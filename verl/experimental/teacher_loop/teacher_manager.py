# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import math
from typing import Any, Optional, Sequence
from uuid import uuid4

import ray
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch.nn import functional as F

from verl.experimental.agent_loop import AsyncLLMServerManager
from verl.protocol import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import DistillationConfig, DistillationLossConfig


MISSING_LOGPROB = -1.0e9
TeacherMixtureWeights = Sequence[float | torch.Tensor]


def _teacher_log_weight(weight: float | torch.Tensor, target_logprobs: torch.Tensor) -> float | torch.Tensor:
    """Return log mixture weight broadcastable to teacher_logprobs.

    Weight may be a scalar, a per-sequence tensor with shape ``(batch,)``, or a
    per-token tensor with shape ``(batch, seq_len)``.
    """
    if torch.is_tensor(weight):
        log_weight = weight.to(device=target_logprobs.device, dtype=torch.float32).clamp_min(1.0e-12).log()
        while log_weight.ndim < target_logprobs.ndim:
            log_weight = log_weight.unsqueeze(-1)
        return log_weight
    return math.log(max(float(weight), 1.0e-12))


def _mix_sampled_token_teacher_batches(
    teacher_batches: list[DataProto],
    mixture_weights: TeacherMixtureWeights,
) -> DataProto:
    """Mix teacher logprobs for sampled-token KL estimators.

    In this mode each teacher returns the log probability of the same sampled
    student token. The correct mixture teacher probability is:
        log q(a|s) = logsumexp_m(log alpha_m + log q_m(a|s)).
    """
    teacher_ids = [batch.batch["teacher_ids"] for batch in teacher_batches]
    first_ids = teacher_ids[0]
    for ids in teacher_ids[1:]:
        if not torch.equal(first_ids, ids):
            raise ValueError(
                "Multi-teacher sampled-token OPD requires matching teacher token ids. "
                "Check that all teachers use compatible tokenizers."
            )

    weighted_logprobs = []
    for batch, weight in zip(teacher_batches, mixture_weights, strict=True):
        teacher_logprobs = batch.batch["teacher_logprobs"].float()
        weighted_logprobs.append(teacher_logprobs + _teacher_log_weight(weight, teacher_logprobs))
    mixed_logprobs = torch.logsumexp(torch.stack(weighted_logprobs, dim=0), dim=0)
    mixed_batch = TensorDict(
        {
            "teacher_ids": first_ids,
            "teacher_logprobs": mixed_logprobs,
        },
        batch_size=len(teacher_batches[0]),
    )
    return DataProto(batch=mixed_batch)


def _mix_topk_teacher_batches(
    teacher_batches: list[DataProto],
    mixture_weights: TeacherMixtureWeights,
    topk: int,
    pad_token_id: int,
) -> DataProto:
    """Mix teacher top-k distributions with a vectorized component-top-k rule.

    Each teacher contributes log(alpha_m) + log p_m(token|prefix) for its top-k
    tokens. ``alpha_m`` may be global, per-sequence, or per-token. We concatenate
    all teacher components and keep the largest global top-k entries. If the same
    token appears from multiple teachers it may appear more than once; this is a
    fast approximation to exact union + logsumexp that preserves the component
    mixture mass without a per-token Python loop.
    """
    weighted_logprobs = []
    teacher_ids = []
    for batch, weight in zip(teacher_batches, mixture_weights, strict=True):
        teacher_ids.append(batch.batch["teacher_ids"])
        teacher_logprobs = batch.batch["teacher_logprobs"].float()
        weighted_logprobs.append(teacher_logprobs + _teacher_log_weight(weight, teacher_logprobs))

    concatenated_ids = torch.cat(teacher_ids, dim=-1)
    concatenated_logprobs = torch.cat(weighted_logprobs, dim=-1)
    target_topk = min(topk, concatenated_logprobs.shape[-1])
    top_logprobs, top_indices = torch.topk(concatenated_logprobs, k=target_topk, dim=-1)
    top_ids = torch.gather(concatenated_ids, dim=-1, index=top_indices)

    if target_topk < topk:
        pad_shape = top_logprobs.shape[:-1] + (topk - target_topk,)
        top_ids = torch.cat(
            [
                top_ids,
                torch.full(pad_shape, pad_token_id, dtype=top_ids.dtype, device=top_ids.device),
            ],
            dim=-1,
        )
        top_logprobs = torch.cat(
            [
                top_logprobs,
                torch.full(pad_shape, MISSING_LOGPROB, dtype=top_logprobs.dtype, device=top_logprobs.device),
            ],
            dim=-1,
        )

    mixed_batch = TensorDict(
        {
            "teacher_ids": top_ids,
            "teacher_logprobs": top_logprobs,
        },
        batch_size=len(teacher_batches[0]),
    )
    return DataProto(batch=mixed_batch)


def _mix_teacher_batches(
    teacher_batches: list[DataProto],
    mixture_weights: TeacherMixtureWeights,
    distillation_loss_config: DistillationLossConfig,
    pad_token_id: int,
) -> DataProto:
    if len(teacher_batches) == 1:
        return teacher_batches[0]
    if distillation_loss_config.loss_settings.use_topk:
        if distillation_loss_config.topk is None:
            raise ValueError("Multi-teacher top-k OPD requires distillation.distillation_loss.topk to be set.")
        return _mix_topk_teacher_batches(
            teacher_batches=teacher_batches,
            mixture_weights=mixture_weights,
            topk=distillation_loss_config.topk,
            pad_token_id=pad_token_id,
        )
    return _mix_sampled_token_teacher_batches(
        teacher_batches=teacher_batches,
        mixture_weights=mixture_weights,
    )


def _get_teacher_sampling_params(
    distillation_config: DistillationConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    if distillation_config.teacher_model.inference.temperature != 1.0:
        raise NotImplementedError("vLLM does not support temperature for prompt_logprobs.")

    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return {
        "max_tokens": 1,
        "temperature": distillation_config.teacher_model.inference.temperature,
        "prompt_logprobs": num_logprobs,
    }


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


def _unpad_teacher_inputs(data: DataProto) -> tuple[list[int], int, int]:
    """Unpad valid sequence ids and prompt/response lengths from a single sample.
    The sample is a left-padded prompt concatenated with a right-padded response.
    TODO(wuxibin): remove padding and use tensordict.
    """
    assert len(data) == 1, "Teacher logprob computation expects a single sample"

    input_ids = data.batch["input_ids"][0]
    attention_mask = data.batch["attention_mask"][0]
    prompt_width = data.batch["prompts"][0].shape[0]
    response_width = data.batch["responses"][0].shape[0]
    assert attention_mask.shape[0] == prompt_width + response_width, (
        "attention_mask sequence length must match prompt and response widths"
    )
    valid_prompt_length = int(attention_mask[:prompt_width].sum().item())
    valid_response_length = int(attention_mask[-response_width:].sum().item())
    prompt_num_padding = prompt_width - valid_prompt_length
    sequence_ids = input_ids[prompt_num_padding : prompt_width + valid_response_length]
    sequence_ids = normalize_token_ids(sequence_ids)
    return sequence_ids, valid_prompt_length, valid_response_length


class AsyncTeacherLLMServerManager(AsyncLLMServerManager):
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        servers: list[tuple[str, ray.actor.ActorHandle]],
        load_balancer_handle: ray.actor.ActorHandle,
        distillation_config: DictConfig | DistillationConfig,
        pad_token_id: int,
    ):
        super().__init__(config=config, servers=servers, load_balancer_handle=load_balancer_handle)
        if isinstance(distillation_config, DistillationConfig):
            self.distillation_config = distillation_config
        else:
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(distillation_config)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.pad_token_id = pad_token_id

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        multi_modal_data = multi_modal_data or {}
        teacher_output = await self.generate(
            request_id=uuid4().hex,
            prompt_ids=sequence_ids,
            sampling_params=_get_teacher_sampling_params(self.distillation_config, self.distillation_loss_config),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
        )
        # Shapes: # S, (1 or K), where S is the response length, K is either 1 or topk depending on
        # the distillation loss settings.
        teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
        teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
        assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
        return teacher_ids, teacher_logprobs

    async def compute_teacher_logprobs_batch(self, data: DataProto) -> DataProto:
        """Compute teacher log probabilities for a batch of prompt-response pairs."""
        multi_modal_data_batch = data.non_tensor_batch.get("teacher_multi_modal_data")
        tasks = []
        lengths = []
        prompt_width = data.batch["prompts"].shape[1]
        response_width = data.batch["responses"].shape[1]

        # Compute logprobs for each sample in the batch
        for i in range(len(data)):
            item = data[i : i + 1]
            sequence_ids, prompt_length, response_length = _unpad_teacher_inputs(item)
            multi_modal_data = None if multi_modal_data_batch is None else multi_modal_data_batch[i]
            lengths.append((prompt_length, response_length))
            tasks.append(
                asyncio.create_task(
                    self.compute_teacher_logprobs_single(
                        sequence_ids=sequence_ids,
                        multi_modal_data=multi_modal_data,
                    )
                )
            )
        outputs = await asyncio.gather(*tasks)

        # Pad the teacher logprobs and ids
        padded_teacher_ids = []
        padded_teacher_logprobs = []
        for (teacher_ids, teacher_logprobs), (prompt_length, response_length) in zip(outputs, lengths, strict=True):
            padded_ids, padded_logprobs = _pad_teacher_outputs(
                teacher_ids,
                teacher_logprobs,
                prompt_width=prompt_width,
                response_width=response_width,
                prompt_length=prompt_length,
                response_length=response_length,
                pad_token_id=self.pad_token_id,
            )
            padded_teacher_ids.append(padded_ids)
            padded_teacher_logprobs.append(padded_logprobs)

        batch = TensorDict(
            {
                "teacher_ids": torch.cat(padded_teacher_ids),
                "teacher_logprobs": torch.cat(padded_teacher_logprobs),
            },
            batch_size=len(data),
        )
        return DataProto(batch=batch)
