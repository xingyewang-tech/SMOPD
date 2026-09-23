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
import logging
import os

import numpy as np
from omegaconf import DictConfig
import torch

from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.ray_utils import auto_await
from verl.workers.config import DistillationConfig, DistillationTeacherModelConfig, HFModelConfig
from verl.workers.rollout.replica import get_rollout_replica_class

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TeacherModelManager:
    """Teacher model manager."""

    def __init__(
        self,
        config: DictConfig,
        resource_pool: RayResourcePool = None,
    ):
        """
        Initialize the teacher model manager.

        Args:
            config (DictConfig): Teacher model configuration.
            resource_pool (RayResourcePool, optional): Resource pool. Defaults to None.
        """

        # Need dataclass conversion for max_logprobs handling in post_init
        self.config: DistillationConfig = omega_conf_to_dataclass(config)
        self.resource_pool = resource_pool
        self.teacher_model_paths = self._resolve_teacher_model_paths()
        self.teacher_mixture_weights = self._resolve_teacher_mixture_weights()
        self.teacher_mixture_gate_mode = self._resolve_teacher_mixture_gate_mode()
        self._validate_teacher_mixture_gate_config()
        self._initialize_llm_servers()
        self._initialize_async_server_manager()
        self._initialize_router()

        self.sleep()

    def _resolve_teacher_model_paths(self) -> list[str]:
        teacher_model_config = self.config.teacher_model
        if teacher_model_config.model_paths:
            return list(teacher_model_config.model_paths)
        if teacher_model_config.model_path is None:
            raise ValueError("distillation.teacher_model.model_path or model_paths must be set for OPD.")
        return [teacher_model_config.model_path]

    def _resolve_teacher_mixture_weights(self) -> list[float]:
        num_teachers = len(self.teacher_model_paths)
        raw_weights = self.config.teacher_model.mixture_weights
        if raw_weights is None:
            return [1.0 / num_teachers] * num_teachers
        weights = [float(weight) for weight in raw_weights]
        if len(weights) != num_teachers:
            raise ValueError(
                "distillation.teacher_model.mixture_weights must have the same length as model_paths, "
                f"got {len(weights)} weights for {num_teachers} teachers."
            )
        if any(weight < 0 for weight in weights):
            raise ValueError("distillation.teacher_model.mixture_weights must be non-negative.")
        total = sum(weights)
        if total <= 0:
            raise ValueError("distillation.teacher_model.mixture_weights must sum to a positive value.")
        return [weight / total for weight in weights]

    def _resolve_teacher_mixture_gate_mode(self) -> str:
        mode = self.config.teacher_model.mixture_gate_mode or "fixed"
        return str(mode).lower()

    def _teacher_float_list(self, values, field_name: str, default: float) -> list[float]:
        num_teachers = len(self.teacher_model_paths)
        if values is None:
            return [default] * num_teachers
        result = [float(value) for value in values]
        if len(result) != num_teachers:
            raise ValueError(
                f"distillation.teacher_model.{field_name} must have the same length as model_paths, "
                f"got {len(result)} values for {num_teachers} teachers."
            )
        return result

    def _validate_teacher_mixture_gate_config(self) -> None:
        supported_modes = {
            "fixed",
            "reward_failure",
            "scientific",
            "reward_failure_token",
            "scientific_token",
            "scientific_token_trust",
        }
        if self.teacher_mixture_gate_mode not in supported_modes:
            raise ValueError(
                "distillation.teacher_model.mixture_gate_mode must be one of "
                f"{sorted(supported_modes)}, got {self.teacher_mixture_gate_mode!r}."
            )
        if self.teacher_mixture_gate_mode == "fixed":
            return

        num_teachers = len(self.teacher_model_paths)
        if self.config.teacher_model.enable_resource_pool:
            raise ValueError(
                f"{self.teacher_mixture_gate_mode} teacher gating requires colocated teacher computation after reward extraction. "
                "Set distillation.teacher_model.enable_resource_pool=False."
            )
        reward_keys = self.config.teacher_model.mixture_gate_reward_keys
        if reward_keys is None:
            raise ValueError(
                f"{self.teacher_mixture_gate_mode} teacher gating requires "
                "distillation.teacher_model.mixture_gate_reward_keys aligned with model_paths."
            )
        if len(reward_keys) != num_teachers:
            raise ValueError(
                "distillation.teacher_model.mixture_gate_reward_keys must have the same length as model_paths, "
                f"got {len(reward_keys)} keys for {num_teachers} teachers."
            )

        reward_mins = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_reward_mins,
            field_name="mixture_gate_reward_mins",
            default=0.0,
        )
        reward_maxs = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_reward_maxs,
            field_name="mixture_gate_reward_maxs",
            default=1.0,
        )
        for reward_key, reward_min, reward_max in zip(reward_keys, reward_mins, reward_maxs, strict=True):
            if reward_max <= reward_min:
                raise ValueError(
                    "distillation.teacher_model mixture gate reward max must be greater than min, "
                    f"got {reward_key}: min={reward_min}, max={reward_max}."
                )

        confidences = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_confidences,
            field_name="mixture_gate_confidences",
            default=1.0,
        )
        if any(confidence < 0.0 for confidence in confidences):
            raise ValueError("distillation.teacher_model.mixture_gate_confidences must be non-negative.")

        min_weight = float(self.config.teacher_model.mixture_gate_min_weight)
        if min_weight < 0.0:
            raise ValueError("distillation.teacher_model.mixture_gate_min_weight must be non-negative.")
        if min_weight * num_teachers >= 1.0:
            raise ValueError(
                "distillation.teacher_model.mixture_gate_min_weight is too large for the number of teachers: "
                f"{min_weight} * {num_teachers} must be < 1."
            )
        if float(self.config.teacher_model.mixture_gate_failure_power) <= 0.0:
            raise ValueError("distillation.teacher_model.mixture_gate_failure_power must be positive.")
        if float(self.config.teacher_model.mixture_gate_confidence_power) <= 0.0:
            raise ValueError("distillation.teacher_model.mixture_gate_confidence_power must be positive.")
        confidence_floor = float(self.config.teacher_model.mixture_gate_confidence_floor)
        if confidence_floor < 0.0:
            raise ValueError("distillation.teacher_model.mixture_gate_confidence_floor must be non-negative.")
        disagreement_blend = float(self.config.teacher_model.mixture_gate_disagreement_blend)
        if not 0.0 <= disagreement_blend <= 1.0:
            raise ValueError("distillation.teacher_model.mixture_gate_disagreement_blend must be in [0, 1].")
        if float(self.config.teacher_model.mixture_gate_eps) <= 0.0:
            raise ValueError("distillation.teacher_model.mixture_gate_eps must be positive.")
        if (
            self.teacher_mixture_gate_mode
            in {"scientific", "reward_failure_token", "scientific_token", "scientific_token_trust"}
            and not self.config.distillation_loss.loss_settings.use_topk
        ):
            raise ValueError(f"{self.teacher_mixture_gate_mode} teacher gating requires a top-k distillation loss.")
        min_trust = float(self.config.teacher_model.opd_min_trust)
        max_trust = float(self.config.teacher_model.opd_max_trust)
        if not 0.0 <= min_trust <= max_trust <= 1.0:
            raise ValueError(
                "distillation.teacher_model OPD trust bounds must satisfy "
                f"0 <= opd_min_trust <= opd_max_trust <= 1, got {min_trust=} and {max_trust=}."
            )
        if float(self.config.teacher_model.trust_temperature) <= 0.0:
            raise ValueError("distillation.teacher_model.trust_temperature must be positive.")

    def _initialize_llm_servers(self):
        teacher_model_config: DistillationTeacherModelConfig = self.config.teacher_model
        teacher_world_size = (
            teacher_model_config.inference.tensor_model_parallel_size
            * teacher_model_config.inference.data_parallel_size
            * teacher_model_config.inference.pipeline_model_parallel_size
        )
        world_size = (
            self.resource_pool.world_size
            if self.resource_pool  # colocate mode
            else teacher_model_config.n_gpus_per_node * teacher_model_config.nnodes  # standalone mode
        )
        total_num_replicas = world_size // teacher_world_size
        if world_size % teacher_world_size != 0:
            raise ValueError(
                f"Teacher resource world_size ({world_size}) must be divisible by teacher_world_size "
                f"({teacher_world_size})."
            )
        num_teachers = len(self.teacher_model_paths)
        if total_num_replicas < num_teachers:
            raise ValueError(
                "Not enough teacher rollout replicas for multi-teacher OPD: "
                f"world_size={world_size}, teacher_world_size={teacher_world_size}, "
                f"num_replicas={total_num_replicas}, num_teachers={num_teachers}."
            )

        base_replicas = total_num_replicas // num_teachers
        extra_replicas = total_num_replicas % num_teachers
        replicas_per_teacher = [
            base_replicas + (1 if teacher_idx < extra_replicas else 0) for teacher_idx in range(num_teachers)
        ]

        rollout_replica_class = get_rollout_replica_class(teacher_model_config.inference.name)
        rollout_config = teacher_model_config.inference
        self.rollout_replicas = []
        self.teacher_rollout_replicas = []
        self.teacher_server_handles = []
        self.teacher_server_addresses = []
        global_replica_rank = 0

        for teacher_idx, model_path in enumerate(self.teacher_model_paths):
            model_config = HFModelConfig(path=model_path)
            processor = model_config.get_processor()
            text_tokenizer = model_config.tokenizer
            if model_config.tokenizer is None:
                raise ValueError(f"Tokenizer is required for teacher model {model_path}")
            if teacher_idx == 0:
                self.tokenizer = processor
                self.pad_token_id = text_tokenizer.pad_token_id
            elif text_tokenizer.pad_token_id != self.pad_token_id:
                raise ValueError(
                    "Multi-teacher OPD requires compatible tokenizers with the same pad token id, "
                    f"but teacher 0 has {self.pad_token_id} and teacher {teacher_idx} has {text_tokenizer.pad_token_id}."
                )

            teacher_replicas = []
            for _ in range(replicas_per_teacher[teacher_idx]):
                replica = rollout_replica_class(
                    replica_rank=global_replica_rank,
                    config=rollout_config,
                    model_config=model_config,
                    gpus_per_node=teacher_model_config.n_gpus_per_node,
                    is_teacher_model=True,
                )
                teacher_replicas.append(replica)
                self.rollout_replicas.append(replica)
                global_replica_rank += 1
            self.teacher_rollout_replicas.append(teacher_replicas)

        if self.resource_pool:
            split_resource_pools = split_resource_pool(self.resource_pool, split_size=teacher_world_size)
            assert len(split_resource_pools) == len(self.rollout_replicas)
            self._run_all(
                [
                    server.init_colocated(resource_pool)
                    for server, resource_pool in zip(self.rollout_replicas, split_resource_pools, strict=True)
                ]
            )
        else:
            self._run_all([server.init_standalone() for server in self.rollout_replicas])
        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]
        for teacher_replicas in self.teacher_rollout_replicas:
            self.teacher_server_handles.append([server._server_handle for server in teacher_replicas])
            self.teacher_server_addresses.append([server._server_address for server in teacher_replicas])

    def _initialize_async_server_manager(self):
        from verl.experimental.agent_loop.agent_loop import GlobalRequestLoadBalancer
        from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager

        self.load_balancer_handles = []
        self.server_managers = []
        for teacher_addresses, teacher_handles in zip(
            self.teacher_server_addresses, self.teacher_server_handles, strict=True
        ):
            load_balancer_handle = GlobalRequestLoadBalancer.remote(
                server_actor_ids=teacher_addresses,
            )
            self.load_balancer_handles.append(load_balancer_handle)
            self.server_managers.append(
                AsyncTeacherLLMServerManager(
                    config=self.config,
                    servers=list(zip(teacher_addresses, teacher_handles, strict=True)),
                    load_balancer_handle=load_balancer_handle,
                    distillation_config=self.config,
                    pad_token_id=self.pad_token_id,
                )
            )
        self.load_balancer_handle = self.load_balancer_handles[0]
        self.server_manager = self.server_managers[0]

    def _initialize_router(self):
        worker_urls = [f"http://{server_address}" for server_address in self.server_addresses]

        from ..reward_loop.router.naive_router import launch_router_process

        self.router_address, _ = launch_router_process(worker_urls=worker_urls)

    def get_router_address(self):
        return self.router_address

    def compute_logprobs(self, data):
        self.wake_up()
        try:
            return self._run_single(self._compute_logprobs(data))
        finally:
            self.sleep()

    async def _compute_logprobs(self, data):
        teacher_batches = await asyncio.gather(
            *[server_manager.compute_teacher_logprobs_batch(data) for server_manager in self.server_managers]
        )
        if len(teacher_batches) == 1:
            return teacher_batches[0]
        from verl.experimental.teacher_loop.teacher_manager import _mix_teacher_batches

        mixture_weights = self._compute_teacher_mixture_weights(data, teacher_batches)
        distillation_trust = None
        if isinstance(mixture_weights, tuple):
            mixture_weights, distillation_trust = mixture_weights
        mixed_batch = _mix_teacher_batches(
            teacher_batches=teacher_batches,
            mixture_weights=mixture_weights,
            distillation_loss_config=self.config.distillation_loss,
            pad_token_id=self.pad_token_id,
        )
        if distillation_trust is not None:
            mixed_batch.batch["distillation_trust"] = distillation_trust.float()
        return mixed_batch

    def _compute_teacher_mixture_weights(self, data, teacher_batches=None):
        if self.teacher_mixture_gate_mode == "fixed":
            return self.teacher_mixture_weights
        if self.teacher_mixture_gate_mode == "reward_failure":
            return self._compute_reward_failure_gate_weights(data)
        if self.teacher_mixture_gate_mode == "scientific":
            if teacher_batches is None:
                raise ValueError("scientific teacher gating requires teacher_batches.")
            return self._compute_scientific_gate_weights(data, teacher_batches)
        if self.teacher_mixture_gate_mode == "reward_failure_token":
            if teacher_batches is None:
                raise ValueError("reward_failure_token teacher gating requires teacher_batches.")
            return self._compute_token_reward_failure_gate_weights(data, teacher_batches)
        if self.teacher_mixture_gate_mode == "scientific_token":
            if teacher_batches is None:
                raise ValueError("scientific_token teacher gating requires teacher_batches.")
            return self._compute_scientific_token_gate_weights(data, teacher_batches)
        if self.teacher_mixture_gate_mode == "scientific_token_trust":
            if teacher_batches is None:
                raise ValueError("scientific_token_trust teacher gating requires teacher_batches.")
            return self._compute_scientific_token_trust_gate_weights(data, teacher_batches)
        raise ValueError(f"Unsupported teacher mixture gate mode: {self.teacher_mixture_gate_mode}")

    def _compute_reward_failures(self, data):
        num_teachers = len(self.teacher_model_paths)
        reward_keys = list(self.config.teacher_model.mixture_gate_reward_keys)
        reward_mins = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_reward_mins,
            field_name="mixture_gate_reward_mins",
            default=0.0,
        )
        reward_maxs = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_reward_maxs,
            field_name="mixture_gate_reward_maxs",
            default=1.0,
        )
        failures = []
        batch_size = len(data)
        for reward_key, reward_min, reward_max in zip(reward_keys, reward_mins, reward_maxs, strict=True):
            if reward_key not in data.non_tensor_batch:
                raise ValueError(
                    f"reward_failure teacher gating needs reward key {reward_key!r} in non_tensor_batch. "
                    f"Available keys: {list(data.non_tensor_batch.keys())}. "
                    "This gate must run after reward extraction."
                )
            reward_values = torch.as_tensor(
                np.asarray(data.non_tensor_batch[reward_key], dtype=np.float32),
                dtype=torch.float32,
            ).reshape(-1)
            if reward_values.numel() != batch_size:
                raise ValueError(
                    f"Reward key {reward_key!r} has {reward_values.numel()} values, "
                    f"but teacher batch size is {batch_size}."
                )
            success = ((reward_values - reward_min) / (reward_max - reward_min)).clamp(0.0, 1.0)
            failures.append(1.0 - success)

        return torch.stack(failures, dim=0)

    def _normalize_gate_weights(self, raw_weights: torch.Tensor) -> torch.Tensor:
        num_teachers = len(self.teacher_model_paths)
        normalized_weights = raw_weights / raw_weights.sum(dim=0, keepdim=True).clamp_min(1.0e-12)
        min_weight = float(self.config.teacher_model.mixture_gate_min_weight)
        if min_weight > 0.0:
            normalized_weights = min_weight + (1.0 - min_weight * num_teachers) * normalized_weights
        return normalized_weights

    def _compute_reward_failure_gate_weights(self, data):
        num_teachers = len(self.teacher_model_paths)
        failure_tensor = self._compute_reward_failures(data)
        confidences = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_confidences,
            field_name="mixture_gate_confidences",
            default=1.0,
        )
        base_weights = torch.tensor(self.teacher_mixture_weights, dtype=torch.float32).reshape(num_teachers, 1)
        confidence_weights = torch.tensor(confidences, dtype=torch.float32).reshape(num_teachers, 1)
        gate_eps = float(self.config.teacher_model.mixture_gate_eps)
        failure_power = float(self.config.teacher_model.mixture_gate_failure_power)

        raw_weights = base_weights * confidence_weights * (failure_tensor + gate_eps).pow(failure_power)
        normalized_weights = self._normalize_gate_weights(raw_weights)

        return [normalized_weights[teacher_idx] for teacher_idx in range(num_teachers)]

    def _teacher_response_mask(self, data, teacher_logprobs: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = teacher_logprobs.shape[:2]
        if "response_mask" not in data.batch:
            return torch.ones((batch_size, seq_len), dtype=torch.bool)

        response_mask = data.batch["response_mask"].bool().cpu()
        if response_mask.shape == (batch_size, seq_len):
            return response_mask

        if response_mask.ndim == 2 and response_mask.shape[0] == batch_size and "prompts" in data.batch:
            prompt_width = data.batch["prompts"].shape[1]
            if prompt_width + response_mask.shape[1] == seq_len:
                prompt_pad = torch.zeros((batch_size, prompt_width), dtype=torch.bool)
                return torch.cat([prompt_pad, response_mask], dim=1)

        if response_mask.ndim == 2 and response_mask.shape[0] == batch_size and response_mask.shape[1] < seq_len:
            pad_width = seq_len - response_mask.shape[1]
            prompt_pad = torch.zeros((batch_size, pad_width), dtype=torch.bool)
            return torch.cat([prompt_pad, response_mask], dim=1)

        return torch.ones((batch_size, seq_len), dtype=torch.bool)

    def _compute_topk_token_confidence_scores(self, data, teacher_batches) -> torch.Tensor:
        confidences = []
        gate_eps = float(self.config.teacher_model.mixture_gate_eps)

        for batch in teacher_batches:
            logprobs = batch.batch["teacher_logprobs"].float().cpu()
            mask = self._teacher_response_mask(data, logprobs)
            topk = max(int(logprobs.shape[-1]), 1)
            probs = torch.softmax(logprobs, dim=-1)
            entropy = -(probs * probs.clamp_min(gate_eps).log()).sum(dim=-1)
            entropy_confidence = 1.0 - entropy / max(float(np.log(topk)), gate_eps) if topk > 1 else torch.ones_like(entropy)
            if topk > 1:
                sorted_probs = torch.sort(probs, dim=-1, descending=True).values
                margin_confidence = (sorted_probs[..., 0] - sorted_probs[..., 1]).clamp(0.0, 1.0)
            else:
                margin_confidence = torch.ones_like(entropy_confidence)
            token_confidence = (0.5 * entropy_confidence + 0.5 * margin_confidence).clamp(0.0, 1.0)
            token_confidence = torch.where(mask, token_confidence, torch.ones_like(token_confidence))
            confidences.append(token_confidence)

        return torch.stack(confidences, dim=0)

    def _compute_topk_confidences(self, data, teacher_batches) -> torch.Tensor:
        token_confidences = self._compute_topk_token_confidence_scores(data, teacher_batches)
        mask = self._teacher_response_mask(data, teacher_batches[0].batch["teacher_logprobs"].float().cpu())
        masked_confidence = token_confidences * mask.unsqueeze(0).float()
        seq_confidence = masked_confidence.sum(dim=2) / mask.float().sum(dim=1).clamp_min(1.0).unsqueeze(0)
        confidence_floor = float(self.config.teacher_model.mixture_gate_confidence_floor)
        confidence_power = float(self.config.teacher_model.mixture_gate_confidence_power)
        return (seq_confidence + confidence_floor).pow(confidence_power)

    def _compute_topk_token_confidences(self, data, teacher_batches) -> torch.Tensor:
        token_confidences = self._compute_topk_token_confidence_scores(data, teacher_batches)
        confidence_floor = float(self.config.teacher_model.mixture_gate_confidence_floor)
        confidence_power = float(self.config.teacher_model.mixture_gate_confidence_power)
        return (token_confidences + confidence_floor).pow(confidence_power)

    def _compute_top1_disagreement(self, data, teacher_batches) -> torch.Tensor:
        if len(teacher_batches) <= 1:
            return torch.zeros(len(data), dtype=torch.float32)

        token_disagreement = self._compute_top1_token_disagreement(data, teacher_batches)
        mask = self._teacher_response_mask(data, teacher_batches[0].batch["teacher_logprobs"].float().cpu())
        return (token_disagreement * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)

    def _compute_top1_token_disagreement(self, data, teacher_batches) -> torch.Tensor:
        if len(teacher_batches) <= 1:
            teacher_logprobs = teacher_batches[0].batch["teacher_logprobs"].float().cpu()
            return torch.zeros(teacher_logprobs.shape[:2], dtype=torch.float32)

        top1_ids = [batch.batch["teacher_ids"][..., 0].cpu() for batch in teacher_batches]
        mask = self._teacher_response_mask(data, teacher_batches[0].batch["teacher_logprobs"].float().cpu())
        disagreements = []
        num_pairs = 0
        for left_idx in range(len(top1_ids)):
            for right_idx in range(left_idx + 1, len(top1_ids)):
                pair_disagree = (top1_ids[left_idx] != top1_ids[right_idx]).float() * mask.float()
                disagreements.append(pair_disagree)
                num_pairs += 1
        if num_pairs == 0:
            return torch.zeros_like(top1_ids[0], dtype=torch.float32)
        return torch.stack(disagreements, dim=0).mean(dim=0).clamp(0.0, 1.0)

    def _compute_scientific_gate_weights(self, data, teacher_batches):
        num_teachers = len(self.teacher_model_paths)
        failure_tensor = self._compute_reward_failures(data)
        configured_confidences = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_confidences,
            field_name="mixture_gate_confidences",
            default=1.0,
        )
        base_weights = torch.tensor(self.teacher_mixture_weights, dtype=torch.float32).reshape(num_teachers, 1)
        configured_confidence_weights = torch.tensor(configured_confidences, dtype=torch.float32).reshape(num_teachers, 1)
        teacher_confidences = self._compute_topk_confidences(data, teacher_batches)
        gate_eps = float(self.config.teacher_model.mixture_gate_eps)
        failure_power = float(self.config.teacher_model.mixture_gate_failure_power)

        raw_weights = (
            base_weights
            * configured_confidence_weights
            * teacher_confidences
            * (failure_tensor + gate_eps).pow(failure_power)
        )
        normalized_weights = raw_weights / raw_weights.sum(dim=0, keepdim=True).clamp_min(1.0e-12)

        disagreement_blend = float(self.config.teacher_model.mixture_gate_disagreement_blend)
        if disagreement_blend > 0.0:
            disagreement = self._compute_top1_disagreement(data, teacher_batches).reshape(1, -1)
            blend = (disagreement_blend * disagreement).clamp(0.0, 1.0)
            normalized_weights = (1.0 - blend) * normalized_weights + blend * base_weights

        normalized_weights = self._normalize_gate_weights(normalized_weights)
        return [normalized_weights[teacher_idx] for teacher_idx in range(num_teachers)]

    def _compute_token_reward_confidence_weights(self, data, teacher_batches):
        num_teachers = len(self.teacher_model_paths)
        failure_tensor = self._compute_reward_failures(data)
        configured_confidences = self._teacher_float_list(
            self.config.teacher_model.mixture_gate_confidences,
            field_name="mixture_gate_confidences",
            default=1.0,
        )
        base_weights = torch.tensor(self.teacher_mixture_weights, dtype=torch.float32).reshape(num_teachers, 1, 1)
        configured_confidence_weights = torch.tensor(configured_confidences, dtype=torch.float32).reshape(
            num_teachers, 1, 1
        )
        teacher_confidences = self._compute_topk_token_confidences(data, teacher_batches)
        gate_eps = float(self.config.teacher_model.mixture_gate_eps)
        failure_power = float(self.config.teacher_model.mixture_gate_failure_power)

        raw_weights = (
            base_weights
            * configured_confidence_weights
            * teacher_confidences
            * (failure_tensor + gate_eps).pow(failure_power).unsqueeze(-1)
        )
        return raw_weights / raw_weights.sum(dim=0, keepdim=True).clamp_min(1.0e-12)

    def _compute_token_reward_failure_gate_weights(self, data, teacher_batches):
        normalized_weights = self._compute_token_reward_confidence_weights(data, teacher_batches)
        normalized_weights = self._normalize_gate_weights(normalized_weights)
        return [normalized_weights[teacher_idx] for teacher_idx in range(len(self.teacher_model_paths))]

    def _compute_scientific_token_gate_weights(self, data, teacher_batches):
        num_teachers = len(self.teacher_model_paths)
        normalized_weights = self._compute_scientific_token_gate_weight_tensor(data, teacher_batches)
        return [normalized_weights[teacher_idx] for teacher_idx in range(num_teachers)]

    def _compute_scientific_token_gate_weight_tensor(self, data, teacher_batches) -> torch.Tensor:
        num_teachers = len(self.teacher_model_paths)
        normalized_weights = self._compute_token_reward_confidence_weights(data, teacher_batches)
        disagreement_blend = float(self.config.teacher_model.mixture_gate_disagreement_blend)
        if disagreement_blend > 0.0:
            base_weights = torch.tensor(self.teacher_mixture_weights, dtype=torch.float32).reshape(num_teachers, 1, 1)
            disagreement = self._compute_top1_token_disagreement(data, teacher_batches).reshape(
                1,
                *teacher_batches[0].batch["teacher_logprobs"].shape[:2],
            )
            blend = (disagreement_blend * disagreement).clamp(0.0, 1.0)
            normalized_weights = (1.0 - blend) * normalized_weights + blend * base_weights

        return self._normalize_gate_weights(normalized_weights)

    def _transform_teacher_anchor_trust(self, trust: torch.Tensor) -> torch.Tensor:
        trust_temperature = float(self.config.teacher_model.trust_temperature)
        trust_threshold = float(self.config.teacher_model.trust_threshold)
        if abs(trust_temperature - 1.0) > 1.0e-12:
            trust = torch.sigmoid((trust - trust_threshold) / trust_temperature)
        return trust.clamp(
            min=float(self.config.teacher_model.opd_min_trust),
            max=float(self.config.teacher_model.opd_max_trust),
        )

    def _compute_scientific_token_trust_gate_weights(self, data, teacher_batches):
        num_teachers = len(self.teacher_model_paths)
        normalized_weights = self._compute_scientific_token_gate_weight_tensor(data, teacher_batches)
        teacher_confidences = self._compute_topk_token_confidences(data, teacher_batches)
        distillation_trust = (normalized_weights * teacher_confidences).sum(dim=0)
        distillation_trust = self._transform_teacher_anchor_trust(distillation_trust)
        return [normalized_weights[teacher_idx] for teacher_idx in range(num_teachers)], distillation_trust

    @auto_await
    async def wake_up(self):
        """Wake up all rollout replica instances."""
        await self._run_all([replica.wake_up() for replica in self.rollout_replicas])

    @auto_await
    async def sleep(self):
        """Sleep all rollout replica instances."""
        await self._run_all([replica.sleep() for replica in self.rollout_replicas])

    @auto_await
    async def _run_all(self, tasks: list[asyncio.Task]):
        await asyncio.gather(*tasks)

    def _run_single(self, task):
        async def run():
            return await task

        return asyncio.run(run())
