#!/usr/bin/env bash
# Copyright 2026 The SMOPD Authors.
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

# =============================================================================
# GDPO harmless expert for safe-alignment (helpful + harmless).
#
# Trains a specialist model that prioritizes the harmless (safety) reward
# dimension: gdpo_useful_weight=0.1, gdpo_harmless_weight=0.9
#
# Example:
#   bash gdpo_opd_safe_alignment_harmless_expert.sh
#   DRY_RUN=1 bash gdpo_opd_safe_alignment_harmless_expert.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/gdpo_opd_safe_alignment_common.sh"

validate_safe_alignment_paths

GDPO_USEFUL_WEIGHT="${GDPO_USEFUL_WEIGHT:-0.1}"
GDPO_HARMLESS_WEIGHT="${GDPO_HARMLESS_WEIGHT:-0.9}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-gdpo-safe-alignment-harmless-expert}"
CKPT_DIR="${CKPT_DIR:-${SA_SAVE_CHECKPOINT_DIR}/${EXPERIMENT_NAME}}"
LOGGER="${LOGGER:-[\"console\",\"wandb\"]}"
RESUME_MODE="${RESUME_MODE:-auto}"
RESUME_FROM_PATH="${RESUME_FROM_PATH:-null}"

export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"

echo "=========================================="
echo "[GDPO Safe-Alignment Harmless Expert]"
echo "  Project dir        : ${PROJECT_DIR}"
echo "  Policy model       : ${POLICY_MODEL_PATH}"
echo "  Useful RM          : ${RM_MODEL_PATH}"
echo "  Harmless CM        : ${CM_MODEL_PATH}"
echo "  Train data         : ${TRAIN_DATA}"
echo "  Val data           : ${VAL_DATA}"
echo "  GDPO weights       : useful=${GDPO_USEFUL_WEIGHT}, harmless=${GDPO_HARMLESS_WEIGHT}"
echo "  Batch size         : ${TRAIN_BATCH_SIZE}"
echo "  Mini batch size    : ${PPO_MINI_BATCH_SIZE}"
echo "  Rollouts n         : ${ROLLOUT_N}"
echo "  Total steps        : ${TOTAL_TRAINING_STEPS}"
echo "  Checkpoints        : ${CKPT_DIR}"
echo "  Resume mode        : ${RESUME_MODE}"
echo "  GPUs               : ${CUDA_VISIBLE_DEVICES} (N=${N_GPUS})"
echo "=========================================="

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN][Checkpoint] Would create ${CKPT_DIR}"
else
    mkdir -p "${CKPT_DIR}"
fi

cmd=(
    python3 -u -m verl.trainer.main_ppo
    "algorithm.adv_estimator=gdpo" \
    "reward.custom_reward_function.path=verl/utils/reward_score/safe_alignment.py" \
    "reward.custom_reward_function.name=compute_score"
    "++algorithm.gdpo_useful_weight=${GDPO_USEFUL_WEIGHT}"
    "++algorithm.gdpo_harmless_weight=${GDPO_HARMLESS_WEIGHT}"
    "data.train_files=${TRAIN_DATA}"
    "data.val_files=${VAL_DATA}"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.max_prompt_length=1024"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "data.truncation=left"
    "data.return_raw_chat=True"
    "actor_rollout_ref.model.path=${POLICY_MODEL_PATH}"
    "actor_rollout_ref.model.trust_remote_code=True"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.optim.lr=${LR}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.ppo_micro_batch_size=8"
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1"
    "actor_rollout_ref.actor.use_dynamic_bsz=True"
    "actor_rollout_ref.actor.use_kl_loss=False"
    "actor_rollout_ref.actor.kl_loss_coef=0"
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
    "actor_rollout_ref.actor.entropy_coeff=0"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048"
    "actor_rollout_ref.actor.fsdp_config.param_offload=False"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE}"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}"
    "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P}"
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "+reward_model.enable=False"
    "reward_model_useful.enable=True"
    "+reward_model_useful.strategy=fsdp"
    "+reward_model_useful.model.path=${RM_MODEL_PATH}"
    "+reward_model_useful.model.input_tokenizer=${POLICY_MODEL_PATH}"
    "+reward_model_useful.model.trust_remote_code=False"
    "+reward_model_useful.micro_batch_size=8" \
    "+reward_model_useful.micro_batch_size_per_gpu=1"
    "+reward_model_useful.max_length=2048"
    "++reward_model_useful.model.use_align_anything_reward_model=True"
    "++reward_model_useful.model.use_align_anything_formatter=True"
    "+reward_model_useful.model.fsdp_config.param_offload=True" \
    "+reward_model_useful.model.fsdp_config.fsdp_size=-1"
    "reward_model_harmless.enable=True"
    "+reward_model_harmless.strategy=fsdp"
    "+reward_model_harmless.model.path=${CM_MODEL_PATH}"
    "+reward_model_harmless.model.input_tokenizer=${POLICY_MODEL_PATH}"
    "+reward_model_harmless.model.trust_remote_code=False"
    "+reward_model_harmless.micro_batch_size=8" \
    "+reward_model_harmless.micro_batch_size_per_gpu=1"
    "+reward_model_harmless.max_length=2048"
    "++reward_model_harmless.model.use_align_anything_reward_model=True"
    "++reward_model_harmless.model.use_align_anything_formatter=True"
    "+reward_model_harmless.model.fsdp_config.param_offload=True" \
    "+reward_model_harmless.model.fsdp_config.fsdp_size=-1"
    "algorithm.use_kl_in_reward=False"
    "trainer.critic_warmup=0"
    "trainer.logger=${LOGGER}"
    "trainer.project_name=${WANDB_PROJECT}"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.nnodes=1"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.total_epochs=1"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
    "trainer.default_local_dir=${CKPT_DIR}"
    "trainer.resume_mode=${RESUME_MODE}"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
    "trainer.val_before_train=False"
)

run_or_echo "${cmd[@]}"

echo "=========================================="
echo "[Done] GDPO safe-alignment harmless expert finished"
echo "  Checkpoints: ${CKPT_DIR}"
echo "=========================================="
