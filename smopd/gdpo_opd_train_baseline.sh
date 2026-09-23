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
# Train the direct GDPO baseline for the reward-conflict + OPD experiment.
#
# This is the no-OPD comparison run:
#   base model -> GDPO on ["accuracy_reward","format_reward"]
#
# It intentionally does NOT set +algorithm.gdpo_reward_weights, so the baseline
# uses the GDPO reward keys directly instead of a hand-assigned expert weighting.
#
# Example:
#   MODEL_FAMILY=qwen2_5_1_5b TOTAL_EPOCHS=5 bash gdpo_opd_train_baseline.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/gdpo_opd_common.sh"

configure_model_profile
export_tool_reward_env
require_reward_script
prepare_model
prepare_dataset

GDPO_REWARD_KEYS='["accuracy_reward","format_reward"]'

RESULT_ROOT="${RESULT_ROOT:-$(default_result_root)}"
CKPT_DIR="${CKPT_DIR:-${RESULT_ROOT}/gdpo_baseline_no_opd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${MODEL_SLUG}-gdpo-baseline-no-opd}"
LOGGER="${LOGGER:-[\"console\",\"wandb\"]}"
RESUME_MODE="${RESUME_MODE:-auto}"
RESUME_FROM_PATH="${RESUME_FROM_PATH:-null}"

export WANDB_PROJECT="${WANDB_PROJECT:-GDPO-OPD-reward-conflict-${MODEL_SLUG}}"
export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"

echo "=========================================="
echo "[GDPO Baseline] no OPD"
echo "  Project dir    : ${PROJECT_DIR}"
echo "  Model          : ${MODEL_DIR}"
echo "  Train data     : ${DATASET_DIR}/train.parquet"
echo "  Val data       : ${DATASET_DIR}/test.parquet"
echo "  Reward script  : ${REWARD_SCRIPT}"
echo "  Reward keys    : ${GDPO_REWARD_KEYS}"
echo "  Reward weights : not set"
echo "  Checkpoints    : ${CKPT_DIR}"
echo "  Resume mode    : ${RESUME_MODE}"
echo "  GPUs           : ${CUDA_VISIBLE_DEVICES} (N=${N_GPUS})"
echo "=========================================="

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN][Checkpoint] Would create ${CKPT_DIR}"
else
    mkdir -p "${CKPT_DIR}"
fi

cmd=(
    python3 -u -m verl.trainer.main_ppo
    "algorithm.adv_estimator=gdpo"
    "+algorithm.gdpo_reward_keys=${GDPO_REWARD_KEYS}"
    "data.train_files=${DATASET_DIR}/train.parquet"
    "data.val_files=${DATASET_DIR}/test.parquet"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.val_batch_size=${VAL_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "data.filter_overlong_prompts=True"
    "actor_rollout_ref.model.path=${MODEL_DIR}"
    "actor_rollout_ref.actor.optim.lr=${LR}"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.use_dynamic_bsz=True"
    "actor_rollout_ref.actor.use_kl_loss=False"
    "actor_rollout_ref.actor.kl_loss_coef=0.001"
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD}"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE}"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "algorithm.kl_ctrl.kl_coef=0.001"
    "reward.custom_reward_function.path=${REWARD_SCRIPT}"
    "reward.custom_reward_function.name=compute_score"
    "reward.reward_manager.name=gdpo"
    "trainer.critic_warmup=0"
    "trainer.logger=${LOGGER}"
    "trainer.project_name=${WANDB_PROJECT}"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.nnodes=1"
    "trainer.save_freq=${SAVE_FREQ:-5}"
    "trainer.test_freq=${TEST_FREQ:-10}"
    "trainer.default_local_dir=${CKPT_DIR}"
    "trainer.resume_mode=${RESUME_MODE}"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
    "trainer.total_epochs=${TOTAL_EPOCHS:-15}"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-null}"
    "trainer.val_before_train=False"
)

run_or_echo "${cmd[@]}"

echo "=========================================="
echo "[Done] GDPO baseline finished"
echo "  Checkpoints: ${CKPT_DIR}"
echo "=========================================="
