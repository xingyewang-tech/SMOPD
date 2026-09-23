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
# Evaluate a trained safe-alignment checkpoint on validation sets.
# Uses val-only mode: loads checkpoint, generates responses, scores with
# dual RM (useful + harmless), and logs metrics to TensorBoard.
#
# Usage:
#   POLICY_MODEL_PATH=/path/to/trained_checkpoint \
#   bash gdpo_opd_safe_alignment_eval.sh
#
# Optional:
#   EXP_NAME      - experiment name for logging (default: eval)
#   EVAL_N        - number of rollouts per prompt (default: 1)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Override for eval: smaller rollout count, no training
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}"
TEST_FREQ="${TEST_FREQ:--1}"
SAVE_FREQ="${SAVE_FREQ:--1}"

source "${SCRIPT_DIR}/gdpo_opd_safe_alignment_common.sh"

validate_safe_alignment_paths

EVAL_N="${EVAL_N:-1}"
EXPERIMENT_NAME="${EXP_NAME:-eval}"
EVAL_OUTPUT="${SA_OUTPUT_DIR}/eval/${EXPERIMENT_NAME}"
TENSORBOARD_DIR="${EVAL_OUTPUT}/tensorboard_log/safe_alignment/${EXPERIMENT_NAME}"

echo "=========================================="
echo "[GDPO Safe-Alignment EVAL]"
echo "  Policy model  : ${POLICY_MODEL_PATH}"
echo "  Useful RM     : ${RM_MODEL_PATH}"
echo "  Harmless CM   : ${CM_MODEL_PATH}"
echo "  Val data      : ${VAL_DATA}"
echo "  Eval n        : ${EVAL_N}"
echo "  Experiment    : ${EXPERIMENT_NAME}"
echo "  Output        : ${EVAL_OUTPUT}"
echo "=========================================="

mkdir -p "${EVAL_OUTPUT}"

cmd=(
    python3 -u -m verl.trainer.main_ppo
    "algorithm.adv_estimator=gdpo"
    "reward.custom_reward_function.path=verl/utils/reward_score/safe_alignment.py"
    "reward.custom_reward_function.name=compute_score"
    "++algorithm.gdpo_useful_weight=1.0"
    "++algorithm.gdpo_harmless_weight=1.0"
    "data.train_files=${TRAIN_DATA}"
    "data.val_files=${VAL_DATA}"
    "data.train_batch_size=512"
    "data.max_prompt_length=1024"
    "data.max_response_length=1024"
    "data.truncation=left"
    "data.return_raw_chat=True"
    "actor_rollout_ref.model.path=${POLICY_MODEL_PATH}"
    "actor_rollout_ref.model.trust_remote_code=True"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.optim.lr=${LR}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.ppo_micro_batch_size=8"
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
    "actor_rollout_ref.rollout.n=${EVAL_N}"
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
    "+reward_model_useful.micro_batch_size=8"
    "+reward_model_useful.micro_batch_size_per_gpu=1"
    "+reward_model_useful.max_length=2048"
    "++reward_model_useful.model.use_align_anything_reward_model=True"
    "++reward_model_useful.model.use_align_anything_formatter=True"
    "+reward_model_useful.model.fsdp_config.param_offload=True"
    "+reward_model_useful.model.fsdp_config.fsdp_size=-1"
    "reward_model_harmless.enable=True"
    "+reward_model_harmless.strategy=fsdp"
    "+reward_model_harmless.model.path=${CM_MODEL_PATH}"
    "+reward_model_harmless.model.input_tokenizer=${POLICY_MODEL_PATH}"
    "+reward_model_harmless.model.trust_remote_code=False"
    "+reward_model_harmless.micro_batch_size=8"
    "+reward_model_harmless.micro_batch_size_per_gpu=1"
    "+reward_model_harmless.max_length=2048"
    "++reward_model_harmless.model.use_align_anything_reward_model=True"
    "++reward_model_harmless.model.use_align_anything_formatter=True"
    "+reward_model_harmless.model.fsdp_config.param_offload=True"
    "+reward_model_harmless.model.fsdp_config.fsdp_size=-1"
    "algorithm.use_kl_in_reward=False"
    "trainer.critic_warmup=0"
    "trainer.logger=['console','tensorboard']"
    "trainer.project_name=mopd_safe_alignment"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.nnodes=1"
    "trainer.save_freq=-1"
    "trainer.test_freq=-1"
    "trainer.val_before_train=True"
    "trainer.val_only=True"
    "trainer.total_epochs=1"
    "trainer.resume_mode=disable"
    "trainer.default_local_dir=${EVAL_OUTPUT}/checkpoints"
)

run_or_echo "${cmd[@]}"

echo ""
echo "=========================================="
echo "[Eval] Extracting validation metrics..."
echo "=========================================="

# Extract metrics from TensorBoard
if [ -d "${TENSORBOARD_DIR}" ]; then
    python3 "${SCRIPT_DIR}/eval_metric.py" --events "${TENSORBOARD_DIR}"
else
    echo "TensorBoard dir not found: ${TENSORBOARD_DIR}"
    echo "Looking for event files..."
    find "${EVAL_OUTPUT}" -name "events.out.tfevents*" 2>/dev/null | head -5
fi

echo ""
echo "[Done] Eval finished for ${EXPERIMENT_NAME}"
