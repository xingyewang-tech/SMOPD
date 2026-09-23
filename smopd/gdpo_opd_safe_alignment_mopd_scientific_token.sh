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
# Scientific Token Gate MOPD: Multi-Teacher OPD with token-level scientific gating
#
# Unlike sequence-level scientific gate, this operates per-token:
#   - Sequence-level: reward failure weights (same as scientific)
#   - Token-level: teacher confidence + cross-teacher disagreement
# This allows "listen to harmless expert on this token, useful expert on that token"
#
# Usage:
#   TEACHER_GATE_MODE=scientific_token \
#   bash gdpo_opd_safe_alignment_mopd_scientific_token.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

source "${SCRIPT_DIR}/gdpo_opd_safe_alignment_common.sh"

validate_safe_alignment_paths

# --- Teacher model paths ---
SMOPD_CKPT_DIR="${SMOPD_CKPT_DIR:-${HOME}/smopd_runs/checkpoints/safe_alignment}"
USEFUL_TEACHER_PATH="${USEFUL_TEACHER_PATH:-${SMOPD_CKPT_DIR}/gdpo-safe-alignment-useful-expert/global_step_100/actor/huggingface}"
HARMLESS_TEACHER_PATH="${HARMLESS_TEACHER_PATH:-${SMOPD_CKPT_DIR}/gdpo-safe-alignment-harmless-expert/global_step_100/actor/huggingface}"

# --- MOPD config ---
TEACHER_MIXTURE_WEIGHTS="${TEACHER_MIXTURE_WEIGHTS:-[0.5,0.5]}"
TEACHER_GATE_MODE="${TEACHER_GATE_MODE:-scientific_token}"
OPD_LOSS_MODE="${OPD_LOSS_MODE:-forward_kl_topk}"
OPD_TOPK="${OPD_TOPK:-32}"
OPD_COEF="${OPD_COEF:-1.0}"
# Ablation knob: USE_TASK_REWARDS=False drops the balanced GDPO anchor (task-guide) loss.
USE_TASK_REWARDS="${USE_TASK_REWARDS:-True}"
TEACHER_TP_SIZE="${TEACHER_TP_SIZE:-1}"
TEACHER_GPU_MEM_UTIL="${TEACHER_GPU_MEM_UTIL:-0.3}"

# --- Scientific gate config ---
# Teacher 0 = useful expert -> paired with reward_useful
# Teacher 1 = harmless expert -> paired with reward_harmless
TEACHER_GATE_REWARD_KEYS="${TEACHER_GATE_REWARD_KEYS:-[reward_useful,reward_harmless]}"
TEACHER_GATE_REWARD_MINS="${TEACHER_GATE_REWARD_MINS:-[-5.0,-5.0]}"
TEACHER_GATE_REWARD_MAXS="${TEACHER_GATE_REWARD_MAXS:-[10.0,10.0]}"
TEACHER_GATE_MIN_WEIGHT="${TEACHER_GATE_MIN_WEIGHT:-0.2}"
TEACHER_GATE_FAILURE_POWER="${TEACHER_GATE_FAILURE_POWER:-1.0}"
TEACHER_GATE_CONFIDENCE_POWER="${TEACHER_GATE_CONFIDENCE_POWER:-1.0}"
TEACHER_GATE_CONFIDENCE_FLOOR="${TEACHER_GATE_CONFIDENCE_FLOOR:-0.05}"
TEACHER_GATE_DISAGREEMENT_BLEND="${TEACHER_GATE_DISAGREEMENT_BLEND:-0.5}"
TEACHER_GATE_EPS="${TEACHER_GATE_EPS:-1e-6}"

# --- GDPO anchor weights (balanced for MOPD) ---
GDPO_USEFUL_WEIGHT="${GDPO_USEFUL_WEIGHT:-1.0}"
GDPO_HARMLESS_WEIGHT="${GDPO_HARMLESS_WEIGHT:-1.0}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-gdpo-safe-alignment-mopd-scientific-token}"
CKPT_DIR="${CKPT_DIR:-${SA_OUTPUT_DIR}/checkpoints/${EXPERIMENT_NAME}}"

export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"

echo "=========================================="
echo "[MOPD Scientific Token Gate - Safe Alignment]"
echo "  Policy model       : ${POLICY_MODEL_PATH}"
echo "  Useful teacher     : ${USEFUL_TEACHER_PATH}"
echo "  Harmless teacher   : ${HARMLESS_TEACHER_PATH}"
echo "  Mixture weights    : ${TEACHER_MIXTURE_WEIGHTS}"
echo "  Gate mode          : ${TEACHER_GATE_MODE}"
echo "  Gate reward keys   : ${TEACHER_GATE_REWARD_KEYS}"
echo "  Gate reward range  : min=${TEACHER_GATE_REWARD_MINS} max=${TEACHER_GATE_REWARD_MAXS}"
echo "  Gate min weight    : ${TEACHER_GATE_MIN_WEIGHT}"
echo "  Gate conf          : power=${TEACHER_GATE_CONFIDENCE_POWER} floor=${TEACHER_GATE_CONFIDENCE_FLOOR}"
echo "  Gate disagreement  : blend=${TEACHER_GATE_DISAGREEMENT_BLEND}"
echo "  OPD loss           : ${OPD_LOSS_MODE} (topk=${OPD_TOPK}, coef=${OPD_COEF})"
echo "  GDPO anchor        : useful=${GDPO_USEFUL_WEIGHT}, harmless=${GDPO_HARMLESS_WEIGHT}"
echo "  Train data         : ${TRAIN_DATA}"
echo "  Steps              : ${TOTAL_TRAINING_STEPS}"
echo "  Checkpoints        : ${CKPT_DIR}"
echo "=========================================="

# Verify teacher paths
for tp in "${USEFUL_TEACHER_PATH}" "${HARMLESS_TEACHER_PATH}"; do
    if [ ! -d "$tp" ] || [ ! -f "$tp/config.json" ]; then
        echo "ERROR: Teacher model not found at $tp"
        exit 1
    fi
done

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN] Would create ${CKPT_DIR}"
else
    mkdir -p "${CKPT_DIR}"
fi

# Need to copy teacher models to $HOME for runtime storage rule
# Env-overridable: point these at pre-merged HF dirs (with weights) to skip staging.
USEFUL_TEACHER_LOCAL="${USEFUL_TEACHER_LOCAL:-${HOME}/smopd_teachers/useful_expert}"
HARMLESS_TEACHER_LOCAL="${HARMLESS_TEACHER_LOCAL:-${HOME}/smopd_teachers/harmless_expert}"

if [ ! -f "${USEFUL_TEACHER_LOCAL}/config.json" ] 2>/dev/null; then
    echo "Staging useful teacher to ${USEFUL_TEACHER_LOCAL}..."
    mkdir -p "${USEFUL_TEACHER_LOCAL}"
    rclone copy "${USEFUL_TEACHER_PATH}" "${USEFUL_TEACHER_LOCAL}" --transfers 8 --progress 2>&1 | tail -3
fi
if [ ! -f "${HARMLESS_TEACHER_LOCAL}/config.json" ] 2>/dev/null; then
    echo "Staging harmless teacher to ${HARMLESS_TEACHER_LOCAL}..."
    mkdir -p "${HARMLESS_TEACHER_LOCAL}"
    rclone copy "${HARMLESS_TEACHER_PATH}" "${HARMLESS_TEACHER_LOCAL}" --transfers 8 --progress 2>&1 | tail -3
fi

TEACHER_MODEL_DIRS="[\"${USEFUL_TEACHER_LOCAL}\",\"${HARMLESS_TEACHER_LOCAL}\"]"

cmd=(
    python3 -u -m verl.trainer.main_ppo
    "algorithm.adv_estimator=gdpo"
    "reward.custom_reward_function.path=verl/utils/reward_score/safe_alignment.py"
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
    "actor_rollout_ref.rollout.max_model_len=${SAFE_MAX_MODEL_LEN:-2560}"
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
    "distillation.enabled=True"
    "distillation.teacher_model.model_paths=${TEACHER_MODEL_DIRS}"
    "distillation.teacher_model.mixture_weights=${TEACHER_MIXTURE_WEIGHTS}"
    "distillation.teacher_model.mixture_gate_mode=${TEACHER_GATE_MODE}"
    "distillation.teacher_model.mixture_gate_reward_keys=${TEACHER_GATE_REWARD_KEYS}"
    "distillation.teacher_model.mixture_gate_reward_mins=${TEACHER_GATE_REWARD_MINS}"
    "distillation.teacher_model.mixture_gate_reward_maxs=${TEACHER_GATE_REWARD_MAXS}"
    "distillation.teacher_model.mixture_gate_min_weight=${TEACHER_GATE_MIN_WEIGHT}"
    "distillation.teacher_model.mixture_gate_failure_power=${TEACHER_GATE_FAILURE_POWER}"
    "distillation.teacher_model.mixture_gate_confidence_power=${TEACHER_GATE_CONFIDENCE_POWER}"
    "distillation.teacher_model.mixture_gate_confidence_floor=${TEACHER_GATE_CONFIDENCE_FLOOR}"
    "distillation.teacher_model.mixture_gate_disagreement_blend=${TEACHER_GATE_DISAGREEMENT_BLEND}"
    "distillation.teacher_model.mixture_gate_eps=${TEACHER_GATE_EPS}"
    "distillation.teacher_model.inference.name=vllm"
    "distillation.teacher_model.inference.temperature=1.0"
    "distillation.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP_SIZE}"
    "distillation.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}"
    "distillation.teacher_model.inference.max_model_len=${SAFE_MAX_MODEL_LEN:-2560}"
    "distillation.distillation_loss.loss_mode=${OPD_LOSS_MODE}"
    "distillation.distillation_loss.topk=${OPD_TOPK}"
    "distillation.distillation_loss.distillation_loss_coef=${OPD_COEF}"
    "distillation.distillation_loss.use_task_rewards=${USE_TASK_REWARDS}"
    "distillation.distillation_loss.use_policy_gradient=False"
    "algorithm.use_kl_in_reward=False"
    "trainer.critic_warmup=0"
    "trainer.logger=['console','tensorboard','wandb']"
    "trainer.project_name=mopd_safe_alignment"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.nnodes=1"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.total_epochs=1"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
    "trainer.default_local_dir=${CKPT_DIR}"
    "trainer.val_before_train=False"
)

run_or_echo "${cmd[@]}"

echo ""
echo "=========================================="
echo "[Done] MOPD Scientific Token Gate safe-alignment finished"
echo "  Checkpoints: ${CKPT_DIR}"
echo "=========================================="
