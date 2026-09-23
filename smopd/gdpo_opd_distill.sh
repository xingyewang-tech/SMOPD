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
# Run one on-policy distillation stage with one teacher.
#
# This repo currently exposes a single-teacher OPD interface. The full pipeline
# script composes two stages to approximate the proposed multi-teacher OPD:
#   base/student -> format teacher OPD -> accuracy teacher OPD
#
# Required in standalone single-teacher mode:
#   TEACHER_MODEL_DIR=/path/to/huggingface/teacher
#
# Required in standalone multi-teacher mode:
#   TEACHER_MODEL_DIRS='["/path/to/format_teacher","/path/to/accuracy_teacher"]'
#   TEACHER_MIXTURE_WEIGHTS='[0.5,0.5]'
#
# Optional:
#   STUDENT_MODEL_DIR=/path/to/huggingface/student   # defaults to base model
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/gdpo_opd_common.sh"

configure_model_profile
export_tool_reward_env
require_reward_script
prepare_model
prepare_dataset

TEACHER_KIND="${TEACHER_KIND:-}"
TEACHER_STEP="${TEACHER_STEP:-latest}"

if [ -z "${TEACHER_MODEL_DIRS:-}" ] && [ -z "${TEACHER_MODEL_DIR:-}" ]; then
    if [ -z "${TEACHER_KIND}" ]; then
        echo "ERROR: Set TEACHER_MODEL_DIRS, TEACHER_MODEL_DIR, or TEACHER_KIND=(format|accuracy|balanced)." >&2
        exit 1
    fi
    TEACHER_CKPT_DIR="${TEACHER_CKPT_DIR:-$(default_result_root)/${TEACHER_KIND}_expert}"
    TEACHER_MODEL_DIR="$(merge_actor_to_hf \
        "${TEACHER_CKPT_DIR}" \
        "${SMOPD_MERGED_MODEL_DIR}/gdpo_opd/${MODEL_SLUG}/${TEACHER_KIND}_expert" \
        "${TEACHER_STEP}")"
fi

if [ -n "${TEACHER_MODEL_DIRS:-}" ]; then
    TEACHER_MODEL_DESC="${TEACHER_MODEL_DIRS}"
    TEACHER_MODEL_PRIMARY="${TEACHER_MODEL_PRIMARY:-${MODEL_DIR}}"
else
    TEACHER_MODEL_DESC="${TEACHER_MODEL_DIR}"
    TEACHER_MODEL_PRIMARY="${TEACHER_MODEL_DIR}"
fi

if [ -z "${STUDENT_MODEL_DIR:-}" ]; then
    if [ -n "${STUDENT_CKPT_DIR:-}" ]; then
        STUDENT_STEP="${STUDENT_STEP:-latest}"
        STUDENT_MODEL_DIR="$(merge_actor_to_hf \
            "${STUDENT_CKPT_DIR}" \
            "${SMOPD_MERGED_MODEL_DIR}/gdpo_opd/${MODEL_SLUG}/student_from_checkpoint" \
            "${STUDENT_STEP}")"
    else
        STUDENT_MODEL_DIR="${MODEL_DIR}"
    fi
fi

STAGE_NAME="${STAGE_NAME:-opd_${TEACHER_KIND:-teacher}}"
RESULT_ROOT="${RESULT_ROOT:-$(default_result_root)}"
CKPT_DIR="${CKPT_DIR:-${RESULT_ROOT}/${STAGE_NAME}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${MODEL_SLUG}-gdpo-opd-${STAGE_NAME}}"

DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-forward_kl_topk}"
DISTILLATION_TOPK="${DISTILLATION_TOPK:-32}"
DISTILLATION_LOSS_COEF="${DISTILLATION_LOSS_COEF:-1.0}"
DISTILLATION_USE_POLICY_GRADIENT="${DISTILLATION_USE_POLICY_GRADIENT:-False}"
DISTILLATION_USE_TASK_REWARDS="${DISTILLATION_USE_TASK_REWARDS:-True}"
DISTILLATION_LOSS_MAX_CLAMP="${DISTILLATION_LOSS_MAX_CLAMP:-10.0}"
DISTILLATION_LOG_PROB_MIN_CLAMP="${DISTILLATION_LOG_PROB_MIN_CLAMP:--10.0}"
TEACHER_MIXTURE_WEIGHTS="${TEACHER_MIXTURE_WEIGHTS:-}"
TEACHER_MIXTURE_GATE_MODE="${TEACHER_MIXTURE_GATE_MODE:-fixed}"
TEACHER_GATE_REWARD_KEYS="${TEACHER_GATE_REWARD_KEYS:-}"
TEACHER_GATE_REWARD_MINS="${TEACHER_GATE_REWARD_MINS:-}"
TEACHER_GATE_REWARD_MAXS="${TEACHER_GATE_REWARD_MAXS:-}"
TEACHER_GATE_CONFIDENCES="${TEACHER_GATE_CONFIDENCES:-}"
TEACHER_GATE_MIN_WEIGHT="${TEACHER_GATE_MIN_WEIGHT:-0.2}"
TEACHER_GATE_FAILURE_POWER="${TEACHER_GATE_FAILURE_POWER:-1.0}"
TEACHER_GATE_CONFIDENCE_POWER="${TEACHER_GATE_CONFIDENCE_POWER:-1.0}"
TEACHER_GATE_CONFIDENCE_FLOOR="${TEACHER_GATE_CONFIDENCE_FLOOR:-0.05}"
TEACHER_GATE_DISAGREEMENT_BLEND="${TEACHER_GATE_DISAGREEMENT_BLEND:-0.5}"
TEACHER_GATE_EPS="${TEACHER_GATE_EPS:-1e-6}"
TEACHER_OPD_MIN_TRUST="${TEACHER_OPD_MIN_TRUST:-${OPD_MIN_TRUST:-0.1}}"
TEACHER_OPD_MAX_TRUST="${TEACHER_OPD_MAX_TRUST:-${OPD_MAX_TRUST:-0.9}}"
TEACHER_TRUST_TEMPERATURE="${TEACHER_TRUST_TEMPERATURE:-${TRUST_TEMPERATURE:-1.0}}"
TEACHER_TRUST_THRESHOLD="${TEACHER_TRUST_THRESHOLD:-${TRUST_THRESHOLD:-0.5}}"

ANCHOR_ACCURACY_WEIGHT="${ANCHOR_ACCURACY_WEIGHT:-0.5}"
ANCHOR_FORMAT_WEIGHT="${ANCHOR_FORMAT_WEIGHT:-0.5}"
GDPO_REWARD_KEYS='["accuracy_reward","format_reward"]'
GDPO_REWARD_WEIGHTS="[${ANCHOR_ACCURACY_WEIGHT},${ANCHOR_FORMAT_WEIGHT}]"

TEACHER_RESOURCE_POOL="${TEACHER_RESOURCE_POOL:-False}"
TEACHER_N_GPUS="${TEACHER_N_GPUS:-${N_GPUS}}"
TEACHER_TP_SIZE="${TEACHER_TP_SIZE:-${ROLLOUT_TP_SIZE}}"
TEACHER_GPU_MEMORY_UTILIZATION="${TEACHER_GPU_MEMORY_UTILIZATION:-0.3}"
TEACHER_NUM_WORKERS="${TEACHER_NUM_WORKERS:-8}"
ENFORCE_EAGER="${ENFORCE_EAGER:-True}"
LOGGER="${LOGGER:-[\"console\",\"wandb\"]}"
RESUME_MODE="${RESUME_MODE:-auto}"
RESUME_FROM_PATH="${RESUME_FROM_PATH:-null}"

export WANDB_PROJECT="${WANDB_PROJECT:-GDPO-OPD-reward-conflict-${MODEL_SLUG}}"
export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"

echo "=========================================="
echo "[OPD Distill] ${STAGE_NAME}"
echo "  Student model : ${STUDENT_MODEL_DIR}"
echo "  Teacher model : ${TEACHER_MODEL_DESC}"
if [ -n "${TEACHER_MIXTURE_WEIGHTS}" ]; then
echo "  Teacher mix   : ${TEACHER_MIXTURE_WEIGHTS}"
fi
echo "  Teacher gate  : ${TEACHER_MIXTURE_GATE_MODE}"
if [ "${TEACHER_MIXTURE_GATE_MODE}" = "reward_failure" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "reward_failure_token" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific_token" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific_token_trust" ]; then
echo "  Gate rewards  : ${TEACHER_GATE_REWARD_KEYS}"
echo "  Gate ranges   : min=${TEACHER_GATE_REWARD_MINS} max=${TEACHER_GATE_REWARD_MAXS}"
echo "  Gate conf     : ${TEACHER_GATE_CONFIDENCES:-default 1.0 per teacher}"
echo "  Gate floor    : ${TEACHER_GATE_MIN_WEIGHT}"
fi
if [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific_token" ] || \
   [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific_token_trust" ]; then
echo "  Gate sci conf : power=${TEACHER_GATE_CONFIDENCE_POWER} floor=${TEACHER_GATE_CONFIDENCE_FLOOR}"
echo "  Gate disagree : blend=${TEACHER_GATE_DISAGREEMENT_BLEND}"
fi
if [ "${TEACHER_MIXTURE_GATE_MODE}" = "scientific_token_trust" ]; then
echo "  Trust gate    : min=${TEACHER_OPD_MIN_TRUST} max=${TEACHER_OPD_MAX_TRUST} temp=${TEACHER_TRUST_TEMPERATURE} threshold=${TEACHER_TRUST_THRESHOLD}"
fi
echo "  Train data    : ${DATASET_DIR}/train.parquet"
echo "  Val data      : ${DATASET_DIR}/test.parquet"
echo "  Loss mode     : ${DISTILLATION_LOSS_MODE}"
echo "  Top-K         : ${DISTILLATION_TOPK}"
echo "  Use rewards   : ${DISTILLATION_USE_TASK_REWARDS}"
echo "  Anchor weights: ${GDPO_REWARD_WEIGHTS}  # [accuracy, format]"
echo "  Checkpoints   : ${CKPT_DIR}"
echo "  Resume mode   : ${RESUME_MODE}"
echo "=========================================="

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN][Checkpoint] Would create ${CKPT_DIR}"
else
    mkdir -p "${CKPT_DIR}"
fi

cmd=(
    python3 -u -m verl.trainer.main_ppo
    "--config-path=config"
    "--config-name=ppo_trainer.yaml"
    "algorithm.adv_estimator=gdpo"
    "+algorithm.gdpo_reward_keys=${GDPO_REWARD_KEYS}"
    "+algorithm.gdpo_reward_weights=${GDPO_REWARD_WEIGHTS}"
    "algorithm.kl_ctrl.kl_coef=0.001"
    "data.train_files=${DATASET_DIR}/train.parquet"
    "data.val_files=${DATASET_DIR}/test.parquet"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.val_batch_size=${VAL_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "data.filter_overlong_prompts=True"
    "actor_rollout_ref.model.path=${STUDENT_MODEL_DIR}"
    "actor_rollout_ref.actor.optim.lr=${LR}"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.use_dynamic_bsz=True"
    "actor_rollout_ref.actor.use_kl_loss=False"
    "actor_rollout_ref.actor.kl_loss_coef=0.001"
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
    "actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD}"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE}"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.temperature=1.0"
    "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_MODEL_LEN}"
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-${MAX_MODEL_LEN}}"
    "actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "distillation.enabled=True"
    "distillation.num_workers=${TEACHER_NUM_WORKERS}"
    "distillation.teacher_model.enable_resource_pool=${TEACHER_RESOURCE_POOL}"
    "distillation.teacher_model.n_gpus_per_node=${TEACHER_N_GPUS}"
    "distillation.teacher_model.nnodes=1"
    "distillation.teacher_model.model_path=${TEACHER_MODEL_PRIMARY}"
    "distillation.teacher_model.mixture_gate_mode=${TEACHER_MIXTURE_GATE_MODE}"
    "distillation.teacher_model.mixture_gate_min_weight=${TEACHER_GATE_MIN_WEIGHT}"
    "distillation.teacher_model.mixture_gate_failure_power=${TEACHER_GATE_FAILURE_POWER}"
    "distillation.teacher_model.mixture_gate_confidence_power=${TEACHER_GATE_CONFIDENCE_POWER}"
    "distillation.teacher_model.mixture_gate_confidence_floor=${TEACHER_GATE_CONFIDENCE_FLOOR}"
    "distillation.teacher_model.mixture_gate_disagreement_blend=${TEACHER_GATE_DISAGREEMENT_BLEND}"
    "distillation.teacher_model.mixture_gate_eps=${TEACHER_GATE_EPS}"
    "distillation.teacher_model.opd_min_trust=${TEACHER_OPD_MIN_TRUST}"
    "distillation.teacher_model.opd_max_trust=${TEACHER_OPD_MAX_TRUST}"
    "distillation.teacher_model.trust_temperature=${TEACHER_TRUST_TEMPERATURE}"
    "distillation.teacher_model.trust_threshold=${TEACHER_TRUST_THRESHOLD}"
    "distillation.teacher_model.inference.name=vllm"
    "distillation.teacher_model.inference.temperature=1.0"
    "distillation.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP_SIZE}"
    "distillation.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEMORY_UTILIZATION}"
    "distillation.teacher_model.inference.enforce_eager=${ENFORCE_EAGER}"
    "distillation.teacher_model.inference.max_model_len=${MAX_MODEL_LEN}"
    "distillation.teacher_model.inference.max_num_batched_tokens=${MAX_MODEL_LEN}"
    "distillation.teacher_model.inference.max_num_seqs=${TEACHER_MAX_NUM_SEQS:-${MAX_MODEL_LEN}}"
    "distillation.distillation_loss.loss_mode=${DISTILLATION_LOSS_MODE}"
    "distillation.distillation_loss.topk=${DISTILLATION_TOPK}"
    "distillation.distillation_loss.use_task_rewards=${DISTILLATION_USE_TASK_REWARDS}"
    "distillation.distillation_loss.distillation_loss_coef=${DISTILLATION_LOSS_COEF}"
    "distillation.distillation_loss.use_policy_gradient=${DISTILLATION_USE_POLICY_GRADIENT}"
    "distillation.distillation_loss.loss_max_clamp=${DISTILLATION_LOSS_MAX_CLAMP}"
    "distillation.distillation_loss.log_prob_min_clamp=${DISTILLATION_LOG_PROB_MIN_CLAMP}"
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
    "trainer.total_epochs=${TOTAL_EPOCHS:-5}"
    "trainer.val_before_train=False"
    "trainer.use_legacy_worker_impl=disable"
)

if [ -n "${TEACHER_MODEL_DIRS:-}" ]; then
    cmd+=("distillation.teacher_model.model_paths=${TEACHER_MODEL_DIRS}")
    if [ -n "${TEACHER_MIXTURE_WEIGHTS}" ]; then
        cmd+=("distillation.teacher_model.mixture_weights=${TEACHER_MIXTURE_WEIGHTS}")
    fi
fi

if [ -n "${TEACHER_GATE_REWARD_KEYS}" ]; then
    cmd+=("distillation.teacher_model.mixture_gate_reward_keys=${TEACHER_GATE_REWARD_KEYS}")
fi
if [ -n "${TEACHER_GATE_REWARD_MINS}" ]; then
    cmd+=("distillation.teacher_model.mixture_gate_reward_mins=${TEACHER_GATE_REWARD_MINS}")
fi
if [ -n "${TEACHER_GATE_REWARD_MAXS}" ]; then
    cmd+=("distillation.teacher_model.mixture_gate_reward_maxs=${TEACHER_GATE_REWARD_MAXS}")
fi
if [ -n "${TEACHER_GATE_CONFIDENCES}" ]; then
    cmd+=("distillation.teacher_model.mixture_gate_confidences=${TEACHER_GATE_CONFIDENCES}")
fi

# Optional hard step cap (env-controlled), e.g. for 7B feasibility.
if [ -n "${TOTAL_TRAINING_STEPS:-}" ]; then
    cmd+=("trainer.total_training_steps=${TOTAL_TRAINING_STEPS}")
fi

run_or_echo "${cmd[@]}"

echo "=========================================="
echo "[Done] OPD distillation finished"
echo "  Checkpoints: ${CKPT_DIR}"
echo "=========================================="
