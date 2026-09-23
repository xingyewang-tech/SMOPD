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
# Full reward-conflict experiment pipeline:
#   1) Train format-heavy GDPO expert.
#   2) Train accuracy-heavy GDPO expert.
#   3) Merge expert checkpoints to HuggingFace format.
#   4) Run multi-teacher OPD by default:
#        base -> mixture(format teacher, accuracy teacher)
#
# Set MULTI_TEACHER_OPD=0 to fall back to sequential two-stage OPD:
#        base -> format teacher OPD -> accuracy teacher OPD
#
# Common overrides:
#   MODEL_FAMILY=qwen2_5_1_5b|qwen2_5_7b
#   SMOPD_BASE_DIR=/path/to/opd_root
#   OPD_SAVE_CHECKPOINT_DIR=/path/to/checkpoint_root
#   RUN_FORMAT_EXPERT=0 RUN_ACCURACY_EXPERT=0 MULTI_TEACHER_OPD=1
#   FORMAT_STEP=latest ACCURACY_STEP=latest STAGE1_STEP=latest
#   DRY_RUN=1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/gdpo_opd_common.sh"

configure_model_profile

RUN_FORMAT_EXPERT="${RUN_FORMAT_EXPERT:-1}"
RUN_ACCURACY_EXPERT="${RUN_ACCURACY_EXPERT:-1}"
MULTI_TEACHER_OPD="${MULTI_TEACHER_OPD:-1}"
RUN_MULTI_TEACHER_OPD="${RUN_MULTI_TEACHER_OPD:-${MULTI_TEACHER_OPD}}"
RUN_OPD_STAGE1="${RUN_OPD_STAGE1:-1}"
RUN_OPD_STAGE2="${RUN_OPD_STAGE2:-1}"

FORMAT_STEP="${FORMAT_STEP:-latest}"
ACCURACY_STEP="${ACCURACY_STEP:-latest}"
STAGE1_STEP="${STAGE1_STEP:-latest}"

RESULT_ROOT="${RESULT_ROOT:-$(default_result_root)}"
MERGE_ROOT="${MERGE_ROOT:-${SMOPD_MERGED_MODEL_DIR}/gdpo_opd/${MODEL_SLUG}}"

FORMAT_EXPERT_CKPT_DIR="${FORMAT_EXPERT_CKPT_DIR:-${RESULT_ROOT}/format_expert}"
ACCURACY_EXPERT_CKPT_DIR="${ACCURACY_EXPERT_CKPT_DIR:-${RESULT_ROOT}/accuracy_expert}"
STAGE1_CKPT_DIR="${STAGE1_CKPT_DIR:-${RESULT_ROOT}/opd_stage1_format_teacher}"
STAGE2_CKPT_DIR="${STAGE2_CKPT_DIR:-${RESULT_ROOT}/opd_stage2_accuracy_teacher}"
MULTI_TEACHER_CKPT_DIR="${MULTI_TEACHER_CKPT_DIR:-${RESULT_ROOT}/opd_multi_teacher}"

echo "=========================================="
echo "[Pipeline] GDPO experts + OPD"
echo "  Model family : ${MODEL_SLUG}"
echo "  Result root  : ${RESULT_ROOT}"
echo "  Merge root   : ${MERGE_ROOT}"
echo "  Multi-teacher: ${MULTI_TEACHER_OPD}"
echo "  Dry run      : ${DRY_RUN:-0}"
echo "=========================================="

if [ "${RUN_FORMAT_EXPERT}" = "1" ]; then
    echo "[Pipeline] Training format-heavy GDPO expert..."
    EXPERT_KIND=format \
    MODEL_FAMILY="${MODEL_FAMILY}" \
    CKPT_DIR="${FORMAT_EXPERT_CKPT_DIR}" \
    bash "${SCRIPT_DIR}/gdpo_opd_train_expert.sh"
fi

if [ "${RUN_ACCURACY_EXPERT}" = "1" ]; then
    echo "[Pipeline] Training accuracy-heavy GDPO expert..."
    EXPERT_KIND=accuracy \
    MODEL_FAMILY="${MODEL_FAMILY}" \
    CKPT_DIR="${ACCURACY_EXPERT_CKPT_DIR}" \
    bash "${SCRIPT_DIR}/gdpo_opd_train_expert.sh"
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
    FORMAT_TEACHER_HF_DIR="${FORMAT_TEACHER_HF_DIR:-${MERGE_ROOT}/format_expert/global_step_${FORMAT_STEP}/actor/huggingface}"
    ACCURACY_TEACHER_HF_DIR="${ACCURACY_TEACHER_HF_DIR:-${MERGE_ROOT}/accuracy_expert/global_step_${ACCURACY_STEP}/actor/huggingface}"
else
    FORMAT_TEACHER_HF_DIR="${FORMAT_TEACHER_HF_DIR:-$(merge_actor_to_hf "${FORMAT_EXPERT_CKPT_DIR}" "${MERGE_ROOT}/format_expert" "${FORMAT_STEP}")}"
    ACCURACY_TEACHER_HF_DIR="${ACCURACY_TEACHER_HF_DIR:-$(merge_actor_to_hf "${ACCURACY_EXPERT_CKPT_DIR}" "${MERGE_ROOT}/accuracy_expert" "${ACCURACY_STEP}")}"
fi

if [ "${MULTI_TEACHER_OPD}" = "1" ]; then
    if [ "${RUN_MULTI_TEACHER_OPD}" = "1" ]; then
        echo "[Pipeline] Multi-teacher OPD: base student -> mixture(format, accuracy)"
        MODEL_FAMILY="${MODEL_FAMILY}" \
        STAGE_NAME="opd_multi_teacher" \
        STUDENT_MODEL_DIR="${MODEL_DIR}" \
        TEACHER_MODEL_DIRS="[\"${FORMAT_TEACHER_HF_DIR}\",\"${ACCURACY_TEACHER_HF_DIR}\"]" \
        TEACHER_MIXTURE_WEIGHTS="${TEACHER_MIXTURE_WEIGHTS:-[0.5,0.5]}" \
        TEACHER_MIXTURE_GATE_MODE="${TEACHER_MIXTURE_GATE_MODE:-reward_failure}" \
        TEACHER_GATE_REWARD_KEYS="${TEACHER_GATE_REWARD_KEYS:-[\"format_reward\",\"accuracy_reward\"]}" \
        TEACHER_GATE_REWARD_MINS="${TEACHER_GATE_REWARD_MINS:-[0.0,-3.0]}" \
        TEACHER_GATE_REWARD_MAXS="${TEACHER_GATE_REWARD_MAXS:-[1.0,3.0]}" \
        TEACHER_GATE_CONFIDENCES="${TEACHER_GATE_CONFIDENCES:-[1.0,1.0]}" \
        TEACHER_GATE_MIN_WEIGHT="${TEACHER_GATE_MIN_WEIGHT:-0.2}" \
        CKPT_DIR="${MULTI_TEACHER_CKPT_DIR}" \
        bash "${SCRIPT_DIR}/gdpo_opd_distill.sh"
    fi
    FINAL_CKPT_DIR="${MULTI_TEACHER_CKPT_DIR}"
else
    if [ "${RUN_OPD_STAGE1}" = "1" ]; then
        echo "[Pipeline] Stage 1 OPD: base student -> format teacher"
        MODEL_FAMILY="${MODEL_FAMILY}" \
        STAGE_NAME="opd_stage1_format_teacher" \
        STUDENT_MODEL_DIR="${MODEL_DIR}" \
        TEACHER_MODEL_DIR="${FORMAT_TEACHER_HF_DIR}" \
        CKPT_DIR="${STAGE1_CKPT_DIR}" \
        bash "${SCRIPT_DIR}/gdpo_opd_distill.sh"
    fi

    if [ "${DRY_RUN:-0}" = "1" ]; then
        STAGE1_HF_DIR="${STAGE1_HF_DIR:-${MERGE_ROOT}/opd_stage1_format_teacher/global_step_${STAGE1_STEP}/actor/huggingface}"
    else
        STAGE1_HF_DIR="${STAGE1_HF_DIR:-$(merge_actor_to_hf "${STAGE1_CKPT_DIR}" "${MERGE_ROOT}/opd_stage1_format_teacher" "${STAGE1_STEP}")}"
    fi

    if [ "${RUN_OPD_STAGE2}" = "1" ]; then
        echo "[Pipeline] Stage 2 OPD: stage1 student -> accuracy teacher"
        MODEL_FAMILY="${MODEL_FAMILY}" \
        STAGE_NAME="opd_stage2_accuracy_teacher" \
        STUDENT_MODEL_DIR="${STAGE1_HF_DIR}" \
        TEACHER_MODEL_DIR="${ACCURACY_TEACHER_HF_DIR}" \
        CKPT_DIR="${STAGE2_CKPT_DIR}" \
        bash "${SCRIPT_DIR}/gdpo_opd_distill.sh"
    fi
    FINAL_CKPT_DIR="${STAGE2_CKPT_DIR}"
fi

echo "=========================================="
echo "[Pipeline Done]"
echo "  Format teacher HF   : ${FORMAT_TEACHER_HF_DIR}"
echo "  Accuracy teacher HF : ${ACCURACY_TEACHER_HF_DIR}"
if [ "${MULTI_TEACHER_OPD}" = "0" ]; then
    echo "  Stage1 HF           : ${STAGE1_HF_DIR}"
fi
echo "  Final checkpoints   : ${FINAL_CKPT_DIR}"
echo "=========================================="
