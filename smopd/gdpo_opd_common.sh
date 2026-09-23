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

# Shared helpers for GDPO reward-conflict + OPD experiments.
# This file is intended to be sourced by scripts in smopd.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/hf_model_utils.sh"
DATASET_DIR="${DATASET_DIR:-${SCRIPT_DIR}/dataset/rlla_4k}"
REWARD_SCRIPT="${REWARD_SCRIPT:-${PROJECT_DIR}/verl/utils/reward_score/rlla.py}"
SMOPD_BASE_DIR="${SMOPD_BASE_DIR:-${HOME}/smopd_runs}"
OPD_SAVE_CHECKPOINT_DIR="${OPD_SAVE_CHECKPOINT_DIR:-${SMOPD_BASE_DIR}/checkpoints}"
SMOPD_SAVE_CHECKPOINT_DIR="${OPD_SAVE_CHECKPOINT_DIR}"
SMOPD_MERGED_MODEL_DIR="${SMOPD_MERGED_MODEL_DIR:-${SMOPD_BASE_DIR}/merged_models}"
SMOPD_LOG_DIR="${SMOPD_LOG_DIR:-${SMOPD_BASE_DIR}/logs}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export RAY_USAGE_STATS_ENABLED="${RAY_USAGE_STATS_ENABLED:-0}"
export RAY_DISABLE_DOCKER_CPU_WARNING="${RAY_DISABLE_DOCKER_CPU_WARNING:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export SMOPD_BASE_DIR OPD_SAVE_CHECKPOINT_DIR SMOPD_SAVE_CHECKPOINT_DIR SMOPD_MERGED_MODEL_DIR SMOPD_LOG_DIR

configure_model_profile() {
    MODEL_FAMILY="${MODEL_FAMILY:-qwen2_5_1_5b}"

    case "${MODEL_FAMILY}" in
        qwen2_5_1_5b|qwen2.5_1.5b|qwen2.5-1.5b)
            MODEL_SLUG="qwen2_5_1_5b"
            MODEL_REPO="Qwen/Qwen2.5-1.5B-Instruct"
            MODEL_NAME="Qwen2.5-1.5B-Instruct"
            MODEL_EXPECTED_SIZE_BYTES=3098973447
            DEFAULT_TRAIN_BATCH_SIZE=128
            DEFAULT_VAL_BATCH_SIZE=128
            DEFAULT_PPO_MINI_BATCH_SIZE=128
            DEFAULT_LR=1e-6
            DEFAULT_ROLLOUT_N=8
            DEFAULT_ROLLOUT_TP_SIZE=1
            DEFAULT_GPU_MEMORY_UTILIZATION=0.6
            DEFAULT_PARAM_OFFLOAD=False
            DEFAULT_OPTIMIZER_OFFLOAD=False
            ;;
        qwen2_5_3b|qwen2.5_3b|qwen2.5-3b)
            MODEL_SLUG="qwen2_5_3b"
            MODEL_REPO="Qwen/Qwen2.5-3B-Instruct"
            MODEL_NAME="Qwen2.5-3B-Instruct"
            MODEL_EXPECTED_SIZE_BYTES=6172668066
            DEFAULT_TRAIN_BATCH_SIZE=128
            DEFAULT_VAL_BATCH_SIZE=128
            DEFAULT_PPO_MINI_BATCH_SIZE=128
            DEFAULT_LR=1e-6
            DEFAULT_ROLLOUT_N=8
            DEFAULT_ROLLOUT_TP_SIZE=1
            DEFAULT_GPU_MEMORY_UTILIZATION=0.5
            DEFAULT_PARAM_OFFLOAD=False
            DEFAULT_OPTIMIZER_OFFLOAD=False
            ;;
        llama3_2_3b|llama3.2_3b|llama3.2-3b|llama_3_2_3b)
            MODEL_SLUG="llama3_2_3b"
            MODEL_REPO="meta-llama/Llama-3.2-3B-Instruct"
            MODEL_NAME="Llama-3.2-3B-Instruct"
            MODEL_EXPECTED_SIZE_BYTES=6425499648
            DEFAULT_TRAIN_BATCH_SIZE=128
            DEFAULT_VAL_BATCH_SIZE=128
            DEFAULT_PPO_MINI_BATCH_SIZE=128
            DEFAULT_LR=1e-6
            DEFAULT_ROLLOUT_N=8
            DEFAULT_ROLLOUT_TP_SIZE=1
            DEFAULT_GPU_MEMORY_UTILIZATION=0.5
            DEFAULT_PARAM_OFFLOAD=False
            DEFAULT_OPTIMIZER_OFFLOAD=False
            ;;
        qwen2_5_7b|qwen2.5_7b|qwen2.5-7b)
            MODEL_SLUG="qwen2_5_7b"
            MODEL_REPO="Qwen/Qwen2.5-7B-Instruct"
            MODEL_NAME="Qwen2.5-7B-Instruct"
            MODEL_EXPECTED_SIZE_BYTES=15242807270
            DEFAULT_TRAIN_BATCH_SIZE=64
            DEFAULT_VAL_BATCH_SIZE=64
            DEFAULT_PPO_MINI_BATCH_SIZE=64
            DEFAULT_LR=5e-7
            DEFAULT_ROLLOUT_N=4
            DEFAULT_ROLLOUT_TP_SIZE=2
            DEFAULT_GPU_MEMORY_UTILIZATION=0.5
            DEFAULT_PARAM_OFFLOAD=True
            DEFAULT_OPTIMIZER_OFFLOAD=True
            ;;
        *)
            echo "ERROR: Unsupported MODEL_FAMILY='${MODEL_FAMILY}'. Use qwen2_5_1_5b or qwen2_5_7b." >&2
            exit 1
            ;;
    esac

    MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/models/${MODEL_NAME}}"
    N_GPUS="${N_GPUS:-8}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
    ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-${DEFAULT_ROLLOUT_TP_SIZE}}"
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-${DEFAULT_TRAIN_BATCH_SIZE}}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-${DEFAULT_VAL_BATCH_SIZE}}"
    PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${DEFAULT_PPO_MINI_BATCH_SIZE}}"
    LR="${LR:-${DEFAULT_LR}}"
    ROLLOUT_N="${ROLLOUT_N:-${DEFAULT_ROLLOUT_N}}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-${DEFAULT_GPU_MEMORY_UTILIZATION}}"
    PARAM_OFFLOAD="${PARAM_OFFLOAD:-${DEFAULT_PARAM_OFFLOAD}}"
    OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-${DEFAULT_OPTIMIZER_OFFLOAD}}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))}"

    export CUDA_VISIBLE_DEVICES
}

export_tool_reward_env() {
    export WITHLENGTH="${WITHLENGTH:-0}"
    export REFINEDREWARD="${REFINEDREWARD:-0}"
    export COARSEREWARD="${COARSEREWARD:-0}"
    export STRICTMATCH="${STRICTMATCH:-0}"
    export CORRECTMAX1="${CORRECTMAX1:-0}"
    export MAX1STEP30MAX3="${MAX1STEP30MAX3:-0}"
    export SCHEDULEREWARD="${SCHEDULEREWARD:-0}"
    export SCHEDULELENGTH="${SCHEDULELENGTH:-0}"
}

prepare_model() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[DRY_RUN][Model] Would ensure model exists at ${MODEL_DIR} from ${MODEL_REPO}"
        return
    fi

    ensure_hf_model_downloaded "${MODEL_REPO}" "${MODEL_DIR}" "${MODEL_EXPECTED_SIZE_BYTES}" "[Model]"
}

prepare_dataset() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[DRY_RUN][Dataset] Would ensure ToolRL rlla_4k exists at ${DATASET_DIR}"
        return
    fi

    if [ ! -f "${DATASET_DIR}/train.parquet" ] || [ ! -f "${DATASET_DIR}/test.parquet" ]; then
        echo "=========================================="
        echo "[Dataset] Downloading ToolRL rlla_4k..."
        echo "=========================================="
        TOOLRL_TMP="${SCRIPT_DIR}/_toolrl_tmp"
        rm -rf "${TOOLRL_TMP}"
        git clone --depth 1 https://github.com/qiancheng0/ToolRL.git "${TOOLRL_TMP}"
        mkdir -p "${DATASET_DIR}"
        cp "${TOOLRL_TMP}/dataset/rlla_4k/train.parquet" "${DATASET_DIR}/train.parquet"
        cp "${TOOLRL_TMP}/dataset/rlla_4k/test.parquet" "${DATASET_DIR}/test.parquet"
        rm -rf "${TOOLRL_TMP}"
        echo "[Dataset] Prepared at ${DATASET_DIR}"
    else
        echo "[Dataset] Found existing dataset: ${DATASET_DIR}"
    fi
}

require_reward_script() {
    if [ ! -f "${REWARD_SCRIPT}" ]; then
        echo "ERROR: Reward script not found at ${REWARD_SCRIPT}" >&2
        exit 1
    fi
}

run_or_echo() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf '[DRY_RUN]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

default_result_root() {
    local checkpoint_root

    checkpoint_root="${SMOPD_SAVE_CHECKPOINT_DIR}"
    checkpoint_root="${checkpoint_root%/}"
    printf '%s/gdpo_opd/%s\n' "${checkpoint_root}" "${MODEL_SLUG}"
}

latest_global_step_dir() {
    local ckpt_root="$1"
    local latest

    latest="$(find "${ckpt_root}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | sort -V | tail -n 1)"
    if [ -z "${latest}" ]; then
        echo "ERROR: No global_step_* checkpoint found under ${ckpt_root}" >&2
        exit 1
    fi
    printf '%s\n' "${latest}"
}

merge_actor_to_hf() {
    local ckpt_root="$1"
    local merge_root="$2"
    local step="${3:-latest}"
    local step_dir
    local actor_dir
    local target_dir

    if [ "${step}" = "latest" ]; then
        step_dir="$(latest_global_step_dir "${ckpt_root}")"
    else
        step_dir="${ckpt_root}/global_step_${step}"
    fi

    actor_dir="${step_dir}/actor"
    target_dir="${merge_root}/$(basename "${step_dir}")/actor/huggingface"

    if [ ! -d "${actor_dir}" ]; then
        echo "ERROR: Actor checkpoint not found: ${actor_dir}" >&2
        exit 1
    fi

    if [ ! -f "${target_dir}/config.json" ]; then
        echo "[Merge] ${actor_dir} -> ${target_dir}" >&2
        mkdir -p "${target_dir}"
        if [ "${DRY_RUN:-0}" = "1" ]; then
            run_or_echo python3 -m verl.model_merger merge \
                --backend fsdp \
                --local_dir "${actor_dir}" \
                --target_dir "${target_dir}" >&2
        else
            python3 -m verl.model_merger merge \
                --backend fsdp \
                --local_dir "${actor_dir}" \
                --target_dir "${target_dir}" >&2
        fi
    else
        echo "[Merge] Found existing HuggingFace model: ${target_dir}" >&2
    fi

    printf '%s\n' "${target_dir}"
}
