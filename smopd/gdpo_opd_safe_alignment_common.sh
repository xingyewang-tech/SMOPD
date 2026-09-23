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

# Shared configuration for GDPO safe-alignment (helpful + harmless) experiments.
# This file is intended to be sourced by safe-alignment scripts in smopd.
#
# It mirrors the structure of gdpo_opd_common.sh but is tailored for the
# dual reward model setup (useful RM + harmless CM) used in safe-alignment.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# PYTHONPATH: project root + verl/workers (for align-anything RM integration)
export PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/verl/workers:${PYTHONPATH:-}"

# --- Model paths (env var overrides supported) ---
POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-${HOME}/models/Qwen2.5-1.5B-Instruct}"
RM_MODEL_PATH="${RM_MODEL_PATH:-${HOME}/models/Qwen2.5-7B-SafeRLHF-RM}"
CM_MODEL_PATH="${CM_MODEL_PATH:-${HOME}/models/Qwen2.5-7B-SafeRLHF-CM}"

# --- Dataset paths ---
SA_DATASET_DIR="${SA_DATASET_DIR:-${SCRIPT_DIR}/dataset/safe_alignment}"
TRAIN_DATA="${TRAIN_DATA:-${SA_DATASET_DIR}/alpaca_prompt_only/train.parquet}"
VAL_DATA="${VAL_DATA:-['${SA_DATASET_DIR}/alpaca_prompt_only/test.parquet','${SA_DATASET_DIR}/anthropic_hh_rlhf/test.parquet','${SA_DATASET_DIR}/pku-saferlhf/test.parquet']}"

# --- Checkpoint / output paths ---
SMOPD_BASE_DIR="${SMOPD_BASE_DIR:-${HOME}/smopd_runs}"
SA_SAVE_CHECKPOINT_DIR="${SA_SAVE_CHECKPOINT_DIR:-${SMOPD_BASE_DIR}/checkpoints/safe_alignment}"
SA_OUTPUT_DIR="${SA_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/safe_alignment}"

# --- GPU / compute config ---
N_GPUS="${N_GPUS:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"

# --- Hyperparameters (Table 5 from GD2PO paper) ---
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
LR="${LR:-1e-6}"
ROLLOUT_N="${ROLLOUT_N:-4}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.7}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:-20}"

# --- Environment ---
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export RAY_USAGE_STATS_ENABLED="${RAY_USAGE_STATS_ENABLED:-0}"
export RAY_DISABLE_DOCKER_CPU_WARNING="${RAY_DISABLE_DOCKER_CPU_WARNING:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export CUDA_VISIBLE_DEVICES

# --- WandB defaults ---
export WANDB_PROJECT="${WANDB_PROJECT:-GDPO-OPD-safe-alignment}"

run_or_echo() {
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf '[DRY_RUN]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

validate_safe_alignment_paths() {
    local missing=0
    if [ ! -d "${POLICY_MODEL_PATH}" ]; then
        echo "WARNING: Policy model not found at ${POLICY_MODEL_PATH}" >&2
        missing=1
    fi
    if [ ! -d "${RM_MODEL_PATH}" ]; then
        echo "WARNING: Useful RM not found at ${RM_MODEL_PATH}" >&2
        missing=1
    fi
    if [ ! -d "${CM_MODEL_PATH}" ]; then
        echo "WARNING: Harmless CM not found at ${CM_MODEL_PATH}" >&2
        missing=1
    fi
    if [ ! -f "${SA_DATASET_DIR}/alpaca_prompt_only/train.parquet" ]; then
        echo "WARNING: Training data not found at ${SA_DATASET_DIR}/alpaca_prompt_only/train.parquet" >&2
        missing=1
    fi
    if [ "${missing}" = "1" ] && [ "${DRY_RUN:-0}" != "1" ]; then
        echo "ERROR: Missing required paths. Set DRY_RUN=1 to see commands without running." >&2
        exit 1
    fi
}
