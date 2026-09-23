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
# Sequential standalone eval driver (run on the eval machine, e.g. 118).
# Args: one or more "EXPNAME=MERGED_DIRNAME" pairs.
#   EXPNAME        -> output json eval_<EXPNAME>.json
#   MERGED_DIRNAME -> dir under ${MERGED_ROOT}
# Skips any whose eval json already exists. n=1, temp=0.7, dual RM.
# =============================================================================
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)"

MERGED_ROOT="${MERGED_ROOT:-${HOME}/smopd_runs/merged_models}"
OUT=smopd/eval_results
mkdir -p "${OUT}"

for pair in "$@"; do
    expname="${pair%%=*}"
    dirname="${pair#*=}"
    model_path="${MERGED_ROOT}/${dirname}"

    if [ -f "${OUT}/eval_${expname}.json" ]; then
        echo "[SKIP] ${expname}: eval_${expname}.json exists"
        continue
    fi
    if [ ! -f "${model_path}/model.safetensors" ] && [ ! -f "${model_path}/model.safetensors.index.json" ]; then
        echo "[SKIP] ${expname}: no weights at ${model_path}"
        continue
    fi

    echo "=================================================="
    echo "[$(date -u)] EVAL ${expname}  <- ${model_path}"
    echo "=================================================="
    python3 -u smopd/eval_safe_alignment_standalone.py \
        --model_path "${model_path}" \
        --output_dir "${OUT}" \
        --exp_name "eval_${expname}" \
        --n "${EVAL_N:-1}" --temperature 0.7 --tp_size 1 --gpu_mem "${GPU_MEM:-0.6}" --rm_batch_size 4
    echo "[$(date -u)] EVAL DONE ${expname}"
done

echo "[$(date -u)] ALL EVALS IN BATCH COMPLETE"
