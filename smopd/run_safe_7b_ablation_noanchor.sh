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

# Ablation: OPD-only, no task-guide (drop the balanced GDPO anchor loss).
# Safe domain, Qwen2.5-7B. Same setup as the 7B SMOPD-fixed run (fixed [0.5,0.5]
# gate, 66 steps, merged 7B experts as teachers) EXCEPT USE_TASK_REWARDS=False,
# so L_total = 1.0 * L_OPD (no L_anchor). Train -> merge -> persist -> dual-RM eval.
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
S=smopd
MERGED="${MERGED_ROOT:-${HOME}/smopd_runs/merged_models}"
PSAFE="${PSAFE:-${HOME}/smopd_runs/merged_models/safe}"
EXP=gdpo-safe-7b-opd-noanchor
CK="${CKROOT:-${HOME}/smopd_runs/checkpoints/safe_alignment_7b}/${EXP}"

if [ ! -f "${MERGED}/${EXP}/config.json" ]; then
    echo "[$(date -u)] === train ${EXP} (OPD-only, no GDPO anchor, 66 steps) ==="
    pkill -9 -f "EngineCore" 2>/dev/null || true; ray stop --force >/dev/null 2>&1 || true; sleep 5
    POLICY_MODEL_PATH=${HOME}/models/Qwen2.5-7B-Instruct \
      TOTAL_TRAINING_STEPS=66 GPU_MEMORY_UTILIZATION=0.4 TEACHER_GPU_MEM_UTIL=0.3 \
      PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
      USE_TASK_REWARDS=False \
      USEFUL_TEACHER_PATH=${MERGED}/gdpo-safe-7b-useful-expert \
      HARMLESS_TEACHER_PATH=${MERGED}/gdpo-safe-7b-harmless-expert \
      EXPERIMENT_NAME=${EXP} CKPT_DIR=${CK} \
      bash ${S}/gdpo_opd_safe_alignment_mopd_fixed.sh
    ray stop --force >/dev/null 2>&1; sleep 5
    step=$(ls ${CK} 2>/dev/null | grep global_step | sort -V | tail -1)
    actor=${CK}/${step}/actor
    [ -f "${actor}/model_world_size_8_rank_7.pt" ] || { echo "[NO-SHARDS] ${EXP} (${step})"; exit 1; }
    python3 -c "
import sys, os
sys.path.insert(0, '.')
from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger
ad='${actor}'
FSDPModelMerger(ModelMergerConfig(operation='merge',backend='fsdp',local_dir=ad,hf_model_config_path=os.path.join(ad,'huggingface'),target_dir='${MERGED}/${EXP}')).merge_and_save()
print('MERGED ${EXP}')
" 2>&1 | grep -vE "tokenizer|fix_mistral|Loading|Processing"
    mkdir -p ${PSAFE}/${EXP} && cp -rf ${MERGED}/${EXP}/. ${PSAFE}/${EXP}/ && echo "[PERSIST] ${EXP}"
fi

echo "[$(date -u)] === dual-RM eval ${EXP} ==="
pkill -9 -f "EngineCore" 2>/dev/null || true; sleep 3
EVAL_N=1 GPU_MEM=0.6 bash ${S}/eval_models_seq.sh safe_7b_opd_noanchor=${EXP}
echo "[$(date -u)] === ABLATION OPD-NOANCHOR ALL DONE ==="
