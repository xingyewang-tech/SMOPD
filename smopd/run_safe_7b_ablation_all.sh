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

# Ablation: OPD-only (no GDPO anchor / task-guide loss) for ALL THREE gates.
# Safe domain, Qwen2.5-7B. Sequential on one machine. USE_TASK_REWARDS=False ->
# L_total = 1.0 * L_OPD. 66 steps, teachers = merged 7B experts. Idempotent
# (SKIP-DONE by merged model). Each variant: train -> merge -> persist -> dual-RM eval.
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
S=smopd
MERGED="${MERGED_ROOT:-${HOME}/smopd_runs/merged_models}"
PSAFE="${PSAFE:-${HOME}/smopd_runs/merged_models/safe}"
CKROOT="${CKROOT:-${HOME}/smopd_runs/checkpoints/safe_alignment_7b}"
UEXP=${MERGED}/gdpo-safe-7b-useful-expert
HEXP=${MERGED}/gdpo-safe-7b-harmless-expert

run_variant() {  # gate_script  suffix
    local script="$1" suf="$2"
    local EXP=gdpo-safe-7b-opd-noanchor-${suf}
    local CK=${CKROOT}/${EXP}
    if [ ! -f "${MERGED}/${EXP}/config.json" ]; then
        echo "[$(date -u)] ====== train ${EXP} (OPD-only, gate=${suf}) ======"
        pkill -9 -f "EngineCore" 2>/dev/null || true; ray stop --force >/dev/null 2>&1 || true; sleep 5
        POLICY_MODEL_PATH=${HOME}/models/Qwen2.5-7B-Instruct \
          TOTAL_TRAINING_STEPS=66 GPU_MEMORY_UTILIZATION=0.4 TEACHER_GPU_MEM_UTIL=0.3 \
          PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True USE_TASK_REWARDS=False \
          USEFUL_TEACHER_PATH=${UEXP} HARMLESS_TEACHER_PATH=${HEXP} \
          EXPERIMENT_NAME=${EXP} CKPT_DIR=${CK} \
          bash ${S}/${script}
        ray stop --force >/dev/null 2>&1; sleep 5
        local step actor
        step=$(ls ${CK} 2>/dev/null | grep global_step | sort -V | tail -1)
        actor=${CK}/${step}/actor
        [ -f "${actor}/model_world_size_8_rank_7.pt" ] || { echo "[NO-SHARDS] ${EXP} (${step})"; return 1; }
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
    else
        echo "[SKIP-DONE] ${EXP}"
    fi
    if [ ! -f "${S}/eval_results/eval_safe_7b_opd_noanchor_${suf}.json" ]; then
        echo "[$(date -u)] === dual-RM eval ${EXP} ==="
        pkill -9 -f "EngineCore" 2>/dev/null || true; sleep 3
        EVAL_N=1 GPU_MEM=0.6 bash ${S}/eval_models_seq.sh safe_7b_opd_noanchor_${suf}=${EXP}
    fi
}

run_variant gdpo_opd_safe_alignment_mopd_fixed.sh            fixed
run_variant gdpo_opd_safe_alignment_mopd_scientific.sh       sciseq
run_variant gdpo_opd_safe_alignment_mopd_scientific_token.sh scitoken
echo "[$(date -u)] === ABLATION OPD-NOANCHOR ALL 3 GATES DONE ==="
