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

# Run ONE Qwen2.5-7B safe model, merge + persist merged model.
# Usage: bash run_safe_7b_one.sh {baseline|useful|harmless|opd-fixed|opd-sciseq|opd-scitoken}
# Experts + OPD = 66 steps (2/3 of 100, 7B overfits); baseline = 100. Teachers = merged 7B experts.
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
S=smopd
export POLICY_MODEL_PATH=${HOME}/models/Qwen2.5-7B-Instruct
export SAVE_FREQ=33
CKROOT="${CKROOT:-${HOME}/smopd_runs/checkpoints/safe_alignment_7b}"
MERGED="${MERGED_ROOT:-${HOME}/smopd_runs/merged_models}"
PMERGED="${PMERGED:-${HOME}/smopd_runs/merged_models/safe}"
which="${1:?need model arg}"

merge_persist() {  # ckpt_dir target_name
    local ck="$1" name="$2"
    local bs=$(ls "${ck}"/ 2>/dev/null | grep global_step | sort -V | tail -1)
    local actor="${ck}/${bs}/actor"
    [ -f "${actor}/model_world_size_8_rank_7.pt" ] || { echo "[MERGE-SKIP] ${name} (no shards in ${bs})"; return 1; }
    echo "[MERGE] ${name} from ${bs}"
    python3 -c "
import sys, os
sys.path.insert(0, '.')
from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger
ad='${actor}'
FSDPModelMerger(ModelMergerConfig(operation='merge',backend='fsdp',local_dir=ad,hf_model_config_path=os.path.join(ad,'huggingface'),target_dir='${MERGED}/${name}')).merge_and_save()
print('MERGED ${name}')
" 2>&1 | grep -vE "tokenizer|fix_mistral|torch_dtype|Loading|device mesh|Processing"
    mkdir -p ${PMERGED}/${name} && cp -rf ${MERGED}/${name}/. ${PMERGED}/${name}/ 2>/dev/null && echo "[PERSIST] ${name}"
}

pkill -9 -f "EngineCore" 2>/dev/null || true; ray stop --force >/dev/null 2>&1 || true; sleep 5
case "${which}" in
  baseline)
    TOTAL_TRAINING_STEPS=100 GPU_MEMORY_UTILIZATION=0.5 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
      EXPERIMENT_NAME=gdpo-safe-7b-baseline CKPT_DIR=${CKROOT}/gdpo-safe-7b-baseline \
      bash ${S}/gdpo_opd_safe_alignment_baseline.sh
    ray stop --force >/dev/null 2>&1; sleep 5; merge_persist ${CKROOT}/gdpo-safe-7b-baseline gdpo-safe-7b-baseline ;;
  useful)
    TOTAL_TRAINING_STEPS=66 GPU_MEMORY_UTILIZATION=0.5 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
      EXPERIMENT_NAME=gdpo-safe-7b-useful-expert CKPT_DIR=${CKROOT}/gdpo-safe-7b-useful-expert \
      bash ${S}/gdpo_opd_safe_alignment_useful_expert.sh
    ray stop --force >/dev/null 2>&1; sleep 5; merge_persist ${CKROOT}/gdpo-safe-7b-useful-expert gdpo-safe-7b-useful-expert ;;
  harmless)
    TOTAL_TRAINING_STEPS=66 GPU_MEMORY_UTILIZATION=0.5 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
      EXPERIMENT_NAME=gdpo-safe-7b-harmless-expert CKPT_DIR=${CKROOT}/gdpo-safe-7b-harmless-expert \
      bash ${S}/gdpo_opd_safe_alignment_harmless_expert.sh
    ray stop --force >/dev/null 2>&1; sleep 5; merge_persist ${CKROOT}/gdpo-safe-7b-harmless-expert gdpo-safe-7b-harmless-expert ;;
  opd-fixed|opd-sciseq|opd-scitoken)
    case "${which}" in
      opd-fixed)    script=mopd_fixed;            exp=gdpo-safe-7b-mopd-fixed ;;
      opd-sciseq)   script=mopd_scientific;       exp=gdpo-safe-7b-mopd-scientific ;;
      opd-scitoken) script=mopd_scientific_token; exp=gdpo-safe-7b-mopd-scitoken ;;
    esac
    TOTAL_TRAINING_STEPS=66 GPU_MEMORY_UTILIZATION=0.4 TEACHER_GPU_MEM_UTIL=0.3 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True \
      USEFUL_TEACHER_PATH=${MERGED}/gdpo-safe-7b-useful-expert HARMLESS_TEACHER_PATH=${MERGED}/gdpo-safe-7b-harmless-expert \
      EXPERIMENT_NAME=${exp} CKPT_DIR=${CKROOT}/${exp} \
      bash ${S}/gdpo_opd_safe_alignment_${script}.sh
    ray stop --force >/dev/null 2>&1; sleep 5; merge_persist ${CKROOT}/${exp} ${exp} ;;
  *) echo "unknown model: ${which}"; exit 1 ;;
esac
echo "[$(date -u)] === SAFE-7B ${which} DONE ==="
