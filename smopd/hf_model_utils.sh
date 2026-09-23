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

# Shared Hugging Face model download helpers for smopd.

set -euo pipefail

hf_model_expected_size_bytes() {
    local repo_id="$1"

    case "${repo_id}" in
        Qwen/Qwen2.5-1.5B-Instruct)
            echo 3098973447
            ;;
        Qwen/Qwen2.5-7B-Instruct)
            echo 15242807270
            ;;
        Qwen/Qwen3-8B)
            echo 16397461266
            ;;
        *)
            python3 - "${repo_id}" <<'PY'
import os
import sys

from huggingface_hub import HfApi

repo_id = sys.argv[1]
endpoint = os.environ.get("HF_ENDPOINT") or os.environ.get("HUGGINGFACE_HUB_ENDPOINT") or "https://huggingface.co"
info = HfApi(endpoint=endpoint).model_info(repo_id, files_metadata=True)
sizes = [getattr(sibling, "size", None) for sibling in info.siblings]
missing = [
    sibling.rfilename
    for sibling in info.siblings
    if getattr(sibling, "size", None) is None
]
if missing:
    raise SystemExit(f"Missing size metadata for {repo_id}: {', '.join(missing)}")
print(sum(sizes))
PY
            ;;
    esac
}

hf_local_model_size_bytes() {
    local model_dir="$1"

    if [ ! -d "${model_dir}" ]; then
        echo 0
        return
    fi

    find "${model_dir}" \
        -path "${model_dir}/.cache" -prune -o \
        -type f -printf '%s\n' \
        | awk '{ total += $1 } END { printf "%.0f\n", total }'
}

ensure_hf_model_downloaded() {
    local repo_id="$1"
    local model_dir="$2"
    local expected_size="${3:-}"
    local label="${4:-[Model]}"
    local hf_endpoint="${HF_ENDPOINT:-https://huggingface.co}"
    local local_size

    export HF_ENDPOINT="${hf_endpoint}"

    if [ -z "${expected_size}" ]; then
        expected_size="$(hf_model_expected_size_bytes "${repo_id}")"
    fi

    local_size="$(hf_local_model_size_bytes "${model_dir}")"
    # Tolerant size check: modelscope vs HF differ by a few KB of metadata.
    local size_diff=$(( local_size - expected_size )); size_diff=${size_diff#-}
    if [ -d "${model_dir}" ] && [ "${local_size}" != "0" ] && [ "${size_diff}" -lt 52428800 ]; then
        echo "${label} Model present at ${model_dir} (${local_size} bytes, expected ~${expected_size}), skipping download."
        return
    fi

    echo "=========================================="
    if [ -d "${model_dir}" ]; then
        echo "${label} Model size mismatch at ${model_dir}."
        echo "${label} Local size: ${local_size} bytes; expected size: ${expected_size} bytes."
        echo "${label} Resuming/downloading ${repo_id} from ${hf_endpoint}..."
    else
        echo "${label} Downloading ${repo_id} from ${hf_endpoint}..."
    fi
    echo "=========================================="

    mkdir -p "$(dirname "${model_dir}")"
    huggingface-cli download \
        "${repo_id}" \
        --local-dir "${model_dir}" \
        --local-dir-use-symlinks False

    local_size="$(hf_local_model_size_bytes "${model_dir}")"
    if [ "${local_size}" != "${expected_size}" ]; then
        echo "ERROR: Model size mismatch after download for ${repo_id}." >&2
        echo "ERROR: Local size: ${local_size} bytes; expected size: ${expected_size} bytes." >&2
        exit 1
    fi

    echo "${label} Model download complete: ${model_dir} (${local_size} bytes)."
}
