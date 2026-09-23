#!/usr/bin/env python3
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

"""Register merged SMOPD models into a bfcl-eval installation (Gorilla BFCL-v4).

Usage:
    python3 register_models.py <bfcl_venv_site_packages>/bfcl_eval \
        name1=/abs/path/to/merged_model1 name2=/abs/path/to/merged_model2 ...

Then run, per model (bfcl accepts ONE --model per invocation):
    bfcl generate --model <name> --test-category single_turn --backend vllm --num-gpus 1
    bfcl evaluate --model <name> --test-category single_turn

Notes (hard-won):
- Keys must contain NO '/' or '.' — bfcl escapes model names internally
  ('/'<->'_', '.'->'/') and a path-like key breaks the round-trip (KeyError).
- Install rlla_handler.py first:
    cp rlla_handler.py <bfcl_eval>/model_handler/local_inference/rlla.py
- The paper's "BFCL AST" metric = mean of Non-Live AST Acc and Live Acc
  columns of score/data_overall.csv; the full-suite Overall is diluted by
  untrained categories (Multi-Turn = 0 for single-turn tool callers).
"""
import sys, os

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    bfcl_eval_dir = sys.argv[1].rstrip("/")
    cfg = os.path.join(bfcl_eval_dir, "constants", "model_config.py")
    src = open(cfg).read()

    if "import RLLAHandler" not in src:
        src = src.replace(
            "local_inference_model_map = {",
            "from bfcl_eval.model_handler.local_inference.rlla import RLLAHandler\n\n"
            "local_inference_model_map = {", 1)

    entries = ""
    for pair in sys.argv[2:]:
        key, path = pair.split("=", 1)
        assert "/" not in key and "." not in key, f"key '{key}' must be '/'- and '.'-free"
        if f'"{key}":' in src:
            print(f"[skip] {key} already registered")
            continue
        entries += (
            f'    "{key}": ModelConfig(model_name="{path}", display_name="{key}", '
            f'url="local", org="local", license="research", model_handler=RLLAHandler, '
            f'input_price=None, output_price=None, is_fc_model=True, underscore_to_dot=False),\n')
        print(f"[add] {key} -> {path}")

    if entries:
        src = src.replace("local_inference_model_map = {",
                          "local_inference_model_map = {\n" + entries, 1)
        open(cfg, "w").write(src)
    print("done")

if __name__ == "__main__":
    main()
