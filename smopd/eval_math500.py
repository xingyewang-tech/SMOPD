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

"""MATH-500 eval: vLLM generation + math_verify grading. Reports accuracy (%)."""
import argparse
import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

PROMPT = "Please reason step by step, and put your final answer within \\boxed{{}}.\n\n{problem}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--test_jsonl", default=None)
    ap.add_argument("--output_dir", default="./eval_results")
    ap.add_argument("--exp_name", default="eval_math500")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--tp_size", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.test_jsonl is None:
        args.test_jsonl = os.path.join(here, "dataset", "math500", "test.jsonl")
    sys.path.insert(0, os.path.join(here, ".."))
    # In-process grader (verl's compute_score uses a ProcessPoolExecutor that can't
    # fork after vLLM CUDA init -> all grades time out to 0). Call math_verify directly.
    from math_verify.grader import verify as mv_verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse as mv_parse

    def compute_score(model_output, gt):
        try:
            gold = mv_parse("\\boxed{" + gt + "}", (LatexExtractionConfig(),))
            pred = mv_parse(model_output, (ExprExtractionConfig(), LatexExtractionConfig()))
            if gold:
                return 1.0 if any(any(mv_verify(g, p) for g in gold) for p in pred) else 0.0
        except Exception:
            pass
        return 0.0

    rows = [json.loads(l) for l in open(args.test_jsonl)]
    print(f"[MATH-500] {len(rows)} problems | model={args.model_path}")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(problem=r["problem"])}],
        tokenize=False, add_generation_prompt=True) for r in rows]

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model_path, tokenizer=args.model_path, tensor_parallel_size=args.tp_size,
              gpu_memory_utilization=args.gpu_mem, trust_remote_code=True, max_model_len=4096)
    sp = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, n=args.n)
    outs = llm.generate(prompts, sp)

    correct = []
    for i, out in enumerate(outs):
        ans = rows[i]["answer"]
        # mean@n correctness
        scs = []
        for comp in out.outputs:
            try:
                scs.append(float(compute_score(comp.text, ans)))
            except Exception:
                scs.append(0.0)
        correct.append(float(np.mean(scs)))

    acc = float(np.mean(correct)) * 100.0
    summary = {"experiment": args.exp_name, "n_problems": len(rows),
               "n_per_problem": args.n, "math500_accuracy": acc}
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, f"{args.exp_name}.json"), "w") as f:
        json.dump({"summary": summary}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
