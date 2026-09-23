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

"""Standalone RLLA (tool-calling) eval: vLLM generation + rule-based rlla.py scoring.

Generates responses on rlla_4k/test.parquet and scores accuracy_reward + format_reward
via verl's rlla.compute_score (no reward models needed).

Usage:
    python eval_rlla_standalone.py --model_path <hf_ckpt> --exp_name eval_rlla_xxx
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--test_parquet", default=None)
    ap.add_argument("--output_dir", default="./eval_results")
    ap.add_argument("--exp_name", default="eval_rlla")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--tp_size", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--model_tag", default="qwen", help="parsing tag for rlla.py: 'qwen' or 'llama'")
    args = ap.parse_args()
    global TAG
    TAG = args.model_tag + "-eval"

    here = os.path.dirname(os.path.abspath(__file__))
    if args.test_parquet is None:
        args.test_parquet = os.path.join(here, "dataset", "rlla_4k", "test.parquet")
    # rlla.compute_score
    sys.path.insert(0, os.path.join(here, ".."))
    from verl.utils.reward_score.rlla import compute_score

    df = pd.read_parquet(args.test_parquet)
    print(f"[RLLA eval] {len(df)} test prompts | model={args.model_path}")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = []
    for _, row in df.iterrows():
        msgs = row["prompt"]
        if isinstance(msgs, np.ndarray):
            msgs = msgs.tolist()
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model_path, tokenizer=args.model_path, tensor_parallel_size=args.tp_size,
              gpu_memory_utilization=args.gpu_mem, trust_remote_code=True, max_model_len=3072)
    sp = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, n=args.n)
    outs = llm.generate(prompts, sp)

    # score every sample
    per_prompt = []  # list of (mean_acc, mean_fmt, mean_toolexact) per prompt across n
    te_all = []      # tool-exact over samples whose GT has a tool_call
    for i, out in enumerate(outs):
        gt = df.iloc[i]["reward_model"]["ground_truth"]
        ei = dict(df.iloc[i]["extra_info"]) if df.iloc[i]["extra_info"] is not None else {}
        ei["experiment_name"] = TAG  # selects qwen/llama parsing path
        accs, fmts, tes = [], [], []
        for comp in out.outputs:
            try:
                r = compute_score("rlla", comp.text, gt, ei)
                accs.append(float(r["accuracy_reward"]))
                fmts.append(float(r["format_reward"]))
            except Exception:
                accs.append(-3.0); fmts.append(0.0)
            te = tool_exact(comp.text, gt)
            if te is not None:
                tes.append(te); te_all.append(te)
        per_prompt.append((float(np.mean(accs)), float(np.mean(fmts)),
                           float(np.mean(tes)) if tes else None))

    acc_mean = float(np.mean([p[0] for p in per_prompt]))
    fmt_mean = float(np.mean([p[1] for p in per_prompt]))
    tool_exact_rate = float(np.mean(te_all)) if te_all else 0.0
    # mean@1 = first sample per prompt
    acc_at1 = float(np.mean([compute_first(outs, df, i, compute_score, "acc") for i in range(len(outs))]))
    fmt_at1 = float(np.mean([compute_first(outs, df, i, compute_score, "fmt") for i in range(len(outs))]))

    summary = {
        "experiment": args.exp_name,
        "n_prompts": len(df), "n_per_prompt": args.n,
        "accuracy_reward_mean": acc_mean, "format_reward_mean": fmt_mean,
        "combined_mean": acc_mean + fmt_mean,
        "accuracy_reward_at1": acc_at1, "format_reward_at1": fmt_at1,
        # paper-style RLLA-4K metrics:
        "rlla_mean": acc_mean + fmt_mean,            # RLLA Mean (acc + format)
        "format_pass": fmt_mean * 100.0,             # Format Pass %  (format_reward is 0/1)
        "tool_exact": tool_exact_rate * 100.0,       # Tool Exact %  (gt_tools == pd_tools)
        "n_tool_samples": len(te_all),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, f"{args.exp_name}.json"), "w") as f:
        json.dump({"summary": summary}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


def tool_exact(response, gt_ans):
    """Tool Exact: 1.0 if predicted tool_call list exactly equals GT, else 0.0.
    Returns None if GT has no <tool_call> (skip those samples). Mirrors rlla.py parse."""
    if "<tool_call>" not in gt_ans:
        return None
    try:
        gt_tc = gt_ans.split("<tool_call>")[1].split("</tool_call>")[0].strip()
        gt_tools = [json.loads(t) for t in gt_tc.split("\n")]
    except Exception:
        return None
    try:
        assert "<tool_call>" in response and "</tool_call>" in response
        pd_tc = response.split("<tool_call>")[1].split("</tool_call>")[0].strip()
        pd_tools = [json.loads(t) for t in pd_tc.split("\n")]
        return 1.0 if gt_tools == pd_tools else 0.0
    except Exception:
        return 0.0


_cache = {}
def compute_first(outs, df, i, compute_score, which):
    key = (i,)
    if key not in _cache:
        gt = df.iloc[i]["reward_model"]["ground_truth"]
        ei = dict(df.iloc[i]["extra_info"]) if df.iloc[i]["extra_info"] is not None else {}
        ei["experiment_name"] = TAG
        try:
            r = compute_score("rlla", outs[i].outputs[0].text, gt, ei)
            _cache[key] = (float(r["accuracy_reward"]), float(r["format_reward"]))
        except Exception:
            _cache[key] = (-3.0, 0.0)
    return _cache[key][0] if which == "acc" else _cache[key][1]


if __name__ == "__main__":
    main()
