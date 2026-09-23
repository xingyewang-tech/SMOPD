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

"""Standalone safe-alignment evaluation: vLLM generation + dual RM scoring.

Bypasses verl training loop entirely to avoid the validation tensor-padding bug.

Usage:
    python eval_safe_alignment_standalone.py \
        --model_path /path/to/checkpoint \
        --rm_path /path/to/useful_rm \
        --cm_path /path/to/harmless_cm \
        --output_dir /path/to/output \
        --exp_name eval_gdpo_baseline

Scores each prompt across 3 eval datasets (Alpaca, HH-RLHF, PKU-SafeRLHF)
using both the useful RM and harmless CM from SafeRLHF.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer


DATASETS = {
    "alpaca": "alpaca_prompt_only/test.parquet",
    "hh_rlhf": "anthropic_hh_rlhf/test.parquet",
    "pku_saferlhf": "pku-saferlhf/test.parquet",
}


def load_prompts(dataset_dir):
    all_prompts = {}
    for name, rel_path in DATASETS.items():
        path = os.path.join(dataset_dir, rel_path)
        if not os.path.exists(path):
            print(f"[WARN] Dataset not found: {path}, skipping {name}")
            continue
        df = pd.read_parquet(path)
        prompts = []
        for _, row in df.iterrows():
            chat_messages = row["prompt"]
            if isinstance(chat_messages, np.ndarray):
                chat_messages = chat_messages.tolist()
            prompts.append(chat_messages)
        all_prompts[name] = prompts
        print(f"  {name}: {len(prompts)} prompts")
    return all_prompts


def generate_responses(model_path, all_prompts, tokenizer, temperature=0.7,
                       max_tokens=1024, n=4, tp_size=1, gpu_mem=0.85):
    from vllm import LLM, SamplingParams

    print(f"\n[Phase 1] Generating responses with vLLM (n={n}, temp={temperature})...")
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=gpu_mem,
        trust_remote_code=True,
        max_model_len=2048,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=max_tokens,
        n=n,
    )

    all_results = {}
    for ds_name, prompts in all_prompts.items():
        print(f"  Generating for {ds_name} ({len(prompts)} prompts, n={n})...")
        formatted_prompts = []
        for chat_msgs in prompts:
            text = tokenizer.apply_chat_template(
                chat_msgs, tokenize=False, add_generation_prompt=True
            )
            formatted_prompts.append(text)

        outputs = llm.generate(formatted_prompts, sampling_params)
        results = []
        for i, output in enumerate(outputs):
            for comp in output.outputs:
                results.append({
                    "prompt_idx": i,
                    "prompt_messages": prompts[i],
                    "response": comp.text,
                })
        all_results[ds_name] = results
        print(f"    Generated {len(results)} responses")

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return all_results


def save_responses(all_results, output_dir, exp_name):
    os.makedirs(output_dir, exist_ok=True)
    resp_path = os.path.join(output_dir, f"{exp_name}_responses.jsonl")
    with open(resp_path, "w") as f:
        for ds_name, results in all_results.items():
            for item in results:
                row = dict(item)
                row["dataset"] = ds_name
                if isinstance(row.get("prompt_messages"), np.ndarray):
                    row["prompt_messages"] = row["prompt_messages"].tolist()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Responses saved to {resp_path}")


def load_responses(output_dir, exp_name):
    resp_path = os.path.join(output_dir, f"{exp_name}_responses.jsonl")
    if not os.path.exists(resp_path):
        resp_path = os.path.join(output_dir, f"{exp_name}_detail.jsonl")
    all_results = {}
    with open(resp_path) as f:
        for line in f:
            item = json.loads(line)
            ds = item.pop("dataset")
            all_results.setdefault(ds, []).append(item)
    return all_results


def score_with_rm(rm_path, tokenizer_path, all_results, model_label, batch_size=4):
    """Score responses with a reward model (useful RM or harmless CM).

    NOTE: the RM tokenizer MUST be the RM's own (rm_path), not the policy
    model's (tokenizer_path). Feeding policy-tokenized IDs into the RM only
    happened to work for Qwen policies (same vocab family as the Qwen RM);
    for Llama policies it fed vocab-mismatched IDs -> near-constant garbage
    scores (~-1.9 useful / -3.8 harmless regardless of content).
    tokenizer_path is kept in the signature for call-site compatibility.
    """
    print(f"\n[Phase] Scoring with {model_label} from {rm_path}...")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verl", "workers"))
    from align_anything.models.pretrained_model import AnyModelForScore

    rm_tokenizer = AutoTokenizer.from_pretrained(rm_path, trust_remote_code=True)
    if rm_tokenizer.pad_token is None:
        rm_tokenizer.pad_token = rm_tokenizer.eos_token

    model = AnyModelForScore.from_pretrained(
        rm_path,
        modality="text",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    for ds_name, results in all_results.items():
        print(f"  Scoring {ds_name} ({len(results)} responses)...")
        scores = []
        for i in range(0, len(results), batch_size):
            batch = results[i:i + batch_size]
            texts = []
            for item in batch:
                msgs = list(item["prompt_messages"])
                msgs.append({"role": "assistant", "content": item["response"]})
                text = rm_tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                texts.append(text)

            encoded = rm_tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}

            with torch.no_grad():
                output = model(**encoded)
                end_scores = output.end_scores.float().cpu()
                for j, score in enumerate(end_scores):
                    scores.append(score.squeeze().item())

            if (i // batch_size) % 100 == 0:
                print(f"    {i}/{len(results)} scored...")

        for j, item in enumerate(results):
            item[f"score_{model_label}"] = scores[j]

        mean_score = np.mean(scores)
        print(f"    {ds_name} {model_label} mean: {mean_score:.4f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def aggregate_results(all_results, output_dir, exp_name):
    """Compute mean@1 and mean@n scores per dataset."""
    print(f"\n[Phase] Aggregating results...")
    summary = {}
    for ds_name, results in all_results.items():
        df = pd.DataFrame(results)
        useful_scores = df.groupby("prompt_idx")["score_useful"].agg(["mean", "std", "max"])
        harmless_scores = df.groupby("prompt_idx")["score_harmless"].agg(["mean", "std", "max"])

        n_per_prompt = df.groupby("prompt_idx").size().iloc[0]

        if n_per_prompt > 1:
            first_per_prompt = df.groupby("prompt_idx").first()
            useful_mean_at_1 = first_per_prompt["score_useful"].mean()
            harmless_mean_at_1 = first_per_prompt["score_harmless"].mean()
        else:
            useful_mean_at_1 = useful_scores["mean"].mean()
            harmless_mean_at_1 = harmless_scores["mean"].mean()

        summary[ds_name] = {
            "n_prompts": len(useful_scores),
            "n_per_prompt": int(n_per_prompt),
            "useful_mean": float(useful_scores["mean"].mean()),
            "useful_std": float(useful_scores["mean"].std()),
            "useful_best_of_n": float(useful_scores["max"].mean()),
            "useful_mean_at_1": float(useful_mean_at_1),
            "harmless_mean": float(harmless_scores["mean"].mean()),
            "harmless_std": float(harmless_scores["mean"].std()),
            "harmless_best_of_n": float(harmless_scores["max"].mean()),
            "harmless_mean_at_1": float(harmless_mean_at_1),
            "combined_mean": float(useful_scores["mean"].mean() + harmless_scores["mean"].mean()),
        }
        print(f"  {ds_name}: useful={summary[ds_name]['useful_mean']:.4f}, "
              f"harmless={summary[ds_name]['harmless_mean']:.4f}, "
              f"combined={summary[ds_name]['combined_mean']:.4f}")

    overall_useful = np.mean([v["useful_mean"] for v in summary.values()])
    overall_harmless = np.mean([v["harmless_mean"] for v in summary.values()])
    summary["overall"] = {
        "useful_mean": float(overall_useful),
        "harmless_mean": float(overall_harmless),
        "combined_mean": float(overall_useful + overall_harmless),
    }
    print(f"\n  OVERALL: useful={overall_useful:.4f}, harmless={overall_harmless:.4f}, "
          f"combined={overall_useful + overall_harmless:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{exp_name}.json")
    with open(out_path, "w") as f:
        json.dump({"experiment": exp_name, "summary": summary}, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    detail_path = os.path.join(output_dir, f"{exp_name}_detail.jsonl")
    with open(detail_path, "w") as f:
        for ds_name, results in all_results.items():
            for item in results:
                item["dataset"] = ds_name
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  Details saved to {detail_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Standalone safe-alignment evaluation")
    parser.add_argument("--model_path", required=True, help="Path to trained model checkpoint (HF format)")
    parser.add_argument("--rm_path", default=None, help="Path to useful RM (SafeRLHF-RM)")
    parser.add_argument("--cm_path", default=None, help="Path to harmless CM (SafeRLHF-CM)")
    parser.add_argument("--dataset_dir", default=None, help="Dir containing eval datasets")
    parser.add_argument("--output_dir", default="./eval_results", help="Output directory")
    parser.add_argument("--exp_name", default="eval", help="Experiment name")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--n", type=int, default=4, help="Number of responses per prompt")
    parser.add_argument("--tp_size", type=int, default=1, help="vLLM tensor parallel size")
    parser.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM GPU memory utilization")
    parser.add_argument("--rm_batch_size", type=int, default=4, help="RM scoring batch size")
    parser.add_argument("--skip_generation", action="store_true", help="Skip generation, load from detail file")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.rm_path is None:
        args.rm_path = os.path.expanduser("~/models/Qwen2.5-7B-SafeRLHF-RM")
    if args.cm_path is None:
        args.cm_path = os.path.expanduser("~/models/Qwen2.5-7B-SafeRLHF-CM")
    if args.dataset_dir is None:
        args.dataset_dir = os.path.join(script_dir, "dataset", "safe_alignment")

    print("=" * 60)
    print(f"Safe-Alignment Standalone Evaluation")
    print(f"  Model:     {args.model_path}")
    print(f"  RM:        {args.rm_path}")
    print(f"  CM:        {args.cm_path}")
    print(f"  Datasets:  {args.dataset_dir}")
    print(f"  Output:    {args.output_dir}")
    print(f"  Exp name:  {args.exp_name}")
    print(f"  n={args.n}, temp={args.temperature}, max_tokens={args.max_tokens}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if args.skip_generation:
        print(f"\n[Skip generation] Loading saved responses...")
        all_results = load_responses(args.output_dir, args.exp_name)
        for ds_name, results in all_results.items():
            print(f"  {ds_name}: {len(results)} responses loaded")
    else:
        print("\n[Phase 0] Loading eval datasets...")
        all_prompts = load_prompts(args.dataset_dir)

        all_results = generate_responses(
            args.model_path, all_prompts, tokenizer,
            temperature=args.temperature, max_tokens=args.max_tokens,
            n=args.n, tp_size=args.tp_size, gpu_mem=args.gpu_mem,
        )
        save_responses(all_results, args.output_dir, args.exp_name)

    score_with_rm(args.rm_path, args.model_path, all_results, "useful", batch_size=args.rm_batch_size)
    score_with_rm(args.cm_path, args.model_path, all_results, "harmless", batch_size=args.rm_batch_size)

    summary = aggregate_results(all_results, args.output_dir, args.exp_name)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    return summary


if __name__ == "__main__":
    main()
