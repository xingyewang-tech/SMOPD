# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Preprocess the AIME 2024 dataset (vanilla, 30 unique problems).

Loads BytedTsinghua-SIA/AIME-2024, deduplicates to 30 unique problems,
and saves as dapo_aime2024.parquet.

Usage:
    python examples/data_preprocess/dapo_aime2024.py
    python examples/data_preprocess/dapo_aime2024.py --local_save_dir ~/data/aime2024
"""

import argparse
import os

import datasets

from verl.utils.hdfs_io import copy, makedirs

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
    "{raw_problem}\n\n"
    'Remember to put your answer on its own line after "Answer:".'
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="Deprecated. Use --local_save_dir.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset.")
    parser.add_argument(
        "--local_save_dir", default="~/data/aime2024", help="The save directory for the preprocessed dataset."
    )
    args = parser.parse_args()

    data_path = "BytedTsinghua-SIA/AIME-2024"

    if args.local_dataset_path is not None:
        dataset = datasets.load_dataset(args.local_dataset_path, "default")
    else:
        print(f"Loading the {data_path} dataset from huggingface...", flush=True)
        dataset = datasets.load_dataset(data_path, "default")

    train_dataset = dataset["train"]
    print(f"Raw dataset size: {len(train_dataset)}")

    # Deduplicate to 30 unique problems by extra_info["index"]
    seen = set()
    records = []
    for row in train_dataset:
        idx = row["extra_info"]["index"]
        if idx in seen:
            continue
        seen.add(idx)
        raw_problem = row["extra_info"]["raw_problem"]
        ground_truth = row["reward_model"]["ground_truth"]
        prompt_text = PROMPT_TEMPLATE.format(raw_problem=raw_problem)
        records.append({
            "data_source": "dapo_aime24",
            "prompt": [{"role": "user", "content": prompt_text}],
            "ability": "MATH",
            "reward_model": {"style": "rule-lighteval/MATH_v2", "ground_truth": ground_truth},
            "extra_info": {"index": idx, "raw_problem": raw_problem, "split": row["extra_info"].get("split")},
        })
    records.sort(key=lambda r: r["extra_info"]["index"])
    print(f"Unique problems: {len(records)}")

    local_save_dir = args.local_dir or args.local_save_dir
    if args.local_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")

    local_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_dir, exist_ok=True)

    output_path = os.path.join(local_dir, "dapo_aime2024.parquet")
    ds = datasets.Dataset.from_list(records)
    ds.to_parquet(output_path)
    print(f"Saved to {output_path} ({len(ds)} rows)")

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
