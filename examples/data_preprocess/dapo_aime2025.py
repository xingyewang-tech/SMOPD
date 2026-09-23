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
Preprocess the AIME 2025 dataset (vanilla, 30 unique problems).

Loads yentinglin/aime_2025 and converts to the same format as AIME-2024
(data_source="dapo_aime25", identical prompt template).

Usage:
    python examples/data_preprocess/dapo_aime2025.py
    python examples/data_preprocess/dapo_aime2025.py --local_save_dir ~/data/aime2025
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
        "--local_save_dir", default="~/data/aime2025", help="The save directory for the preprocessed dataset."
    )
    args = parser.parse_args()

    data_path = "yentinglin/aime_2025"

    if args.local_dataset_path is not None:
        dataset = datasets.load_dataset(args.local_dataset_path)
    else:
        print(f"Loading the {data_path} dataset from huggingface...", flush=True)
        dataset = datasets.load_dataset(data_path)

    train_dataset = dataset["train"]
    print(f"Raw dataset size: {len(train_dataset)}")

    records = []
    for idx, example in enumerate(train_dataset):
        raw_problem = example["problem"]
        ground_truth = str(example["answer"])
        prompt_text = PROMPT_TEMPLATE.format(raw_problem=raw_problem)
        records.append({
            "data_source": "dapo_aime25",
            "prompt": [{"role": "user", "content": prompt_text}],
            "ability": "MATH",
            "reward_model": {"style": "rule-lighteval/MATH_v2", "ground_truth": ground_truth},
            "extra_info": {"index": idx, "raw_problem": raw_problem, "split": None},
        })
    print(f"Processed records: {len(records)}")

    local_save_dir = args.local_dir or args.local_save_dir
    if args.local_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")

    local_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_dir, exist_ok=True)

    output_path = os.path.join(local_dir, "dapo_aime2025.parquet")
    ds = datasets.Dataset.from_list(records)
    ds.to_parquet(output_path)
    print(f"Saved to {output_path} ({len(ds)} rows)")

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
