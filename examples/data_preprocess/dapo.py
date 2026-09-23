# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 3-2024 SGLang Team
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
Preprocess the DAPO-Math-17k dataset to parquet format for single-turn training.

The HuggingFace dataset (BytedTsinghua-SIA/DAPO-Math-17k) already contains
fields in the verl-compatible format:
  - data_source: "math_dapo"
  - prompt: [{"role": "user", "content": "..."}]
  - ability: "MATH"
  - reward_model: {"ground_truth": "<answer>", "style": "rule-lighteval/MATH_v2"}
  - extra_info: {"index": "<uuid>"}

Usage:
    python examples/data_preprocess/dapo.py
    python examples/data_preprocess/dapo.py --local_save_dir ~/data/dapo
    python examples/data_preprocess/dapo.py --local_dataset_path /path/to/local/dataset
"""

import argparse
import os

import datasets

from verl.utils.hdfs_io import copy, makedirs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="~/data/dapo", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()

    data_path = "BytedTsinghua-SIA/DAPO-Math-17k"

    if args.local_dataset_path is not None:
        dataset = datasets.load_dataset(args.local_dataset_path, "default")
    else:
        print(f"Loading the {data_path} dataset from huggingface...", flush=True)
        dataset = datasets.load_dataset(data_path, "default")

    train_dataset = dataset["train"]
    print(f"Train dataset size: {len(train_dataset)}")

    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    local_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_dir, exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    print(f"Saved to {os.path.join(local_dir, 'train.parquet')}")

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
