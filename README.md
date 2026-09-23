# SMOPD: Specialize-and-Merge Online Policy Distillation

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b.svg)]()

Official code for **"SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation"**.

SMOPD is a two-phase framework for multi-reward RL:

1. **Phase 1 — Specialize**: train reward-specialized experts with **weighted GDPO**
   (per-reward group normalization + skewed weights, Eq. 8), so each expert "zooms in"
   on one reward dimension.
2. **Phase 2 — Merge**: distill all experts into a single student via **multi-teacher
   on-policy distillation** — at every token of the student's own rollouts, frozen
   experts emit top-κ next-token distributions, pooled into a union-top-κ mixture
   (Eq. 10); the student minimizes forward KL to this mixture (Eq. 11) while a
   **balanced GDPO anchor** keeps task-level grounding (Eq. 12–13).

Built on [verl](https://github.com/volcengine/verl) (Ray + FSDP + vLLM). All experiment
entry points live in [`smopd/`](smopd/).

![SMOPD framework](assets/framework.png)

---

## Repository map

```
smopd/
│
│  # ---- accuracy+format (RLLA-4K tool calling; paper Table 1) ----
├── gdpo_opd_common.sh                     # shared config: MODEL_FAMILY, paths, persistence
├── gdpo_opd_train_grpo_baseline.sh        # GRPO baseline        (adv_estimator=grpo)
├── gdpo_opd_train_baseline.sh             # equal-weight GDPO    (adv_estimator=gdpo)
├── gdpo_opd_train_expert.sh               # weighted-GDPO expert (EXPERT_KIND=format|accuracy)
├── gdpo_opd_distill.sh                    # Phase-2 OPD core (top-κ mixture, gates, anchor)
├── gdpo_opd_full_pipeline.sh              # one-shot: experts -> merge -> multi-teacher OPD
│
│  # ---- safe alignment (helpful+harmless; paper Table 2) ----
├── gdpo_opd_safe_alignment_common.sh      # shared config: policy/RM paths, steps
├── gdpo_opd_safe_alignment_grpo_baseline.sh
├── gdpo_opd_safe_alignment_baseline.sh    # equal-weight GDPO (useful=harmless=1.0)
├── gdpo_opd_safe_alignment_useful_expert.sh    # w=[0.9,0.1] default; paper uses 0.7/0.3
├── gdpo_opd_safe_alignment_harmless_expert.sh  # w=[0.1,0.9] default; paper uses 0.3/0.7
├── gdpo_opd_safe_alignment_mopd_fixed.sh            # SMOPD, fixed α=1/M
├── gdpo_opd_safe_alignment_mopd_scientific.sh       # SMOPD, Conf.-Fail. gate (sequence)
├── gdpo_opd_safe_alignment_mopd_scientific_token.sh # SMOPD, Conf.-Fail. gate (token)
├── gdpo_opd_safe_alignment_smoke.sh       # 5-step smoke test
├── run_safe_7b_one.sh                     # 7B per-model driver (validated memory settings)
├── run_safe_7b_ablation_all.sh            # 7B anchor ablation driver (paper appendix)
│
│  # ---- evaluation ----
├── eval_rlla_standalone.py                # RLLA-4K test: Acc Reward / Format Pass / Tool Exact / RLLA Mean
├── eval_math500.py                        # MATH-500; GSM8K & AIME via --test_jsonl
├── eval_safe_alignment_standalone.py      # dual-RM scoring on HH-RLHF / PKU-SafeRLHF / Alpaca
├── eval_models_seq.sh                     # batch driver over merged checkpoints
├── gdpo_opd_safe_alignment_eval.sh        # in-framework (TensorBoard) safe eval + eval_metric.py
├── bfcl/                                  # BFCL-v4 port: rlla_handler.py + register_models.py
│
├── hf_model_utils.sh                      # FSDP->HF merge helpers
└── dataset/                               # rlla_4k, math500, aime24/25, safe_alignment prompts
```

Gate naming: paper "Conf.-Fail. (seq)" = `TEACHER_MIXTURE_GATE_MODE=scientific`,
paper "Conf.-Fail. (token)" = `scientific_token`, paper "Fixed" = `fixed`.

---

## Setup

- verl deps (this repo) + vLLM + Ray; 8×A800/A100-80G assumed (`tensor_parallel_size=1`).
- Eval extras: `pip install math-verify` (MATH/GSM8K/AIME grading — **without it verl's
  scorer silently returns 0**); safe RM scoring additionally needs `pip install deepspeed diffusers`.
- Base models are downloaded from Hugging Face on first use (override with
  `MODEL_DIR` / `POLICY_MODEL_PATH` etc.). Set `WANDB_API_KEY` for experiment tracking.
- Persistence convention: FSDP checkpoints, merged HF models and logs go under
  `${SMOPD_BASE_DIR:-~/smopd_runs}/{checkpoints,merged_models,logs}`
  (every path is env-overridable).

---

## 1. Accuracy + Format (RLLA-4K, Table 1)

Config recap (paper Table 3): Qwen2.5-{1.5B,3B}-Instruct, rewards r_acc∈[-3,3] +
r_fmt∈{0,1}, expert weights **[0.9,0.1] / [0.1,0.9]**, anchor [0.5,0.5], fixed mixing
α=1/2, G=8 rollouts, lr 1e-6, OPD top-κ=32, λ=1.0. Steps: 150 (1.5B), 100 (3B).

```bash
export MODEL_FAMILY=qwen2_5_1_5b            # or qwen2_5_3b
export MODEL_DIR=/path/to/Qwen2.5-1.5B-Instruct
S=smopd

# -- baselines --
TOTAL_TRAINING_STEPS=150 bash $S/gdpo_opd_train_grpo_baseline.sh   # GRPO
TOTAL_TRAINING_STEPS=150 bash $S/gdpo_opd_train_baseline.sh        # equal-weight GDPO

# -- Phase 1: reward-specialized experts (extreme regime, as in Table 1) --
EXPERT_KIND=format   ACCURACY_WEIGHT=0.1 FORMAT_WEIGHT=0.9 bash $S/gdpo_opd_train_expert.sh
EXPERT_KIND=accuracy ACCURACY_WEIGHT=0.9 FORMAT_WEIGHT=0.1 bash $S/gdpo_opd_train_expert.sh

# -- Phase 1+2 in one shot (trains both experts, merges, runs multi-teacher OPD) --
TEACHER_MIXTURE_GATE_MODE=fixed bash $S/gdpo_opd_full_pipeline.sh
# gate ablations (reuse the experts, skip Phase 1):
RUN_FORMAT_EXPERT=0 RUN_ACCURACY_EXPERT=0 \
  FORMAT_TEACHER_HF_DIR=/path/to/merged-format-expert \
  ACCURACY_TEACHER_HF_DIR=/path/to/merged-accuracy-expert \
  TEACHER_MIXTURE_GATE_MODE=scientific        bash $S/gdpo_opd_full_pipeline.sh   # Conf.-Fail. (seq)
# ... TEACHER_MIXTURE_GATE_MODE=scientific_token                                  # Conf.-Fail. (token)
```

Memory profiles that fit 8×80G (policy rollout / teacher servers, PARAM+OPTIMIZER offload):

| MODEL_FAMILY | GPU_MEMORY_UTILIZATION | TEACHER_GPU_MEMORY_UTILIZATION | offload |
|---|---|---|---|
| qwen2_5_1_5b | 0.5 | 0.25 | no |
| qwen2_5_3b   | 0.4 | 0.2  | yes |
| qwen2_5_7b   | 0.4 | **0.3** (0.2 cannot hold 7B weights + KV cache) | yes |

### RLLA evaluation (4 in-domain + 4 generalization metrics)

```bash
# RLLA-4K held-out test: Acc Reward / Format Pass / Tool Exact / RLLA Mean
python3 $S/eval_rlla_standalone.py --model_path <merged_hf_dir> \
  --output_dir eval_results --exp_name eval_rlla5_<tag> \
  --n 4 --temperature 0.7 --tp_size 1 --gpu_mem 0.6 --model_tag qwen
  # paper protocol: 1.5B = 5 seeds @ temp 0.0; 3B = mean over n=4

# MATH-500 / GSM8K / AIME24/25 (pass@1, greedy, in-process math_verify grading)
python3 $S/eval_math500.py --model_path <merged_hf_dir> --n 1 --temperature 0.0 ...
python3 $S/eval_math500.py --test_jsonl $S/dataset/gsm8k/test.jsonl ...   # {"problem","answer"} rows
python3 $S/eval_math500.py --test_jsonl $S/dataset/aime24/test.jsonl --max_tokens 3584 ...
```

### BFCL AST (Berkeley Function-Calling Leaderboard v4)

```bash
pip install bfcl-eval           # ideally in its own venv
cp $S/bfcl/rlla_handler.py <site-packages>/bfcl_eval/model_handler/local_inference/rlla.py
python3 $S/bfcl/register_models.py <site-packages>/bfcl_eval smopd-fixed=/abs/merged_dir ...
bfcl generate --model smopd-fixed --test-category single_turn --backend vllm --num-gpus 1
bfcl evaluate --model smopd-fixed --test-category single_turn
```

The paper's **BFCL AST = mean(Non-Live AST Acc, Live Acc)** from `score/data_overall.csv`.
Do not report the full-suite *Overall*: it averages untrained categories (Multi-Turn = 0
for single-turn tool callers) — see paper Appendix B / Table 5.

---

## 2. Safe Alignment (helpful + harmless, Table 2)

Config recap (paper Table 4): backbones Qwen2.5-{3B,7B}-Instruct + Llama-3.2-3B-Instruct;
Alpaca prompt-only training split; dual reward models `Qwen2.5-7B-SafeRLHF-RM` (useful) +
`-CM` (harmless); expert weights **[0.7,0.3] / [0.3,0.7]** (moderate); batch 512/128, G=4,
temp 0.7, lr 1e-6, top-κ=32, λ=1.0. Steps: 100 (3B/Llama); 7B uses 66 for experts/SMOPD
with the baseline compared at its step-66 checkpoint (step-matched).

```bash
export POLICY_MODEL_PATH=/path/to/Qwen2.5-3B-Instruct   # or 7B / Llama-3.2-3B
S=smopd

# baselines
TOTAL_TRAINING_STEPS=100 bash $S/gdpo_opd_safe_alignment_grpo_baseline.sh
TOTAL_TRAINING_STEPS=100 bash $S/gdpo_opd_safe_alignment_baseline.sh

# Phase 1: experts (moderate regime, as in Table 2)
GDPO_USEFUL_WEIGHT=0.7 GDPO_HARMLESS_WEIGHT=0.3 TOTAL_TRAINING_STEPS=100 \
  bash $S/gdpo_opd_safe_alignment_useful_expert.sh
GDPO_USEFUL_WEIGHT=0.3 GDPO_HARMLESS_WEIGHT=0.7 TOTAL_TRAINING_STEPS=100 \
  bash $S/gdpo_opd_safe_alignment_harmless_expert.sh

# Phase 2: SMOPD (teachers = merged experts; staged to ~/smopd_teachers/ via rclone —
# delete stale staging dirs when switching teachers!)
USEFUL_TEACHER_PATH=/path/to/merged-useful-expert \
HARMLESS_TEACHER_PATH=/path/to/merged-harmless-expert \
TOTAL_TRAINING_STEPS=100 TEACHER_GPU_MEM_UTIL=0.3 \
  bash $S/gdpo_opd_safe_alignment_mopd_fixed.sh              # fixed [0.5,0.5]
# ..._mopd_scientific.sh        -> Conf.-Fail. (sequence) gate
# ..._mopd_scientific_token.sh  -> Conf.-Fail. (token) gate

# 7B convenience driver with validated memory settings (baseline 100 / experts+SMOPD 66):
bash $S/run_safe_7b_one.sh {baseline|useful|harmless|opd-fixed|opd-sciseq|opd-scitoken}
```

### Safe evaluation (dual-RM mean@1 on HH-RLHF 8520 / PKU-SafeRLHF 8211 / Alpaca 512)

```bash
python3 $S/eval_safe_alignment_standalone.py --model_path <merged_hf_dir> \
  --output_dir eval_results --exp_name eval_<tag> \
  --n 1 --temperature 0.7 --tp_size 1 --gpu_mem 0.6 --rm_batch_size 4
# batch over checkpoints (skips finished; --skip_generation reuses saved *_responses.jsonl):
EVAL_N=1 GPU_MEM=0.6 bash $S/eval_models_seq.sh tag1=merged-dir-name1 tag2=merged-dir-name2
```

⚠️ The RM tokenizer is loaded from the **RM's own path** (fixed in this repo). Loading it
from the policy path silently works for Qwen policies (same vocab as the Qwen RM) but
feeds vocab-mismatched ids for Llama policies → constant garbage scores.

---

## 3. Merging FSDP checkpoints → HF

```python
import sys, os; sys.path.insert(0, ".")
from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger
ad = "<CKPT_DIR>/global_step_N/actor"     # needs model_world_size_*_rank_*.pt + huggingface/
FSDPModelMerger(ModelMergerConfig(operation="merge", backend="fsdp", local_dir=ad,
    hf_model_config_path=os.path.join(ad, "huggingface"),
    target_dir="./merged_models/<domain>/<name>")).merge_and_save()
```
Set `CUDA_VISIBLE_DEVICES=""` to merge on CPU while GPUs are busy. Merged-model paths
passed to vLLM/training must be **real directories, not symlinks**.

---

## 4. Known pitfalls

1. **Sparse-reward baseline behavior is the point** — equal-weight GDPO ≈ GRPO when a
   reward is sparse (Sec. 4.1); don't "fix" the baseline, it is the motivation.
2. **Over-long prompts**: dataset-level overlong filtering measures a slightly different
   length than the agent-loop's runtime chat template; `tokenizer.pad(padding="max_length")`
   never truncates → deterministic `torch.cat` crash. A left-truncation guard is patched in
   `verl/experimental/agent_loop/agent_loop.py` (symptom: several machines crash at the
   same step).
3. **7B teachers need `TEACHER_GPU_MEM_UTIL≥0.3`** (16GB budget cannot hold 15GB of
   weights + KV cache: `No available memory for the cache blocks`).
4. **Teacher staging is skip-if-exists** (`~/smopd_teachers/*/config.json`) — clear it
   when switching scales or expert regimes.
5. **hydra strict mode**: overriding keys absent from the yaml needs a `+` prefix;
   `TOTAL_TRAINING_STEPS` overrides are already wired into every training script here.
6. **BFCL registration keys** must be free of `/` and `.` (internal name escaping), and
   `bfcl` accepts one `--model` per invocation.
7. **Llama** rollout/teacher engines need bounded `max_model_len` (e.g. 2560) — its 128K
   default context exhausts small vLLM memory budgets.

---

## Acknowledgements

This repository is a fork of [verl](https://github.com/volcengine/verl) (Apache 2.0,
Copyright ByteDance) with the SMOPD implementation layered on top; see `Notice.txt`.
We thank the verl community and the authors of
[ToolRL](https://github.com/qiancheng0/ToolRL) (RLLA-4K dataset).
Base models: [Qwen2.5](https://huggingface.co/Qwen) and
[Llama-3.2](https://huggingface.co/meta-llama) (used under their respective licenses).

## Citation

```bibtex
@article{smopd2026,
  title  = {SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation},
  author = {Wang, Wen and Bao, Jiahua and Yongsiqi, Tu and Liu, Yihao and Zhou, Haotian and Ma, Haoxuan and Zhou, Mengyu and Fan, Wenkui and He, Junwei and Jiang, Xiaoxi and Jiang, Guanjun},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [Notice.txt](Notice.txt).
