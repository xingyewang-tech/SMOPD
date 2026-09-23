"""Dummy reward function for safe-alignment experiments.

When using dual reward models (useful RM + harmless CM), the actual rewards
come from the RM/CM model workers, not from rule-based compute_score.
This dummy function returns 0.0 so the reward loop doesn't crash.
The real scores are injected via rm_scores_useful + rm_scores_harmless
in the training loop.
"""


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 0.0
