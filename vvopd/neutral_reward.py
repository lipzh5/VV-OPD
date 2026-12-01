#!/usr/bin/env python3
"""Neutral task reward interface for on-policy distillation.

Provide the task reward callback required by the training framework.
Rollout correctness for visual contrastive supervision is handled
separately by the reward-gating module.
"""

GEO3K_DATA_SOURCES = frozenset({
    "vvopd-geo3k",
    "hiyouga/geometry3k",
    "geo3k",
    "geo3k_stepmix_math",
})


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **kwargs,
):
    if str(data_source) not in GEO3K_DATA_SOURCES:
        raise ValueError(
            f"Expected Geo3K data_source, got {data_source!r}"
        )

    e = extra_info if isinstance(extra_info, dict) else {}

    if e.get("reward_task") not in (None, "", "math"):
        raise ValueError(
            f"Unexpected reward task: {e.get('reward_task')!r}"
        )

    return {"score": 0.0, "acc": 0.0}