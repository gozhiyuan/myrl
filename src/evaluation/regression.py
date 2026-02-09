"""Regression testing: compare two checkpoints or result sets."""

from __future__ import annotations

import numpy as np

from src.evaluation.statistical import bootstrap_ci, cohens_d, paired_t_test


def compare_policies(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    name_a: str = "baseline",
    name_b: str = "candidate",
    alpha: float = 0.05,
) -> dict:
    """Compare two policies and produce a regression report.

    Args:
        returns_a: Episode returns from policy A.
        returns_b: Episode returns from policy B.
        name_a: Label for policy A.
        name_b: Label for policy B.
        alpha: Significance level.

    Returns:
        Dict with comparison results.
    """
    mean_a, ci_lo_a, ci_hi_a = bootstrap_ci(returns_a)
    mean_b, ci_lo_b, ci_hi_b = bootstrap_ci(returns_b)

    # Use min length for paired tests
    min_len = min(len(returns_a), len(returns_b))
    t_stat, p_val = paired_t_test(returns_a[:min_len], returns_b[:min_len])
    d = cohens_d(returns_b[:min_len], returns_a[:min_len])

    significant = p_val < alpha
    improved = mean_b > mean_a

    return {
        name_a: {"mean": mean_a, "ci": [ci_lo_a, ci_hi_a]},
        name_b: {"mean": mean_b, "ci": [ci_lo_b, ci_hi_b]},
        "t_statistic": t_stat,
        "p_value": p_val,
        "cohens_d": d,
        "significant": significant,
        "improved": improved,
        "regression": significant and not improved,
    }
