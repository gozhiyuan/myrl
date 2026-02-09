"""Statistical testing utilities: bootstrap CI, paired t-test, Cohen's d."""

from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(
    data: np.ndarray,
    confidence_level: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for the mean.

    Args:
        data: 1-D array of samples.
        confidence_level: Confidence level (e.g. 0.95).
        n_bootstrap: Number of bootstrap resamples.
        seed: Random seed.

    Returns:
        (mean, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(data)
    means = np.array(
        [rng.choice(data, size=n, replace=True).mean() for _ in range(n_bootstrap)]
    )
    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(means, 100 * alpha / 2))
    ci_upper = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(data.mean()), ci_lower, ci_upper


def paired_t_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> tuple[float, float]:
    """Paired t-test between two sets of scores.

    Args:
        scores_a: Scores from method A.
        scores_b: Scores from method B.

    Returns:
        (t_statistic, p_value)
    """
    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
    return float(t_stat), float(p_val)


def cohens_d(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> float:
    """Compute Cohen's d effect size.

    Args:
        scores_a: Scores from method A.
        scores_b: Scores from method B.

    Returns:
        Cohen's d value.
    """
    diff = scores_a - scores_b
    return float(diff.mean() / (diff.std(ddof=1) + 1e-8))
