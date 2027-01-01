"""Agreement metrics for comparing judge scores against reference labels.

Pure standard library: no numpy/scipy, so the whole kit runs out of the box.
"""

from __future__ import annotations

import math
from typing import Sequence


def exact_match_rate(predicted: Sequence[float], gold: Sequence[float]) -> float:
    _check_lengths(predicted, gold)
    return sum(1 for p, g in zip(predicted, gold) if p == g) / len(gold)


def within_one_accuracy(predicted: Sequence[float], gold: Sequence[float]) -> float:
    """Share of scores within one point of the reference label — the tolerance

    commonly used for ordinal 1-5 ratings."""
    _check_lengths(predicted, gold)
    return sum(1 for p, g in zip(predicted, gold) if abs(p - g) <= 1) / len(gold)


def mean_absolute_error(predicted: Sequence[float], gold: Sequence[float]) -> float:
    _check_lengths(predicted, gold)
    return sum(abs(p - g) for p, g in zip(predicted, gold)) / len(gold)


def _ranks(values: Sequence[float]) -> list:
    """Average ranks with tie correction (1-based)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return 0.0  # no variance: correlation undefined, treat as no agreement
    return cov / math.sqrt(var_x * var_y)


def spearman(predicted: Sequence[float], gold: Sequence[float]) -> float:
    """Spearman's rank correlation (rho), computed as Pearson on averaged ranks."""
    _check_lengths(predicted, gold)
    return _pearson(_ranks(predicted), _ranks(gold))


def quadratic_weighted_kappa(
    predicted: Sequence[int], gold: Sequence[int], min_score: int = 1, max_score: int = 5
) -> float:
    """Cohen's kappa with quadratic weights — the standard metric for

    agreement between two ordinal raters on a fixed scale."""
    _check_lengths(predicted, gold)
    n_categories = max_score - min_score + 1
    observed = [[0.0] * n_categories for _ in range(n_categories)]
    for p, g in zip(predicted, gold):
        observed[int(p) - min_score][int(g) - min_score] += 1.0
    n = len(gold)
    hist_p = [sum(row) for row in observed]
    hist_g = [sum(observed[i][j] for i in range(n_categories)) for j in range(n_categories)]

    weighted_observed = 0.0
    weighted_expected = 0.0
    for i in range(n_categories):
        for j in range(n_categories):
            weight = (i - j) ** 2 / (n_categories - 1) ** 2
            weighted_observed += weight * observed[i][j]
            weighted_expected += weight * hist_p[i] * hist_g[j] / n
    if weighted_expected == 0:
        return 1.0  # perfect agreement on a single score value
    return 1.0 - weighted_observed / weighted_expected


def _check_lengths(predicted: Sequence[float], gold: Sequence[float]) -> None:
    if len(predicted) != len(gold):
        raise ValueError(f"length mismatch: {len(predicted)} predicted vs {len(gold)} gold")
    if not gold:
        raise ValueError("empty inputs")
