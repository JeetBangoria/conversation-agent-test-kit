"""Tests for the pure-python agreement metric implementations."""

import pytest

from convtestkit.metrics import (
    exact_match_rate,
    mean_absolute_error,
    quadratic_weighted_kappa,
    spearman,
    within_one_accuracy,
)


def test_exact_match_rate():
    assert exact_match_rate([1, 2, 3], [1, 2, 3]) == 1.0
    assert exact_match_rate([1, 2, 3], [1, 2, 2]) == pytest.approx(2 / 3)


def test_within_one_accuracy():
    assert within_one_accuracy([1, 3, 5], [2, 3, 4]) == 1.0  # all within one
    assert within_one_accuracy([1, 5], [2, 1]) == 0.5  # the 5 vs 1 pair is off by four


def test_mean_absolute_error():
    assert mean_absolute_error([1, 5], [2, 1]) == pytest.approx((1 + 4) / 2)


def test_spearman_perfect_and_reversed():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_with_ties():
    # Monotone with ties on both sides: still perfect agreement.
    assert spearman([1, 2, 2, 3], [5, 6, 6, 7]) == pytest.approx(1.0)


def test_spearman_constant_input_is_zero():
    assert spearman([3, 3, 3], [1, 2, 3]) == 0.0


def test_kappa_perfect_agreement():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_kappa_complete_disagreement_on_two_point_scale():
    # Swapped raters: every pair disagrees by the maximum distance.
    assert quadratic_weighted_kappa([1, 2], [2, 1], min_score=1, max_score=2) == pytest.approx(-1.0)


def test_kappa_chance_level_on_two_point_scale():
    assert quadratic_weighted_kappa([1, 2, 1, 2], [1, 1, 2, 2], min_score=1, max_score=2) == pytest.approx(0.0)


def test_kappa_penalises_large_errors_more_than_small():
    predicted = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    small_errors = [1, 2, 3, 4, 4, 1, 2, 3, 4, 4]  # one-point errors on the 5s
    large_errors = [1, 2, 3, 1, 1, 1, 2, 3, 1, 1]  # four-point errors on the 5s
    small = quadratic_weighted_kappa(predicted, small_errors)
    large = quadratic_weighted_kappa(predicted, large_errors)
    assert large < small < 1
    assert large < 0.2  # systematic large errors score near or below chance


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        exact_match_rate([1], [1, 2])
    with pytest.raises(ValueError):
        spearman([], [])
