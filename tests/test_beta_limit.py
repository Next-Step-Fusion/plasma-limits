"""beta_limit: the bracket of a fixed scan (cases of PR #5's estimate_limit and more)."""
import math

import pytest

from plasma_limits.mhd_stability.GPEC_interface import BetaLimit, beta_limit


def test_linear_zero_in_the_bracket():
    result = beta_limit([2.0, 3.0], [0.4, -0.4])
    assert result == BetaLimit(status="bracketed", beta_N=2.5, bracket=(2.0, 3.0), points=(0, 1))


def test_bracket_in_a_longer_scan():
    result = beta_limit([1.0, 2.0, 3.0, 4.0], [1.0, 0.3, -0.1, -0.5])
    assert result.points == (1, 2)
    assert result.beta_N == pytest.approx(2.75)


def test_exact_zero_at_the_upper_point():
    assert beta_limit([2.0, 3.0], [0.1, 0.0]).beta_N == 3.0


def test_later_points_do_not_change_the_first_bracket():
    result = beta_limit([2.0, 3.0, 4.0], [0.4, -0.4, 0.2], ["stable", "unstable", "inconclusive"])
    assert (result.status, result.beta_N) == ("bracketed", 2.5)


def test_inconclusive_point_before_the_bracket_blocks():
    result = beta_limit([2.0, 3.0, 4.0], [0.4, -0.4, 0.2], ["stable", "inconclusive", "stable"])
    assert result == BetaLimit(status="blocked_by_failed_screening", points=(1,))


@pytest.mark.parametrize("internal_crossings, point", [([0, 1, 0, 0], 1), ([0, 0, 2, 0], 2)])
def test_crossing_at_or_before_the_bracket_stops(internal_crossings, point):
    result = beta_limit([1.0, 2.0, 3.0, 4.0], [1.0, 0.3, -0.1, -0.5], internal_crossings=internal_crossings)
    assert result == BetaLimit(status="fixed_boundary_unstable", points=(point,))


def test_crossing_after_the_bracket_has_no_effect():
    result = beta_limit([1.0, 2.0, 3.0, 4.0], [1.0, 0.3, -0.1, 2.2], ["stable", "stable", "unstable", "unstable"],
                        [0, 0, 0, 1])
    assert (result.status, result.points) == ("bracketed", (1, 2))


def test_inconclusive_point_without_crossing_count_blocks():
    result = beta_limit([2.0, 3.0], [0.4, -0.4], ["inconclusive", "unstable"], [-1, 0])
    assert result == BetaLimit(status="blocked_by_failed_screening", points=(0,))


def test_lowest_point_already_unstable():
    assert beta_limit([2.0, 3.0], [-0.1, -0.2]) == BetaLimit(status="lowest_point_already_unstable", points=(0,))


@pytest.mark.parametrize("beta_N, delta_W, point", [
    ([3.0, 2.0], [0.1, -0.1], 1),
    ([2.0, 2.0], [0.1, -0.1], 1),
    ([2.0, math.nan], [0.1, -0.1], 1),
    ([2.0, 3.0], [math.inf, -0.1], 0),
])
def test_invalid_beta_order(beta_N, delta_W, point):
    assert beta_limit(beta_N, delta_W) == BetaLimit(status="invalid_beta_order", points=(point,))


def test_no_unstable_point():
    assert beta_limit([1.0, 2.0, 3.0], [0.3, 0.2, 0.1]) == BetaLimit(status="no_unstable_point_in_scan")


@pytest.mark.parametrize("beta_N, delta_W", [([], []), ([2.0], [-0.1])])
def test_insufficient_points(beta_N, delta_W):
    assert beta_limit(beta_N, delta_W) == BetaLimit(status="insufficient_points")


@pytest.mark.parametrize("args, match", [
    (([1.0, 2.0], [0.1]), "one length"),
    (([[1.0, 2.0]], [[0.1, -0.1]]), "1D arrays"),
    (([1.0, 2.0], [0.1, -0.1], ["stable"]), "one value per point"),
    (([1.0, 2.0], [0.1, -0.1], ["stable", "marginal"]), "stability values must be in"),
    (([1.0, 2.0], [0.1, -0.1], None, [0]), "internal_crossings must have one value per point"),
])
def test_wrong_arguments_raise(args, match):
    with pytest.raises(ValueError, match=match):
        beta_limit(*args)
