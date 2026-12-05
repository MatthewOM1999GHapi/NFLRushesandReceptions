import numpy as np
import pytest

from model.distributions import line_probs
from model.pricing import expected_value, kelly, no_vig, price_line


def test_no_vig_multiplicative_known_pair():
    o, u = no_vig(1.87, 1.95)
    io, iu = 1 / 1.87, 1 / 1.95
    assert o == pytest.approx(io / (io + iu))
    assert o + u == pytest.approx(1.0)
    assert o > u  # shorter price is more likely


def test_no_vig_even_market():
    assert no_vig(1.91, 1.91) == pytest.approx((0.5, 0.5))


def test_no_vig_power_sums_to_one():
    o, u = no_vig(1.50, 2.60, "power")
    assert o + u == pytest.approx(1.0)
    assert o > u


def test_edge_sign_and_side():
    # model says 60% over at a fair-ish market -> over, positive edge
    pr = price_line(0.60, 0.40, 0.0, 1.91, 1.91)
    assert pr["side"] == "over" and pr["edge"] == pytest.approx(0.10)
    pr = price_line(0.30, 0.70, 0.0, 1.91, 1.91)
    assert pr["side"] == "under" and pr["edge"] == pytest.approx(0.20)


def test_push_handling_integer_line():
    x = np.array([3, 4, 4, 5, 6])
    over, under, push = line_probs(x, 4.0)
    assert (over, under, push) == pytest.approx((0.4, 0.2, 0.4))
    over, under, push = line_probs(x, 4.5)
    assert push == pytest.approx(0.0)
    # EV with push refunds the stake
    assert expected_value(0.4, 0.4, 2.0) == pytest.approx(0.4 * 2 + 0.4 - 1)


def test_kelly_zero_without_edge():
    assert kelly(0.50, 0.0, 1.90) == 0.0
    assert kelly(0.45, 0.0, 2.00) == 0.0
    assert kelly(0.60, 0.0, 2.00, fraction=1.0, cap=1.0) == pytest.approx(0.2)
    assert kelly(0.60, 0.0, 2.00, fraction=0.25, cap=0.03) == pytest.approx(0.03)
