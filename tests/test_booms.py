import numpy as np

from model.booms import alt_ladder, alt_line, p_over_cal


def test_alt_line_steps_above_main():
    assert alt_line(20.5, 1.5) == 30.5
    assert alt_line(4.5, 1.5) == 6.5
    assert alt_line(0.5, 1.5) == 1.5
    assert alt_line(1.5, 1.25) == 2.5


def test_ladder_sorted_unique():
    lad = alt_ladder(0.5)
    assert lad == sorted(set(lad)) and lad[0] > 0.5


def test_p_over_cal_raw_without_params():
    x = np.arange(10)
    assert p_over_cal(x, 4.5, None) == 0.5


def test_boom_line_min_step():
    from model.booms import boom_line
    assert boom_line(0.5, "receptions") == 2.5
    assert boom_line(20.5, "rush_att") == 30.5
    assert boom_line(3.5, "rush_att") == 7.5


def test_market_implied_matches_book_at_main():
    from model.booms import market_implied_p
    x = np.random.default_rng(1).poisson(6, 50000).astype(float)
    assert abs(market_implied_p(x, 5.5, 0.4, 5.5) - 0.4) < 0.01
