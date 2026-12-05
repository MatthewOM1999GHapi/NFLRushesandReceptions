import numpy as np
import pytest

from model.calibration import apply_platt, calibrate_line, fit_platt


def test_platt_recovers_overconfidence():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.2, 0.8, 20000)
    y = rng.random(20000) < true_p
    # an overconfident model: logit stretched by 1.6
    logit = np.log(true_p / (1 - true_p))
    raw = 1 / (1 + np.exp(-1.6 * logit))
    params = fit_platt(raw, y)
    assert params["a"] == pytest.approx(1 / 1.6, abs=0.05)
    assert abs(params["b"]) < 0.05
    cal = apply_platt(raw, params)
    assert np.mean(np.abs(cal - true_p)) < np.mean(np.abs(raw - true_p))


def test_identity_without_params():
    assert apply_platt([0.3, 0.7], None) == pytest.approx([0.3, 0.7])
    assert calibrate_line(0.5, 0.3, 0.2, None) == (0.5, 0.3, 0.2)


def test_calibrate_line_keeps_push_and_sums_to_one():
    o, u, p = calibrate_line(0.6, 0.3, 0.1, {"a": 0.6, "b": 0.0})
    assert p == 0.1
    assert o + u + p == pytest.approx(1.0)
    # shrinks the no-push over probability (0.667) toward 0.5
    assert 0.5 < o / (o + u) < 0.6 / 0.9
