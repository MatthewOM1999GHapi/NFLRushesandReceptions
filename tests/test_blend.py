import numpy as np

from model.blend import blend, fit_weight, shrink_weight


def test_blend_endpoints():
    assert np.isclose(blend(0.7, 0.5, 1.0), 0.7)
    assert np.isclose(blend(0.7, 0.5, 0.0), 0.5)
    assert 0.5 < blend(0.7, 0.5, 0.5) < 0.7


def test_fit_weight_recovers_book_when_model_is_noise():
    rng = np.random.default_rng(0)
    n = 4000
    p_true = rng.uniform(0.3, 0.7, n)
    y = rng.uniform(size=n) < p_true
    p_book = p_true
    p_model = np.clip(p_true + rng.normal(0, 0.2, n), 0.02, 0.98)   # overconfident noise
    w = fit_weight(p_model, p_book, y)
    assert w < 0.25


def test_fit_weight_high_when_model_is_better():
    rng = np.random.default_rng(1)
    n = 4000
    p_true = rng.uniform(0.2, 0.8, n)
    y = rng.uniform(size=n) < p_true
    w = fit_weight(p_true, np.full(n, 0.5), y)
    assert w > 0.8


def test_shrink_weight():
    assert shrink_weight(0.2, 300, 0.6, 300) == 0.4
