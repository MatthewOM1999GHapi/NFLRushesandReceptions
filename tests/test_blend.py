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


def test_weight_for_side():
    from model.blend import model_side, weight_for
    bl = {"receptions": {"w": 0.3, "w_under": 0.1}, "rush_att": {"w": 0.5}}
    assert weight_for(bl, "receptions", "under") == 0.1
    assert weight_for(bl, "receptions", "over") == 0.3      # no side weight: market w
    assert weight_for(bl, "rush_att", "under") == 0.5
    assert weight_for(bl, "receptions") == 0.3
    assert model_side(0.4, 0.5) == "under" and model_side(0.6, 0.5) == "over"


def test_refit_fits_side_weights(tmp_path):
    import pandas as pd
    from model.blend import refit_from_log
    rng = np.random.default_rng(2)
    n = 3000
    p_true = rng.uniform(0.3, 0.7, n)
    y = rng.uniform(size=n) < p_true
    # model is right when it leans over, noise when it leans under
    noise = np.clip(p_true + rng.normal(0, 0.2, n), 0.02, 0.98)
    p_model = np.where(noise > p_true, p_true + 0.0001, noise)
    log = pd.DataFrame({"market": "receptions", "p_over_model": p_model, "novig_over": p_true,
                        "outcome": np.where(y, "over", "under")})
    f = tmp_path / "log.csv"
    log.to_csv(f, index=False)
    out = refit_from_log(f, tmp_path / "blend.json", prior_n=10, prior_w=0.5, side_prior_n=10)
    assert out["receptions"]["w_under"] < 0.25
    assert "w_over" in out["receptions"]
