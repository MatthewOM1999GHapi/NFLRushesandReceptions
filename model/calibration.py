"""Probability calibration (Platt scaling) per market.

The raw simulation is overconfident in the tails (backtest: a projected 85% over hit ~73%).
We fit  logit(p_cal) = a * logit(p_raw) + b  on walk-forward backtest predictions, which
are out of sample, and apply it to the push-free probability before pricing.
backtest.py writes cache/calibration.json; run_week.py applies it when present.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_platt(p: np.ndarray, y: np.ndarray) -> dict:
    x, y = _logit(p), np.asarray(y, dtype=float)

    def nll(theta):
        q = np.clip(_sigmoid(theta[0] * x + theta[1]), EPS, 1 - EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead")
    return {"a": float(res.x[0]), "b": float(res.x[1]), "n": int(len(y))}


def apply_platt(p, params: dict | None):
    if not params:
        return np.asarray(p, dtype=float)
    return _sigmoid(params["a"] * _logit(p) + params["b"])


def calibrate_line(p_over: float, p_under: float, p_push: float, params: dict | None
                   ) -> tuple[float, float, float]:
    """Calibrate the over/under split given no push; the push probability is unchanged."""
    dec = p_over + p_under
    if not params or dec <= 0:
        return p_over, p_under, p_push
    q = float(apply_platt(p_over / dec, params))
    return q * dec, (1 - q) * dec, p_push


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=2))
