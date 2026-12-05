"""Distribution helpers: Dirichlet share noise, sample summaries, line probabilities,
negative-binomial utilities and dispersion persistence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats


def dirichlet_rows(rng: np.random.Generator, p: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Row-wise Dirichlet(alpha * p). p: (N, K) rows summing to 1."""
    a = np.asarray(alpha)
    if a.ndim == 1:
        a = a[:, None]
    shape = np.maximum(p * a, 1e-9)
    g = rng.gamma(shape)
    g = np.where(p > 0, g, 0.0)
    s = g.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return g / s


def safe_multinomial(rng: np.random.Generator, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0, None)
    s = p.sum(axis=1, keepdims=True)
    p = np.where(s > 1, p / (s * (1 + 1e-12)), p)
    rest = np.clip(1 - p.sum(axis=1, keepdims=True), 0, 1)
    full = np.hstack([p, rest])
    full = full / full.sum(axis=1, keepdims=True)
    return rng.multinomial(n.astype(np.int64), full)[:, :-1]


def summarize(x: np.ndarray) -> dict:
    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
        "sd": float(x.std()),
    }


def line_probs(x: np.ndarray, line: float) -> tuple[float, float, float]:
    """(P(over), P(under), P(push)) from samples."""
    over = float((x > line).mean())
    under = float((x < line).mean())
    return over, under, 1.0 - over - under


def nb_from_mean_var(mean: float, var: float):
    """scipy nbinom with given mean / variance (falls back to Poisson when var <= mean)."""
    if var <= mean or mean <= 0:
        return stats.poisson(max(mean, 1e-9))
    r = mean ** 2 / (var - mean)
    return stats.nbinom(r, r / (r + mean))


def fit_nb_r(y: np.ndarray, mu: np.ndarray) -> float:
    """Method-of-moments NB size r from residuals: Var = mu + mu^2 / r."""
    excess = np.mean((y - mu) ** 2 - mu)
    if excess <= 0:
        return 1e6
    return float(np.mean(mu ** 2) / excess)


def load_dispersion(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_dispersion(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=2))
