"""Shared helpers: neutral-situation filter, recency weights, game-state buckets."""
from __future__ import annotations

import numpy as np
import pandas as pd


def neutral_mask(p: pd.DataFrame) -> pd.Series:
    """Score within 7, win prob 20-80%, outside the last 2 minutes of each half, real plays."""
    return (
        p["is_play"]
        & p["score_differential"].abs().le(7)
        & p["wp"].between(0.2, 0.8)
        & p["half_seconds_remaining"].gt(120)
    )


def recency_weights(order: pd.Series, half_life: float, season: pd.Series | None = None,
                    current_season: int | None = None, prior_weight: float = 1.0) -> np.ndarray:
    """Exponential weights from a recency index (0 = most recent game).

    Games from earlier seasons are additionally multiplied by ``prior_weight``.
    """
    w = np.power(0.5, order.to_numpy(dtype=float) / half_life)
    if season is not None and current_season is not None:
        w = np.where(season.to_numpy() < current_season, w * prior_weight, w)
    return w


def team_game_order(games: pd.DataFrame, team_col: str = "team") -> pd.Series:
    """Recency index per team (0 = most recent) for a frame with season/week/team rows."""
    key = games["season"] * 100 + games["week"]
    return key.groupby(games[team_col]).rank(ascending=False, method="dense") - 1


STATES = ("lead", "close", "trail")


def game_state(score_diff: pd.Series) -> pd.Series:
    """Possession-team score state: leading by >7, within 7, trailing by >7."""
    return pd.Series(
        np.select([score_diff > 7, score_diff < -7], ["lead", "trail"], "close"),
        index=score_diff.index,
    )


def situation_bucket(p: pd.DataFrame) -> pd.Series:
    """Down/field situational split used for RB role diagnostics."""
    two_min = p["half_seconds_remaining"].le(120)
    return pd.Series(
        np.select(
            [p["yardline_100"].le(10), p["down"].ge(3) | two_min, p["down"].le(2)],
            ["inside10", "third_or_2min", "early_down"],
            "other",
        ),
        index=p.index,
    )


def ewm_mean(values: pd.Series, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    v = values.to_numpy(dtype=float)
    ok = ~np.isnan(v)
    if w[ok].sum() == 0:
        return float("nan")
    return float(np.sum(v[ok] * w[ok]) / w[ok].sum())


def shrink(obs_sum: float, n: float, prior_mean: float, k: float) -> float:
    """Empirical-Bayes / beta-binomial style shrinkage: (sum + k*prior) / (n + k)."""
    return (obs_sum + k * prior_mean) / (n + k)
