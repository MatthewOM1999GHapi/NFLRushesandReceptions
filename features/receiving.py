"""Catch rate: league curve by air yards, player residual (shrunk), QB adjustment.

Routes / TPRR are not in free data. ``ShareProvider`` is the slot to swap target-share based
volume for routes-run x TPRR once a paid feed is available.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from config import Config

AY_EDGES = np.array([-15, -5, 0, 5, 10, 15, 20, 30, 70])


class ShareProvider(Protocol):
    """Anything that yields per-player target shares for a team-game."""

    def target_shares(self, team: str) -> pd.DataFrame: ...


def catch_curve(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    t = p[p["is_target"]]
    t = t[t["air_yards"].notna()]
    bins = pd.cut(t["air_yards"].clip(-14, 69), AY_EDGES)
    g = t.groupby(bins, observed=True)
    x = g["air_yards"].mean().to_numpy()
    y = g["complete_pass"].mean().to_numpy()
    return x, y, float(p.loc[p["is_target"], "complete_pass"].mean())


def player_catch_rates(p: pd.DataFrame, curve, cfg: Config) -> pd.DataFrame:
    """Shrunk catch rate per receiver from current + prior season targets."""
    x, y, lg = curve
    t = p[p["is_target"]].copy()
    t["exp"] = np.where(t["air_yards"].notna(), np.interp(t["air_yards"].fillna(0), x, y), lg)
    t["w"] = np.where(t["season"] < cfg.season, cfg.prior_season_weight, 1.0)
    t["wc"] = t["w"] * t["complete_pass"]
    t["we"] = t["w"] * t["exp"]
    t["way"] = t["w"] * t["air_yards"].fillna(t["air_yards"].mean())
    g = t.groupby("receiver_player_id")
    agg = g[["w", "wc", "we", "way"]].sum()
    k = cfg.shrink_catch_rate
    exp_cr = agg["we"] / agg["w"]
    agg["exp_catch_rate"] = exp_cr
    agg["catch_rate"] = exp_cr + (agg["wc"] - agg["we"]) / (agg["w"] + k)
    agg["adot"] = agg["way"] / agg["w"]
    agg["targets_w"] = agg["w"]
    return agg[["catch_rate", "exp_catch_rate", "adot", "targets_w"]].rename_axis("player_id")


def qb_cpoe(p: pd.DataFrame, cfg: Config, k: float = 200.0) -> pd.Series:
    """Shrunk completion % over expected per passer (fraction, not percentage points)."""
    t = p[p["is_throw"] & p["cpoe"].notna()].copy()
    t["w"] = np.where(t["season"] < cfg.season, cfg.prior_season_weight, 1.0)
    g = t.groupby("passer_player_id")
    return (g.apply(lambda d: np.sum(d["w"] * d["cpoe"]) / 100.0, include_groups=False)
            / (g["w"].sum() + k))


def team_recent_cpoe(p: pd.DataFrame, team: str, n_games: int = 8) -> float:
    t = p[(p["posteam"] == team) & p["is_throw"] & p["cpoe"].notna()]
    games = sorted(t["game_id"].unique())[-n_games:]
    t = t[t["game_id"].isin(games)]
    return float(t["cpoe"].mean() / 100.0) if len(t) else 0.0
