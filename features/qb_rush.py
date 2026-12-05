"""QB rushing: designed runs (incl. sneaks / RPO keeps), scrambles, kneel-downs.

Designed QB runs share the team designed-run pool with the RBs (see player_shares), so they
reduce RB carries. Scrambles are drawn per dropback. Kneels come from the script model.
Phase 2: scramble rate scaled by the opponent's pressure / blitz rate (FTN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from features.situational import recency_weights, team_game_order


def starting_qb(team: str, shares: pd.DataFrame, avail: pd.Series, depth: pd.DataFrame) -> str | None:
    d = depth[(depth["team"] == team) & (depth["pos_abb"] == "QB")].sort_values("pos_rank")
    for pid in d["gsis_id"].dropna():
        if avail.get(pid, 1.0 if pid not in shares["player_id"].values else 0.0) >= 0.5:
            return pid
    qbs = shares[(shares["position"] == "QB")].copy()
    qbs["avail"] = qbs["player_id"].map(avail).fillna(0)
    qbs = qbs[qbs["avail"] >= 0.5].sort_values("dropbacks_pg", ascending=False)
    return qbs["player_id"].iloc[0] if len(qbs) else None


def scramble_rate(qb_row: pd.Series | None, lg_rate: float, cfg: Config) -> float:
    k = cfg.shrink_scramble
    if qb_row is None:
        return lg_rate
    return float((qb_row["scrambles_w"] + k * lg_rate) / (qb_row["dropbacks_w"] + k))


def defense_pressure(p: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Opponent pass-rush profile from FTN: blitz rate and pressure-related scramble rate.

    Returns per defense team: blitz_rate, rushers, scramble_rate_allowed, and a shrunk
    scramble multiplier relative to league (capped by cfg.pressure_scramble_cap).
    """
    db = p[p["is_dropback"] & p["defteam"].notna()].copy()
    if "n_blitzers" not in db.columns:
        return pd.DataFrame()
    db["blitz"] = (db["n_blitzers"].fillna(0) > 0).astype(float)
    db["ord"] = team_game_order(db.rename(columns={"defteam": "team"})[["season", "week", "team"]])
    db["w"] = recency_weights(db["ord"], 6.0, db["season"], cfg.season, cfg.prior_season_weight)
    lg_scr = db["is_scramble"].mean()
    lg_blitz = db["blitz"].mean()
    lg_rush = db["n_pass_rushers"].mean()
    rows = []
    k = 400.0
    for team, g in db.groupby("defteam"):
        w = g["w"].to_numpy()
        n = w.sum()
        scr = (np.sum(w * g["is_scramble"]) + k * lg_scr) / (n + k)
        blitz = (np.sum(w * g["blitz"]) + k * lg_blitz) / (n + k)
        rushers = (np.nansum(w * g["n_pass_rushers"]) + k * lg_rush) / (n + k)
        mult = float(np.clip(scr / lg_scr, 1 - cfg.pressure_scramble_cap, 1 + cfg.pressure_scramble_cap))
        rows.append({"team": team, "scramble_rate_allowed": scr, "blitz_rate": blitz,
                     "pass_rushers": rushers, "scramble_mult": mult})
    return pd.DataFrame(rows).set_index("team")


def designed_run_profile(p: pd.DataFrame, qb_id: str, n_games: int = 8) -> dict:
    """Diagnostics for a QB's designed runs per game: sneaks, RPO keeps, other."""
    d = p[(p["rusher_player_id"] == qb_id) & p["is_designed_run"]]
    games = p[(p["passer_player_id"] == qb_id)]["game_id"].unique()
    games = sorted(games)[-n_games:]
    d = d[d["game_id"].isin(games)]
    ng = max(len(games), 1)
    sneak = d.get("is_qb_sneak", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    rpo = d.get("is_rpo", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    return {"designed_pg": len(d) / ng, "sneaks_pg": sneak.sum() / ng,
            "rpo_keeps_pg": (rpo & ~sneak).sum() / ng}
