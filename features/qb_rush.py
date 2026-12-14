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


def scramble_rate(qb_row: pd.Series | None, lg_rate: float, cfg: Config,
                  prior_rate: float | None = None) -> float:
    """Team-window scramble rate shrunk toward ``prior_rate`` (the QB's own other starts, see
    qb_career_prior) or, without one, the league rate."""
    k = cfg.shrink_scramble
    target = lg_rate if prior_rate is None else prior_rate
    if qb_row is None:
        return target
    return float((qb_row["scrambles_w"] + k * target) / (qb_row["dropbacks_w"] + k))


def qb_starts(pg: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Every QB start (>= qb_start_snap_pct of snaps or >= qb_start_dropbacks), any team."""
    q = pg[pg["position"].eq("QB")]
    start = (q["offense_pct"].fillna(0) >= cfg.qb_start_snap_pct) | (q["dropbacks"] >= cfg.qb_start_dropbacks)
    cols = ["player_id", "game_id", "team", "season", "week", "dropbacks", "scrambles", "carries_d", "team_dr"]
    return q.loc[start, cols]


def qb_career_prior(starts: pd.DataFrame, qb_id: str, team: str, recent_seasons, lg_scramble: float,
                    lg_designed_share: float, cfg: Config) -> dict | None:
    """The QB's own rushing profile from starts the team window does not already count (other
    teams, or seasons before the recent window), recency-weighted by his own start order and
    shrunk to league with the usual pseudo-counts. None when he has no such starts."""
    g = starts[starts["player_id"].eq(qb_id)]
    g = g[~(g["team"].eq(team) & g["season"].isin(list(recent_seasons)))]
    if g.empty:
        return None
    g = g.sort_values(["season", "week"], ascending=False).head(cfg.qb_career_max_starts)
    w = np.power(0.5, np.arange(len(g)) / cfg.qb_career_half_life)
    db, scr = float(np.sum(w * g["dropbacks"])), float(np.sum(w * g["scrambles"]))
    cd, dr = float(np.sum(w * g["carries_d"])), float(np.sum(w * g["team_dr"]))
    k_s, k_d = cfg.shrink_scramble, 60.0
    return {"starts": int(len(g)),
            "scramble_rate": (scr + k_s * lg_scramble) / (db + k_s),
            "designed_share": (cd + k_d * lg_designed_share) / (dr + k_d)}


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
