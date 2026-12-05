"""Run scheme vs. defense matchup from free proxies.

Offense run buckets: direction/gap (end = outside/stretch proxy; guard, tackle, middle =
inside) x formation (under center vs shotgun/pistol from FTN ``qb_location``).
Box: light (<= 6), normal (7), heavy (>= 8) from FTN ``n_defense_box``.

Matchup score (in rush success-rate points) =
    sum_b usage_off(b) * [(off_sr(b) - lg(b)) + (def_sr_allowed(b) - lg(b))]
  + box term: offense success by box type x how the defense's box mix differs from league.
Every rate is empirical-Bayes shrunk toward the league bucket rate (k = cfg.shrink_matchup_plays),
because buckets often hold only 30-40 plays.

The score feeds the projection mostly through efficiency -> first downs -> more plays (capped
at +/- cfg.matchup_plays_cap), with a small run/pass-rate nudge (capped at +/-
cfg.matchup_pass_rate_cap). Paid-data hooks: RunConceptProvider and CoverageProvider.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from features.situational import recency_weights, team_game_order

# efficiency -> volume mapping (per 1.0 of success-rate delta on runs)
PLAYS_PER_SR = 0.5        # +10 pts rush success on ~45% of plays -> ~ +2.2% plays (before cap)
DB_SHIFT_PER_SR = -0.08   # better run matchup -> slightly fewer dropbacks


class RunConceptProvider(Protocol):
    """Paid data (outside zone / inside zone / power / counter / duo). Return a bucket label
    per play (index aligned with pbp) to replace the free direction x formation proxy."""

    def run_concept(self, plays: pd.DataFrame) -> pd.Series: ...


class CoverageProvider(Protocol):
    """Paid data: two-high safety rate, man vs zone. Used for scrambles and catch rate."""

    def coverage(self, plays: pd.DataFrame) -> pd.DataFrame: ...


def run_bucket(r: pd.DataFrame, concept: RunConceptProvider | None = None) -> pd.Series:
    if concept is not None:
        return concept.run_concept(r)
    outside = r["run_gap"].eq("end")
    uc = r["qb_location"].eq("U") if "qb_location" in r.columns else r["shotgun"].fillna(0).eq(0)
    return (np.where(outside, "outside", "inside") + pd.Series(np.where(uc, "_uc", "_gun"), index=r.index))


def box_type(r: pd.DataFrame) -> pd.Series:
    b = r.get("n_defense_box")
    if b is None:
        return pd.Series("unk", index=r.index)
    return pd.Series(np.select([b <= 6, b >= 8], ["light", "heavy"], "normal"), index=r.index).where(
        b.notna(), "unk")


def build_matchup_tables(p: pd.DataFrame, cfg, concept: RunConceptProvider | None = None) -> dict:
    r = p[p["is_designed_run"] & p["success"].notna() & p["run_location"].notna()].copy()
    if r.empty:
        return {}
    r["bucket"] = run_bucket(r, concept)
    r["box"] = box_type(r)
    for side, col in (("off", "posteam"), ("def", "defteam")):
        r[f"ord_{side}"] = team_game_order(r[["season", "week", col]].rename(columns={col: "team"}))
        r[f"w_{side}"] = recency_weights(r[f"ord_{side}"], 6.0, r["season"], cfg.season,
                                         cfg.prior_season_weight)
    k = cfg.shrink_matchup_plays
    lg_b = r.groupby("bucket")["success"].mean()
    lg_box_sr = r.groupby("box")["success"].mean()
    lg_box_mix = r["box"].value_counts(normalize=True)

    def shrunk(side: str, key: str, lg: pd.Series) -> pd.DataFrame:
        col = "posteam" if side == "off" else "defteam"
        w = r[f"w_{side}"]
        g = r.assign(ws=w * r["success"], w=w).groupby([col, key])[["ws", "w"]].sum()
        prior = g.index.get_level_values(key).map(lg).to_numpy()
        g["sr"] = (g["ws"] + k / 4 * prior) / (g["w"] + k / 4)  # bucket-level k split across 4
        g["lg"] = prior
        return g

    off_b = shrunk("off", "bucket", lg_b)
    def_b = shrunk("def", "bucket", lg_b)
    off_box = shrunk("off", "box", lg_box_sr)
    usage = off_b["w"] / off_b.groupby(level=0)["w"].transform("sum")
    def_box_mix = r.assign(w=r["w_def"]).groupby(["defteam", "box"])["w"].sum()
    def_box_mix = def_box_mix / def_box_mix.groupby(level=0).transform("sum")
    off_box_drawn = r.assign(w=r["w_off"]).groupby(["posteam", "box"])["w"].sum()
    off_box_drawn = off_box_drawn / off_box_drawn.groupby(level=0).transform("sum")
    run_rate = p[p["is_play"]].groupby("posteam")["is_designed_run"].mean()
    return {"off_b": off_b, "def_b": def_b, "usage": usage, "off_box": off_box,
            "def_box_mix": def_box_mix, "lg_box_mix": lg_box_mix, "lg_b": lg_b,
            "off_box_drawn": off_box_drawn, "run_rate": run_rate}


def matchup_score(team: str, opp: str, t: dict) -> float:
    if not t or team not in t["usage"].index.get_level_values(0):
        return 0.0
    use = t["usage"].loc[team]
    score = 0.0
    for b, u in use.items():
        o = t["off_b"].loc[(team, b)] if (team, b) in t["off_b"].index else None
        d = t["def_b"].loc[(opp, b)] if (opp, b) in t["def_b"].index else None
        lg = t["lg_b"].get(b, np.nan)
        o_dev = (o["sr"] - lg) if o is not None else 0.0
        d_dev = (d["sr"] - lg) if d is not None else 0.0
        score += u * (o_dev + d_dev)
    # box term: how the opponent's box mix differs from league, valued by the offense's
    # (shrunk) success against each box type, relative to the offense's average
    if opp in t["def_box_mix"].index.get_level_values(0) and team in t["off_box"].index.get_level_values(0):
        ob = t["off_box"].loc[team]["sr"]
        dm = t["def_box_mix"].loc[opp]
        for box in ("light", "normal", "heavy"):
            if box in ob.index and box in dm.index:
                score += (dm[box] - t["lg_box_mix"].get(box, 0)) * (ob[box] - ob.mean())
    return float(score)


def matchup_adjustment(team: str, opp: str, tables: dict, cfg) -> dict:
    s = matchup_score(team, opp, tables)
    if not tables:
        return {"plays_mult": 1.0, "db_shift": 0.0, "score": 0.0}
    run_rate = float(tables["run_rate"].get(team, 0.42))
    plays_mult = 1.0 + float(np.clip(PLAYS_PER_SR * s * run_rate, -cfg.matchup_plays_cap,
                                     cfg.matchup_plays_cap))
    db_shift = float(np.clip(DB_SHIFT_PER_SR * s, -cfg.matchup_pass_rate_cap, cfg.matchup_pass_rate_cap))
    return {"plays_mult": plays_mult, "db_shift": db_shift, "score": s}


def matchup_report(teams: list[tuple[str, str]], tables: dict) -> pd.DataFrame:
    rows = []
    for team, opp in teams:
        row = {"team": team, "opp": opp, "score": matchup_score(team, opp, tables)}
        if tables and team in tables["usage"].index.get_level_values(0):
            for b, u in tables["usage"].loc[team].items():
                row[f"use_{b}"] = u
        if tables and team in tables["off_box_drawn"].index.get_level_values(0):
            for b, v in tables["off_box_drawn"].loc[team].items():
                row[f"box_drawn_{b}"] = v
        rows.append(row)
    return pd.DataFrame(rows)
