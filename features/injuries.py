"""Availability and injury redistribution.

Availability: injury report status for the target week -> play probability, overridden by
``lines/overrides_week{N}.csv`` (columns: player, team, play_prob).

Redistribution: when a player is out, his share goes to teammates in proportion to how the
team ACTUALLY used them in past games he missed (current + prior season, same team). If
there are fewer than two such games, fall back to same-position teammates pro rata.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from odds.names import normalize_name

POS_GROUP = {"RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "QB": "QB"}


def injury_status(inj: pd.DataFrame, season: int, week: int) -> tuple[pd.DataFrame, int | None]:
    cur = inj[(inj["season"] == season) & (inj["week"] == week)]
    used = week
    if cur.empty:
        prev = inj[(inj["season"] == season) & (inj["week"] < week)]
        if prev.empty:
            return cur, None
        used = int(prev["week"].max())
        warnings.warn(f"No injury report for week {week}; using week {used}. Check overrides.")
        cur = prev[prev["week"] == used]
    return cur[["gsis_id", "team", "report_status"]].drop_duplicates("gsis_id"), used


def availability(shares: pd.DataFrame, team: str, inj_week: pd.DataFrame, report_week: int | None,
                 target_week: int, roster_latest: pd.DataFrame, depth: pd.DataFrame,
                 overrides: pd.DataFrame | None, cfg: Config,
                 scratch_rate: dict | None = None) -> pd.Series:
    """Play probability for every player in ``shares`` (index = player_id).

    scratch_rate: recent healthy-scratch rate per player (inactive with no injury listed);
    applied to players without a designation this week.
    """
    scratch_rate = scratch_rate or {}
    status = inj_week.set_index("gsis_id")["report_status"].to_dict()
    ros = roster_latest.set_index("gsis_id")
    on_depth = set(depth.loc[depth["team"] == team, "gsis_id"].dropna())
    stale_report = report_week is not None and report_week < target_week
    out = {}
    for _, r in shares.iterrows():
        pid = r["player_id"]
        p = 1.0
        if pid in ros.index:
            rr = ros.loc[pid]
            if isinstance(rr, pd.DataFrame):
                rr = rr.iloc[-1]
            if rr["team"] != team or rr["status"] in ("RES", "CUT", "RET", "TRD", "EXE", "DEV"):
                p = 0.0
        else:
            p = 0.0
        st = status.get(pid)
        if p > 0 and st is not None:
            if st == "Out":
                # a stale (last week's) "Out" is less certain than this week's
                p = 0.3 if stale_report else 0.0
            elif st == "Doubtful":
                p = cfg.doubtful_play_prob
            elif st == "Questionable":
                p = cfg.questionable_play_prob
        # missed the team's last 2 games and not listed this week: only active if on the
        # depth chart (activated from IR / healthy scratch returning)
        if p > 0 and st is None and r["last_ord"] >= 2 and on_depth and pid not in on_depth:
            p = 0.0
        if p > 0 and st is None:
            p = min(p, 1.0 - scratch_rate.get(pid, 0.0))
        out[pid] = p
    s = pd.Series(out, dtype=float)
    if overrides is not None and len(overrides):
        names = shares.assign(key=shares["name"].map(normalize_name)).set_index("key")["player_id"]
        for _, o in overrides[overrides["team"] == team].iterrows():
            pid = names.get(normalize_name(o["player"]))
            if pid is not None and pid in s.index:
                s[pid] = float(o["play_prob"])
            elif pid is None and "player_name" in depth.columns:
                # not in the usage pool (e.g. a QB with no snaps for this team): match the depth
                # chart, so the starting-QB pick sees the override
                dd = depth[(depth["team"] == team) & depth["gsis_id"].notna()]
                hit = dd.loc[dd["player_name"].map(normalize_name) == normalize_name(o["player"]), "gsis_id"]
                if len(hit):
                    s[hit.iloc[0]] = float(o["play_prob"])
    return s


def healthy_scratch_rates(pg: pd.DataFrame, team_games: pd.DataFrame, inj: pd.DataFrame,
                          team: str, n_games: int = 4, rosters: pd.DataFrame | None = None) -> dict:
    """Share of the team's last ``n_games`` (since the player joined) in which the player was
    inactive without appearing on that week's injury report (healthy scratch / coach's decision).

    With ``rosters`` (weekly roster rows), weeks the player was on IR / reserve or the practice
    squad do not count: those are not healthy scratches, and IR players are not on injury reports.
    """
    tg = team_games[team_games["team"] == team].sort_values(["season", "week"]).tail(n_games)
    if tg.empty:
        return {}
    keys = list(zip(tg["season"], tg["week"]))
    d = pg[(pg["team"] == team) & pg["season"].isin(set(tg["season"]))]
    active = d[(d["offense_pct"] > 0) | (d["carries_d"] + d["targets"] > 0)]
    first = active.groupby("player_id").apply(
        lambda g: (g["season"] * 100 + g["week"]).min(), include_groups=False)
    act = set(zip(active["player_id"], active["season"], active["week"]))
    listed = set(zip(inj["gsis_id"], inj["season"], inj["week"])) if len(inj) else set()
    # nflverse lacks some teams' reports in some weeks: an absence that week is unexplained,
    # not a healthy scratch, so only weeks with a report for this team count
    reported = set(zip(inj.loc[inj["team"] == team, "season"], inj.loc[inj["team"] == team, "week"])) \
        if len(inj) else set()
    keys = [k for k in keys if k in reported]
    on_active = None
    if rosters is not None and len(rosters):
        r = rosters[(rosters["team"] == team) & rosters["status"].isin(["ACT", "INA"])]
        on_active = set(zip(r["gsis_id"], r["season"], r["week"]))
    out = {}
    for pid, f in first.items():
        games = [(s, w) for s, w in keys if s * 100 + w >= f]
        if on_active is not None:
            games = [(s, w) for s, w in games if (pid, s, w) in on_active or (pid, s, w) in act]
        if not games:
            continue
        scratched = sum((pid, s, w) not in act and (pid, s, w) not in listed for s, w in games)
        out[pid] = scratched / len(games)
    return out


def load_overrides(lines_dir: Path, week: int) -> pd.DataFrame | None:
    f = lines_dir / f"overrides_week{week}.csv"
    if not f.exists():
        return None
    return pd.read_csv(f)


def with_without_weights(pg: pd.DataFrame, team: str, absent_id: str, teammates: list[str],
                         kind_cols: tuple[str, str], positions: dict, season: int
                         ) -> tuple[dict, str]:
    """Weights (sum 1) for distributing ``absent_id``'s share among ``teammates``.

    Uses games for ``team`` in the current and prior season in which the absent player was on
    the team (season with >= 1 active game) but did not play.
    """
    num, den = kind_cols
    d = pg[(pg["team"] == team) & pg["season"].isin([season - 1, season])].copy()
    d["active"] = (d["offense_pct"] > 0) | (d["carries_d"] + d["targets"] > 0)
    d = d[d["active"]]
    x = d[d["player_id"] == absent_id]
    seasons = set(x["season"])
    d = d[d["season"].isin(seasons)]
    games = d[["game_id"]].drop_duplicates()
    with_ids = set(x["game_id"])
    without_ids = set(games["game_id"]) - with_ids
    if len(without_ids) >= 2 and len(with_ids) >= 2:
        d["share"] = d[num] / d[den].replace(0, np.nan)
        d = d[d["player_id"].isin(teammates)]
        m_with = d[d["game_id"].isin(with_ids)].groupby("player_id")["share"].mean()
        m_wo = d[d["game_id"].isin(without_ids)].groupby("player_id")["share"].mean()
        uplift = (m_wo.reindex(teammates).fillna(0) - m_with.reindex(teammates).fillna(0)).clip(lower=0)
        if uplift.sum() > 0.01:
            return (uplift / uplift.sum()).to_dict(), f"hist({len(without_ids)}g)"
    return {}, "fallback"


SAME_POSITION_MULT = 3.0


def fallback_weights(absent_pos: str, teammates: pd.DataFrame, share_col: str) -> dict:
    """Pro rata by current share, with same-position teammates weighted 3x."""
    grp = POS_GROUP.get(absent_pos, absent_pos)
    t = teammates[teammates[share_col] > 0]
    if t.empty:
        return {}
    same = t["position"].map(lambda p: POS_GROUP.get(p, p)).eq(grp).to_numpy()
    w = t[share_col].to_numpy(float) * np.where(same, SAME_POSITION_MULT, 1.0)
    return dict(zip(t["player_id"], w / w.sum()))
