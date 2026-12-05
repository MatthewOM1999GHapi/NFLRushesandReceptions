"""nflreadpy loaders with a local parquet cache.

Every loader returns a pandas DataFrame. Completed seasons are cached permanently; the
current season is refreshed when the cache file is older than ``max_age_hours``.

FTN charting data: FTN Data via nflverse, licensed CC-BY-SA 4.0.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from config import DEFAULT, Config

_cfg: Config = DEFAULT
_refresh: bool = False


def configure(cfg: Config, refresh: bool = False) -> None:
    global _cfg, _refresh
    _cfg, _refresh = cfg, refresh
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)


def _nfl():
    import nflreadpy  # imported lazily so unit tests do not need network access

    return nflreadpy


def _fresh(path: Path, season: int | None) -> bool:
    if not path.exists():
        return False
    if season is not None and season < _cfg.season:
        return True  # completed season: permanent
    if _refresh:
        return False
    return (time.time() - path.stat().st_mtime) / 3600 < _cfg.max_cache_age_hours


def _cached(name: str, season: int | None, fetch: Callable[[], object]) -> pd.DataFrame:
    path = _cfg.cache_dir / (f"{name}_{season}.parquet" if season is not None else f"{name}.parquet")
    if _fresh(path, season):
        return pd.read_parquet(path)
    obj = fetch()
    df = obj.to_pandas() if hasattr(obj, "to_pandas") else pd.DataFrame(obj)
    df.to_parquet(path, index=False)
    return df


def _per_season(name: str, seasons: Iterable[int], fetch: Callable[[int], object]) -> pd.DataFrame:
    frames = [_cached(name, s, lambda s=s: fetch(s)) for s in seasons]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- raw loaders ---------------------------------------------------------------------------

PBP_COLS = [
    "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team",
    "posteam", "defteam", "play_type", "pass", "rush", "sack", "qb_scramble", "qb_kneel",
    "qb_spike", "two_point_attempt", "down", "ydstogo", "yardline_100", "drive",
    "game_seconds_remaining", "half_seconds_remaining", "qtr", "score_differential",
    "wp", "xpass", "pass_oe", "epa", "success", "first_down", "air_yards", "complete_pass",
    "cpoe", "rusher_player_id", "rusher_player_name", "receiver_player_id",
    "receiver_player_name", "passer_player_id", "passer_player_name", "run_location",
    "run_gap", "shotgun", "no_huddle", "qb_dropback", "result", "spread_line", "total_line",
    "roof", "wind",
]


def pbp(seasons: Iterable[int]) -> pd.DataFrame:
    def fetch(s):
        df = _nfl().load_pbp([s])
        cols = [c for c in PBP_COLS if c in df.columns]
        return df.select(cols)

    df = _per_season("pbp", seasons, fetch)
    df["play_id"] = df["play_id"].astype("int64")
    return df


def schedules(seasons: Iterable[int]) -> pd.DataFrame:
    seasons = list(seasons)
    df = _cached("schedules", None, lambda: _nfl().load_schedules(True))
    return df[df["season"].isin(seasons)].reset_index(drop=True)


def snaps(seasons: Iterable[int]) -> pd.DataFrame:
    return _per_season("snaps", seasons, lambda s: _nfl().load_snap_counts([s]))


def ftn(seasons: Iterable[int]) -> pd.DataFrame:
    seasons = [s for s in seasons if s >= 2022]
    cols = ["nflverse_game_id", "nflverse_play_id", "qb_location", "n_offense_backfield",
            "n_defense_box", "is_play_action", "is_motion", "is_rpo", "is_screen_pass",
            "is_qb_sneak", "is_qb_out_of_pocket", "n_blitzers", "n_pass_rushers", "read_thrown"]
    df = _per_season("ftn", seasons, lambda s: _nfl().load_ftn_charting([s]))
    return df[[c for c in cols if c in df.columns]] if len(df) else df


def injuries(seasons: Iterable[int]) -> pd.DataFrame:
    return _per_season("injuries", seasons, lambda s: _nfl().load_injuries([s]))


def rosters_weekly(seasons: Iterable[int]) -> pd.DataFrame:
    return _per_season("rosters_weekly", seasons, lambda s: _nfl().load_rosters_weekly([s]))


def depth_charts_latest(season: int) -> pd.DataFrame:
    """Latest depth-chart snapshot per team (the raw file holds daily snapshots)."""

    def fetch():
        import polars as pl

        df = _nfl().load_depth_charts([season])
        if "dt" in df.columns:
            df = df.filter(pl.col("dt") == pl.col("dt").max().over("team"))
        return df

    return _cached("depth_latest", season, fetch)


def ngs(seasons: Iterable[int], stat_type: str = "passing") -> pd.DataFrame:
    df = _cached(f"ngs_{stat_type}", None,
                 lambda: _nfl().load_nextgen_stats(True, stat_type=stat_type))
    return df[df["season"].isin(list(seasons))]


def participation(seasons: Iterable[int]) -> pd.DataFrame:
    """Only for completed seasons (published after the season ends)."""
    seasons = [s for s in seasons if s < _cfg.season]
    return _per_season("participation", seasons, lambda s: _nfl().load_participation([s]))


# --- derived ------------------------------------------------------------------------------

def pbp_ftn(seasons: Iterable[int]) -> pd.DataFrame:
    """Play-by-play left-joined to FTN charting on game id + play id."""
    seasons = list(seasons)
    p = pbp(seasons)
    f = ftn(seasons)
    if len(f):
        f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        f["play_id"] = pd.to_numeric(f["play_id"], errors="coerce").astype("Int64").astype("int64")
        f = f.drop_duplicates(["game_id", "play_id"])
        p = p.merge(f, on=["game_id", "play_id"], how="left")
    return add_play_flags(p)


def add_play_flags(p: pd.DataFrame) -> pd.DataFrame:
    """Standard play classifications used everywhere downstream."""
    p = p.copy()
    two = p["two_point_attempt"].fillna(0).eq(1)
    pt = p["play_type"]
    p["is_kneel"] = pt.eq("qb_kneel") & ~two
    p["is_spike"] = pt.eq("qb_spike") & ~two
    p["is_dropback"] = pt.isin(["pass", "run"]) & p["pass"].fillna(0).eq(1) & ~two
    p["is_scramble"] = p["is_dropback"] & p["qb_scramble"].fillna(0).eq(1)
    p["is_designed_run"] = pt.eq("run") & p["pass"].fillna(0).eq(0) & ~two
    p["is_throw"] = pt.eq("pass") & p["sack"].fillna(0).eq(0) & ~two
    p["is_target"] = p["is_throw"] & p["receiver_player_id"].notna()
    p["is_sack"] = pt.eq("pass") & p["sack"].fillna(0).eq(1) & ~two
    # scrimmage play that counts toward team "plays" (kneels/spikes handled separately)
    p["is_play"] = p["is_dropback"] | p["is_designed_run"]
    # official carries: designed runs + scrambles + kneels (2-pt excluded)
    p["is_carry"] = p["is_designed_run"] | p["is_scramble"] | p["is_kneel"]
    return p


def completed_games(sched: pd.DataFrame) -> pd.DataFrame:
    return sched[sched["result"].notna()]
