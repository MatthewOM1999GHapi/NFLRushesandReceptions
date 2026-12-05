"""Pluggable odds sources.

Every source returns a DataFrame with columns:
    player, team, market (rush_att | receptions), line, over_odds, under_odds (decimal), book
Add a paid feed (odds-api.io, SportsGameOdds, ...) by implementing ``OddsSource`` and
registering it in ``SOURCES``.
"""
from __future__ import annotations

from typing import Protocol

import pandas as pd

COLUMNS = ["player", "team", "market", "line", "over_odds", "under_odds", "book"]
MARKETS = {"rush_att", "receptions"}


class OddsSource(Protocol):
    name: str

    def get_lines(self, season: int, week: int) -> pd.DataFrame: ...


def validate(df: pd.DataFrame, source: str) -> pd.DataFrame:
    missing = set(COLUMNS) - {"book"} - set(df.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    df = df.copy()
    df["market"] = df["market"].str.strip().str.lower()
    bad = ~df["market"].isin(MARKETS)
    if bad.any():
        raise ValueError(f"{source}: unknown markets {sorted(df.loc[bad, 'market'].unique())}")
    for c in ("line", "over_odds", "under_odds"):
        df[c] = pd.to_numeric(df[c], errors="raise")
    if ((df["over_odds"] <= 1) | (df["under_odds"] <= 1)).any():
        raise ValueError(f"{source}: odds must be decimal (> 1.0)")
    if "book" not in df.columns:
        df["book"] = source
    return df[COLUMNS]


SOURCES: dict[str, type] = {}


def register(cls):
    SOURCES[cls.name] = cls
    return cls


def get_source(name: str, **kwargs) -> OddsSource:
    from odds import bet365_csv  # noqa: F401  (registers itself)

    if name not in SOURCES:
        raise KeyError(f"unknown odds source {name!r}; available: {sorted(SOURCES)}")
    return SOURCES[name](**kwargs)
