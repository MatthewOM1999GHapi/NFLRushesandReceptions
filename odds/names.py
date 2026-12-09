"""Player-name normalisation and matching (odds feed name -> nflverse gsis_id)."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
TEAM_ALIASES = {"JAC": "JAX", "LAR": "LA", "STL": "LA", "SD": "LAC", "OAK": "LV", "WSH": "WAS",
                "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}


def normalize_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[.'`’]", "", s.lower())
    s = re.sub(r"[^a-z ]", " ", s)
    parts = [p for p in s.split() if p not in SUFFIXES]
    return " ".join(parts)


def normalize_team(team: str) -> str:
    t = str(team).strip().upper()
    return TEAM_ALIASES.get(t, t)


def match_players(lines: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Attach ``player_id`` to odds rows.

    players: candidate projections with columns player_id, name, team.
    Exact normalised name + team first; then last name + first initial + team.
    """
    # a player can be in several teams' pools (traded / re-signed): keep one row per team
    cand = players[["player_id", "name", "team"]].drop_duplicates(["player_id", "team"]).copy()
    cand["key"] = cand["name"].map(normalize_name)
    cand["short"] = cand["key"].map(_short)
    out = lines.copy()
    out["team"] = out["team"].map(normalize_team)
    out["key"] = out["player"].map(normalize_name)
    out["short"] = out["key"].map(_short)

    exact = cand.drop_duplicates(["key", "team"]).set_index(["key", "team"])["player_id"]
    shortm = cand.drop_duplicates(["short", "team"], keep=False).set_index(["short", "team"])["player_id"]
    ids = []
    for _, r in out.iterrows():
        pid = exact.get((r["key"], r["team"]))
        if pid is None:
            pid = shortm.get((r["short"], r["team"]))
        ids.append(pid)
    out["player_id"] = ids
    return out.drop(columns=["key", "short"])


def _short(key: str) -> str:
    parts = key.split()
    if len(parts) < 2:
        return key
    return f"{parts[0][0]} {parts[-1]}"
