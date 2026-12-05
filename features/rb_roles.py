"""RB1 / RB2 role diagnostics: situational carry and target splits, screens, drive rotation.

Game-state (lead / close / trail) shares are modelled directly in the simulator via
player_shares; the down/field splits and rotation here are reported as drivers and feed
carry-share dispersion (series-rotation backfields are more volatile).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.situational import situation_bucket


def rb_roles(p: pd.DataFrame, team: str, rb_ids: list[str], n_games: int = 6) -> pd.DataFrame:
    t = p[p["posteam"] == team]
    games = sorted(t["game_id"].unique())[-n_games:]
    t = t[t["game_id"].isin(games)].copy()
    t["sit"] = situation_bucket(t)
    dr = t[t["is_designed_run"]]
    tg = t[t["is_target"]]
    rows = []
    # drive rotation: for drives with >= 3 designed runs, share of drives led by each back
    drv = dr[dr["rusher_player_id"].isin(rb_ids)].groupby(["game_id", "drive"])
    lead_back = drv["rusher_player_id"].agg(lambda s: s.value_counts().index[0])
    n_runs = drv.size()
    lead_back = lead_back[n_runs >= 3]
    for pid in rb_ids:
        row = {"player_id": pid}
        for sit in ("early_down", "third_or_2min", "inside10"):
            d = dr[dr["sit"] == sit]
            row[f"carry_share_{sit}"] = float((d["rusher_player_id"] == pid).mean()) if len(d) else np.nan
        d3 = tg[tg["sit"] == "third_or_2min"]
        row["target_share_third_2min"] = float((d3["receiver_player_id"] == pid).mean()) if len(d3) else np.nan
        if "is_screen_pass" in tg.columns:
            scr = tg[tg["is_screen_pass"].fillna(False).astype(bool)]
            row["screen_share"] = float((scr["receiver_player_id"] == pid).mean()) if len(scr) else np.nan
        row["drive_lead_share"] = float((lead_back == pid).mean()) if len(lead_back) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def rotation_index(roles: pd.DataFrame) -> float:
    """0 = one back leads every drive, -> 1 = even series rotation."""
    s = roles["drive_lead_share"].dropna()
    if s.empty:
        return 0.0
    return float(1 - s.max()) if s.max() > 0 else 0.0
