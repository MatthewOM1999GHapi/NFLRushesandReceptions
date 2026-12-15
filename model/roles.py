"""Role tags for priced lines, so grading can show where the model is over- or under-confident.

  QB new starter   a QB with fewer than NEW_STARTER_STARTS starts for this team this season
  QB established   any other QB
  role moved       a non-QB whose share the model moved by >= ROLE_SWING because teammates are
                   out / back (from inj_note); the card's no-bet rule starts at 15%
  backup           a non-QB on under BACKUP_SNAPS of the offensive snaps
  settled          everyone else

Weeks 13-14 2026 (rush lines with EV >= 3%): QB new starter 7-4, QB established 6-7, role moved
11-9, backup 3-3, settled 11-9, each within about one win of what the blended probabilities
expected. Too few lines to fit a weight per role yet: grade_week.py reports them each week.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NEW_STARTER_STARTS = 4
ROLE_SWING = 0.05
BACKUP_SNAPS = 0.40
ROLES = ["QB new starter", "QB established", "role moved", "backup", "settled"]


def share_swing(inj_note, market: str) -> float:
    """Total share moved by teammates' availability (from inj_note, e.g. "-39% carry: X back")."""
    if not isinstance(inj_note, str):
        return 0.0
    kind = "carry" if market == "rush_att" else "target"
    return sum(abs(int(x)) for x in re.findall(rf"([+-]\d+)% {kind}", inj_note)) / 100.0


def role_tag(position: str, market: str, team_starts: float | None, swing: float,
             snap_share: float | None) -> str:
    if position == "QB":
        if team_starts is not None and not pd.isna(team_starts) and team_starts >= NEW_STARTER_STARTS:
            return "QB established"
        return "QB new starter"
    if swing >= ROLE_SWING:
        return "role moved"
    if snap_share is not None and not pd.isna(snap_share) and snap_share < BACKUP_SNAPS:
        return "backup"
    return "settled"


def team_starts(starts: pd.DataFrame, season: int, week: int) -> dict:
    """{(player_id, team): starts this season before ``week``} from features.qb_rush.qb_starts."""
    s = starts[(starts["season"] == season) & (starts["week"] < week)]
    return s.groupby(["player_id", "team"]).size().to_dict()


def tag_roles(priced: pd.DataFrame, starts: dict) -> pd.Series:
    out = []
    for r in priced.itertuples(index=False):
        n = starts.get((getattr(r, "player_id", None), r.team), 0) if r.position == "QB" else None
        out.append(role_tag(r.position, r.market, n, share_swing(getattr(r, "inj_note", None), r.market),
                            getattr(r, "snap_share", np.nan)))
    return pd.Series(out, index=priced.index)
