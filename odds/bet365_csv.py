"""bet365 lines entered by hand: lines/bet365_week{N}.csv

Columns: player, team, market (rush_att | receptions), line, over_odds, under_odds (decimal)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from odds.base import register, validate


@register
class Bet365Csv:
    name = "bet365_csv"

    def __init__(self, lines_dir: Path, path: Path | None = None):
        self.lines_dir = Path(lines_dir)
        self.path = Path(path) if path else None

    def get_lines(self, season: int, week: int) -> pd.DataFrame:
        f = self.path or self.lines_dir / f"bet365_week{week}.csv"
        if not f.exists():
            return pd.DataFrame(columns=["player", "team", "market", "line", "over_odds",
                                         "under_odds", "book"])
        df = pd.read_csv(f, comment="#", skipinitialspace=True)
        df.columns = [c.strip().lower() for c in df.columns]
        df["book"] = "bet365"
        return validate(df, self.name)
