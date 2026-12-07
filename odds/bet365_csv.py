"""bet365 lines entered by hand: lines/bet365_week{N}.csv

Columns: player, team, market (rush_att | receptions), line, over_odds, under_odds (decimal)

Without an explicit path, bet365_week{N}.csv and any bet365_week{N}_<suffix>.csv (e.g. _mnf)
are combined; the closing-line file (_close) and *.example.csv are skipped. A later file wins
for a duplicated player/team/market.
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

    def files(self, week: int) -> list[Path]:
        if self.path:
            return [self.path] if self.path.exists() else []
        main = self.lines_dir / f"bet365_week{week}.csv"
        extra = sorted(f for f in self.lines_dir.glob(f"bet365_week{week}_*.csv")
                       if not f.stem.endswith("_close") and ".example" not in f.name)
        return ([main] if main.exists() else []) + extra

    def get_lines(self, season: int, week: int) -> pd.DataFrame:
        files = self.files(week)
        if not files:
            return pd.DataFrame(columns=["player", "team", "market", "line", "over_odds",
                                         "under_odds", "book"])
        df = pd.concat([read_lines_csv(f) for f in files], ignore_index=True)
        df = df.drop_duplicates(["player", "team", "market"], keep="last")
        df["book"] = "bet365"
        return validate(df, self.name)


def read_lines_csv(f: Path) -> pd.DataFrame:
    df = pd.read_csv(f, comment="#", skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    return df
