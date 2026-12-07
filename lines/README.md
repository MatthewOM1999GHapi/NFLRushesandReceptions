Put each week's bet365 lines in `bet365_week{N}.csv`:

```
player,team,market,line,over_odds,under_odds
Bijan Robinson,ATL,rush_att,17.5,1.83,1.91
Drake London,ATL,receptions,6.5,1.87,1.87
```

- `market`: `rush_att` or `receptions`
- odds: decimal
- lines starting with `#` are ignored

Optional `overrides_week{N}.csv` (`player,team,play_prob`) forces availability, e.g. a late scratch
(`0`) or a confirmed active (`1`).

Extra files `bet365_week{N}_<suffix>.csv` (e.g. `bet365_week13_mnf.csv`) are read together with the
main file. `bet365_week{N}_close.csv` (same columns, odds just before kickoff) is used by
`grade_week.py` for closing-line value and is not priced.
