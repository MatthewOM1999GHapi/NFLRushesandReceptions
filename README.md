# nfl_props: rushing attempts & receptions prop model (QB / RB / WR / TE)

Projects full distributions of **rushing attempts** and **receptions** for each upcoming NFL
game and prices them against bet365 lines you enter by hand. Free data only
(nflverse via `nflreadpy`).

```bash
pip install -r requirements.txt
python run_week.py --week 13            # projects every not-yet-played game of week 13
python -m pytest                        # unit tests
python backtest.py --fit-dispersion     # walk-forward 2023-2025 backtest + dispersion fit
```

Weekly workflow:
1. Paste bet365 lines into `lines/bet365_week{N}.csv` (`player,team,market,line,over_odds,under_odds`,
   decimal odds; market `rush_att` or `receptions`). See `lines/README.md`.
2. Optional: `lines/overrides_week{N}.csv` (`player,team,play_prob`) for late scratches or confirmed actives.
3. `python run_week.py --week N [--refresh]` (`--refresh` re-downloads current-season data; the
   cache otherwise expires after 12 h).
4. Read the **availability check** first (console + `output/week{N}_availability.csv`): lined
   players the model has out / questionable / not projected, and projected starters with no line,
   with game status and practice participation. Suggested overrides go to
   `output/week{N}_overrides_suggested.csv`; `--trust-book` re-projects with them (your own
   overrides file still wins).
5. Read the **card** (console): lines whose EV after the market blend is >= 3%, best 20 by EV,
   minus no-bet lines whose projection leans on a >= 15-pt availability-driven share swing.
   `output/week{N}_projections.csv` has every line (`card` column, `p_over_model` before blending).
   A priced snapshot is kept in `bets/week{N}_priced.csv` (tracked) for grading.
   **Game scripts:** `--scenarios` splits the same simulations by final margin (home blowout /
   close / away blowout, `--blowout 14` points) and prices every line per script, written to
   `output/week{N}_scenarios.csv`, with the most script-dependent lines listed. `--view SEA=win`
   (or `=close`, `=lose`; repeatable) prices one game under your read of it. Script prices start
   from the main card's blended number and move it by the model's script effect; no-bet lines stay
   out. They are a bet on your view of the game (the book prices all scripts at once), not the
   model's edge, so keep them apart from the card.
6. After the games: `python grade_week.py --week N` grades the snapshot (1u on the model's side):
   record, P/L, ROI by market, side, EV tier, line size and card, MAE line vs model; appends to
   `bets/season_log.csv`. For closing-line value, save the lines just before kickoff as
   `lines/bet365_week{N}_close.csv` (same columns).

Lines in `bet365_week{N}.csv` and any `bet365_week{N}_<suffix>.csv` (e.g. `_mnf`) are combined;
`_close` files are only used by the grader. `--include-played` replays a past week from pre-week
data (the depth chart is still today's snapshot).

Other outputs: `output/week{N}_teams.csv` (team volume, script, PROE, pace, QB scramble inputs,
matchup multiplier) and `output/week{N}_rb_roles.csv` (RB situational splits, screens, drive rotation).

## Model

Mean = **team plays × run/pass split × player share × matchup/situation adjustments**, then a
joint Monte Carlo per game gives the distribution.

| Piece | Where | What |
|---|---|---|
| Data + cache | `data.py` | nflreadpy loaders, parquet cache in `cache/`, pbp ⨝ FTN on game id + play id, play flags (designed run, scramble, kneel, dropback, target, official carry) |
| Team volume | `features/team_volume.py` | Neutral pace (s/play) and PROE (score within 7, WP 20–80%, outside the final 2 min of each half; recency-weighted, shrunk). The script model is fit on 2023+ team-games: plays and dropback rate as a function of implied team total and final margin; kneels and game-state mix by margin. Opponent pace, plays allowed, PROE allowed. Wind > 15 mph outdoors cuts pass rate. |
| Player shares | `features/player_shares.py` | Carry share of team *designed* runs (the QB is in the same pool, so QB designed runs reduce RB carries) and target share. Exponentially weighted over the team's last 8 games (QBs: half-life 8, 17 games), measured on games the player was active, shrunk toward a snap-share prior, split by game state (lead > 7 / within 7 / trail > 7). |
| RB roles | `features/rb_roles.py` | Early-down, 3rd-down / 2-minute and inside-10 splits; screen share; drive rotation (higher rotation means more carry variance). |
| Injuries | `features/injuries.py` | Injury report → play probability; players without a designation get 1 − their recent healthy-scratch rate (games inactive with no injury listed). An absent player's share goes to teammates by how the team **actually** used them in past games he missed (fallback: pro rata, same position ×3). Shares teammates already absorbed during recent absences are backed out first. Trades reset windows (shares are per team). Play-caller changes go in `playcallers.csv`. |
| QB rushing | `features/qb_rush.py` | Designed runs (share of the designed-run pool; sneak / RPO-keep diagnostics), scrambles per dropback × the opponent's scramble-allowed multiplier (FTN pressure / blitz profile), and kneels from the script model. `--no-kneels` if your book excludes them. Backup starters with little history are blended toward the league starter rate. The starter gets only his historical share of team scrambles and kneels (backups kneel in blowouts; starters leave some games early). |
| Receiving | `features/receiving.py` | Catch rate = league curve at the player's air yards + shrunk player residual + ½ × (starter CPOE − team recent CPOE). `ShareProvider` is the slot for routes / TPRR. |
| Matchup | `features/matchup.py` | Run buckets (end = outside, guard / tackle / middle = inside) × under center vs shotgun, plus box type (≤ 6 / 7 / ≥ 8). Offense success vs defense success allowed per bucket, usage-weighted and EB-shrunk. Acts through plays (capped ±3%) and a tiny pass-rate nudge (±1 pt). Hooks for paid run-concept and coverage data. |
| Simulation | `model/simulate.py` | One margin draw shared by both teams per sim. Per team: plays → dropbacks (binomial) → scrambles, sacks, targets; kneels; questionable-player availability draws; Dirichlet-multinomial carries and targets; binomial catches. RB carries and WR receptions co-move with game script. |
| Pricing | `model/pricing.py` | No-vig (multiplicative or power), edge vs the no-vig probability, EV, fair odds, fractional Kelly (¼, capped at 3%). Pushes are handled on integer lines. Distributions are **conditional on the player playing**, because props are void otherwise. Over/under probabilities are then calibrated (`model/calibration.py`, Platt scaling per market fit on the walk-forward backtest) because the raw simulation is overconfident in the tails; `p_over_raw` keeps the uncalibrated value. |
| Market blend | `model/blend.py` | logit p = w·logit(model) + (1−w)·logit(book no-vig), per market. `w` is fit by `backtest.py` against a Poisson-around-baseline stand-in market (provisional: that market is weaker than bet365) and written to `cache/blend.json`; refit on graded real lines with `python -m model.blend --from-log bets/season_log.csv` (shrunk toward the current `w`). |
| Odds | `odds/` | `OddsSource` protocol; `bet365_csv` is the default. To add a paid feed (odds-api.io, SportsGameOdds), implement `get_lines(season, week)` and `@register` it. Name matching normalizes suffixes and punctuation and matches on name + team; unmatched rows trigger a warning. |

Tunables (half-lives, shrinkage k's, caps, Kelly fraction, kneel handling) are in `config.py`.
`backtest.py --fit-dispersion` writes `cache/dispersion.json` (share-noise concentration per market)
and every backtest writes `cache/calibration.json`; `run_week.py` picks both up automatically.
Refit once or twice a season: `python backtest.py --fit-dispersion` (about 25 minutes).

## Validation

`backtest.py` runs a walk-forward test: each week is projected using only earlier games. Historical
bet365 lines aren't available, so each player-market gets a synthetic line at floor(rolling-4 avg) + 0.5.
It reports MAE vs the rolling-4 baseline, log loss of P(over) vs a Poisson-around-baseline, and a
calibration table, all written to `output/backtest_report.txt`. Calibration is checked honestly: it is
fit on the earlier seasons and scored on the last one before the final fit on all seasons.

## Known limits / next steps

- No routes run, run concepts or in-season coverage in free data: proxies are used, with hooks for paid data.
- Participation data (available after each season ends) is not used yet. It could train box / coverage features.
- Historical depth charts aren't loaded, so the backtest relies on roster status and injury reports for availability.
- A starting QB who leaves mid-game isn't modelled (his sims keep full scrambles / kneels).

## Credits

Data: [nflverse](https://github.com/nflverse) via `nflreadpy`.
FTN charting data: **FTN Data via nflverse, licensed CC-BY-SA 4.0**.
