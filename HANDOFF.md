# Handoff notes (after week 13, 2026)

Read this first in a new session. Work on branch `claude/week13-lines` (not merged to `main`).

## Where things stand

- `run_week.py --week N [--refresh] [--lines PATH]` projects not-yet-played games and prices
  `lines/bet365_week{N}.csv`. Availability overrides go in `lines/overrides_week{N}.csv`.
- New on this branch: **boom / alt-line ladder** (`model/booms.py`, `tests/test_booms.py`), written to
  `output/week{N}_booms.csv`. Boom line = ~1.5x the main line and at least +2 receptions / +4 carries.
  `boom_edge` = model P(over boom line) minus the P implied by the book's main-line price.
- Week 13 lines: `lines/bet365_week13.csv` (Sunday, 175 lines from screenshots, fractional odds
  converted to decimal) and `lines/bet365_week13_mnf.csv` (DAL@SEA).
- Workflow the user follows: sends bet365 app screenshots (fractional odds, "Last 5" shown);
  transcribe to the lines CSV, run, report a ranked card. The user is in Europe and bets on bet365.

## Week 13 results (Sunday, 171 graded lines, 1u on the model's side)

| Group | Record | P/L | ROI |
|---|---|---|---|
| All lines | 80-91 | -14.8u | -9% |
| EV >= 15% | 29-23 | +5.7u | +11% |
| EV 5-15% | 20-30 | -11.0u | -22% |
| Rush attempts | 26-24 | 0.0u | 0% |
| Receptions | 54-67 | -14.8u | -12% |

- Book lines beat the model on accuracy: MAE 1.96 (line) vs 2.14 (model mean).
- The model showed +EV on ~100 of 175 lines: it is overconfident.
- Boom alt bets the user priced went 2-2 for +5.5u (Irving 25+ rush, Estime 10+ rush won).
- Grading was done ad hoc: `nflreadpy.load_player_stats([season])`, filter week, join on
  `player_id`, `carries` / `receptions`; absent from stats = void. Not yet a script.

## Lessons

1. **Availability errors were the worst misses.** The model had RJ Harvey (DEN), Emanuel Wilson (SEA)
   out and Zach Wilson starting at NO, and did not project Jashaun Corbin (DAL); bet365 had lines on
   all of them (Rattler started for NO). Each swung projections by 5-10 carries. If the book posts a
   line, the player is expected to play.
2. The SEA backfield flipped whole-hog either way (Charbonnet vs E. Wilson): the share model leans too
   hard on games one back missed. Treat such splits as no-bet.
3. Team-specific game-state tendencies (PROE when leading/trailing by 8+) are noise: odd vs even week
   split-half r = 0.25 (lead) and 0.09 (trail), vs 0.65 for close-game PROE. Don't build them.
   Untested: play-caller-level tendencies.
4. Model expected margins come from the market spread, so it has no opinion on spreads.

## Next work (agreed with the user, in order)

1. **Availability check** (~20-30 min): when a lines file is loaded, list (a) players with a book line
   whom the model has out or does not project, (b) projected starters with no book line. Use
   Wed-Fri practice participation from the injury data, not just game status. Test on week 13: it
   should flag Harvey, Rattler/Zach Wilson, Emanuel Wilson, Corbin.
2. **Market blend** (~1-1.5 h, backtests take ~25 min each): shrink the model toward the book's no-vig
   probability, fit the weight on the backtest (synthetic lines only, so treat it as provisional and
   refit once a few weeks of real bet365 lines are graded). Goal: a short card (10-20 bets), not 100.
3. **Weekly grader + CLV** (~20-30 min): `grade_week.py --week N` -> record, P/L, ROI by market, side,
   EV tier, line size; append to a season log. Closing-line value from an optional
   `lines/bet365_week{N}_close.csv` the user supplies before kickoff.
4. Later: receptions model (routes / targets per route from participation data, depth-chart snaps,
   man/zone splits), then backtest.

Staking advice given: 0.5-1% of bankroll per bet, top tier only, until CLV shows an edge.
