# Handoff notes (mid week 14, 2026)

Read this first in a new session. Work on branch `claude/week13-lines` (not merged to `main`).

## Week 14 status (14 Dec 2026, before MNF)

- Lines: `lines/bet365_week14.csv` (all games; PIT@JAX from Monday 14 Dec screenshots). Snapshot
  `bets/week14_priced.csv` (each game priced by its last pre-kickoff run).
- Graded so far (`bets/season_log.csv`, week 13 from the replay snapshot, week 14 minus PIT@JAX):
  462 lines 223-239, -37.4u; the model expected 245 wins and +6.4u (overconfident, mostly
  receptions unders). Card 23-19, +4.0u (expected 23.8 wins).
- After MNF: `python grade_week.py --week 14` again (grades PIT@JAX), ask for closing prices
  (`lines/bet365_week14_close.csv`) for CLV, then `python -m model.blend --from-log bets/season_log.csv`.
- MNF advice given with the +40% Bet Builder boost (3+ legs, min evens): after the fixes below the
  edges are Dowdle U7.5 rush (+7%) and Lawrence U2.5 rush (+4%); Hunter U1.5 rec no longer +EV.
  Same-game builder pricing: `WeekResult.samples` are joint within a game; scratchpad scripts priced
  combos as product of blended leg probabilities x the sims' correlation lift.

## Fixes after week 14 Sunday

- Receptions blend is side-specific (`w_over` / `w_under` in `cache/blend.json`, fit by
  `model.blend --from-log`, shrunk to the market w with 100 pseudo-lines; `--sides` picks markets,
  default receptions). Weeks 13-14: fitted w = 0 on both sides (216 under-lean lines, bootstrap 90%
  upper bound 0.09) -> w_under 0.08, w_over 0.11, market w 0.24; rush_att w 0.55 -> 0.45 (rush
  under-lean fit 0.09 on 93 lines, 90% CI 0-0.56: watch it, not applied yet).
- QB rushing prior from the QB's own starts for other teams / older seasons
  (`qb_career_prior`, `features/qb_rush.qb_career_prior`) instead of a league-average starter, for
  the scramble rate and a low-sample starter's designed-run share. Backtest 2024-25 (every other
  week): QBs it moves (n=186) log loss 0.628 -> 0.595, MAE 1.73 -> 1.68; other markets unchanged.
  Dalton wk14 still 3.0 (one ATL game with 2 designed carries counts as 41 dropbacks vs 60 pseudo:
  the low-sample designed-share shrink mixes units; a next step).
- Role tags (`model/roles.py`: QB new starter < 4 team starts, QB established, role moved >= 5%
  injury share swing, backup < 40% snaps, settled) saved in the priced snapshot and season log;
  `grade_week.py` reports EV >= 3% bets by role with expected wins. Weeks 13-14, EV >= 10% rush:
  QB new starter 4-4 (exp 4.7), QB established 1-1, backup 1-2, role moved 4-6 (exp 6.6), settled
  3-3. Not enough to fit a weight per role; watch role moved.
- `grade_week.py` adds margin / by_one and a noise check: results within one carry / catch of the
  line apart from clear ones, and wins / units vs what the blended probabilities expected.
- Fixed: overrides file (per week number) was applied to backtest weeks; depth charts without
  player_name no longer crash the override fallback.

## How the user works

- In Europe, bets on bet365, sends app screenshots with fractional odds and bet365's "Last 5".
  Transcribe to `lines/bet365_week{N}.csv` (decimal = fraction + 1); a game-day file can be
  `bet365_week{N}_<suffix>.csv`.
- Wants reports as artifact pages (Data/dashboard type): week 14 card
  https://claude.ai/artifact/XYKMtWN3S1CvC4hF1Uq2Lg, TNF rated lines
  https://claude.ai/artifact/QMqKZP98FN8KBpPXwhw5uk. Generator scripts live in the session scratchpad
  (rebuild from `output/week{N}_projections.csv` and `_scenarios.csv`).
- Ratings used: Bet (blended EV >= 3%), Bet (caution) (model likes it, recent form or a known bias
  disagrees), Lean (0-3%), Pass. Stakes 0.5-1% of bankroll; accas 0.25-0.5%, priced from the
  sims' joint hit rate (legs in one game were ~independent) with a minimum Bet Builder price.
- Asks for script reads ("if the Vikings blow them out", "assume X wins"): `--view TEAM=win|close|lose`
  or condition the sims on the margin (`WeekResult.margins`).
- Grades with 10 EUR stakes; likes per-line results with actuals.

## Done in week 14

- Game-script scenarios (`model/scenarios.py`, `--scenarios`, `--view`).
- QB rushing from starts only (`qb_starts_only`, >= 50% snaps or >= 15 dropbacks). Backtest
  2024-25: QBs it changes, bias -1.9 -> -1.2 carries; others unchanged. New starters are still
  projected low (shrunk to a league-average starter); next step: shrink toward the QB's own
  earlier starts.
- Recent-form share weighting (`role_recent_weight`) built and tested at 0.33 / 0.5 / 0.7: no gain on
  rush, worse on receptions. Left off (0).
- Fixed: bye-week teams treated as absent; line matching for players in several teams' pools
  (Dalton CAR/PHI/ATL).
- Note: `backtest.run` / `project_week` read settings from `ctx.cfg`, not the cfg argument: set
  `ctx.cfg` when comparing variants.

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

## Done (after week 13, this branch)

1. **Availability check** (`model/availability_check.py`, runs in `run_week.py`): flags lined players
   the model has out / questionable / not projected and projected starters with no line, with game
   status + practice (nflverse has one practice status per player-week, not each Wed-Fri day).
   Writes `output/week{N}_availability.csv` and `output/week{N}_overrides_suggested.csv`;
   `--trust-book` re-projects with the suggestions (user overrides win). Replay of week 13 without
   overrides (`--include-played --lines-dir <dir without overrides>`) flags Corbin, Rattler / Zach
   Wilson, Emanuel Wilson (model out) and Harvey (Questionable, full practice). Also fixed: the
   healthy-scratch rate counted IR / practice-squad weeks and weeks with no team injury report as
   scratches (made e.g. Croskey-Merritt, Ertz, Iosivas 50-75%).
   Lines files `bet365_week{N}_<suffix>.csv` (e.g. `_mnf`) are now read with the main file.
2. **Market blend** (`model/blend.py`, `cache/blend.json`): logit blend of the calibrated model with
   bet365 no-vig, then the card = EV >= 3%, top 20, minus lines with a >= 15-pt availability-driven
   share swing (lesson 2). Backtest fit is useless here: vs its Poisson-baseline stand-in market w =
   0.95 (the model beats that market easily). Week 13 real lines: best w = 0.04 receptions, 0.85
   rush (126 / 50 lines). Shipped: shrunk to 0.5 with 300 pseudo-lines -> **receptions 0.36,
   rush 0.55**. Refit as weeks are graded: `python -m model.blend --from-log bets/season_log.csv`
   (week 13 is not in the log: it was a replay). Week 13 replay card: 20 bets, 11-7 +4.1u graded,
   2 MNF pending; in-sample, so no evidence yet.
3. **Grader** (`grade_week.py --week N`): grades `bets/week{N}_priced.csv` (snapshot `run_week.py`
   saves; tracked so it survives the container) by market, side, EV tier, line size and card;
   pending for unplayed games; CLV from `lines/bet365_week{N}_close.csv`; appends to
   `bets/season_log.csv`. Week 13 grading uses `bets/week13_priced_replay.csv` (replay from
   pre-week data, not the prices actually bet) and is not logged.

## Next work

1. Each week: run before kickoff (snapshot), ask the user for closing prices (`_close.csv`) just
   before kickoff, grade after MNF, refit the blend every 1-2 weeks.
2. Raise `card_min_ev` if the card stays at the 20 cap: a capped card means the threshold, not the
   edge, decides the size.
3. Later: receptions model (routes / targets per route from participation data, depth-chart snaps,
   man/zone splits), then backtest. Receptions is where the book beats the model most (w ~0).

Staking advice given: 0.5-1% of bankroll per bet, top tier only, until CLV shows an edge.
