"""Central configuration. Every tunable knob lives here so it can be changed in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    season: int = 2026
    # Seasons used to fit league-level relationships (script slopes, kneels, catch-rate curve).
    history_seasons: tuple[int, ...] = (2023, 2024, 2025)

    cache_dir: Path = ROOT / "cache"
    lines_dir: Path = ROOT / "lines"
    output_dir: Path = ROOT / "output"
    bets_dir: Path = ROOT / "bets"           # tracked: priced snapshots + season log for grading
    playcallers_file: Path = ROOT / "playcallers.csv"
    max_cache_age_hours: float = 12.0

    # --- recency weighting / shrinkage -------------------------------------------------
    team_half_life_games: float = 4.0      # team pace / PROE
    player_half_life_games: float = 3.0    # player shares
    player_max_games: int = 8              # lookback window for player shares (current team)
    qb_half_life_games: float = 8.0        # QB rushing rates are stable -> longer memory
    qb_max_games: int = 17
    prior_season_weight: float = 0.35      # weight of last season's games relative to a current-season game
    # QB rushing / scramble rates from starts only (relief and mop-up cameos left out)
    qb_starts_only: bool = True
    qb_start_snap_pct: float = 0.5         # a start: >= this share of offensive snaps ...
    qb_start_dropbacks: int = 15           # ... or at least this many dropbacks (snap data missing)
    # QB's own starts for other teams / older seasons as the prior for his scramble rate and
    # designed-run share (instead of a league-average starter): a backup promoted to start, or a
    # QB new to his team, keeps his own rushing profile (week 14 2026: Dalton, 0 rushes on 1.5)
    qb_career_prior: bool = True
    qb_career_half_life: float = 16.0      # starts
    qb_career_max_starts: int = 48
    # recent form: when a player's share over his last few games has moved clearly away from the
    # recency-weighted share, move part of the way toward it (role changes show up faster)
    role_recent_games: int = 2
    role_change_min: float = 0.10          # absolute share gap that counts as a role change
    role_recent_weight: float = 0.0        # fraction of the gap closed (0 = off)
    role_recent_min_den: float = 20.0      # min team designed runs / targets in those games

    shrink_team_plays: float = 6.0         # pseudo-games toward league mean (pace)
    shrink_team_proe: float = 250.0        # pseudo-plays toward 0 PROE (neutral plays)
    shrink_share_games: float = 0.3        # pseudo-games toward the snap-share-implied share
    shrink_state_share_att: float = 15.0   # pseudo-attempts: state-specific share -> overall share
    shrink_catch_rate: float = 60.0        # pseudo-targets toward expected catch rate
    shrink_scramble: float = 150.0         # pseudo-dropbacks toward league scramble rate
    shrink_matchup_plays: float = 150.0    # empirical-Bayes k for run bucket efficiency

    # --- team volume -------------------------------------------------------------------
    pace_weight_own: float = 0.50          # fraction of own pace deviation that turns into plays
    pace_weight_opp: float = 0.25          # fraction of opponent pace deviation that turns into plays
    opp_proe_weight: float = 0.5           # weight on PROE the opponent allows
    margin_sd: float = 13.5                # SD of final margin around the market spread
    wind_threshold_mph: float = 15.0
    wind_pass_rate_per_mph: float = 0.004  # dropback-rate reduction per mph over threshold
    wind_max_effect: float = 0.06

    # --- matchup (phase 2) -------------------------------------------------------------
    matchup_plays_cap: float = 0.03        # matchup can move expected plays by at most +/-3%
    matchup_pass_rate_cap: float = 0.01    # and dropback rate by at most +/-1 pt
    pressure_scramble_cap: float = 0.25    # opponent-pressure scramble multiplier capped at +/-25%

    # --- availability ------------------------------------------------------------------
    questionable_play_prob: float = 0.75
    doubtful_play_prob: float = 0.10
    min_share_to_redistribute: float = 0.03

    # --- simulation --------------------------------------------------------------------
    n_sims: int = 20000
    seed: int = 7
    # Dirichlet concentration for share noise (higher = less game-to-game share variance).
    # Overwritten by cache/dispersion.json when backtest.py --fit-dispersion has been run.
    alpha_carries: float = 45.0
    alpha_targets: float = 35.0
    state_noise_sd: float = 0.03           # per-game noise on dropback rate beyond binomial

    # --- props / pricing ---------------------------------------------------------------
    kneels_count_for_prop: bool = True     # official stats (and so most books) count kneels as rushes
    devig_method: str = "multiplicative"   # or "power"
    kelly_fraction: float = 0.25
    kelly_cap: float = 0.03                # max stake as fraction of bankroll
    min_edge_report: float = 0.0
    # market blend (model.blend; weights in cache/blend.json) and the bet card
    use_market_blend: bool = True
    card_min_ev: float = 0.03              # EV per unit after blending
    card_max_bets: int = 20
    card_max_share_swing: float = 0.15     # availability-driven share change that makes it no-bet

    extra: dict = field(default_factory=dict)


DEFAULT = Config()
