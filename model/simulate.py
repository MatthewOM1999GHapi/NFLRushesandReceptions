"""Joint Monte Carlo of one game.

Both teams share one simulated final margin (game script). Per draw, for each team:
  plays      ~ Normal(script plays(itt, margin) + adjustments, resid sd)
  dropbacks  ~ Binomial(plays, dropback rate(margin) + adj + noise)
  scrambles  ~ Binomial(dropbacks, QB scramble rate); sacks; throws; targets
  kneels     ~ Poisson(lambda(margin))
  availability draws for questionable players -> share redistribution
  carries    ~ Multinomial(designed runs, Dirichlet(game-state-mixed carry shares))
  targets    ~ Multinomial(targets, Dirichlet(game-state-mixed target shares))
  receptions ~ Binomial(targets, catch rate)
So a team's RB carries and WR receptions co-move through the shared margin and play count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from features.team_volume import ScriptModel, TeamGameSpec
from model.distributions import dirichlet_rows, safe_multinomial


@dataclass
class TeamInputs:
    spec: TeamGameSpec
    players: pd.DataFrame         # player_id, name, position, play_prob, catch_rate, qb_starter
    carry_states: np.ndarray      # (J, 3) base "with everyone" carry shares by state
    target_states: np.ndarray     # (J, 3)
    carry_full: np.ndarray        # (J, 3) each player's own share (added when he plays)
    target_full: np.ndarray
    v_carry: np.ndarray           # (J, J) row X: where X's carry share goes if he is out
    v_target: np.ndarray
    scramble_rate: float
    qb_index: int | None
    alpha_carries: float
    alpha_targets: float
    drivers: dict = field(default_factory=dict)
    # share of team scrambles / kneels the starter actually takes (early exits, backups
    # kneeling in blowouts); fit from history in model.project
    qb_scramble_frac: float = 1.0
    qb_kneel_frac: float = 1.0


def simulate_team(rng: np.random.Generator, ti: TeamInputs, margin: np.ndarray, sm: ScriptModel,
                  kneels_count: bool) -> dict:
    n = margin.shape[0]
    s = ti.spec
    plays_mu = sm.plays(s.itt, margin) + s.plays_adj
    plays = np.clip(np.rint(rng.normal(plays_mu, sm.plays_sd)), 35, 95).astype(np.int64)
    db = sm.db_rate(s.itt, margin) + s.db_adj + rng.normal(0, sm.db_sd, n)
    db = np.clip(db, 0.30, 0.85)
    dropbacks = rng.binomial(plays, db)
    runs = plays - dropbacks
    scr = rng.binomial(dropbacks, ti.scramble_rate)
    sacks = rng.binomial(dropbacks - scr, s.sack_rate)
    throws = dropbacks - scr - sacks
    team_targets = rng.binomial(throws, min(s.target_per_throw, 1.0))
    kneels = rng.poisson(np.clip(sm.kneels(margin), 0, None))

    J = len(ti.players)
    p_play = ti.players["play_prob"].to_numpy(float)
    plays_flag = rng.random((n, J)) < p_play[None, :]          # (n, J)

    def shares(base, full, v, kind):
        w = sm.state_weights(margin, kind)                    # (n, 3)
        b = w @ base.T                                        # (n, J)
        f = w @ full.T                                        # (n, J) own share by sim
        own = np.where(plays_flag, b, 0.0)
        # absent players' shares to teammates: sum_X (1-play_X) * f_X * v_X
        gone = np.where(plays_flag, 0.0, f)                   # (n, J)
        moved = gone @ v                                      # (n, J)
        sh = np.where(plays_flag, own + moved, 0.0)
        tot = sh.sum(axis=1, keepdims=True)
        tot[tot == 0] = 1
        return sh / tot

    c_sh = shares(ti.carry_states, ti.carry_full, ti.v_carry, "run")
    t_sh = shares(ti.target_states, ti.target_full, ti.v_target, "tgt")
    c_sh = dirichlet_rows(rng, c_sh, ti.alpha_carries)
    t_sh = dirichlet_rows(rng, t_sh, ti.alpha_targets)
    carries = safe_multinomial(rng, runs, c_sh)
    targets = safe_multinomial(rng, team_targets, t_sh)
    cr = ti.players["catch_rate"].to_numpy(float)
    rec = rng.binomial(targets, np.clip(cr, 0.05, 0.95)[None, :])

    rush_att = carries.copy()
    if ti.qb_index is not None:
        q = ti.qb_index
        qb_scr = rng.binomial(scr, ti.qb_scramble_frac)
        qb_kn = rng.binomial(kneels, ti.qb_kneel_frac) if kneels_count else 0
        rush_att[:, q] += np.where(plays_flag[:, q], qb_scr + qb_kn, 0)

    return {"rush_att": rush_att, "receptions": rec, "targets": targets, "active": plays_flag,
            "team": {"plays": plays, "dropbacks": dropbacks, "designed_runs": runs,
                     "scrambles": scr, "kneels": kneels, "targets": team_targets}}


def simulate_game(home: TeamInputs, away: TeamInputs, sm: ScriptModel, n_sims: int, seed: int,
                  margin_sd: float, kneels_count: bool) -> dict:
    rng = np.random.default_rng(seed)
    margin = rng.normal(home.spec.exp_margin, margin_sd, n_sims)   # home perspective
    return {
        "margin": margin,
        home.spec.team: simulate_team(rng, home, margin, sm, kneels_count),
        away.spec.team: simulate_team(rng, away, -margin, sm, kneels_count),
    }
