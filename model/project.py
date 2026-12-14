"""Build per-game inputs (team volume x run/pass split x player share x adjustments) and run
the joint simulation for every game of a week.

Projection = team plays x run/pass split x player share x matchup/situation adjustments,
with distributions coming from the joint Monte Carlo in model.simulate.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import data
from config import Config
from features import injuries as inj_mod
from features.matchup import build_matchup_tables, matchup_adjustment
from features.player_shares import league_snap_ratios, player_game_table, player_shares
from features.qb_rush import (defense_pressure, designed_run_profile, qb_career_prior, qb_starts,
                              scramble_rate, starting_qb)
from features.rb_roles import rb_roles, rotation_index
from features.receiving import catch_curve, player_catch_rates, qb_cpoe, team_recent_cpoe
from features.situational import STATES
from features.team_volume import fit_script_model, team_game_spec, team_game_table, team_profiles
from model.distributions import load_dispersion, summarize
from model.simulate import TeamInputs, simulate_game


# ---------------------------------------------------------------------------------------
# Data context (load once; reuse across weeks in the backtest)
# ---------------------------------------------------------------------------------------

@dataclass
class Context:
    cfg: Config
    seasons: list[int]
    p: pd.DataFrame
    sched: pd.DataFrame
    tg: pd.DataFrame
    pg: pd.DataFrame
    rosters: pd.DataFrame
    inj: pd.DataFrame
    depth: pd.DataFrame
    playcallers: dict = field(default_factory=dict)

    @classmethod
    def load(cls, cfg: Config, seasons: list[int], live: bool = True) -> "Context":
        seasons = sorted(set(seasons))
        sched = data.schedules(seasons)
        done = set(data.completed_games(sched)["game_id"])
        p = data.pbp_ftn(seasons)
        p = p[p["game_id"].isin(done)]
        tg = team_game_table(p, sched)
        snaps = data.snaps(seasons)
        rosters = data.rosters_weekly(seasons)
        pg = player_game_table(p, snaps, rosters, sched)
        injs = data.injuries([s for s in seasons if s >= 2009])
        depth = data.depth_charts_latest(cfg.season) if live else pd.DataFrame(
            columns=["team", "gsis_id", "pos_abb", "pos_rank"])
        return cls(cfg, seasons, p, sched, tg, pg, rosters, injs, depth, load_playcallers(cfg))


def load_playcallers(cfg: Config) -> dict:
    """playcallers.csv: team, season, week  (first game under a new play-caller)."""
    f = cfg.playcallers_file
    if not f.exists():
        return {}
    df = pd.read_csv(f, comment="#")
    return {r.team: (int(r.season), int(r.week)) for r in df.itertuples()}


def _before(df: pd.DataFrame, season: int, week: int, extra_ids: set | None = None) -> pd.DataFrame:
    key = df["season"] * 100 + df["week"]
    m = key < season * 100 + week
    if extra_ids:
        m |= df["game_id"].isin(extra_ids)
    return df[m]


# ---------------------------------------------------------------------------------------
# Week projection
# ---------------------------------------------------------------------------------------

@dataclass
class WeekResult:
    projections: pd.DataFrame
    samples: dict           # (player_id, market) -> np.ndarray
    teams: pd.DataFrame
    roles: pd.DataFrame
    games: pd.DataFrame
    # (player_id, market) -> simulated final margin from the HOME team's view, aligned with samples
    margins: dict = field(default_factory=dict)
    # every player the model considered (incl. play_prob 0 and players dropped for tiny shares)
    players: pd.DataFrame = field(default_factory=pd.DataFrame)


def project_week(ctx: Context, season: int, week: int, live: bool = True,
                 game_ids: list[str] | None = None, include_played: bool = False,
                 overrides: pd.DataFrame | None = None) -> WeekResult:
    """include_played: also project games of this week that are already final, from data before
    the week only (replays a past week, e.g. to test the availability check).
    overrides: availability overrides (player, team, play_prob); default lines/overrides_week{N}.csv.
    """
    cfg = ctx.cfg
    sched_w = ctx.sched[(ctx.sched["season"] == season) & (ctx.sched["week"] == week)]
    same_week_done = (set(sched_w.loc[sched_w["result"].notna(), "game_id"])
                      if live and not include_played else set())
    games = sched_w[~sched_w["game_id"].isin(same_week_done)] if live else sched_w
    if game_ids:
        games = games[games["game_id"].isin(game_ids)]
    games = games[games["spread_line"].notna() & games["total_line"].notna()]
    if games.empty:
        raise SystemExit(f"No projectable games for {season} week {week}.")

    p = _before(ctx.p, season, week, same_week_done)
    tg = _before(ctx.tg, season, week, same_week_done)
    pg = _before(ctx.pg, season, week, same_week_done)

    sm = fit_script_model(tg[tg["season"] >= min(cfg.history_seasons) - 1])
    recent_seasons = [season - 1, season]
    tg_r = tg[tg["season"].isin(recent_seasons)]
    p_r = p[p["season"].isin(recent_seasons)]
    pg_r = pg[pg["season"].isin(recent_seasons)]
    prof = team_profiles(tg_r, sm, cfg, ctx.playcallers)
    ratios = league_snap_ratios(pg_r)
    curve = catch_curve(p[p["season"] >= min(cfg.history_seasons)])
    catch = player_catch_rates(p_r, curve, cfg)
    cpoe = qb_cpoe(p_r, cfg)
    pressure = defense_pressure(p_r, cfg)
    mtables = build_matchup_tables(p_r, cfg)
    lg_qb_share = _league_qb_designed_share(pg_r)
    qb_fracs = _starter_rush_fractions(pg[pg["season"] >= min(cfg.history_seasons) - 1])
    qb_hist = qb_starts(pg, cfg) if cfg.qb_career_prior else None

    inj_week, report_week = inj_mod.injury_status(ctx.inj, season, week)
    ros = ctx.rosters[ctx.rosters["season"] == season]
    ros_w = ros[ros["week"] <= week]
    # each team's latest roster week: a team on bye has no rows for the league's latest week
    roster_latest = (ros_w[ros_w["week"] == ros_w.groupby("team")["week"].transform("max")]
                     if len(ros_w) else ros).sort_values("week")   # a player's last row = newest
    if overrides is None and live:
        # the overrides file is per week number, not season: never apply it to a backtest week
        overrides = inj_mod.load_overrides(cfg.lines_dir, week)

    disp = load_dispersion(cfg.cache_dir / "dispersion.json")
    alpha_c = disp.get("alpha_carries", cfg.alpha_carries)
    alpha_t = disp.get("alpha_targets", cfg.alpha_targets)

    rows, samples, margins, team_rows, role_rows, avail_log = [], {}, {}, [], [], []
    for gi, g in enumerate(games.itertuples(index=False)):
        g = pd.Series(g._asdict())
        tis = {}
        for team, opp, is_home in ((g.home_team, g.away_team, True), (g.away_team, g.home_team, False)):
            mu = matchup_adjustment(team, opp, mtables, cfg)
            spec = team_game_spec(team, opp, is_home, g, prof, cfg, mu, sm.lg_plays)
            spec.drivers["matchup_score"] = round(mu.get("score", 0.0), 3)
            ti, roles = _team_inputs(team, opp, spec, ctx, p_r, pg_r, tg_r, cfg, ratios, catch, cpoe,
                                     pressure, inj_week, report_week, week, roster_latest, overrides,
                                     sm, lg_qb_share, alpha_c, alpha_t, qb_fracs,
                                     avail_log, qb_hist=qb_hist, recent_seasons=recent_seasons)
            tis[team] = ti
            role_rows.append(roles.assign(team=team))
        sim = simulate_game(tis[g.home_team], tis[g.away_team], sm, cfg.n_sims, cfg.seed + gi,
                            cfg.margin_sd, cfg.kneels_count_for_prop)
        for team, opp in ((g.home_team, g.away_team), (g.away_team, g.home_team)):
            ti, res = tis[team], sim[team]
            t = res["team"]
            team_rows.append({"game_id": g.game_id, "team": team, "opp": opp,
                              **{k: float(v.mean()) for k, v in t.items()},
                              "pass_rate": float((t["dropbacks"] / t["plays"]).mean()),
                              **ti.spec.drivers, **ti.drivers})
            for j, pl in enumerate(ti.players.itertuples(index=False)):
                # props are void if the player does not play -> distribution conditional on playing
                act = res["active"][:, j]
                if act.sum() < 50:
                    continue
                for market, arr in (("rush_att", res["rush_att"][act, j]),
                                    ("receptions", res["receptions"][act, j])):
                    if market == "receptions" and pl.position == "QB":
                        continue
                    if arr.mean() < 0.25 and pl.play_prob > 0:
                        continue
                    if pl.play_prob == 0:
                        continue
                    samples[(pl.player_id, market)] = arr
                    margins[(pl.player_id, market)] = sim["margin"][act].astype(np.float32)
                    rows.append({
                        "game_id": g.game_id, "player_id": pl.player_id, "player": pl.name,
                        "position": pl.position, "team": team, "opp": opp, "market": market,
                        **summarize(arr), "play_prob": pl.play_prob,
                        "share": pl.carry_share if market == "rush_att" else pl.target_share,
                        "share_last": pl.carry_last if market == "rush_att" else pl.target_last,
                        "snap_share": pl.snap_share, "catch_rate": pl.catch_rate,
                        "inj_note": pl.inj_note,
                    })
    proj = pd.DataFrame(rows)
    teams = pd.DataFrame(team_rows)
    roles = pd.concat(role_rows, ignore_index=True) if role_rows else pd.DataFrame()
    players = pd.concat(avail_log, ignore_index=True) if avail_log else pd.DataFrame()
    return WeekResult(proj, samples, teams, roles, games, margins, players)


def _starter_rush_fractions(pg: pd.DataFrame) -> tuple[float, float]:
    """Share of team scrambles and kneels taken by the starting QB (most dropbacks).

    Starters leave some games early and backups often take the kneel-downs in blowouts, so
    crediting the starter with every team scramble / kneel over-projects QB rush attempts.
    """
    q = pg[pg["position"] == "QB"]
    if q.empty:
        return 1.0, 1.0
    idx = q.groupby(["game_id", "team"])["dropbacks"].idxmax()
    starters = q.loc[idx]
    team = q.groupby(["game_id", "team"])[["scrambles", "kneels"]].sum()
    s = starters.set_index(["game_id", "team"])[["scrambles", "kneels"]]
    scr = float(s["scrambles"].sum() / max(team["scrambles"].sum(), 1))
    kn = float(s["kneels"].sum() / max(team["kneels"].sum(), 1))
    return scr, kn


def _league_qb_designed_share(pg: pd.DataFrame) -> float:
    q = pg[(pg["position"] == "QB") & (pg["dropbacks"] >= 15) & (pg["team_dr"] > 0)]
    return float((q["carries_d"] / q["team_dr"]).median()) if len(q) else 0.06


def _team_inputs(team, opp, spec, ctx, p_r, pg_r, tg_r, cfg, ratios, catch, cpoe, pressure, inj_week,
                 report_week, week, roster_latest, overrides, sm, lg_qb_share, alpha_c, alpha_t,
                 qb_fracs=(1.0, 1.0), avail_log: list | None = None, qb_hist=None,
                 recent_seasons=()):
    sh = player_shares(pg_r, tg_r, team, cfg, ratios, ctx.playcallers.get(team))
    scratch = inj_mod.healthy_scratch_rates(pg_r, tg_r, ctx.inj, team, rosters=ctx.rosters)
    avail = inj_mod.availability(sh, team, inj_week, report_week, week, roster_latest, ctx.depth,
                                 overrides, cfg, scratch)
    sh["play_prob"] = sh["player_id"].map(avail).fillna(0.0)

    # ---- quarterback -----------------------------------------------------------------
    qb = starting_qb(team, sh, avail, ctx.depth)
    if qb is not None and qb not in set(sh["player_id"]):
        meta = roster_latest[roster_latest["gsis_id"] == qb]
        name = meta["full_name"].iloc[0] if len(meta) else qb
        new = {"player_id": qb, "name": name, "position": "QB", "team": team, "games": 0, "last_ord": 99,
               "snap_share": 1.0, "absent_frac": 0.0, "dropbacks_w": 0.0, "scrambles_w": 0.0,
               "dropbacks_pg": 0.0, "dropbacks_n": 0.0, "play_prob": 1.0, "missed_last": False}
        for kind in ("carry", "target"):
            v = lg_qb_share if kind == "carry" else 0.0
            new[f"{kind}_share"] = new[f"{kind}_share_last"] = v
            for s in STATES:
                new[f"{kind}_share_{s}"] = v
        sh = pd.concat([sh, pd.DataFrame([new])], ignore_index=True)
    is_qb = sh["position"].eq("QB")
    sh.loc[is_qb & sh["player_id"].ne(qb), "play_prob"] = 0.0
    career = None
    if qb is not None:
        sh.loc[sh["player_id"].eq(qb), "play_prob"] = max(float(avail.get(qb, 1.0)), 0.5)
        if qb_hist is not None:
            career = qb_career_prior(qb_hist, qb, team, recent_seasons, sm.lg_scramble_rate,
                                     lg_qb_share, cfg)
        # low-sample starter (e.g. backup promoted): blend toward his own earlier starts, else
        # the league starting-QB share
        qi = sh.index[sh["player_id"].eq(qb)][0]
        n_db = float(sh.at[qi, "dropbacks_n"]) if "dropbacks_n" in sh else 0.0
        k = 60.0 if n_db < 150 else 0.0
        target = career["designed_share"] if career else lg_qb_share
        for col in ["carry_share"] + [f"carry_share_{s}" for s in STATES]:
            sh.at[qi, col] = (n_db * sh.at[qi, col] + k * target) / (n_db + k)
    sh.loc[is_qb, [f"target_share_{s}" for s in STATES] + ["target_share"]] = 0.0
    if avail_log is not None:
        log = sh[["player_id", "name", "position", "play_prob", "carry_share", "target_share"]].copy()
        avail_log.append(log.assign(team=team, opp=opp, is_starting_qb=log["player_id"].eq(qb)))

    # keep players that matter
    keep = (sh["carry_share"] > 0.003) | (sh["target_share"] > 0.003) | sh["player_id"].eq(qb)
    sh = sh[keep].reset_index(drop=True)
    J = len(sh)
    ids = sh["player_id"].tolist()
    qb_index = ids.index(qb) if qb in ids else None

    carry_full = sh[[f"carry_share_{s}" for s in STATES]].to_numpy(float)
    target_full = sh[[f"target_share_{s}" for s in STATES]].to_numpy(float)

    # ---- redistribution matrices (row X: where X's share goes when he is out) ------------
    v_c = np.zeros((J, J))
    v_t = np.zeros((J, J))
    notes: dict[str, list[str]] = {pid: [] for pid in ids}
    base_c, base_t = carry_full.copy(), target_full.copy()
    for x in range(J):
        r = sh.iloc[x]
        a, pp = float(r["absent_frac"]), float(r["play_prob"])
        if pp >= 1.0 and a <= 0:
            continue
        for kind, full, v, base, cols in (("carry", carry_full, v_c, base_c, ("carries_d", "team_dr")),
                                          ("target", target_full, v_t, base_t, ("targets", "team_tgt"))):
            s_x = float(r[f"{kind}_share"])
            if s_x < 0.005:
                continue
            mates = [i for i in range(J) if i != x and sh.iloc[i]["position"] != "QB"]
            if not mates:
                continue
            if r["position"] == "QB":
                # the replacement QB's own designed-run rate is modelled directly, so the
                # absent QB's share is spread pro rata over the non-QB ball carriers
                tot = float(sh.iloc[mates][f"{kind}_share"].sum())
                w = {ids[i]: float(sh.iloc[i][f"{kind}_share"]) / tot for i in mates} if tot else {}
                how = "QB"
            else:
                w, how = inj_mod.with_without_weights(pg_r, team, r["player_id"],
                                                      [ids[i] for i in mates], cols, {}, cfg.season)
                if not w:
                    w = inj_mod.fallback_weights(r["position"], sh.iloc[mates], f"{kind}_share")
            for pid, wt in w.items():
                if pid in ids and wt > 0:
                    v[x, ids.index(pid)] = wt
            if v[x].sum() > 0:
                v[x] /= v[x].sum()
            # undo shares teammates already absorbed during X's recent absences
            if a > 0:
                base -= a * np.outer(v[x], full[x])
            # net change vs the recent window (absences already absorbed show no change)
            net = (1 - pp) - a
            if abs(net) * s_x >= cfg.min_share_to_redistribute:
                for i in np.nonzero(v[x])[0]:
                    gain = net * s_x * v[x, i]
                    if abs(gain) >= 0.01:
                        verb = "out" if net > 0 else "back"
                        notes[ids[i]].append(f"{gain:+.0%} {kind}: {r['name']} {verb} "
                                             f"(p={pp:.0%}, {how})")
    base_c = np.clip(base_c, 0, None)
    base_t = np.clip(base_t, 0, None)

    # ---- catch rate with QB adjustment ---------------------------------------------------
    cpoe_adj = 0.0
    if qb is not None:
        cpoe_adj = 0.5 * (float(cpoe.get(qb, 0.0)) - team_recent_cpoe(p_r, team))
    lg_cr = 0.66
    cr = sh["player_id"].map(catch["catch_rate"]).fillna(
        sh["position"].map({"RB": 0.78, "FB": 0.78, "TE": 0.70, "WR": 0.62}).fillna(lg_cr))
    sh["catch_rate"] = np.clip(cr + cpoe_adj, 0.3, 0.92)

    # ---- QB scramble rate (opponent pressure scaled) ----------------------------------------
    qb_row = sh.iloc[qb_index] if qb_index is not None else None
    scr = scramble_rate(qb_row, sm.lg_scramble_rate, cfg,
                        career["scramble_rate"] if career else None)
    scr_mult = float(pressure.loc[opp, "scramble_mult"]) if opp in pressure.index else 1.0
    scr *= scr_mult

    # ---- RB roles / rotation -> carry dispersion ----------------------------------------
    rb_ids = sh.loc[sh["position"].isin(["RB", "FB"]) & (sh["play_prob"] > 0), "player_id"].tolist()
    roles = rb_roles(p_r, team, rb_ids) if rb_ids else pd.DataFrame()
    rot = rotation_index(roles) if len(roles) else 0.0
    a_c = alpha_c * (1 - 0.5 * rot)

    sh["carry_last"] = sh["carry_share_last"]
    sh["target_last"] = sh["target_share_last"]
    sh["inj_note"] = [", ".join(notes[pid]) for pid in ids]
    players = sh[["player_id", "name", "position", "play_prob", "catch_rate", "carry_share",
                  "target_share", "carry_last", "target_last", "snap_share", "inj_note"]].copy()
    drivers = {"qb": sh.iloc[qb_index]["name"] if qb_index is not None else None,
               "qb_scramble_rate": round(scr, 4), "opp_scramble_mult": round(scr_mult, 3),
               "rb_rotation": round(rot, 2), "cpoe_adj": round(cpoe_adj, 3)}
    if qb is not None:
        drivers.update({f"qb_{k}": round(v, 2) for k, v in designed_run_profile(p_r, qb).items()})
        if career:
            drivers.update({"qb_prior_starts": career["starts"],
                            "qb_prior_scramble": round(career["scramble_rate"], 4),
                            "qb_prior_designed": round(career["designed_share"], 4)})
    ti = TeamInputs(spec=spec, players=players, carry_states=base_c, target_states=base_t,
                    carry_full=carry_full, target_full=target_full, v_carry=v_c, v_target=v_t,
                    scramble_rate=scr, qb_index=qb_index, alpha_carries=a_c, alpha_targets=alpha_t,
                    drivers=drivers, qb_scramble_frac=qb_fracs[0], qb_kneel_frac=qb_fracs[1])
    return ti, roles
