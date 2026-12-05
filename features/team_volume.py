"""Team volume: neutral pace, PROE, game-script relationships, kneel-downs.

Sign convention (nflverse schedules): ``spread_line`` > 0 means the HOME team is favored by
that many points, so expected home margin = +spread_line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import Config
from features.situational import STATES, game_state, neutral_mask, recency_weights, team_game_order

MARGIN_BINS = np.array([-60, -21, -14, -7, -3, 3, 7, 14, 21, 60])


def implied_totals(total: float, spread: float) -> tuple[float, float]:
    """(home, away) implied team totals from total and nflverse spread (home favored if > 0)."""
    return (total + spread) / 2.0, (total - spread) / 2.0


# ---------------------------------------------------------------------------------------
# Team-game table
# ---------------------------------------------------------------------------------------

def team_game_table(p: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, offense team) with volume, script and neutral-situation stats."""
    off = p[p["posteam"].notna()].copy()
    off["team"] = off["posteam"]
    neu = neutral_mask(off)
    off["neutral"] = neu
    off["dpass"] = off["is_dropback"].astype(float)
    off["pass_minus_x"] = np.where(neu & off["xpass"].notna(), off["dpass"] - off["xpass"], np.nan)
    off["state"] = game_state(off["score_differential"].fillna(0))

    # seconds per play in neutral situations (consecutive plays within a drive)
    off = off.sort_values(["game_id", "play_id"])
    plays = off[off["is_play"]].copy()
    plays["next_gsr"] = plays.groupby(["game_id", "drive"])["game_seconds_remaining"].shift(-1)
    plays["sec"] = plays["game_seconds_remaining"] - plays["next_gsr"]
    plays["sec"] = plays["sec"].where(plays["neutral"] & plays["sec"].between(1, 60))

    g = plays.groupby(["game_id", "team"])
    tg = pd.DataFrame({
        "plays": g.size(),
        "dropbacks": g["is_dropback"].sum(),
        "designed_runs": g["is_designed_run"].sum(),
        "scrambles": g["is_scramble"].sum(),
        "sacks": g["is_sack"].sum(),
        "throws": g["is_throw"].sum(),
        "targets": g["is_target"].sum(),
        "neutral_n": g["neutral"].sum(),
        "neutral_pass": g["pass_minus_x"].apply(lambda s: s.notna().sum()),
        "proe_sum": g["pass_minus_x"].sum(),
        "sec_sum": g["sec"].sum(),
        "sec_n": g["sec"].count(),
    })
    kn = off[off["is_kneel"]].groupby(["game_id", "team"]).size().rename("kneels")
    tg = tg.join(kn).fillna({"kneels": 0}).reset_index()

    # state mix of designed runs and targets (for the RB/receiver game-state shares)
    for kind, flag in (("run", "is_designed_run"), ("tgt", "is_target")):
        sub = off[off[flag]]
        mix = sub.groupby(["game_id", "team"])["state"].value_counts(normalize=True).unstack(fill_value=0)
        mix = mix.reindex(columns=list(STATES), fill_value=0).add_prefix(f"{kind}_frac_").reset_index()
        tg = tg.merge(mix, on=["game_id", "team"], how="left")

    s = sched[["game_id", "season", "week", "home_team", "away_team", "result", "spread_line",
               "total_line", "roof", "wind"]]
    tg = tg.merge(s, on="game_id", how="left")
    home = tg["team"].eq(tg["home_team"])
    tg["opp"] = np.where(home, tg["away_team"], tg["home_team"])
    tg["is_home"] = home
    tg["margin"] = np.where(home, tg["result"], -tg["result"])
    tg["exp_margin"] = np.where(home, tg["spread_line"], -tg["spread_line"])
    tg["itt"] = (tg["total_line"] + tg["exp_margin"]) / 2.0
    return tg


# ---------------------------------------------------------------------------------------
# League script model (fit on history)
# ---------------------------------------------------------------------------------------

@dataclass
class ScriptModel:
    plays_coef: np.ndarray          # [1, itt_dev, margin, |margin|]
    plays_sd: float
    db_coef: np.ndarray             # [1, itt_dev, margin]
    db_sd: float
    itt_mean: float
    kneel_x: np.ndarray
    kneel_y: np.ndarray
    state_x: np.ndarray
    state_run: np.ndarray           # (bins, 3)
    state_tgt: np.ndarray
    lg_neutral_spp: float
    lg_plays: float
    lg_scramble_rate: float
    lg_sack_rate: float
    lg_target_per_throw: float
    meta: dict = field(default_factory=dict)

    @staticmethod
    def _clip(m):
        return np.clip(m, -35, 35)

    def plays(self, itt: float | np.ndarray, margin: np.ndarray) -> np.ndarray:
        m = self._clip(margin)
        c = self.plays_coef
        return c[0] + c[1] * (itt - self.itt_mean) + c[2] * m + c[3] * np.abs(m)

    def db_rate(self, itt: float | np.ndarray, margin: np.ndarray) -> np.ndarray:
        m = self._clip(margin)
        c = self.db_coef
        return c[0] + c[1] * (itt - self.itt_mean) + c[2] * m

    def kneels(self, margin: np.ndarray) -> np.ndarray:
        return np.interp(margin, self.kneel_x, self.kneel_y)

    def state_weights(self, margin: np.ndarray, kind: str) -> np.ndarray:
        tab = self.state_run if kind == "run" else self.state_tgt
        out = np.stack([np.interp(margin, self.state_x, tab[:, j]) for j in range(3)], axis=-1)
        return out / out.sum(axis=-1, keepdims=True)


def fit_script_model(tg: pd.DataFrame) -> ScriptModel:
    d = tg.dropna(subset=["margin", "itt"]).copy()
    itt_mean = float(d["itt"].mean())
    m = d["margin"].clip(-35, 35)
    X = np.column_stack([np.ones(len(d)), d["itt"] - itt_mean, m, m.abs()])
    pc, *_ = np.linalg.lstsq(X, d["plays"].to_numpy(float), rcond=None)
    p_sd = float(np.std(d["plays"] - X @ pc))

    db = d["dropbacks"] / d["plays"]
    Xd = X[:, :3]
    w = d["plays"].to_numpy(float)
    dc, *_ = np.linalg.lstsq(Xd * np.sqrt(w)[:, None], db.to_numpy(float) * np.sqrt(w), rcond=None)
    db_resid = db - Xd @ dc
    # excess game-level SD beyond binomial noise
    binom_var = float(np.mean(db * (1 - db) / d["plays"]))
    db_sd = float(np.sqrt(max(np.var(db_resid) - binom_var, 1e-5)))

    bins = pd.cut(d["margin"], MARGIN_BINS)
    centers = d.groupby(bins, observed=True)["margin"].mean()
    kneel = d.groupby(bins, observed=True)["kneels"].mean()
    run_cols = [f"run_frac_{s}" for s in STATES]
    tgt_cols = [f"tgt_frac_{s}" for s in STATES]
    srun = d.groupby(bins, observed=True)[run_cols].mean().fillna(1 / 3)
    stgt = d.groupby(bins, observed=True)[tgt_cols].mean().fillna(1 / 3)

    spp = d["sec_sum"].sum() / d["sec_n"].sum()
    return ScriptModel(
        plays_coef=pc, plays_sd=p_sd, db_coef=dc, db_sd=db_sd, itt_mean=itt_mean,
        kneel_x=centers.to_numpy(), kneel_y=kneel.to_numpy(),
        state_x=centers.to_numpy(), state_run=srun.to_numpy(), state_tgt=stgt.to_numpy(),
        lg_neutral_spp=float(spp), lg_plays=float(d["plays"].mean()),
        lg_scramble_rate=float(d["scrambles"].sum() / d["dropbacks"].sum()),
        lg_sack_rate=float(d["sacks"].sum() / (d["dropbacks"] - d["scrambles"]).sum()),
        lg_target_per_throw=float(d["targets"].sum() / d["throws"].sum()),
        meta={"n_team_games": int(len(d))},
    )


# ---------------------------------------------------------------------------------------
# Team profiles (as of a date; caller passes only completed games before the target game)
# ---------------------------------------------------------------------------------------

def team_profiles(tg: pd.DataFrame, sm: ScriptModel, cfg: Config, reset_week: dict | None = None
                  ) -> pd.DataFrame:
    """Recency-weighted, shrunk offensive and defensive team tendencies.

    tg: team-game rows for the current and previous season (completed games only).
    reset_week: {team: (season, week)} play-caller change; earlier games for that team's
    offense are dropped (only when the team has >= 3 games since).
    """
    reset_week = reset_week or {}
    tg = tg.copy()
    tg["plays_fit"] = sm.plays(tg["itt"].to_numpy(), tg["margin"].to_numpy())
    tg["plays_resid"] = tg["plays"] - tg["plays_fit"]

    def weighted(df: pd.DataFrame, key: str) -> pd.DataFrame:
        df = df.copy()
        df["ord"] = team_game_order(df, key)
        df["w"] = recency_weights(df["ord"], cfg.team_half_life_games, df["season"], cfg.season,
                                  cfg.prior_season_weight)
        return df

    off = tg.copy()
    if reset_week:
        keep = []
        for t, grp in off.groupby("team"):
            if t in reset_week:
                s, w = reset_week[t]
                after = grp[(grp["season"] * 100 + grp["week"]) >= s * 100 + w]
                grp = after if len(after) >= 3 else grp
            keep.append(grp)
        off = pd.concat(keep)
    off = weighted(off, "team")
    dfn = weighted(tg, "opp")

    rows = []
    k_pl, k_pr = cfg.shrink_team_plays, cfg.shrink_team_proe
    for team in sorted(set(tg["team"]) | set(tg["opp"])):
        o = off[off["team"] == team]
        d = dfn[dfn["opp"] == team]
        wo, wd = o["w"].to_numpy(), d["w"].to_numpy()
        # neutral PROE (pass - xpass), shrunk toward 0 by pseudo neutral plays
        proe = (wo * o["proe_sum"]).sum() / ((wo * o["neutral_pass"]).sum() + k_pr)
        proe_allowed = (wd * d["proe_sum"]).sum() / ((wd * d["neutral_pass"]).sum() + k_pr)
        # neutral seconds per play, shrunk toward league
        spp = ((wo * o["sec_sum"]).sum() + 60 * sm.lg_neutral_spp) / ((wo * o["sec_n"]).sum() + 60)
        def_spp = ((wd * d["sec_sum"]).sum() + 60 * sm.lg_neutral_spp) / ((wd * d["sec_n"]).sum() + 60)
        plays_resid = (wo * o["plays_resid"]).sum() / (wo.sum() + k_pl)
        plays_allowed_resid = (wd * d["plays_resid"]).sum() / (wd.sum() + k_pl)
        rows.append({
            "team": team,
            "games": len(o),
            "neutral_proe": proe,
            "proe_allowed": proe_allowed,
            "neutral_spp": spp,
            "def_neutral_spp": def_spp,
            "pace_plays_dev": sm.lg_plays * (sm.lg_neutral_spp / spp - 1),
            "plays_resid": plays_resid,
            "plays_allowed_resid": plays_allowed_resid,
            "sack_rate": _ratio(o, "sacks", wo, sm.lg_sack_rate, 120, denom=o["dropbacks"] - o["scrambles"]),
            "sack_rate_allowed": _ratio(d, "sacks", wd, sm.lg_sack_rate, 120,
                                        denom=d["dropbacks"] - d["scrambles"]),
            "target_per_throw": _ratio(o, "targets", wo, sm.lg_target_per_throw, 150, denom=o["throws"]),
        })
    return pd.DataFrame(rows).set_index("team")


def _ratio(df, num, w, prior, k, denom):
    n = (w * denom.to_numpy(float)).sum()
    return float(((w * df[num].to_numpy(float)).sum() + k * prior) / (n + k))


# ---------------------------------------------------------------------------------------
# Game-level team projection inputs
# ---------------------------------------------------------------------------------------

@dataclass
class TeamGameSpec:
    team: str
    opp: str
    is_home: bool
    itt: float
    exp_margin: float
    plays_adj: float          # added to script-model plays
    db_adj: float             # added to script-model dropback rate
    sack_rate: float
    target_per_throw: float
    drivers: dict = field(default_factory=dict)


def wind_adjustment(roof: str | None, wind: float | None, cfg: Config) -> float:
    if roof not in ("outdoors", "open") or wind is None or np.isnan(wind):
        return 0.0
    over = max(0.0, float(wind) - cfg.wind_threshold_mph)
    return -min(cfg.wind_max_effect, over * cfg.wind_pass_rate_per_mph)


def team_game_spec(team: str, opp: str, is_home: bool, game: pd.Series, prof: pd.DataFrame,
                   cfg: Config, matchup: dict | None = None, lg_plays: float = 63.0) -> TeamGameSpec:
    total, spread = float(game["total_line"]), float(game["spread_line"])
    h_itt, a_itt = implied_totals(total, spread)
    itt = h_itt if is_home else a_itt
    exp_margin = spread if is_home else -spread
    tp, op = prof.loc[team], prof.loc[opp]
    pace = cfg.pace_weight_own * tp["pace_plays_dev"] + cfg.pace_weight_opp * op["pace_plays_dev"]
    plays_adj = pace + 0.5 * op["plays_allowed_resid"]
    wind = wind_adjustment(game.get("roof"), game.get("wind"), cfg)
    db_adj = tp["neutral_proe"] + cfg.opp_proe_weight * op["proe_allowed"] + wind
    matchup = matchup or {}
    plays_mult = matchup.get("plays_mult", 1.0)
    db_adj += matchup.get("db_shift", 0.0)
    sack = 0.5 * tp["sack_rate"] + 0.5 * op["sack_rate_allowed"]
    return TeamGameSpec(
        team=team, opp=opp, is_home=is_home, itt=itt, exp_margin=exp_margin,
        plays_adj=plays_adj + (plays_mult - 1.0) * lg_plays, db_adj=db_adj, sack_rate=sack,
        target_per_throw=tp["target_per_throw"],
        drivers={
            "itt": round(itt, 1), "exp_margin": round(exp_margin, 1),
            "proe": round(tp["neutral_proe"], 3), "opp_proe_allowed": round(op["proe_allowed"], 3),
            "pace_plays": round(pace, 1), "wind_adj": round(wind, 3),
            "matchup_plays_mult": round(plays_mult, 3),
        },
    )
