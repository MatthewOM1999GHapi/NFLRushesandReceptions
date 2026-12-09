"""Player-game usage table and recency-weighted, shrunk carry / target shares.

Shares are measured over the games a player was *active*, so they read as "share when he
plays". Absences are handled by features.injuries (historical with/without redistribution).

Carry share  = designed (non-scramble, non-kneel) rushes / team designed rushes. QB designed
               runs live in the same pool, so QB carries reduce RB carries automatically.
Target share = player targets / team targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from features.situational import STATES, game_state, team_game_order

SHARE_KINDS = {"carry": ("carries_d", "team_dr"), "target": ("targets", "team_tgt")}


def _counts(df: pd.DataFrame, id_col: str, name: str, team_level: bool = False) -> pd.DataFrame:
    keys = ["game_id", "posteam"] + ([] if team_level else [id_col])
    g = df.groupby(keys)
    out = g.size().rename(name).to_frame()
    st = df.groupby(keys + ["state"]).size().unstack("state", fill_value=0)
    st = st.reindex(columns=list(STATES), fill_value=0).add_prefix(f"{name}_")
    return out.join(st).reset_index()


def player_game_table(p: pd.DataFrame, snaps: pd.DataFrame, rosters: pd.DataFrame,
                      sched: pd.DataFrame) -> pd.DataFrame:
    p = p[p["posteam"].notna()].copy()
    p["state"] = game_state(p["score_differential"].fillna(0))

    dr = p[p["is_designed_run"] & p["rusher_player_id"].notna()]
    tg = p[p["is_target"]]
    car = _counts(dr, "rusher_player_id", "carries_d").rename(columns={"rusher_player_id": "player_id"})
    tgt = _counts(tg, "receiver_player_id", "targets").rename(columns={"receiver_player_id": "player_id"})
    rec = (tg[tg["complete_pass"].eq(1)].groupby(["game_id", "posteam", "receiver_player_id"]).size()
           .rename("receptions").reset_index().rename(columns={"receiver_player_id": "player_id"}))
    ay = (tg.groupby(["game_id", "posteam", "receiver_player_id"])["air_yards"].agg(["sum", "count"])
          .rename(columns={"sum": "air_yards", "count": "air_n"}).reset_index()
          .rename(columns={"receiver_player_id": "player_id"}))
    scr = (p[p["is_scramble"]].groupby(["game_id", "posteam", "rusher_player_id"]).size()
           .rename("scrambles").reset_index().rename(columns={"rusher_player_id": "player_id"}))
    kn = (p[p["is_kneel"]].groupby(["game_id", "posteam", "rusher_player_id"]).size()
          .rename("kneels").reset_index().rename(columns={"rusher_player_id": "player_id"}))
    db = (p[p["is_dropback"] & p["passer_player_id"].notna()]
          .groupby(["game_id", "posteam", "passer_player_id"]).size().rename("dropbacks").reset_index()
          .rename(columns={"passer_player_id": "player_id"}))
    # scrambles carry the QB as rusher, not passer
    db_scr = (p[p["is_scramble"] & p["passer_player_id"].isna()]
              .groupby(["game_id", "posteam", "rusher_player_id"]).size().rename("dropbacks_scr")
              .reset_index().rename(columns={"rusher_player_id": "player_id"}))

    keys = ["game_id", "posteam", "player_id"]
    pg = car
    for f in (tgt, rec, ay, scr, kn, db, db_scr):
        pg = pg.merge(f, on=keys, how="outer")

    # snap counts (pfr id -> gsis id)
    idmap = (rosters[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
             .set_index("pfr_id")["gsis_id"])
    sn = snaps[snaps["offense_snaps"].fillna(0) > 0].copy()
    sn["player_id"] = sn["pfr_player_id"].map(idmap)
    sn = sn.dropna(subset=["player_id"]).rename(columns={"team": "posteam"})
    sn = sn[["game_id", "posteam", "player_id", "offense_pct", "offense_snaps"]]
    sn = sn.drop_duplicates(["game_id", "player_id"])
    pg = pg.merge(sn, on=keys, how="outer")

    count_cols = [c for c in pg.columns if c not in keys + ["offense_pct", "offense_snaps", "air_yards"]]
    pg[count_cols] = pg[count_cols].fillna(0)
    pg["dropbacks"] = pg["dropbacks"] + pg.pop("dropbacks_scr")
    pg["offense_pct"] = pg["offense_pct"].fillna(0)

    team_dr = _counts(dr, "", "team_dr", team_level=True)
    team_tg = _counts(tg, "", "team_tgt", team_level=True)
    pg = pg.merge(team_dr, on=["game_id", "posteam"], how="left").merge(
        team_tg, on=["game_id", "posteam"], how="left")
    pg = pg.rename(columns={"posteam": "team"})
    pg = pg.merge(sched[["game_id", "season", "week"]], on="game_id", how="left")

    # player meta: most recent roster row
    meta = (rosters.sort_values(["season", "week"]).drop_duplicates("gsis_id", keep="last")
            [["gsis_id", "full_name", "position"]].rename(columns={"gsis_id": "player_id",
                                                                   "full_name": "name"}))
    pg = pg.merge(meta, on="player_id", how="left")
    pg = pg[pg["team_dr"].notna()]  # drop games without pbp (e.g. not yet loaded)
    return pg


def league_snap_ratios(pg: pd.DataFrame) -> dict:
    """Share per unit of snap share, by position (prior for low-sample players)."""
    out = {}
    for kind, (num, den) in SHARE_KINDS.items():
        d = pg[pg["offense_pct"] > 0]
        share = d[num] / d[den].replace(0, np.nan)
        r = (share.groupby(d["position"]).sum() / d["offense_pct"].groupby(d["position"]).sum())
        out[kind] = r.fillna(0).to_dict()
    return out


def team_window(team_games: pd.DataFrame, team: str, n: int) -> pd.DataFrame:
    tgm = team_games[team_games["team"] == team].copy()
    tgm["ord"] = team_game_order(tgm)
    return tgm[tgm["ord"] < n]


def player_shares(pg: pd.DataFrame, team_games: pd.DataFrame, team: str, cfg: Config,
                  ratios: dict, reset_after: tuple[int, int] | None = None) -> pd.DataFrame:
    """Shares for every player who has been active for `team` (current + prior season).

    Weights use the TEAM's game order, so a missed game does not make older games 'recent'.
    Returns one row per player with overall and per-game-state shares, snap share, and the
    absence fraction over the team's recent window (used to undo already-absorbed absences).
    """
    tgm = team_games[team_games["team"] == team].copy()
    tgm["ord"] = team_game_order(tgm)
    if reset_after is not None:  # play-caller change: drop earlier games if enough remain
        key = tgm["season"] * 100 + tgm["week"]
        after = tgm[key >= reset_after[0] * 100 + reset_after[1]]
        if len(after) >= 3:
            tgm = after
            tgm["ord"] = team_game_order(tgm)
    tgm["w"] = np.power(0.5, tgm["ord"] / cfg.player_half_life_games) * np.where(
        tgm["season"] < cfg.season, cfg.prior_season_weight, 1.0)
    window_ids = set(tgm.loc[tgm["ord"] < cfg.player_max_games, "game_id"])
    wmap = tgm.set_index("game_id")["w"]
    mean_dr = tgm["designed_runs"].mean()
    mean_tg = tgm["targets"].mean()

    d = pg[(pg["team"] == team) & pg["game_id"].isin(wmap.index)].copy()
    d["active"] = (d["offense_pct"] > 0) | (d["carries_d"] + d["targets"] + d["dropbacks"] > 0)
    d = d[d["active"]]
    d["w"] = d["game_id"].map(wmap)
    d["ord"] = d["game_id"].map(tgm.set_index("game_id")["ord"])
    d_all = d.copy()   # every active game: absences are measured against these
    # QBs: rushing rates from starts only, when the QB has any in the window (a 10% relief
    # cameo says little about how much he runs as the starter)
    if cfg.qb_starts_only:
        is_qb = d["position"].eq("QB")
        start = (d["offense_pct"].fillna(0) >= cfg.qb_start_snap_pct) | (d["dropbacks"] >= cfg.qb_start_dropbacks)
        has_start = d[is_qb & start].groupby("player_id").size()
        drop = is_qb & ~start & d["player_id"].isin(has_start.index)
        d = d[~drop]
    # QBs: longer memory (designed-run / scramble rates are stable)
    is_qb = d["position"].eq("QB")
    season_f = np.where(d["season"] < cfg.season, cfg.prior_season_weight, 1.0)
    d.loc[is_qb, "w"] = (np.power(0.5, d.loc[is_qb, "ord"] / cfg.qb_half_life_games) * season_f[is_qb.to_numpy()])
    # each player's last N active games with this team
    d["pord"] = d.groupby("player_id")["ord"].rank(method="first")
    d = d[d["pord"] <= np.where(is_qb, cfg.qb_max_games, cfg.player_max_games)]

    rows = []
    win = tgm[tgm["game_id"].isin(window_ids)]
    for pid, g in d.groupby("player_id"):
        w = g["w"].to_numpy()
        pos = g["position"].iloc[-1]
        snap = float(np.sum(w * g["offense_pct"]) / w.sum())
        row = {"player_id": pid, "name": g["name"].iloc[-1], "position": pos, "team": team,
               "games": int(len(g)), "last_ord": int(g["ord"].min()), "snap_share": snap,
               "w_sum": float(w.sum())}
        for kind, (num, den) in SHARE_KINDS.items():
            mean_den = mean_dr if kind == "carry" else mean_tg
            prior = min(0.95, snap * ratios[kind].get(pos, 0.0))
            k = cfg.shrink_share_games * mean_den
            num_s, den_s = float(np.sum(w * g[num])), float(np.sum(w * g[den]))
            overall = (num_s + k * prior) / (den_s + k)
            row[f"{kind}_share"] = overall
            ks = cfg.shrink_state_share_att
            for s in STATES:
                ns, dsn = float(np.sum(w * g[f"{num}_{s}"])), float(np.sum(w * g[f"{den}_{s}"]))
                row[f"{kind}_share_{s}"] = (ns + ks * overall) / (dsn + ks)
            last = g.sort_values("ord").iloc[0]
            row[f"{kind}_share_last"] = float(last[num] / last[den]) if last[den] else 0.0
            if cfg.role_recent_weight > 0 and pos != "QB":
                rec = g.sort_values("ord").head(cfg.role_recent_games)
                rden = float(rec[den].sum())
                if rden >= cfg.role_recent_min_den:
                    recent = float(rec[num].sum()) / rden
                    if abs(recent - overall) >= cfg.role_change_min:
                        new = overall + cfg.role_recent_weight * (recent - overall)
                        f = new / overall if overall > 0 else 1.0
                        row[f"{kind}_share"] = new
                        for s in STATES:
                            row[f"{kind}_share_{s}"] = min(0.95, row[f"{kind}_share_{s}"] * f) if overall > 0 else new
                        row[f"{kind}_role_change"] = round(recent - overall, 3)
        # absence fraction in the team window since the player's first game with the team
        ga = d_all[d_all["player_id"] == pid]
        first_key = (ga["season"] * 100 + ga["week"]).min()
        span = win[(win["season"] * 100 + win["week"]) >= first_key]
        if len(span):
            missed = ~span["game_id"].isin(set(ga["game_id"]))
            row["absent_frac"] = float(span.loc[missed, "w"].sum() / span["w"].sum())
            row["missed_last"] = bool(missed[span["ord"] == span["ord"].min()].any())
        else:
            row["absent_frac"], row["missed_last"] = 1.0, True
        # QB-specific
        row["dropbacks_w"] = float(np.sum(w * g["dropbacks"]))
        row["scrambles_w"] = float(np.sum(w * g["scrambles"]))
        row["dropbacks_pg"] = float(np.sum(w * g["dropbacks"]) / w.sum())
        row["dropbacks_n"] = float(g["dropbacks"].sum())
        rows.append(row)
    return pd.DataFrame(rows)
