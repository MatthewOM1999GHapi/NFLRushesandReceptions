"""Grade a week's bet365 lines: python grade_week.py --week 13 [--season 2026] [--stake card|all]

Reads the priced snapshot run_week.py saved before kickoff (bets/week{N}_priced.csv; falls back
to bets/week{N}_priced_replay.csv from a --include-played replay), grades each line at 1u on the
model's side against nflverse box scores, and reports record, P/L and ROI by market, side, EV
tier, line size and (when present) the blended card. Graded rows replace that week's rows in
bets/season_log.csv, and the season-to-date summary is printed.

Results: rush_att = official carries (scrambles and kneels included), receptions = receptions.
A player missing from the box score is graded 0 if he played offensive snaps, otherwise void
(bet365 voids player props for non-participants).

Closing-line value: optional lines/bet365_week{N}_close.csv (same columns as the lines file,
prices just before kickoff). Same line: clv = taken odds x closing no-vig probability of our side
- 1 (the EV of the bet if the closing market is right). Line moved: reported as points moved in
our favour (over: close line higher; under: close line lower).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config  # noqa: E402
from model.pricing import no_vig  # noqa: E402
from odds.bet365_csv import read_lines_csv  # noqa: E402
from odds.names import normalize_name, normalize_team  # noqa: E402

EV_TIERS = [-np.inf, 0.0, 0.05, 0.15, np.inf]
EV_LABELS = ["EV < 0", "EV 0-5%", "EV 5-15%", "EV >= 15%"]
LINE_BINS = {"receptions": ([0, 1, 3, 5, np.inf], ["0.5", "1.5-2.5", "3.5-4.5", "5.5+"]),
             "rush_att": ([0, 4, 10, 15, np.inf], ["0.5-3.5", "4.5-9.5", "10.5-14.5", "15.5+"])}


# --- results ------------------------------------------------------------------------------

def load_results(season: int, week: int) -> pd.DataFrame:
    """player_id, name, team, rush_att, receptions, played for every player in the week's games."""
    import nflreadpy as nfl

    st = nfl.load_player_stats([season]).to_pandas()
    st = st[(st["week"] == week) & (st["season_type"] == "REG")]
    st = st.rename(columns={"player_display_name": "name", "carries": "rush_att"})
    st = st[["player_id", "name", "team", "rush_att", "receptions"]].assign(played=True)
    sn = nfl.load_snap_counts([season]).to_pandas()
    sn = sn[(sn["week"] == week) & (sn["offense_snaps"].fillna(0) > 0)]
    return combine_results(st, sn)


def combine_results(stats: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Players with offensive snaps but no box-score line get 0 / 0 (they played)."""
    k = stats["name"].map(normalize_name) + "|" + stats["team"].map(normalize_team)
    s = snaps.assign(key=snaps["player"].map(normalize_name) + "|" + snaps["team"].map(normalize_team))
    s = s[~s["key"].isin(set(k))].drop_duplicates("key")
    zero = pd.DataFrame({"player_id": None, "name": s["player"], "team": s["team"].map(normalize_team),
                         "rush_att": 0, "receptions": 0, "played": True})
    return pd.concat([stats, zero], ignore_index=True)


def attach_results(bets: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Join on player_id, else normalised name + team; unmatched -> void."""
    b = bets.copy()
    by_id = res.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")
    key = res["name"].map(normalize_name) + "|" + res["team"].map(normalize_team)
    by_key = res.assign(key=key).drop_duplicates("key").set_index("key")
    actual = []
    for r in b.itertuples(index=False):
        row = None
        pid = getattr(r, "player_id", None)
        if isinstance(pid, str) and pid in by_id.index:
            row = by_id.loc[pid]
        else:
            k = normalize_name(r.player) + "|" + normalize_team(r.team)
            if k in by_key.index:
                row = by_key.loc[k]
        actual.append(float(row[r.market]) if row is not None else np.nan)
    b["actual"] = actual
    # team with no box score yet: game not played (e.g. MNF when grading on Monday)
    b["pending"] = ~b["team"].map(normalize_team).isin(set(res["team"].map(normalize_team)))
    return b


def grade(b: pd.DataFrame) -> pd.DataFrame:
    """Adds result (win / loss / push / void), units (1u on ``side``) and hit_over."""
    b = b.copy()
    a, ln = b["actual"], b["line"]
    over = np.where(a > ln, "over", np.where(a < ln, "under", "push"))
    b["outcome"] = np.where(a.isna(), "void", over)
    if "pending" in b:
        b["outcome"] = np.where(b["pending"], "pending", b["outcome"])
    odds = np.where(b["side"] == "over", b["over_odds"], b["under_odds"])
    b["taken_odds"] = odds
    b["result"] = np.select([b["outcome"].isin(["void", "push", "pending"]), b["outcome"] == b["side"]],
                            [b["outcome"], "win"], "loss")
    b["units"] = np.select([b["result"] == "win", b["result"] == "loss"], [odds - 1.0, -1.0], 0.0)
    # by how much the bet cleared (+) or missed (-) its line, in carries / catches
    b["margin"] = np.where(b["side"] == "over", a - ln, ln - a)
    b["by_one"] = b["result"].isin(["win", "loss"]) & ((a - ln).abs() <= 0.5)
    return b


# --- closing line value -------------------------------------------------------------------

def add_clv(b: pd.DataFrame, close: pd.DataFrame | None) -> pd.DataFrame:
    b = b.copy()
    b["close_line"] = np.nan
    b["close_novig_side"] = np.nan
    b["clv"] = np.nan
    b["line_move"] = np.nan
    if close is None or close.empty:
        return b
    c = close.copy()
    c["key"] = c["player"].map(normalize_name) + "|" + c["team"].map(normalize_team) + "|" + c["market"]
    c = c.drop_duplicates("key", keep="last").set_index("key")
    for i, r in b.iterrows():
        k = normalize_name(r["player"]) + "|" + normalize_team(r["team"]) + "|" + r["market"]
        if k not in c.index:
            continue
        cr = c.loc[k]
        nv_o, nv_u = no_vig(float(cr["over_odds"]), float(cr["under_odds"]))
        b.at[i, "close_line"] = cr["line"]
        sign = 1 if r["side"] == "over" else -1
        b.at[i, "line_move"] = sign * (float(cr["line"]) - float(r["line"]))
        if float(cr["line"]) == float(r["line"]):
            p = nv_o if r["side"] == "over" else nv_u
            b.at[i, "close_novig_side"] = p
            b.at[i, "clv"] = r["taken_odds"] * p - 1.0
    return b


# --- summaries ----------------------------------------------------------------------------

def summarize(b: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    g = b[~b["result"].isin(["void", "pending"])]
    groups = [("All", g)] if by is None else [(k, d) for k, d in g.groupby(by, observed=True)]
    rows = []
    for k, d in groups:
        n = len(d)
        w, l, p = (d["result"] == "win").sum(), (d["result"] == "loss").sum(), (d["result"] == "push").sum()
        pl = d["units"].sum()
        clv = d["clv"] if "clv" in d else pd.Series(dtype=float)
        rows.append({"group": k, "bets": n, "record": f"{w}-{l}" + (f"-{p}" if p else ""),
                     "exp_wins": round(float(d["p_side"].sum()), 1) if "p_side" in d else np.nan,
                     "pl_u": round(pl, 2), "roi": round(pl / n, 3) if n else np.nan,
                     "avg_clv": round(clv.mean(), 3) if clv.notna().any() else np.nan,
                     "clv_n": int(clv.notna().sum())})
    return pd.DataFrame(rows)


def add_groups(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    b["ev_tier"] = pd.cut(b["ev"], EV_TIERS, labels=EV_LABELS, right=False)
    if "role" in b:
        b["role_bet"] = np.where(b["ev"] >= 0.03, b["market"] + " " + b["role"].astype(str), None)
    b["line_size"] = ""
    for m, (bins, labels) in LINE_BINS.items():
        sel = b["market"] == m
        b.loc[sel, "line_size"] = m + " " + pd.cut(b.loc[sel, "line"], bins, labels=labels).astype(str)
    return b


def report(b: pd.DataFrame) -> str:
    out = []
    sections = [("All lines", None), ("By market", "market"), ("By side", "side"),
                ("By EV tier", "ev_tier"), ("By line size", "line_size")]
    if "role" in b and b["role"].notna().any():
        sections.append(("By role (model.roles), EV >= 3% only", "role_bet"))
    if "card" in b and b["card"].any():
        sections.insert(1, ("Card (blended bets)", "card"))
    for title, by in sections:
        s = summarize(b, by)
        if s.empty:
            continue
        if by == "card":
            s = s[s["group"] == True]  # noqa: E712
            s["group"] = "card"
        out.append(f"\n{title}\n" + s.to_string(index=False))
    g = b[~b["result"].isin(["void", "pending"])]
    if len(g):
        out.append("\n" + noise_report(g))
    if len(g) and "mean" in g:
        mae_line = (g["line"] - g["actual"]).abs().mean()
        mae_model = (g["mean"] - g["actual"]).abs().mean()
        out.append(f"\nAccuracy (n={len(g)}): MAE line {mae_line:.2f} vs model mean {mae_model:.2f}")
    if b["line_move"].notna().any():
        lm = b["line_move"].dropna()
        out.append(f"Line movement (n={len(lm)}): our way {(lm > 0).sum()}, against {(lm < 0).sum()}, "
                   f"unchanged {(lm == 0).sum()}; same-line CLV avg {b['clv'].mean():+.1%} "
                   f"(n={b['clv'].notna().sum()})")
    pend = b[b["result"] == "pending"]
    if len(pend):
        out.append(f"Pending, no box score in nflverse yet ({len(pend)}): rerun later to grade "
                   + ", ".join(sorted(set(pend["team"]))))
    voids = b[b["result"] == "void"]
    if len(voids):
        out.append(f"Void ({len(voids)}): " + ", ".join(f"{r.player} {r.market}" for r in voids.itertuples()))
    return "\n".join(out)


def noise_report(g: pd.DataFrame) -> str:
    """Results decided by one carry / catch are close to coin flips: show them apart from the
    clear results, and compare wins with what the blended probabilities expected (luck vs edge).
    Judge the model on the expected column and on CLV, not on a week's record."""
    if "margin" not in g:
        g = grade(g)
    lines = ["Noise check (a result within one carry / catch of the line is close to a coin flip):"]
    groups = [("all lines", g)]
    if "card" in g and g["card"].fillna(False).astype(bool).any():
        groups.append(("card", g[g["card"].fillna(False).astype(bool)]))
    for name, d in groups:
        one, clear = d[d["by_one"]], d[~d["by_one"]]
        rec = lambda x: f"{(x['result'] == 'win').sum()}-{(x['result'] == 'loss').sum()}"
        dec = d[d["result"].isin(["win", "loss"])]
        exp_w = float(dec["p_side"].sum()) if "p_side" in dec else np.nan
        exp_u = float(dec["ev"].sum()) if "ev" in dec else np.nan
        lines.append(f"  {name:<9} decided by one: {len(one):>3} ({rec(one)}, {one['units'].sum():+.1f}u)   "
                     f"clear: {len(clear):>3} ({rec(clear)}, {clear['units'].sum():+.1f}u)   "
                     f"wins {(dec['result'] == 'win').sum()} vs expected {exp_w:.1f}, "
                     f"units {dec['units'].sum():+.1f} vs expected {exp_u:+.1f}")
    return "\n".join(lines)


def update_log(log_path: Path, b: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    keep = ["season", "week", "player", "team", "market", "line", "over_odds", "under_odds", "side",
            "taken_odds", "p_side", "p_over_model", "novig_over", "blend_w", "edge", "ev", "card",
            "mean", "actual", "outcome", "result", "units", "margin", "by_one", "role", "close_line", "clv", "line_move", "source"]
    rows = b[b["result"] != "pending"].assign(season=season, week=week)
    rows = rows[[c for c in keep if c in rows.columns]]
    if log_path.exists():
        old = pd.read_csv(log_path)
        old = old[~((old["season"] == season) & (old["week"] == week))]
        rows = pd.concat([old, rows], ignore_index=True)
    rows = rows.sort_values(["season", "week", "market", "player"])
    rows.round(4).to_csv(log_path, index=False)
    return rows


def load_priced(cfg: Config, week: int, path: Path | None) -> tuple[pd.DataFrame, str]:
    cands = [path] if path else [cfg.bets_dir / f"week{week}_priced.csv",
                                 cfg.bets_dir / f"week{week}_priced_replay.csv"]
    for f in cands:
        if f is not None and f.exists():
            return pd.read_csv(f), f.name
    raise SystemExit(f"No priced snapshot for week {week} (looked for {', '.join(map(str, cands))}). "
                     "Run run_week.py before kickoff, or replay with --include-played.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--season", type=int, default=Config.season)
    ap.add_argument("--priced", type=Path, default=None, help="priced snapshot CSV (default bets/)")
    ap.add_argument("--close", type=Path, default=None,
                    help="closing lines CSV (default lines/bet365_week{N}_close.csv if present)")
    ap.add_argument("--no-log", action="store_true", help="do not write bets/season_log.csv")
    ap.add_argument("--log-replay", action="store_true", help="log a replay snapshot anyway")
    args = ap.parse_args(argv)

    cfg = Config(season=args.season)
    priced, source = load_priced(cfg, args.week, args.priced)
    if source.endswith("_replay.csv"):
        print(f"Note: grading the replay snapshot {source} (post-week data); not the prices you bet.")
    cf = args.close or cfg.lines_dir / f"bet365_week{args.week}_close.csv"
    close = read_lines_csv(cf) if cf.exists() else None

    b = priced.copy()
    b["p_side"] = np.where(b["side"] == "over", b["p_over"], b["p_under"])
    b["source"] = source
    if "card" not in b:
        b["card"] = False
    b = grade(attach_results(b, load_results(args.season, args.week)))
    b = add_groups(add_clv(b, close))
    print(f"{args.season} week {args.week}: {len(b)} lines from {source}"
          + (f", closing lines {cf.name}" if close is not None else ", no closing-line file"))
    print(report(b))
    cfg.output_dir.mkdir(exist_ok=True)
    b.round(4).to_csv(cfg.output_dir / f"week{args.week}_graded.csv", index=False)
    if source.endswith("_replay.csv") and not args.log_replay:
        print("\nReplay snapshot: not written to the season log (use --log-replay to force).")
    elif not args.no_log:
        cfg.bets_dir.mkdir(exist_ok=True)
        log = update_log(cfg.bets_dir / "season_log.csv", b, args.season, args.week)
        lg = log[log["season"] == args.season]
        print(f"\nSeason to date ({lg['week'].nunique()} weeks, bets/season_log.csv)")
        print(summarize(lg).to_string(index=False))
        print(noise_report(lg[lg["result"].isin(["win", "loss", "push"])]))
        if "card" in lg and lg["card"].fillna(False).astype(bool).any():
            print(summarize(lg[lg["card"].fillna(False).astype(bool)]).assign(group="card")
                  .to_string(index=False, header=False))
    return b


if __name__ == "__main__":
    main()
