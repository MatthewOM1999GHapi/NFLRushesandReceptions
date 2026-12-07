"""Weekly run: python run_week.py --week 14 [--season 2026] [--refresh] [--sims 20000]

Projects rushing attempts and receptions for every not-yet-played game of the week, prices
the bet365 lines in lines/bet365_week{N}.csv and writes output/week{N}_projections.csv.

FTN charting data: FTN Data via nflverse (CC-BY-SA 4.0).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data  # noqa: E402
from config import Config  # noqa: E402
from features import injuries as inj_mod  # noqa: E402
from model import availability_check as avc  # noqa: E402
from model import calibration as calib  # noqa: E402
from model.booms import boom_table  # noqa: E402
from model.distributions import line_probs  # noqa: E402
from model.pricing import price_line  # noqa: E402
from model.project import Context, project_week  # noqa: E402
from odds.base import get_source  # noqa: E402
from odds.names import match_players  # noqa: E402


def price_week(res, lines: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    proj = res.projections
    if lines.empty:
        return proj.assign(line=np.nan)
    m = match_players(lines, proj[["player_id", "player", "team"]].rename(columns={"player": "name"}))
    unmatched = m[m["player_id"].isna()]
    for _, r in unmatched.iterrows():
        warnings.warn(f"No projection matched odds row: {r['player']} ({r['team']}) {r['market']}")
    cal = calib.load(cfg.cache_dir / "calibration.json")
    if not cal:
        warnings.warn("No cache/calibration.json: using raw (overconfident) probabilities. "
                      "Run backtest.py to fit calibration.")
    out = []
    for _, r in m.dropna(subset=["player_id"]).iterrows():
        x = res.samples.get((r["player_id"], r["market"]))
        if x is None:
            warnings.warn(f"No {r['market']} projection for {r['player']} ({r['team']})")
            continue
        raw_over, raw_under, pp = line_probs(x, float(r["line"]))
        po, pu, pp = calib.calibrate_line(raw_over, raw_under, pp, cal.get(r["market"]))
        pr = price_line(po, pu, pp, float(r["over_odds"]), float(r["under_odds"]), cfg.devig_method,
                        cfg.kelly_fraction, cfg.kelly_cap)
        out.append({"player_id": r["player_id"], "market": r["market"], "line": r["line"],
                    "over_odds": r["over_odds"], "under_odds": r["under_odds"], "book": r["book"],
                    "p_over": po, "p_under": pu, "p_push": pp, "p_over_raw": raw_over, **pr})
    priced = pd.DataFrame(out)
    if priced.empty:
        return proj.assign(line=np.nan)
    return proj.merge(priced, on=["player_id", "market"], how="left")


def drivers_text(r: pd.Series, teams: pd.DataFrame) -> str:
    t = teams[teams["team"] == r["team"]].iloc[0]
    kind = "carry" if r["market"] == "rush_att" else "tgt"
    parts = [f"{kind} share {r['share']:.0%} (last g {r['share_last']:.0%})",
             f"snaps {r['snap_share']:.0%}",
             f"team plays {t['plays']:.1f}, pass rate {t['pass_rate']:.0%} (PROE {t['proe']:+.1%})",
             f"script: exp margin {t['exp_margin']:+.1f}, implied {t['itt']:.1f}"]
    if r["market"] == "rush_att" and r["position"] == "QB":
        parts.append(f"scramble {t['qb_scramble_rate']:.1%} x opp {t['opp_scramble_mult']:.2f}, "
                     f"designed {t.get('qb_designed_pg', 0):.1f}/g, kneels {t['kneels']:.1f}")
    if r["market"] == "receptions":
        parts.append(f"catch {r['catch_rate']:.0%}")
    if abs(t.get("matchup_plays_mult", 1) - 1) > 0.002:
        parts.append(f"matchup plays x{t['matchup_plays_mult']:.3f}")
    if isinstance(r.get("inj_note"), str) and r["inj_note"]:
        parts.append(f"inj: {r['inj_note']}")
    if r["play_prob"] < 1:
        parts.append(f"play prob {r['play_prob']:.0%}")
    return "; ".join(parts)


def availability_step(ctx: Context, res, lines: pd.DataFrame, cfg: Config, args):
    """Compare the model's availability with the book's lines; optionally re-project."""
    if lines.empty:
        return res
    info = avc.injury_info(ctx.inj, args.season, args.week)
    ros = ctx.rosters[(ctx.rosters["season"] == args.season) & (ctx.rosters["week"] <= args.week)]
    flags, sugg = avc.check(res.players, res.projections, lines, info, ros)
    f = cfg.output_dir / f"week{args.week}_availability.csv"
    flags.to_csv(f, index=False)
    if flags.empty:
        print("\nAvailability check: model and book agree on who plays.")
        return res
    print(f"\nAvailability check ({len(flags)} flags, written to {f}):")
    print("\n".join(avc.format_flags(flags)))
    if sugg.empty:
        return res
    sf = cfg.output_dir / f"week{args.week}_overrides_suggested.csv"
    sugg.to_csv(sf, index=False)
    if not args.trust_book:
        print(f"Suggested overrides in {sf}: copy rows to {cfg.lines_dir / f'overrides_week{args.week}.csv'}"
              " or rerun with --trust-book.")
        return res
    merged = avc.merge_overrides(inj_mod.load_overrides(cfg.lines_dir, args.week), sugg)
    print(f"--trust-book: re-projecting with {len(sugg)} suggested overrides ...", flush=True)
    return project_week(ctx, args.season, args.week, live=True, include_played=args.include_played,
                        overrides=merged)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--season", type=int, default=Config.season)
    ap.add_argument("--refresh", action="store_true", help="re-download current-season data")
    ap.add_argument("--sims", type=int, default=Config.n_sims)
    ap.add_argument("--book", default="bet365_csv", help="odds source name")
    ap.add_argument("--lines", type=Path, default=None, help="explicit lines CSV path")
    ap.add_argument("--lines-dir", type=Path, default=None, help="folder with lines / overrides CSVs")
    ap.add_argument("--no-kneels", action="store_true", help="exclude kneel-downs from QB rush props")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--trust-book", action="store_true",
                    help="re-project with the availability check's suggested overrides (a lined "
                         "player the model has out is set active; your overrides file still wins)")
    ap.add_argument("--include-played", action="store_true",
                    help="also project games already played this week, from pre-week data (replay)")
    args = ap.parse_args(argv)

    cfg = Config(season=args.season, n_sims=args.sims,
                 kneels_count_for_prop=not args.no_kneels)
    if args.lines_dir:
        cfg.lines_dir = args.lines_dir
    data.configure(cfg, refresh=args.refresh)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    seasons = sorted(set(cfg.history_seasons) | {args.season - 1, args.season})

    print(f"Loading data for {seasons} ...", flush=True)
    ctx = Context.load(cfg, seasons, live=True)
    print(f"Projecting {args.season} week {args.week} ({cfg.n_sims} sims/game) ...", flush=True)
    res = project_week(ctx, args.season, args.week, live=True, include_played=args.include_played)

    src = get_source(args.book, lines_dir=cfg.lines_dir, path=args.lines)
    lines = src.get_lines(args.season, args.week)
    res = availability_step(ctx, res, lines, cfg, args)
    out = price_week(res, lines, cfg)

    cols = ["player", "position", "team", "opp", "market", "mean", "median", "p10", "p90", "sd",
            "line", "book", "over_odds", "under_odds", "p_over", "p_under", "p_push", "p_over_raw", "novig_over",
            "novig_under", "side", "edge", "ev", "fair_over_odds", "fair_under_odds", "kelly",
            "share", "share_last", "snap_share", "catch_rate", "play_prob", "inj_note", "player_id",
            "game_id"]
    out = out[[c for c in cols if c in out.columns]].sort_values(
        ["edge", "mean"] if "edge" in out else ["mean"], ascending=False, na_position="last")
    f = cfg.output_dir / f"week{args.week}_projections.csv"
    out.round(4).to_csv(f, index=False)
    res.teams.round(3).to_csv(cfg.output_dir / f"week{args.week}_teams.csv", index=False)
    if len(res.roles):
        res.roles.round(3).to_csv(cfg.output_dir / f"week{args.week}_rb_roles.csv", index=False)
    print(f"Wrote {f} ({len(out)} rows)")

    priced = out.dropna(subset=["edge"]) if "edge" in out else pd.DataFrame()
    if not priced.empty:
        booms = boom_table(priced, res.samples, calib.load(cfg.cache_dir / "calibration.json"))
        bf = cfg.output_dir / f"week{args.week}_booms.csv"
        booms.round(4).to_csv(bf, index=False)
        print(f"Wrote {bf} ({len(booms)} rows)")
        print("\nTop boom candidates (model vs main-line-implied chance of a big alt line; compare fair odds to bet365 alt price):")
        for _, b in booms.head(args.top).iterrows():
            print(f"  {b['player']:<24}{b['team']:>4} vs {b['opp']:<4}{b['market']:<11} main {b['main_line']:>4} "
                  f"-> over {b['boom_line']:>4}: model {b['p_boom']:5.1%} vs book-implied {b['p_boom_mkt']:5.1%}  fair {b['fair_boom_odds']:.2f}  (mean {b['mean']:.1f})")
    if priced.empty:
        print(f"No priced lines (add {cfg.lines_dir / f'bet365_week{args.week}.csv'}). "
              "Top projections:")
        for m in ("rush_att", "receptions"):
            top = out[out["market"] == m].nlargest(8, "mean")
            print(f"\n  {m}:")
            for _, r in top.iterrows():
                print(f"    {r['player']:<24}{r['team']:>4} vs {r['opp']:<4} mean {r['mean']:5.1f} "
                      f"[p10 {r['p10']:.0f}, p90 {r['p90']:.0f}]")
        return out
    top = priced[priced["edge"] > cfg.min_edge_report].nlargest(args.top, "edge")
    print(f"\nTop edges vs {priced['book'].iloc[0]} (no-vig):")
    for _, r in top.iterrows():
        side_p = r["p_over"] if r["side"] == "over" else r["p_under"]
        nv = r["novig_over"] if r["side"] == "over" else r["novig_under"]
        odds = r["over_odds"] if r["side"] == "over" else r["under_odds"]
        print(f"  {r['player']} ({r['team']} vs {r['opp']}) {r['market']} {r['side']} {r['line']} @ {odds:.2f}"
              f" | model {side_p:.1%} vs no-vig {nv:.1%} | edge {r['edge']:+.1%}, EV {r['ev']:+.1%},"
              f" kelly {r['kelly']:.2%} | mean {r['mean']:.1f} [p10 {r['p10']:.0f}, p90 {r['p90']:.0f}]")
        print(f"      drivers: {drivers_text(r, res.teams)}")
    return out


if __name__ == "__main__":
    main()
