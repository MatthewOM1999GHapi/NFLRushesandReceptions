"""Weekly run: python run_week.py --week 14 [--season 2026] [--refresh] [--sims 20000]

Projects rushing attempts and receptions for every not-yet-played game of the week, prices
the bet365 lines in lines/bet365_week{N}.csv and writes output/week{N}_projections.csv.

FTN charting data: FTN Data via nflverse (CC-BY-SA 4.0).
"""
from __future__ import annotations

import argparse
import re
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
from model import blend as mblend  # noqa: E402
from model import calibration as calib  # noqa: E402
from model import scenarios as scn  # noqa: E402
from model.booms import boom_table  # noqa: E402
from model.distributions import line_probs  # noqa: E402
from model.pricing import no_vig, price_line  # noqa: E402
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
    bl = mblend.load(cfg.cache_dir / "blend.json") if cfg.use_market_blend else {}
    if cfg.use_market_blend and not bl:
        warnings.warn(f"No cache/blend.json: blending with default w={mblend.DEFAULT_W}. Run backtest.py.")
    out = []
    for _, r in m.dropna(subset=["player_id"]).iterrows():
        x = res.samples.get((r["player_id"], r["market"]))
        if x is None:
            warnings.warn(f"No {r['market']} projection for {r['player']} ({r['team']})")
            continue
        raw_over, raw_under, pp = line_probs(x, float(r["line"]))
        po, pu, pp = calib.calibrate_line(raw_over, raw_under, pp, cal.get(r["market"]))
        dec = po + pu
        q_model = po / dec if dec > 0 else 0.5
        w = 1.0
        if cfg.use_market_blend:
            nv_over = no_vig(float(r["over_odds"]), float(r["under_odds"]), cfg.devig_method)[0]
            w = mblend.weight_for(bl, r["market"], mblend.model_side(q_model, nv_over))
            q = float(mblend.blend(q_model, nv_over, w))
            po, pu = q * dec, (1 - q) * dec
        pr = price_line(po, pu, pp, float(r["over_odds"]), float(r["under_odds"]), cfg.devig_method,
                        cfg.kelly_fraction, cfg.kelly_cap)
        out.append({"player_id": r["player_id"], "market": r["market"], "line": r["line"],
                    "over_odds": r["over_odds"], "under_odds": r["under_odds"], "book": r["book"],
                    "p_over": po, "p_under": pu, "p_push": pp, "p_over_raw": raw_over,
                    "p_over_model": q_model, "blend_w": w, **pr})
    priced = pd.DataFrame(out)
    if priced.empty:
        return proj.assign(line=np.nan)
    out = proj.merge(priced, on=["player_id", "market"], how="left")
    has = out["line"].notna()
    out["card"] = False
    out.loc[has, "card"] = select_card(out[has], cfg)
    return out


def share_swing(inj_note, market: str) -> float:
    """Total share moved by teammates' availability (from inj_note, e.g. "-39% carry: X back")."""
    if not isinstance(inj_note, str):
        return 0.0
    kind = "carry" if market == "rush_att" else "target"
    return sum(abs(int(x)) for x in re.findall(rf"([+-]\d+)% {kind}", inj_note)) / 100.0


def select_card(priced: pd.DataFrame, cfg: Config) -> pd.Series:
    """The bet card: blended EV >= card_min_ev, best card_max_bets by EV. Lines whose projection
    leans on a big availability-driven share swing (a backfield that flips with who is active)
    are no-bet: the with/without split is too noisy (week 13 2026, SEA)."""
    swing = [share_swing(n, m) for n, m in zip(priced["inj_note"], priced["market"])]
    ok = (priced["ev"] >= cfg.card_min_ev) & (pd.Series(swing, index=priced.index) < cfg.card_max_share_swing)
    top = priced[ok].nlargest(cfg.card_max_bets, "ev").index
    return priced.index.isin(top)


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


def save_priced(priced: pd.DataFrame, f: Path) -> None:
    """Snapshot of priced lines for grade_week.py. Rows from earlier runs this week are kept
    unless re-priced now (a Sunday run then an MNF-only run keeps both)."""
    new = priced.assign(priced_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"))
    if f.exists():
        old = pd.read_csv(f)
        key = ["player_id", "market"]
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.round(4).to_csv(f, index=False)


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
    ap.add_argument("--scenarios", action="store_true",
                    help="also price every line per game script: home blowout / close / away blowout")
    ap.add_argument("--view", action="append", default=[], metavar="TEAM=win|close|lose",
                    help="your read of a game, e.g. --view SEA=win (SEA by blowout+), --view DAL=close; "
                         "repeatable; implies --scenarios")
    ap.add_argument("--blowout", type=float, default=14.0,
                    help="points that make a blowout for --scenarios (default 14)")
    ap.add_argument("--script-min-ev", type=float, default=0.05,
                    help="EV shown per script with --scenarios / --view (default 5%%)")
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
            "line", "book", "card", "over_odds", "under_odds", "p_over", "p_under", "p_push", "p_over_raw",
            "p_over_model", "blend_w", "novig_over",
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
        cfg.bets_dir.mkdir(exist_ok=True)
        # a replay uses data the bettor did not have: keep it apart from the real snapshot
        suffix = "_replay" if args.include_played else ""
        save_priced(priced, cfg.bets_dir / f"week{args.week}_priced{suffix}.csv")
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
    card = priced[priced["card"].astype(bool)].sort_values("ev", ascending=False)
    ws = ", ".join(f"{m} w={'/'.join(f'{v:.2f}' for v in sorted(g.unique()))}"
                   for m, g in priced.groupby("market")["blend_w"])
    if card.empty:
        print(f"\nNo bets: nothing clears EV {cfg.card_min_ev:.0%} after the market blend ({ws}). "
              "Best by EV:")
        card = priced.nlargest(min(args.top, 5), "ev")
    else:
        print(f"\nCard: {len(card)} bets (EV >= {cfg.card_min_ev:.0%} after market blend, {ws}; "
              f"{len(priced)} lines priced). Model = calibrated model before blending.")
    for _, r in card.iterrows():
        over = r["side"] == "over"
        side_p = r["p_over"] if over else r["p_under"]
        dec = 1 - r["p_push"]
        model_p = r["p_over_model"] if over else 1 - r["p_over_model"]
        nv = r["novig_over"] if over else r["novig_under"]
        odds = r["over_odds"] if over else r["under_odds"]
        print(f"  {r['player']} ({r['team']} vs {r['opp']}) {r['market']} {r['side']} {r['line']} @ {odds:.2f}"
              f" | blend {side_p / dec:.1%} (model {model_p:.1%}, no-vig {nv:.1%}) | EV {r['ev']:+.1%},"
              f" kelly {r['kelly']:.2%} | mean {r['mean']:.1f} [p10 {r['p10']:.0f}, p90 {r['p90']:.0f}]")
        print(f"      drivers: {drivers_text(r, res.teams)}")
    if args.scenarios or args.view:
        scenario_report(res, priced, cfg, args)
    return out


def scenario_report(res, priced: pd.DataFrame, cfg: Config, args) -> pd.DataFrame:
    home = res.games.set_index("game_id")["home_team"]
    swing = [share_swing(n, m) for n, m in zip(priced["inj_note"], priced["market"])]
    p = priced.assign(is_home=priced["team"].values == priced["game_id"].map(home).values,
                      no_bet=[x >= cfg.card_max_share_swing for x in swing])
    cal = calib.load(cfg.cache_dir / "calibration.json")
    tab = scn.scenario_table(p, res.samples, res.margins, cal, args.blowout)
    f = cfg.output_dir / f"week{args.week}_scenarios.csv"
    tab.round(4).to_csv(f, index=False)
    t = args.blowout
    print(f"\nGame scripts (blowout = {t:g}+ points; chances from the sims, centred on the spread):")
    for g in scn.game_script_chances(res.margins, p, t).itertuples():
        print(f"  {g.away} @ {g.home}: {g.home} by {t:g}+ {g.p_home_blowout:.0%} | within {t:g} "
              f"{g.p_close:.0%} | {g.away} by {t:g}+ {g.p_away_blowout:.0%}")
    print(f"\nIf you expect a script: lines with EV >= {args.script_min_ev:.0%} in it (main-card "
          "blend, moved by the model's script effect; no-bet lines left out). A bet on your read of the "
          "game, not the model's edge. Full table: " + str(f))
    for v in args.view:
        try:
            gid, name, text = scn.parse_view(v, res.games, t)
        except ValueError as e:
            print(f"\n  --view {v}: {e}")
            continue
        g = tab[tab["game_id"] == gid]
        chance = g[f"{name}_p_script"].iloc[0] if len(g) else float("nan")
        best = scn.best_by_script(g, name, args.script_min_ev, len(g))
        print(f"\n  Your view: {text} (the sims give it {chance:.0%}). {len(best)} lines with EV >= "
              f"{args.script_min_ev:.0%} if it happens:")
        for r in best.itertuples():
            odds = r.over_odds if r.side == "over" else r.under_odds
            print(f"    {r.player:<22}{r.team:>4} {r.market:<11}{r.side:<6}{r.line:>5} @ {odds:.2f}"
                  f" | {r.p_side:5.1%}, EV {r.ev:+.0%} | mean {r.mean:.1f} (all scripts {r.mean_all:.1f})")
    if args.view:
        return tab
    for name in scn.SCRIPTS:
        best = scn.best_by_script(tab, name, args.script_min_ev, args.top)
        print(f"\n  {scn.LABELS[name]}: {len(best)} lines")
        for r in best.itertuples():
            odds = r.over_odds if r.side == "over" else r.under_odds
            print(f"    {r.player:<22}{r.team:>4} {r.market:<11}{r.side:<6}{r.line:>5} @ {odds:.2f}"
                  f" | {r.p_side:5.1%}, EV {r.ev:+.0%} | mean {r.mean:.1f} (all scripts {r.mean_all:.1f})")
    swing = tab.dropna(subset=["swing"]).head(min(args.top, 8))
    if len(swing):
        print("\n  Most script-dependent lines (model P(over) by script):")
        for r in swing.itertuples():
            ps = " / ".join("—" if pd.isna(getattr(r, f"{n}_p_model")) else f"{getattr(r, f'{n}_p_model'):.0%}"
                            for n in scn.SCRIPTS)
            print(f"    {r.player:<22}{r.team:>4} {r.market:<11}{r.line:>5}  over: home blowout / close / "
                  f"away blowout = {ps}  (swing {r.swing:.0%})")
    return tab


if __name__ == "__main__":
    main()
