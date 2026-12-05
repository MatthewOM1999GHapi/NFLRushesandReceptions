"""Walk-forward backtest: python backtest.py [--seasons 2023 2024 2025] [--weeks 3-18] [--sims 2000]

For each week, the model is built only from games completed before that week, then scored
against what actually happened. Historical bet365 lines are not available, so each player-
market gets a synthetic line at floor(rolling-4 average) + 0.5 (the naive baseline).

Reports, per market and position:
  * MAE of the projected mean vs. the naive baseline (rolling 4-game average)
  * log loss of P(over synthetic line): model vs. a Poisson around the baseline
  * calibration: projected P(over) bucket vs. actual hit rate
``--fit-dispersion`` grid-searches the Dirichlet share concentration (carries / targets) on a
subset of weeks and writes cache/dispersion.json, which run_week.py then uses.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data  # noqa: E402
from config import Config  # noqa: E402
from model.distributions import line_probs, load_dispersion, save_dispersion  # noqa: E402
from model.project import Context, project_week  # noqa: E402


def actuals(pg: pd.DataFrame) -> pd.DataFrame:
    a = pg[["game_id", "season", "week", "team", "player_id", "carries_d", "scrambles", "kneels",
            "receptions", "offense_pct", "targets", "dropbacks"]].copy()
    a["rush_att"] = a["carries_d"] + a["scrambles"] + a["kneels"]
    a["active"] = (a["offense_pct"] > 0) | (a["rush_att"] + a["targets"] + a["dropbacks"] > 0)
    return a[a["active"]]


def baseline(act: pd.DataFrame) -> pd.DataFrame:
    """Rolling 4-game average of each player's previous active games (any team)."""
    a = act.sort_values(["player_id", "season", "week"]).copy()
    for m in ("rush_att", "receptions"):
        a[f"base_{m}"] = a.groupby("player_id")[m].transform(
            lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    return a


def run(ctx: Context, weeks: list[tuple[int, int]], cfg: Config, verbose: bool = True) -> pd.DataFrame:
    act = baseline(actuals(ctx.pg))
    out = []
    for season, week in weeks:
        t0 = time.time()
        try:
            res = project_week(ctx, season, week, live=False)
        except SystemExit:
            continue
        proj = res.projections
        a = act[(act["season"] == season) & (act["week"] == week)]
        for m in ("rush_att", "receptions"):
            pm = proj[proj["market"] == m]
            j = pm.merge(a[["player_id", "game_id", m, f"base_{m}"]], on=["player_id", "game_id"], how="inner")
            j = j.rename(columns={m: "actual", f"base_{m}": "baseline"}).dropna(subset=["baseline"])
            j = j[j["baseline"] >= 0.5]
            lines = np.floor(j["baseline"]) + 0.5
            j["line"] = lines.to_numpy()
            j["p_over"] = [line_probs(res.samples[(pid, m)], ln)[0]
                           for pid, ln in zip(j["player_id"], j["line"])]
            j["p_over_base"] = 1 - stats.poisson.cdf(np.floor(j["line"]), j["baseline"])
            j["hit"] = (j["actual"] > j["line"]).astype(int)
            j["season"], j["week"] = season, week
            out.append(j[["season", "week", "game_id", "player_id", "player", "position", "team", "market",
                          "mean", "sd", "baseline", "actual", "line", "p_over", "p_over_base", "hit",
                          "play_prob"]])
        if verbose:
            print(f"  {season} wk {week:>2}: {len(proj)} projections ({time.time() - t0:.1f}s)", flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def report(bt: pd.DataFrame) -> str:
    lines = []
    bt = bt[bt["play_prob"] > 0]
    for (m, pos), d in [((m, "ALL"), bt[bt["market"] == m]) for m in ("rush_att", "receptions")] + \
            list(bt.groupby(["market", "position"])):
        if len(d) < 50:
            continue
        mae_m = (d["mean"] - d["actual"]).abs().mean()
        mae_b = (d["baseline"] - d["actual"]).abs().mean()
        ll_m = log_loss(d["p_over"].to_numpy(), d["hit"].to_numpy())
        ll_b = log_loss(d["p_over_base"].to_numpy(), d["hit"].to_numpy())
        z = ((d["actual"] - d["mean"]) / d["sd"].clip(lower=0.5))
        lines.append(f"{m:<11}{pos:<5} n={len(d):>5}  MAE model {mae_m:5.2f} vs base {mae_b:5.2f} "
                     f"({(mae_m / mae_b - 1):+.1%})  logloss {ll_m:.4f} vs {ll_b:.4f}  "
                     f"bias {(d['mean'] - d['actual']).mean():+.2f}  z-sd {z.std():.2f}")
    lines.append("\nCalibration (all markets): projected P(over) bucket -> actual hit rate")
    b = pd.cut(bt["p_over"], np.linspace(0, 1, 11))
    cal = bt.groupby(b, observed=True).agg(n=("hit", "size"), proj=("p_over", "mean"), actual=("hit", "mean"))
    for idx, r in cal.iterrows():
        lines.append(f"  {str(idx):<12} n={int(r['n']):>5}  proj {r['proj']:.3f}  actual {r['actual']:.3f}")
    return "\n".join(lines)


def parse_weeks(seasons: list[int], spec: str) -> list[tuple[int, int]]:
    lo, hi = (int(x) for x in spec.split("-"))
    return [(s, w) for s in seasons for w in range(lo, hi + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--weeks", default="3-18")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--fit-dispersion", action="store_true")
    args = ap.parse_args(argv)

    cfg = Config(n_sims=args.sims)
    data.configure(cfg)
    seasons = sorted(set(args.seasons) | {min(args.seasons) - 1} | set(cfg.history_seasons))
    print(f"Loading {seasons} ...", flush=True)
    ctx = Context.load(cfg, seasons, live=False)
    weeks = parse_weeks(args.seasons, args.weeks)
    cfg.output_dir.mkdir(exist_ok=True)

    if args.fit_dispersion:
        fit_weeks = weeks[::3]
        best = {}
        path = cfg.cache_dir / "dispersion.json"
        old = load_dispersion(path)
        path.unlink(missing_ok=True)
        results = {}
        for alpha in (10.0, 20.0, 40.0, 80.0, 200.0):
            cfg.alpha_carries = cfg.alpha_targets = alpha
            bt = run(ctx, fit_weeks, cfg, verbose=False)
            for m in ("rush_att", "receptions"):
                d = bt[(bt["market"] == m) & (bt["play_prob"] > 0)]
                results[(m, alpha)] = log_loss(d["p_over"].to_numpy(), d["hit"].to_numpy())
            print(f"  alpha {alpha:>5}: logloss rush {results[('rush_att', alpha)]:.4f}  "
                  f"rec {results[('receptions', alpha)]:.4f}", flush=True)
        for m, key in (("rush_att", "alpha_carries"), ("receptions", "alpha_targets")):
            best[key] = min((a for (mm, a) in results if mm == m), key=lambda a: results[(m, a)])
        save_dispersion(path, {**old, **best})
        print(f"Wrote {path}: {best}")
        cfg.alpha_carries, cfg.alpha_targets = best["alpha_carries"], best["alpha_targets"]

    bt = run(ctx, weeks, cfg)
    f = cfg.output_dir / f"backtest_{'_'.join(map(str, args.seasons))}.csv"
    bt.to_csv(f, index=False)
    rep = report(bt)
    (cfg.output_dir / "backtest_report.txt").write_text(rep)
    print(f"\nWrote {f}\n\n{rep}")


if __name__ == "__main__":
    main()
