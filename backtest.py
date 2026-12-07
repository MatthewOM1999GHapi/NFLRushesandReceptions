"""Walk-forward backtest: python backtest.py [--seasons 2023 2024 2025] [--weeks 3-18] [--sims 2000]

For each week, the model is built only from games completed before that week, then scored
against what actually happened. Historical bet365 lines are not available, so each player-
market gets a synthetic line at floor(rolling-4 average) + 0.5 (the naive baseline).

Reports, per market and position:
  * MAE of the projected mean vs. the naive baseline (rolling 4-game average)
  * log loss of P(over synthetic line): model vs. a Poisson around the baseline
  * calibration: projected P(over) bucket vs. actual hit rate
Calibration: Platt scaling per market is fit on all but the last backtest season and scored on
the last (honest holdout), then refit on everything and written to cache/calibration.json,
which run_week.py applies. ``--from-csv`` recalibrates from a saved backtest without rerunning.
Market blend: the weight w of logit(p) = w*logit(model) + (1-w)*logit(market) is fit per market
with the Poisson-around-baseline probability as a stand-in market (no historical bet365 prices)
and written to cache/blend.json (see model/blend.py; refit on real lines once graded).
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
from model import blend as mblend  # noqa: E402
from model import calibration as calib  # noqa: E402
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
    lines.append("\nCalibration, raw model (all markets): projected P(over) bucket -> actual hit rate")
    lines += calibration_table(bt["p_over"], bt["hit"])
    return "\n".join(lines)


def calibration_table(p: pd.Series, hit: pd.Series) -> list[str]:
    b = pd.cut(p, np.linspace(0, 1, 11))
    cal = pd.DataFrame({"p": p, "hit": hit}).groupby(b, observed=True).agg(
        n=("hit", "size"), proj=("p", "mean"), actual=("hit", "mean"))
    return [f"  {str(i):<12} n={int(r['n']):>5}  proj {r['proj']:.3f}  actual {r['actual']:.3f}"
            for i, r in cal.iterrows()]


def fit_calibration(bt: pd.DataFrame, cfg: Config) -> str:
    """Holdout test (fit on earlier seasons, score the last), then refit on all and save."""
    bt = bt[bt["play_prob"] > 0]
    lines = ["\nProbability calibration (Platt scaling per market)"]
    seasons = sorted(bt["season"].unique())
    if len(seasons) > 1:
        train, test = bt[bt["season"] < seasons[-1]], bt[bt["season"] == seasons[-1]]
        lines.append(f"Holdout: fit on {seasons[:-1]}, scored on {seasons[-1]}")
        cal_p = pd.Series(np.nan, index=test.index)
        for m, d in train.groupby("market"):
            params = calib.fit_platt(d["p_over"].to_numpy(), d["hit"].to_numpy())
            t = test["market"] == m
            cal_p[t] = calib.apply_platt(test.loc[t, "p_over"].to_numpy(), params)
            tt = test[t]
            lines.append(f"  {m:<11} logloss raw {log_loss(tt['p_over'].to_numpy(), tt['hit'].to_numpy()):.4f}"
                         f" -> calibrated {log_loss(cal_p[t].to_numpy(), tt['hit'].to_numpy()):.4f}"
                         f"  (a={params['a']:.3f}, b={params['b']:+.3f})")
        lines.append(f"Holdout calibration after scaling ({seasons[-1]}):")
        lines += calibration_table(cal_p, test["hit"])
    final = {m: calib.fit_platt(d["p_over"].to_numpy(), d["hit"].to_numpy()) for m, d in bt.groupby("market")}
    path = cfg.cache_dir / "calibration.json"
    calib.save(path, final)
    lines.append(f"Final fit on all seasons written to {path}: " +
                 ", ".join(f"{m} a={p['a']:.3f} b={p['b']:+.3f}" for m, p in final.items()))
    return "\n".join(lines)


def fit_blend(bt: pd.DataFrame, cfg: Config) -> str:
    """Fit the market-blend weight per market on calibrated backtest probabilities, with the
    Poisson-around-baseline P(over) as the market. Holdout: fit on earlier seasons, score the last."""
    bt = bt[bt["play_prob"] > 0].copy()
    cal = calib.load(cfg.cache_dir / "calibration.json")
    bt["p_cal"] = np.nan
    for m, d in bt.groupby("market"):
        bt.loc[d.index, "p_cal"] = calib.apply_platt(d["p_over"].to_numpy(), cal.get(m))
    lines = ["\nMarket blend: logit p = w*logit(model, calibrated) + (1-w)*logit(baseline market)"]
    seasons = sorted(bt["season"].unique())
    out = {}
    for m, d in bt.groupby("market"):
        y = d["hit"].to_numpy()
        if len(seasons) > 1:
            tr, te = d[d["season"] < seasons[-1]], d[d["season"] == seasons[-1]]
            w_tr = mblend.fit_weight(tr["p_cal"], tr["p_over_base"], tr["hit"])
            yt = te["hit"].to_numpy()
            lines.append(f"  {m:<11} holdout {seasons[-1]}: w={w_tr:.2f}  logloss model "
                         f"{mblend.log_loss(te['p_cal'], yt):.4f}  market {mblend.log_loss(te['p_over_base'], yt):.4f}"
                         f"  blend {mblend.log_loss(mblend.blend(te['p_cal'], te['p_over_base'], w_tr), yt):.4f}")
        w = mblend.fit_weight(d["p_cal"], d["p_over_base"], y)
        out[m] = {"w": round(w, 4), "n": int(len(d)),
                  "source": "backtest vs Poisson-baseline market (provisional; refit on real lines)"}
        lines.append(f"  {m:<11} all seasons: w={w:.2f} (n={len(d)})")
    path = cfg.cache_dir / "blend.json"
    cur = mblend.load(path)
    for m, v in out.items():
        if str(cur.get(m, {}).get("source", "")).startswith("real lines"):
            # a fit on real bet365 lines beats this stand-in market: keep it, record ours
            cur[m]["w_backtest"] = v["w"]
            lines.append(f"  {m}: kept real-lines w={cur[m]['w']:.2f} (backtest w recorded only)")
        else:
            cur[m] = v
    mblend.save(path, cur)
    lines.append(f"Written to {path}")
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
    ap.add_argument("--from-csv", type=Path, default=None,
                    help="recalibrate from a saved backtest CSV instead of rerunning")
    args = ap.parse_args(argv)

    cfg = Config(n_sims=args.sims)
    data.configure(cfg)
    if args.from_csv:
        bt = pd.read_csv(args.from_csv)
        rep = report(bt) + "\n" + fit_calibration(bt, cfg) + "\n" + fit_blend(bt, cfg)
        (cfg.output_dir / "backtest_report.txt").write_text(rep)
        print(rep)
        return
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
        # carry and target noise act on separate share pools, so the two grids are walked
        # together and each market picks its own best value
        for a_c, a_t in zip((4.0, 6.0, 8.0, 10.0, 14.0, 20.0), (20.0, 28.0, 35.0, 40.0, 50.0, 70.0)):
            cfg.alpha_carries, cfg.alpha_targets = a_c, a_t
            bt = run(ctx, fit_weeks, cfg, verbose=False)
            for m, a in (("rush_att", a_c), ("receptions", a_t)):
                d = bt[(bt["market"] == m) & (bt["play_prob"] > 0)]
                results[(m, a)] = log_loss(d["p_over"].to_numpy(), d["hit"].to_numpy())
            print(f"  alpha carries {a_c:>4}: rush logloss {results[('rush_att', a_c)]:.4f} | "
                  f"alpha targets {a_t:>4}: rec logloss {results[('receptions', a_t)]:.4f}", flush=True)
        for m, key in (("rush_att", "alpha_carries"), ("receptions", "alpha_targets")):
            best[key] = min((a for (mm, a) in results if mm == m), key=lambda a: results[(m, a)])
        save_dispersion(path, {**old, **best})
        print(f"Wrote {path}: {best}")
        cfg.alpha_carries, cfg.alpha_targets = best["alpha_carries"], best["alpha_targets"]

    bt = run(ctx, weeks, cfg)
    f = cfg.output_dir / f"backtest_{'_'.join(map(str, args.seasons))}.csv"
    bt.to_csv(f, index=False)
    rep = report(bt) + "\n" + fit_calibration(bt, cfg) + "\n" + fit_blend(bt, cfg)
    (cfg.output_dir / "backtest_report.txt").write_text(rep)
    print(f"\nWrote {f}\n\n{rep}")


if __name__ == "__main__":
    main()
