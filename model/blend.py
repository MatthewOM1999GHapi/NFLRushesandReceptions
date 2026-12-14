"""Market blend: shrink the model's (calibrated) probability toward the book's no-vig probability.

    logit(p_blend) = w * logit(p_model) + (1 - w) * logit(p_book)

w = 1 is the raw model, w = 0 is the book. Week 13 2026 showed bet365's lines are more accurate
than the model's means (MAE 1.96 vs 2.14) and the unblended model saw +EV on ~100 of 175 lines,
so the model alone is overconfident against a real market.

w is fit per market by log loss on out-of-sample predictions:
  * backtest.py: the "book" is a Poisson around the player's rolling-4 average at the synthetic
    line. That market is weaker than bet365, so the backtest w is an upper bound; treat it as
    provisional.
    In practice (2023-25) that market is so weak that w comes out ~0.95, which does not shrink
    at all, so backtest.py records its w but does not overwrite a real-lines fit.
  * python -m model.blend --from-log bets/season_log.csv: refit on graded real bet365 lines,
    shrunk toward a prior w (default: the stored prior, 0.5 initially) with ``prior_n``
    pseudo-lines. Rerun every week or two as graded weeks accumulate.
cache/blend.json holds {market: {"w": ..., "n": ..., "source": ...}}; run_week.py applies it.

Side-specific weights: a market entry may also hold w_over / w_under, used when the model leans
that way (p_model above / below the book's no-vig). They are fit on the graded lines where the
model leaned that side, shrunk toward the market's w (``side_prior_n`` pseudo-lines). Weeks 13-14
2026: on 216 receptions lines where the model leaned under, the fitted w was 0 (bootstrap 90%
upper bound 0.09); the over side was also 0 on 111 lines. --sides picks the markets that get them
(default receptions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-4
DEFAULT_W = 0.5   # used when cache/blend.json is missing


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def blend(p_model, p_book, w: float):
    """Blend two over probabilities (push-free) in logit space."""
    x = w * _logit(p_model) + (1 - w) * _logit(p_book)
    return 1.0 / (1.0 + np.exp(-x))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_weight(p_model, p_book, y) -> float:
    """w in [0, 1] minimising log loss of the blend."""
    p_model, p_book, y = (np.asarray(a, dtype=float) for a in (p_model, p_book, y))
    res = minimize_scalar(lambda w: log_loss(blend(p_model, p_book, w), y), bounds=(0.0, 1.0),
                          method="bounded")
    return float(res.x)


def shrink_weight(w_fit: float, n: int, w_prior: float, prior_n: float) -> float:
    return float((n * w_fit + prior_n * w_prior) / (n + prior_n))


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save(path: Path, d: dict) -> None:
    path.write_text(json.dumps(d, indent=2))


def weight_for(blend_params: dict, market: str, side: str | None = None) -> float:
    """w for a market; with ``side`` (the model's lean: over / under) the side weight if fit."""
    m = blend_params.get(market, {})
    if side is not None and f"w_{side}" in m:
        return float(m[f"w_{side}"])
    return float(m.get("w", DEFAULT_W))


def model_side(p_model: float, p_book: float) -> str:
    return "over" if p_model > p_book else "under"


def refit_from_log(log_path: Path, blend_path: Path, prior_n: float = 300.0,
                   prior_w: float | None = None, sides: tuple[str, ...] = ("receptions",),
                   side_prior_n: float = 100.0) -> dict:
    """Refit w per market on graded real lines in the season log (rows with p_over_model,
    novig_over and an over / under outcome), shrunk toward the current w."""
    import pandas as pd

    log = pd.read_csv(log_path)
    need = {"p_over_model", "novig_over", "outcome"}
    if not need <= set(log.columns):
        raise SystemExit(f"{log_path} lacks {sorted(need - set(log.columns))}: grade weeks with grade_week.py")
    d = log[log["outcome"].isin(["over", "under"])].dropna(subset=["p_over_model", "novig_over"])
    cur = load(blend_path)
    out = dict(cur)
    for m, g in d.groupby("market"):
        y = (g["outcome"] == "over").astype(float).to_numpy()
        w_fit = fit_weight(g["p_over_model"], g["novig_over"], y)
        prior = prior_w if prior_w is not None else float(cur.get(m, {}).get("w_prior", weight_for(cur, m)))
        w = shrink_weight(w_fit, len(g), prior, prior_n)
        ll = {k: log_loss(blend(g["p_over_model"], g["novig_over"], v), y)
              for k, v in (("model", 1.0), ("book", 0.0), ("blend", w))}
        print(f"{m:<11} n={len(g):>4}  w fit {w_fit:.2f} (prior {prior:.2f}) -> {w:.2f}   logloss "
              f"model {ll['model']:.4f}  book {ll['book']:.4f}  blend {ll['blend']:.4f}")
        keep = {k: v for k, v in cur.get(m, {}).items() if not k.startswith(("w_over", "w_under", "n_over", "n_under"))}
        out[m] = {**keep, "w": round(w, 4), "n": int(len(g)), "w_real_fit": round(w_fit, 4),
                  "w_prior": prior, "source": f"real lines ({log_path.name}) shrunk to prior, "
                                                f"prior_n={prior_n:g}"}
        lean = np.where(g["p_over_model"].to_numpy() > g["novig_over"].to_numpy(), "over", "under")
        for side in ("over", "under"):
            gs, ys = g[lean == side], y[lean == side]
            if not len(gs):
                continue
            ws_fit = fit_weight(gs["p_over_model"], gs["novig_over"], ys)
            ws = shrink_weight(ws_fit, len(gs), w, side_prior_n)
            ll_s = {k: log_loss(blend(gs["p_over_model"], gs["novig_over"], v), ys)
                    for k, v in (("model", 1.0), ("book", 0.0), ("blend", ws))}
            used = m in sides
            print(f"  model leans {side:<5} n={len(gs):>4}  w fit {ws_fit:.2f} -> {ws:.2f}{'' if used else ' (not applied)'}"
                  f"   logloss model {ll_s['model']:.4f}  book {ll_s['book']:.4f}  blend {ll_s['blend']:.4f}")
            if used:
                out[m][f"w_{side}"] = round(ws, 4)
                out[m][f"n_{side}"] = int(len(gs))
    save(blend_path, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Refit the market-blend weight on graded real lines.")
    ap.add_argument("--from-log", type=Path, required=True)
    ap.add_argument("--blend", type=Path, default=Path(__file__).resolve().parents[1] / "cache" / "blend.json")
    ap.add_argument("--prior-n", type=float, default=300.0)
    ap.add_argument("--prior-w", type=float, default=None,
                    help="weight to shrink toward (default: the prior stored in blend.json)")
    ap.add_argument("--sides", nargs="*", default=["receptions"],
                    help="markets that get side-specific weights (default receptions; none: --sides)")
    ap.add_argument("--side-prior-n", type=float, default=100.0)
    args = ap.parse_args(argv)
    refit_from_log(args.from_log, args.blend, args.prior_n, args.prior_w, tuple(args.sides),
                   args.side_prior_n)


if __name__ == "__main__":
    main()
