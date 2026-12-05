"""Boom / alt-line ladder: probability a player clears alt lines well above the main line.

For each priced player-market we take the simulated distribution (conditional on playing),
compute P(X > alt) at alt lines ~1.25x, 1.5x and 2x the main line, apply the same per-market
Platt calibration used for main lines (the raw sim is overconfident in the tails), and report
fair decimal odds. Compare those fair odds with bet365's alt-line price: bet only if bet365
pays more than fair.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from model import calibration as calib

MULTS = (1.25, 1.5, 2.0)
BOOM_MULT = 1.5
MIN_STEP = {"receptions": 2.0, "rush_att": 4.0}   # a boom must be a real jump, not +1


def boom_line(main: float, market: str) -> float:
    return max(alt_line(main, BOOM_MULT), main + MIN_STEP.get(market, 2.0))


def market_implied_p(x: np.ndarray, main: float, novig_over: float, alt: float, seed: int = 0) -> float:
    """P(X > alt) if the model's distribution shape is kept but shifted so P(X > main) equals the
    book's no-vig over probability. The gap to the model's own P(X > alt) is the 'boom edge':
    upside the model sees beyond what the main-line price already implies."""
    if not np.isfinite(novig_over) or not 0 < novig_over < 1:
        return np.nan
    xj = x + np.random.default_rng(seed).uniform(-0.5, 0.5, size=len(x))
    shift = np.quantile(xj, 1 - novig_over) - main
    return float((xj - shift > alt).mean())


def alt_line(main: float, mult: float) -> float:
    """Half-point alt line at roughly mult x main, at least one full step above main."""
    v = math.floor(main * mult - 0.5) + 0.5
    return max(v, main + 1.0)


def alt_ladder(main: float, mults=MULTS) -> list[float]:
    return sorted({alt_line(main, m) for m in mults})


def p_over_cal(x: np.ndarray, line: float, params: dict | None) -> float:
    raw = float((x > line).mean())
    if not params or raw <= 0:
        return raw
    return float(calib.apply_platt(raw, params))


def boom_table(priced: pd.DataFrame, samples: dict, cal: dict) -> pd.DataFrame:
    rows = []
    for _, r in priced.dropna(subset=["line"]).iterrows():
        x = samples.get((r["player_id"], r["market"]))
        if x is None:
            continue
        main = float(r["line"])
        params = cal.get(r["market"])
        boom = boom_line(main, r["market"])
        pb = p_over_cal(x, boom, params)
        pm = market_implied_p(x, main, r.get("novig_over", np.nan), boom)
        pm = float(calib.apply_platt(pm, params)) if params and pm and np.isfinite(pm) and pm > 0 else pm
        row = {"player": r["player"], "team": r["team"], "opp": r["opp"], "market": r["market"],
               "main_line": main, "mean": r["mean"], "p90": r["p90"], "p_over_main": r["p_over"],
               "boom_line": boom, "p_boom": pb, "p_boom_mkt": pm, "boom_edge": pb - pm, "fair_boom_odds": (1 / pb) if pb > 0 else np.inf,
               "play_prob": r["play_prob"], "inj_note": r.get("inj_note")}
        for i, a in enumerate(sorted({*alt_ladder(main), boom}), 1):
            p = p_over_cal(x, a, params)
            row[f"alt{i}_line"] = a
            row[f"alt{i}_p"] = p
            row[f"alt{i}_fair"] = (1 / p) if p > 0 else np.inf
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("boom_edge", ascending=False) if len(out) else out
