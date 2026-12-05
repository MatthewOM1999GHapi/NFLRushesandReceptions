"""Pricing: implied probabilities, vig removal, edge, EV, fair odds, fractional Kelly."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def implied(odds: float) -> float:
    return 1.0 / odds


def no_vig(over_odds: float, under_odds: float, method: str = "multiplicative") -> tuple[float, float]:
    """Remove the bookmaker margin from a two-way market (decimal odds)."""
    po, pu = implied(over_odds), implied(under_odds)
    if method == "multiplicative":
        s = po + pu
        return po / s, pu / s
    if method == "power":
        k = brentq(lambda k: po ** k + pu ** k - 1.0, 0.5, 3.0)
        return po ** k, pu ** k
    raise ValueError(method)


def expected_value(p_win: float, p_push: float, odds: float) -> float:
    """EV per unit stake; a push refunds the stake."""
    return p_win * odds + p_push - 1.0


def kelly(p_win: float, p_push: float, odds: float, fraction: float = 0.25, cap: float = 0.03) -> float:
    """Fractional Kelly stake (fraction of bankroll). Pushes are removed from the bet."""
    p_dec = 1.0 - p_push
    if p_dec <= 0:
        return 0.0
    p = p_win / p_dec
    b = odds - 1.0
    f = (b * p - (1 - p)) / b
    return float(np.clip(f * fraction, 0.0, cap))


def price_line(p_over: float, p_under: float, p_push: float, over_odds: float, under_odds: float,
               method: str = "multiplicative", kelly_fraction: float = 0.25, kelly_cap: float = 0.03
               ) -> dict:
    nv_over, nv_under = no_vig(over_odds, under_odds, method)
    dec = max(1.0 - p_push, 1e-9)
    # compare like with like: model probability conditional on no push
    m_over, m_under = p_over / dec, p_under / dec
    ev_over = expected_value(p_over, p_push, over_odds)
    ev_under = expected_value(p_under, p_push, under_odds)
    side = "over" if ev_over >= ev_under else "under"
    edge = (m_over - nv_over) if side == "over" else (m_under - nv_under)
    odds = over_odds if side == "over" else under_odds
    p_side = p_over if side == "over" else p_under
    return {
        "novig_over": nv_over, "novig_under": nv_under, "hold": 1 / over_odds + 1 / under_odds - 1,
        "side": side, "edge": edge, "ev": max(ev_over, ev_under),
        "fair_over_odds": 1 / m_over if m_over > 0 else np.inf,
        "fair_under_odds": 1 / m_under if m_under > 0 else np.inf,
        "kelly": kelly(p_side, p_push, odds, kelly_fraction, kelly_cap),
    }
