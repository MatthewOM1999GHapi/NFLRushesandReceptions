"""Game-script scenarios: split the simulations by final margin and price each line per script.

Every simulation draws one final margin per game (centred on the market spread, sd
cfg.margin_sd) and plays both teams out to fit it. The normal projection averages over all
draws; here they are grouped into scripts:

  home_blowout  home team wins by >= threshold
  close         margin within the threshold either way
  away_blowout  away team wins by >= threshold

For each priced line and script: the chance of the script (among sims where the player plays),
the projected mean, and P(over) and EV at the book's price IF that script happens. The script
price starts from the same blended number as the main card (model shrunk toward the book) and
moves it by the script effect the model sees:

    logit p_script = logit p_blend(all) + [logit p_model(script) - logit p_model(all)]

so the book's view of the player is kept and only the game-script effect is the model's. It is
still a bet on your read of the game: the book prices all scripts at once. ``swing`` (max - min
model P(over) across scripts) shows how much a line depends on the script. Lines that are
no-bet on the main card (big availability-driven share swing) stay no-bet here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import calibration as calib
from model.blend import _logit
from model.distributions import line_probs

SCRIPTS = ("home_blowout", "close", "away_blowout")
LABELS = {"home_blowout": "Home blowout", "close": "Close", "away_blowout": "Away blowout"}
MIN_SIMS = 200   # fewer sims in a script than this: too noisy to report


def script_masks(margin_home: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    return {"home_blowout": margin_home >= threshold,
            "close": np.abs(margin_home) < threshold,
            "away_blowout": margin_home <= -threshold}


def game_script_chances(margins: dict, priced: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Chance of each script per game (from one player's margins in that game, all players
    played -> same draws; a player with a play probability below 1 sees nearly the same split)."""
    rows = []
    for gid, g in priced.groupby("game_id"):
        r = g.iloc[0]
        m = margins.get((r["player_id"], r["market"]))
        if m is None:
            continue
        masks = script_masks(m, threshold)
        home = r["team"] if r["is_home"] else r["opp"]
        away = r["opp"] if r["is_home"] else r["team"]
        rows.append({"game_id": gid, "home": home, "away": away,
                     **{f"p_{k}": float(v.mean()) for k, v in masks.items()},
                     "mean_margin_home": float(m.mean())})
    return pd.DataFrame(rows)


def scenario_table(priced: pd.DataFrame, samples: dict, margins: dict, cal: dict,
                   threshold: float = 14.0) -> pd.DataFrame:
    """One row per priced line with mean / P(over) / EV per script.

    priced needs: player_id, player, team, opp, is_home, market, line, over_odds, under_odds,
    mean, p_over / p_push (the main card's blended numbers), p_over_model (calibrated model,
    push-free, before blending) and side; no_bet (bool) is carried through if present."""
    rows = []
    for _, r in priced.iterrows():
        key = (r["player_id"], r["market"])
        x, m = samples.get(key), margins.get(key)
        if x is None or m is None:
            continue
        line = float(r["line"])
        row = {"player": r["player"], "team": r["team"], "opp": r["opp"],
               "home": bool(r["is_home"]), "market": r["market"], "line": line,
               "over_odds": r["over_odds"], "under_odds": r["under_odds"],
               "mean_all": float(r["mean"]), "p_over_all": float(r["p_over"]),
               "side_all": r.get("side"), "game_id": r.get("game_id"),
               "no_bet": bool(r.get("no_bet", False))}
        dec_all = 1 - float(r.get("p_push", 0.0))
        p_blend_all = float(r["p_over"]) / dec_all if dec_all > 0 else 0.5
        p_model_all = float(r.get("p_over_model", p_blend_all))
        p_overs = []
        for name, mask in script_masks(m, threshold).items():
            n = int(mask.sum())
            row[f"{name}_p_script"] = n / len(m)
            if n < MIN_SIMS:
                for c in ("mean", "p_over", "ev_over", "ev_under"):
                    row[f"{name}_{c}"] = np.nan
                continue
            xs = x[mask]
            po, pu, pp = line_probs(xs, line)
            po, pu, pp = calib.calibrate_line(po, pu, pp, cal.get(r["market"]))
            dec = po + pu
            q_model = po / max(dec, 1e-9)
            q = float(1 / (1 + np.exp(-(_logit(p_blend_all) + _logit(q_model) - _logit(p_model_all)))))
            row[f"{name}_mean"] = float(xs.mean())
            row[f"{name}_p_model"] = q_model
            row[f"{name}_p_over"] = q
            row[f"{name}_ev_over"] = q * dec * float(r["over_odds"]) + pp - 1
            row[f"{name}_ev_under"] = (1 - q) * dec * float(r["under_odds"]) + pp - 1
            p_overs.append(q_model)
        row["swing"] = (max(p_overs) - min(p_overs)) if len(p_overs) > 1 else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("swing", ascending=False) if len(out) else out


def best_by_script(tab: pd.DataFrame, script: str, min_ev: float, top: int) -> pd.DataFrame:
    """Lines with EV >= min_ev on either side if ``script`` happens (model only, no blend)."""
    if tab.empty:
        return tab
    t = tab[~tab["no_bet"]].copy() if "no_bet" in tab else tab.copy()
    eo, eu = t[f"{script}_ev_over"], t[f"{script}_ev_under"]
    t["side"] = np.where(eo >= eu, "over", "under")
    t["ev"] = np.maximum(eo, eu)
    t["p_side"] = np.where(t["side"] == "over", t[f"{script}_p_over"], 1 - t[f"{script}_p_over"])
    t["mean"] = t[f"{script}_mean"]
    return t[t["ev"] >= min_ev].nlargest(top, "ev")


def parse_view(view: str, games: pd.DataFrame, threshold: float) -> tuple[str, str, str]:
    """'SEA=win' -> (game_id, script, description). win / lose = by >= threshold, close = within it."""
    from odds.names import normalize_team

    if "=" not in view:
        raise ValueError("use TEAM=win, TEAM=close or TEAM=lose")
    team, how = (x.strip() for x in view.split("=", 1))
    team, how = normalize_team(team), how.lower()
    if how not in ("win", "close", "lose"):
        raise ValueError(f"unknown outcome {how!r}: use win, close or lose")
    g = games[(games["home_team"] == team) | (games["away_team"] == team)]
    if g.empty:
        raise ValueError(f"{team} is not in this week's projected games")
    g = g.iloc[0]
    home = g["home_team"] == team
    opp = g["away_team"] if home else g["home_team"]
    if how == "close":
        return g["game_id"], "close", f"{team} vs {opp} within {threshold:g}"
    script = "home_blowout" if (how == "win") == home else "away_blowout"
    winner, loser = (team, opp) if how == "win" else (opp, team)
    return g["game_id"], script, f"{winner} beats {loser} by {threshold:g}+"
