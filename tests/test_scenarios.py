import numpy as np
import pandas as pd
import pytest

from model.scenarios import best_by_script, parse_view, scenario_table, script_masks


def test_script_masks_partition():
    m = np.array([-20.0, -14.0, -13.9, 0.0, 13.9, 14.0, 30.0])
    k = script_masks(m, 14)
    assert list(k["away_blowout"]) == [True, True, False, False, False, False, False]
    assert list(k["home_blowout"]) == [False, False, False, False, False, True, True]
    assert (k["home_blowout"].astype(int) + k["close"] + k["away_blowout"] == 1).all()


def test_parse_view():
    games = pd.DataFrame({"game_id": ["g1"], "home_team": ["SEA"], "away_team": ["DAL"]})
    assert parse_view("SEA=win", games, 14)[:2] == ("g1", "home_blowout")
    assert parse_view("dal=win", games, 14)[:2] == ("g1", "away_blowout")
    assert parse_view("DAL=lose", games, 14)[:2] == ("g1", "home_blowout")
    assert parse_view("SEA=close", games, 14)[:2] == ("g1", "close")
    with pytest.raises(ValueError):
        parse_view("NYG=win", games, 14)


def _priced(no_bet=False):
    return pd.DataFrame([{"player_id": "p1", "player": "RB One", "team": "SEA", "opp": "DAL",
                          "is_home": True, "market": "rush_att", "line": 15.5, "over_odds": 1.9,
                          "under_odds": 1.9, "mean": 15.0, "p_over": 0.5, "p_push": 0.0,
                          "p_over_model": 0.5, "side": "over", "game_id": "g1", "no_bet": no_bet}])


def test_script_moves_blend_in_right_direction():
    rng = np.random.default_rng(0)
    margin = rng.normal(0, 13.5, 20000)
    carries = np.round(15 + 0.3 * margin + rng.normal(0, 3, 20000))   # more carries when ahead
    tab = scenario_table(_priced(), {("p1", "rush_att"): carries}, {("p1", "rush_att"): margin}, {}, 14)
    r = tab.iloc[0]
    assert r["home_blowout_p_over"] > 0.8 > 0.2 > r["away_blowout_p_over"]
    assert r["home_blowout_mean"] > r["away_blowout_mean"]
    assert best_by_script(tab, "home_blowout", 0.05, 5)["side"].iloc[0] == "over"
    tab_nb = scenario_table(_priced(True), {("p1", "rush_att"): carries}, {("p1", "rush_att"): margin}, {}, 14)
    assert best_by_script(tab_nb, "home_blowout", 0.05, 5).empty
