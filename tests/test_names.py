import pandas as pd
import pytest

from odds.base import validate
from odds.names import match_players, normalize_name


def test_normalize_suffix_and_punctuation():
    assert normalize_name("Michael Penix Jr.") == "michael penix"
    assert normalize_name("Amon-Ra St. Brown") == "amon ra st brown"
    assert normalize_name("Ja'Marr Chase") == "jamarr chase"
    assert normalize_name("Kenneth Walker III") == "kenneth walker"


def test_match_uses_team_to_disambiguate():
    players = pd.DataFrame({"player_id": ["1", "2"], "name": ["Josh Allen", "Josh Allen"],
                            "team": ["BUF", "JAX"]})
    lines = pd.DataFrame({"player": ["Josh Allen", "Josh Allen"], "team": ["BUF", "JAC"],
                          "market": ["rush_att"] * 2})
    m = match_players(lines, players)
    assert m["player_id"].tolist() == ["1", "2"]


def test_match_initial_fallback_and_unmatched():
    players = pd.DataFrame({"player_id": ["9"], "name": ["Jaxon Smith-Njigba"], "team": ["SEA"]})
    lines = pd.DataFrame({"player": ["J. Smith-Njigba", "Nobody Here"], "team": ["SEA", "SEA"],
                          "market": ["receptions"] * 2})
    m = match_players(lines, players)
    assert m["player_id"].iloc[0] == "9"
    assert m["player_id"].iloc[1] is None or pd.isna(m["player_id"].iloc[1])


def test_validate_rejects_american_odds_and_bad_market():
    good = pd.DataFrame({"player": ["A"], "team": ["BUF"], "market": ["rush_att"], "line": [10.5],
                         "over_odds": [1.9], "under_odds": [1.9]})
    assert len(validate(good, "t")) == 1
    with pytest.raises(ValueError):
        validate(good.assign(over_odds=-110), "t")
    with pytest.raises(ValueError):
        validate(good.assign(market="rush_yds"), "t")


def test_match_players_traded_player_in_several_pools():
    import pandas as pd
    from odds.names import match_players
    players = pd.DataFrame([("d1", "Andy Dalton", "CAR"), ("d1", "Andy Dalton", "PHI"),
                            ("d1", "Andy Dalton", "ATL")], columns=["player_id", "name", "team"])
    lines = pd.DataFrame([("Andy Dalton", "ATL", "rush_att", 1.5)], columns=["player", "team", "market", "line"])
    assert match_players(lines, players)["player_id"].iloc[0] == "d1"
