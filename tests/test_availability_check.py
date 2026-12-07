import pandas as pd

from model.availability_check import check, merge_overrides


def _players():
    return pd.DataFrame([
        # team, player_id, name, position, play_prob, is_starting_qb
        ("NO", "q1", "Zach Wilson", "QB", 1.0, True),
        ("NO", "q2", "Spencer Rattler", "QB", 0.0, False),
        ("NO", "r1", "Alvin Kamara", "RB", 1.0, False),
        ("DEN", "r2", "RJ Harvey", "RB", 0.75, False),
        ("DEN", "r3", "Jonah Coleman", "RB", 1.0, False),
        ("DEN", "w1", "Courtland Sutton", "WR", 1.0, False),
        ("SEA", "r4", "Emanuel Wilson", "RB", 0.0, False),
        ("SEA", "r5", "Zach Charbonnet", "RB", 1.0, False),
        ("SEA", "w2", "Jaxon Smith-Njigba", "WR", 1.0, False),
    ], columns=["team", "player_id", "name", "position", "play_prob", "is_starting_qb"])


def _proj():
    return pd.DataFrame([
        ("q1", "rush_att", 3.0), ("r1", "rush_att", 15.0), ("r2", "rush_att", 7.0),
        ("r3", "rush_att", 14.0), ("w1", "receptions", 5.0), ("r5", "rush_att", 16.0),
        ("w2", "receptions", 7.5),
    ], columns=["player_id", "market", "mean"])


def _lines():
    return pd.DataFrame([
        ("Spencer Rattler", "NO", "rush_att", 3.5), ("Alvin Kamara", "NO", "rush_att", 14.5),
        ("Alvin Kamara", "NO", "receptions", 3.5),
        ("RJ Harvey", "DEN", "rush_att", 4.5), ("Jonah Coleman", "DEN", "rush_att", 13.5),
        ("Courtland Sutton", "DEN", "receptions", 4.5),
        ("Emanuel Wilson", "SEA", "rush_att", 5.5), ("Zach Charbonnet", "SEA", "rush_att", 15.5),
        ("Jashaun Corbin", "SEA", "rush_att", 3.5),
    ], columns=["player", "team", "market", "line"])


def _inj():
    return pd.DataFrame([("r2", "RJ Harvey", "DEN", "Questionable", "Full", "Knee")],
                        columns=["gsis_id", "full_name", "team", "report_status", "practice", "injury"])


def test_flags_week13_style_misses():
    flags, sugg = check(_players(), _proj(), _lines(), _inj())
    kinds = {(r.player, r.kind) for r in flags.itertuples()}
    assert ("Spencer Rattler", "line_model_out") in kinds
    assert ("Emanuel Wilson", "line_model_out") in kinds
    assert ("RJ Harvey", "line_model_questionable") in kinds
    assert ("Jashaun Corbin", "line_not_projected") in kinds
    assert ("Zach Wilson", "starter_no_line") in kinds          # model's QB, book lines Rattler
    assert ("Jaxon Smith-Njigba", "starter_no_line") in kinds   # 7.5 rec projected, no line
    s = sugg.set_index("player")["play_prob"].to_dict()
    assert s == {"Spencer Rattler": 1.0, "RJ Harvey": 1.0, "Emanuel Wilson": 1.0, "Zach Wilson": 0.0}
    harvey = flags[flags["player"] == "RJ Harvey"].iloc[0]
    assert harvey["practice"] == "Full"


def test_dnp_player_not_suggested():
    inj = pd.DataFrame([("r4", "Emanuel Wilson", "SEA", "Out", "DNP", "Ankle")],
                       columns=["gsis_id", "full_name", "team", "report_status", "practice", "injury"])
    flags, sugg = check(_players(), _proj(), _lines(), inj)
    assert "Emanuel Wilson" not in set(sugg["player"])
    assert "check news" in flags.loc[flags["player"] == "Emanuel Wilson", "note"].iloc[0]


def test_uncovered_team_not_flagged_for_missing_lines():
    lines = _lines()
    lines = lines[lines["team"] != "SEA"]
    flags, _ = check(_players(), _proj(), lines, _inj())
    assert "Jaxon Smith-Njigba" not in set(flags["player"])


def test_user_overrides_win():
    existing = pd.DataFrame([("Spencer Rattler", "NO", 0.0)], columns=["player", "team", "play_prob"])
    sugg = pd.DataFrame([("Spencer Rattler", "NO", 1.0), ("RJ Harvey", "DEN", 1.0)],
                        columns=["player", "team", "play_prob"])
    m = merge_overrides(existing, sugg).set_index("player")["play_prob"]
    assert m["Spencer Rattler"] == 0.0 and m["RJ Harvey"] == 1.0
