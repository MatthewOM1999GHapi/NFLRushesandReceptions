import numpy as np
import pandas as pd

from grade_week import add_clv, attach_results, combine_results, grade, summarize


def _bets():
    return pd.DataFrame([
        ("p1", "A One", "DEN", "rush_att", 14.5, 1.9, 1.9, "over"),
        ("p2", "B Two", "DEN", "receptions", 3.5, 2.0, 1.8, "under"),
        ("p3", "C Three", "DEN", "receptions", 2.0, 1.9, 1.9, "over"),
        (None, "D Four", "DEN", "receptions", 1.5, 1.9, 1.9, "over"),
        ("p5", "E Five", "SEA", "rush_att", 9.5, 1.9, 1.9, "under"),
        ("p6", "F Six", "DEN", "rush_att", 4.5, 1.9, 1.9, "under"),
    ], columns=["player_id", "player", "team", "market", "line", "over_odds", "under_odds", "side"])


def _results():
    stats = pd.DataFrame([("p1", "A One", "DEN", 18, 1, True), ("p2", "B Two", "DEN", 0, 5, True),
                          ("p3", "C Three", "DEN", 0, 2, True)],
                         columns=["player_id", "name", "team", "rush_att", "receptions", "played"])
    snaps = pd.DataFrame([("D. Four", "DEN", 20.0)], columns=["player", "team", "offense_snaps"])
    snaps["player"] = "D Four"
    return combine_results(stats, snaps)


def test_grade_outcomes():
    b = grade(attach_results(_bets(), _results()))
    res = dict(zip(b["player"], b["result"]))
    assert res == {"A One": "win", "B Two": "loss", "C Three": "push", "D Four": "loss",
                   "E Five": "pending", "F Six": "void"}
    assert np.isclose(b["units"].sum(), 0.9 - 1 - 1)
    s = summarize(b).iloc[0]
    assert s["bets"] == 4 and s["record"] == "1-2-1"


def test_clv_same_line_and_move():
    b = grade(attach_results(_bets(), _results()))
    close = pd.DataFrame([("A One", "DEN", "rush_att", 14.5, 1.7, 2.1),
                          ("B Two", "DEN", "receptions", 4.5, 1.9, 1.9)],
                         columns=["player", "team", "market", "line", "over_odds", "under_odds"])
    c = add_clv(b, close).set_index("player")
    nv_over = (1 / 1.7) / (1 / 1.7 + 1 / 2.1)
    assert np.isclose(c.loc["A One", "clv"], 1.9 * nv_over - 1)
    assert c.loc["A One", "line_move"] == 0
    assert c.loc["B Two", "line_move"] == -1 and np.isnan(c.loc["B Two", "clv"])  # under, line went up


def test_margin_and_by_one():
    b = _bets()
    b.loc[len(b)] = ("p7", "G Seven", "DEN", "rush_att", 15.5, 1.9, 1.9, "under")
    stats = pd.DataFrame([("p1", "A One", "DEN", 15, 1, True), ("p2", "B Two", "DEN", 0, 5, True),
                          ("p7", "G Seven", "DEN", 16, 0, True)],
                         columns=["player_id", "name", "team", "rush_att", "receptions", "played"])
    g = grade(attach_results(b, combine_results(stats, pd.DataFrame(columns=["player", "team", "offense_snaps"]))))
    r = g.set_index("player")
    assert r.loc["A One", "margin"] == 0.5 and r.loc["A One", "by_one"]          # over 14.5, got 15
    assert r.loc["G Seven", "margin"] == -0.5 and r.loc["G Seven", "by_one"]     # under 15.5, got 16
    assert r.loc["B Two", "margin"] == -1.5 and not r.loc["B Two", "by_one"]     # under 3.5, got 5
    from grade_week import noise_report
    txt = noise_report(g[g["result"].isin(["win", "loss"])].assign(p_side=0.55, ev=0.05))
    assert "decided by one:   2 (1-1" in txt
