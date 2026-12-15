import pandas as pd

from config import Config
from run_week import select_card, share_swing


def test_share_swing_parses_market_kind():
    note = "-39% carry: Emanuel Wilson back (p=100%, hist(4g)), -1% target: E W back, +2% carry: X out"
    assert share_swing(note, "rush_att") == 0.41
    assert share_swing(note, "receptions") == 0.01
    assert share_swing(None, "rush_att") == 0.0


def test_card_caps_and_skips_swings():
    cfg = Config(card_min_ev=0.03, card_max_bets=2)
    p = pd.DataFrame({"ev": [0.30, 0.20, 0.10, 0.05, 0.01],
                      "market": ["rush_att"] * 5,
                      "inj_note": ["-39% carry: X back", None, None, None, None]})
    assert list(select_card(p, cfg)) == [False, True, True, False, False]


def test_role_tags():
    import pandas as pd
    from model.roles import role_tag, tag_roles
    assert role_tag("QB", "rush_att", 1, 0.0, 1.0) == "QB new starter"
    assert role_tag("QB", "rush_att", 9, 0.0, 1.0) == "QB established"
    assert role_tag("RB", "rush_att", None, 0.06, 0.7) == "role moved"
    assert role_tag("RB", "rush_att", None, 0.01, 0.2) == "backup"
    assert role_tag("WR", "receptions", None, 0.0, 0.8) == "settled"
    p = pd.DataFrame({"player_id": ["q", "r"], "team": ["ATL", "ATL"], "position": ["QB", "RB"],
                      "market": ["rush_att", "rush_att"], "snap_share": [1.0, 0.6],
                      "inj_note": [None, "+12% carry: X out (p=0%, hist(4g))"]})
    assert tag_roles(p, {("q", "ATL"): 5}).tolist() == ["QB established", "role moved"]
