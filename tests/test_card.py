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
