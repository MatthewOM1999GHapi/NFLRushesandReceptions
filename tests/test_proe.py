import numpy as np
import pandas as pd
import pytest

from config import Config
from data import add_play_flags
from features.situational import neutral_mask
from features.team_volume import fit_script_model, implied_totals, team_game_table, team_profiles


def _plays(n, game="2026_01_AAA_BBB", team="AAA", pass_flags=None, xpass=0.55, score=0, wp=0.5,
           hsr=900, start_play=1, drive=1):
    pass_flags = pass_flags if pass_flags is not None else [1, 0] * (n // 2)
    return pd.DataFrame({
        "game_id": game, "play_id": np.arange(start_play, start_play + n), "season": 2026, "week": 1,
        "posteam": team, "defteam": "BBB" if team == "AAA" else "AAA",
        "play_type": ["pass" if f else "run" for f in pass_flags], "pass": pass_flags,
        "rush": [1 - f for f in pass_flags], "sack": 0, "qb_scramble": 0, "two_point_attempt": 0,
        "receiver_player_id": ["r1" if f else None for f in pass_flags], "complete_pass": 0,
        "score_differential": score, "wp": wp, "half_seconds_remaining": hsr, "xpass": xpass,
        "drive": drive, "game_seconds_remaining": np.arange(3000, 3000 - 30 * n, -30)[:n],
    })


def test_neutral_mask_excludes_blowouts_and_two_minute():
    p = add_play_flags(pd.concat([
        _plays(2),
        _plays(2, score=14, start_play=10),
        _plays(2, wp=0.9, start_play=20),
        _plays(2, hsr=100, start_play=30),
    ], ignore_index=True))
    m = neutral_mask(p)
    assert m.tolist() == [True, True] + [False] * 6


def test_proe_matches_hand_calculation():
    # 10 neutral plays, 7 dropbacks, xpass 0.55 everywhere -> PROE = 0.70 - 0.55 = 0.15
    flags = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    p = add_play_flags(_plays(10, pass_flags=flags))
    sched = pd.DataFrame({"game_id": ["2026_01_AAA_BBB"], "season": [2026], "week": [1],
                          "home_team": ["AAA"], "away_team": ["BBB"], "result": [3.0],
                          "spread_line": [2.5], "total_line": [44.5], "roof": ["dome"], "wind": [np.nan]})
    tg = team_game_table(p, sched)
    row = tg.iloc[0]
    assert row["proe_sum"] / row["neutral_pass"] == pytest.approx(0.15)
    assert row["dropbacks"] == 7 and row["designed_runs"] == 3
    assert row["itt"] == pytest.approx((44.5 + 2.5) / 2)


def test_profile_shrinks_proe_toward_zero():
    flags = [1] * 8 + [0] * 2
    p = add_play_flags(_plays(10, pass_flags=flags))
    sched = pd.DataFrame({"game_id": ["2026_01_AAA_BBB"], "season": [2026], "week": [1],
                          "home_team": ["AAA"], "away_team": ["BBB"], "result": [3.0],
                          "spread_line": [2.5], "total_line": [44.5], "roof": ["dome"], "wind": [np.nan]})
    tg = team_game_table(p, sched)
    raw = 0.8 - 0.55
    big = pd.concat([tg.assign(game_id=f"g{i}", margin=i % 7 - 3, itt=20 + i % 5,
                               plays=60 + i % 9, dropbacks=35 + i % 4) for i in range(40)])
    sm = fit_script_model(big)
    cfg = Config(shrink_team_proe=10.0)
    prof = team_profiles(tg, sm, cfg)
    assert 0 < prof.loc["AAA", "neutral_proe"] < raw
    assert prof.loc["AAA", "neutral_proe"] == pytest.approx(raw * 10 / (10 + 10))


def test_implied_totals_sign_convention():
    home, away = implied_totals(44.0, 6.0)  # home favored by 6
    assert home == 25.0 and away == 19.0
