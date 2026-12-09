import numpy as np
import pandas as pd
import pytest

from config import Config
from features.injuries import fallback_weights
from features.player_shares import player_shares
from features.situational import STATES, recency_weights
from features.team_volume import ScriptModel
from model.simulate import TeamInputs, simulate_team
from features.team_volume import TeamGameSpec


def _pg(rows):
    base = {"season": 2026, "team": "AAA", "position": "RB", "offense_pct": 0.5, "targets": 0,
            "dropbacks": 0, "scrambles": 0, "team_tgt": 30}
    out = []
    for r in rows:
        d = {**base, **r}
        for s in STATES:  # put everything in the "close" state
            d[f"carries_d_{s}"] = d["carries_d"] if s == "close" else 0
            d[f"team_dr_{s}"] = d["team_dr"] if s == "close" else 0
            d[f"targets_{s}"] = d["targets"] if s == "close" else 0
            d[f"team_tgt_{s}"] = d["team_tgt"] if s == "close" else 0
        out.append(d)
    return pd.DataFrame(out)


def _tg(n):
    return pd.DataFrame({"team": "AAA", "season": 2026, "week": range(1, n + 1),
                         "game_id": [f"g{w}" for w in range(1, n + 1)], "designed_runs": 25,
                         "targets": 30})


def test_recency_weights_half_life():
    w = recency_weights(pd.Series([0, 3, 6]), 3.0)
    assert w == pytest.approx([1.0, 0.5, 0.25])
    w = recency_weights(pd.Series([0, 0]), 3.0, pd.Series([2026, 2025]), 2026, 0.5)
    assert w == pytest.approx([1.0, 0.5])


def test_shares_sum_to_at_most_one_and_track_usage():
    rows = []
    for w in range(1, 7):
        rows += [
            {"game_id": f"g{w}", "week": w, "player_id": "a", "name": "A", "carries_d": 15, "team_dr": 25},
            {"game_id": f"g{w}", "week": w, "player_id": "b", "name": "B", "carries_d": 8, "team_dr": 25},
            {"game_id": f"g{w}", "week": w, "player_id": "q", "name": "Q", "carries_d": 2, "team_dr": 25,
             "position": "QB"},
        ]
    pg = _pg(rows)
    cfg = Config(shrink_share_games=0.0)
    sh = player_shares(pg, _tg(6), "AAA", cfg, {"carry": {}, "target": {}}).set_index("player_id")
    assert sh["carry_share"].sum() == pytest.approx(1.0)
    assert sh.loc["a", "carry_share"] == pytest.approx(0.6)
    assert sh.loc["b", "carry_share"] == pytest.approx(0.32)
    # with shrinkage, shares are pulled toward the (zero here) prior and still sum to <= 1
    sh2 = player_shares(pg, _tg(6), "AAA", Config(shrink_share_games=1.0), {"carry": {}, "target": {}})
    assert sh2["carry_share"].sum() < 1.0


def test_recent_games_weigh_more():
    rows = [{"game_id": f"g{w}", "week": w, "player_id": "a", "name": "A",
             "carries_d": 5 if w < 5 else 20, "team_dr": 25} for w in range(1, 7)]
    sh = player_shares(_pg(rows), _tg(6), "AAA", Config(shrink_share_games=0.0),
                       {"carry": {}, "target": {}})
    plain = np.mean([5] * 4 + [20] * 2) / 25
    assert sh["carry_share"].iloc[0] > plain


def test_absent_fraction_detects_missed_games():
    rows = [{"game_id": f"g{w}", "week": w, "player_id": "a", "name": "A", "carries_d": 15, "team_dr": 25}
            for w in range(1, 7) if w not in (5, 6)]
    sh = player_shares(_pg(rows), _tg(6), "AAA", Config(), {"carry": {}, "target": {}})
    assert sh["absent_frac"].iloc[0] > 0.4
    assert bool(sh["missed_last"].iloc[0])


def test_fallback_weights_sum_to_one_and_prefer_same_position():
    mates = pd.DataFrame({"player_id": ["b", "c", "w"], "position": ["RB", "RB", "WR"],
                          "carry_share": [0.3, 0.1, 0.05]})
    w = fallback_weights("RB", mates, "carry_share")
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["b"] > w["c"] > w["w"]


def _sm():
    x = np.array([-20.0, 0.0, 20.0])
    return ScriptModel(plays_coef=np.array([62.0, 0.0, 0.0, 0.0]), plays_sd=0.01,
                       db_coef=np.array([0.6, 0.0, 0.0]), db_sd=1e-6, itt_mean=22.0,
                       kneel_x=x, kneel_y=np.zeros(3), state_x=x,
                       state_run=np.tile([0.0, 1.0, 0.0], (3, 1)), state_tgt=np.tile([0.0, 1.0, 0.0], (3, 1)),
                       lg_neutral_spp=28.0, lg_plays=62.0, lg_scramble_rate=0.0, lg_sack_rate=0.0,
                       lg_target_per_throw=1.0)


def test_redistribution_conserves_share_in_simulation():
    """RB A (60%) is out; his share goes to B and C by v. Totals are conserved."""
    sm = _sm()
    players = pd.DataFrame({"player_id": ["a", "b", "c"], "name": list("ABC"), "position": ["RB"] * 3,
                            "play_prob": [0.0, 1.0, 1.0], "catch_rate": [0.8] * 3})
    full = np.array([[0.6] * 3, [0.3] * 3, [0.1] * 3])
    v = np.zeros((3, 3))
    v[0, 1], v[0, 2] = 0.75, 0.25
    spec = TeamGameSpec("AAA", "BBB", True, 22.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    ti = TeamInputs(spec, players, full, full, full, full, v, v, 0.0, None, 1e6, 1e6)
    res = simulate_team(np.random.default_rng(0), ti, np.zeros(4000), sm, True)
    runs = res["team"]["designed_runs"]
    c = res["rush_att"]
    assert c[:, 0].sum() == 0
    assert c.sum(axis=1) == pytest.approx(runs)
    share_b = c[:, 1].sum() / runs.sum()
    assert share_b == pytest.approx(0.3 + 0.6 * 0.75, abs=0.01)


def test_qb_rushing_from_starts_only():
    # QB "q" started g5-g6 (8 designed runs each) after four relief cameos (0 runs, 10% snaps)
    rows = []
    for w in range(1, 7):
        start = w >= 5
        rows += [{"game_id": f"g{w}", "week": w, "player_id": "q", "name": "Q", "position": "QB",
                  "carries_d": 8 if start else 0, "team_dr": 25, "offense_pct": 1.0 if start else 0.1,
                  "dropbacks": 30 if start else 2}]
    pg = _pg(rows)
    ratios = {"carry": {}, "target": {}}
    on = player_shares(pg, _tg(6), "AAA", Config(shrink_share_games=0.0), ratios).set_index("player_id")
    off = player_shares(pg, _tg(6), "AAA", Config(shrink_share_games=0.0, qb_starts_only=False),
                        ratios).set_index("player_id")
    assert on.loc["q", "carry_share"] == pytest.approx(8 / 25)
    assert off.loc["q", "carry_share"] < 0.25
    assert on.loc["q", "snap_share"] == pytest.approx(1.0)
    assert on.loc["q", "absent_frac"] == pytest.approx(0.0)   # cameo games still count as active


def test_recent_role_change_moves_share():
    # back "a": 30% of carries for six games, then 70% in the last two
    rows = []
    for w in range(1, 9):
        n = 17 if w >= 7 else 7
        rows += [{"game_id": f"g{w}", "week": w, "player_id": "a", "name": "A", "carries_d": n, "team_dr": 25},
                 {"game_id": f"g{w}", "week": w, "player_id": "b", "name": "B", "carries_d": 24 - n, "team_dr": 25}]
    pg = _pg(rows)
    ratios = {"carry": {}, "target": {}}
    base = player_shares(pg, _tg(8), "AAA", Config(shrink_share_games=0.0), ratios).set_index("player_id")
    rf = player_shares(pg, _tg(8), "AAA", Config(shrink_share_games=0.0, role_recent_weight=0.5),
                       ratios).set_index("player_id")
    gap = 17 / 25 - base.loc["a", "carry_share"]
    assert rf.loc["a", "carry_share"] == pytest.approx(base.loc["a", "carry_share"] + 0.5 * gap)
    assert rf.loc["b", "carry_share"] < base.loc["b", "carry_share"]
    assert rf.loc["a", "carry_share_close"] == pytest.approx(rf.loc["a", "carry_share"])
