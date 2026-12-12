import pandas as pd

from config import Config
from features.injuries import availability
from features.qb_rush import starting_qb


def test_override_reaches_depth_chart_qb_outside_usage_pool():
    # MIA: McCord in the usage pool; Cook (rank 2) and Willis (rank 3) only on the depth chart.
    shares = pd.DataFrame({"player_id": ["mcc"], "name": ["Kyle McCord"], "position": ["QB"],
                           "dropbacks_pg": [30.0], "last_ord": [1]})
    ros = pd.DataFrame({"gsis_id": ["mcc"], "team": ["MIA"], "status": ["ACT"]})
    depth = pd.DataFrame({"team": ["MIA"] * 3, "pos_abb": ["QB"] * 3, "pos_rank": [1, 2, 3],
                          "gsis_id": ["mcc", "cook", "wil"],
                          "player_name": ["Kyle McCord", "Brady Cook", "Malik Willis"]})
    inj = pd.DataFrame(columns=["gsis_id", "team", "report_status"])
    ov = pd.DataFrame({"player": ["Malik Willis", "Kyle McCord", "Brady Cook"],
                       "team": ["MIA"] * 3, "play_prob": [1, 0, 0]})
    avail = availability(shares, "MIA", inj, 14, 14, ros, depth, ov, Config())
    assert avail["cook"] == 0 and avail["mcc"] == 0
    assert starting_qb("MIA", shares, avail, depth) == "wil"
