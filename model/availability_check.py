"""Availability check: compare the model's who-plays view with the book's lines.

A posted prop line means the book expects the player to play; a projected starter with no line
often means he is out or the role has changed. Week 13 2026: the model had RJ Harvey and
Emanuel Wilson out, started Zach Wilson over Spencer Rattler and did not project Jashaun
Corbin; bet365 had lines on all of them. Each swung projections by 5-10 carries.

Flags (``kind``):
  line_model_out       book line, model play_prob 0 (or the model starts another QB)
  line_model_doubtful  book line, model play_prob < 0.5
  line_model_questionable  book line, model play_prob 0.5-0.99 (questionable draw in the sims,
                       which also moves teammates' shares)
  line_not_projected   book line, player not in the model's player pool (no usage history)
  line_tiny_share      book line, player in the pool but projected ~0 for that market
  starter_no_line      model expects a starter-sized role (RB >= 8 carries, >= 4 receptions,
                       or the starting QB when the book lines another QB) but the book has no
                       line on him in any market
Practice participation and game status from the injury report are attached to each flag. The
free nflverse injury data carries one practice status per player-week (the latest report of the
week), not each Wed-Fri day.

Suggested overrides (play_prob 1) are produced for lined players the model has below 100%,
unless the injury report has them Out or Doubtful, or they did not practice (DNP); a QB the book
lines over the model's starter also gets the model's starter set to 0.
"""
from __future__ import annotations

import pandas as pd

from odds.names import match_players, normalize_name, normalize_team

STARTER_RUSH = 8.0
STARTER_REC = 4.0
MIN_LINES_PER_TEAM = 3   # teams with fewer lines are treated as not covered by the lines file
PRACTICE_SHORT = {"Full Participation in Practice": "Full",
                  "Limited Participation in Practice": "Limited",
                  "Did Not Participate In Practice": "DNP"}


def injury_info(inj: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """gsis_id -> report_status, practice (Full / Limited / DNP), injury for the target week."""
    w = inj[(inj["season"] == season) & (inj["week"] == week)]
    cols = ["gsis_id", "full_name", "team", "report_status", "practice_status", "report_primary_injury"]
    w = w[[c for c in cols if c in w.columns]].drop_duplicates("gsis_id", keep="last").copy()
    w["practice"] = w.get("practice_status", pd.Series(dtype=object)).map(PRACTICE_SHORT)
    return w.rename(columns={"report_primary_injury": "injury"})


def _likely_out(report_status, practice) -> bool:
    return report_status in ("Out", "Doubtful") or practice == "DNP"


def check(players: pd.DataFrame, proj: pd.DataFrame, lines: pd.DataFrame, inj_info: pd.DataFrame,
          roster: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (flags, suggested_overrides).

    players: every player the model considered (WeekResult.players): team, player_id, name,
             position, play_prob, is_starting_qb.
    proj:    WeekResult.projections (player_id, market, mean).
    lines:   book lines (player, team, market, line).
    inj_info: from ``injury_info``.  roster: weekly roster rows (gsis_id, full_name, team, status).
    """
    empty = pd.DataFrame(columns=["kind", "player", "team", "market", "line", "model_play_prob",
                                  "model_mean", "report_status", "practice", "injury", "note"])
    if lines.empty or players.empty:
        return empty, pd.DataFrame(columns=["player", "team", "play_prob"])
    teams = set(players["team"])
    lines = lines.copy()
    lines["team"] = lines["team"].map(normalize_team)
    lines = lines[lines["team"].isin(teams)]
    # a traded player can sit in both teams' pools: keep the row where the model plays him
    pool = players.sort_values("play_prob", ascending=False).drop_duplicates(["player_id", "team"])
    m = match_players(lines, pool[["player_id", "name", "team"]])
    pp = pool.drop_duplicates("player_id").set_index("player_id")
    ppt = pool.set_index(["player_id", "team"])["play_prob"]   # this team's row for a traded player
    mean = proj.set_index(["player_id", "market"])["mean"].to_dict() if len(proj) else {}
    info = inj_info.set_index("gsis_id") if len(inj_info) else pd.DataFrame()
    inj_by_name = ({(normalize_name(r.full_name), r.team): r.Index for r in info.itertuples()}
                   if len(info) and "full_name" in info else {})

    def inj(pid, name=None, team=None):
        if pid is None and name is not None:
            pid = inj_by_name.get((normalize_name(name), team))
        if pid is not None and len(info) and pid in info.index:
            r = info.loc[pid]
            return tuple(v if isinstance(v, str) else None
                         for v in (r.get("report_status"), r.get("practice"), r.get("injury")))
        return None, None, None

    rows, sugg = [], []
    qb_lined = {}
    for r in m.itertuples(index=False):
        pid = r.player_id if isinstance(r.player_id, str) else None
        if pid is not None and pp.loc[pid, "position"] == "QB":
            qb_lined.setdefault(r.team, set()).add(pid)
        rs, pr, injury = inj(pid, r.player, r.team)
        base = {"player": r.player, "team": r.team, "market": r.market, "line": r.line,
                "report_status": rs, "practice": pr, "injury": injury}
        if pid is None:
            note = _roster_note(roster, r.player, r.team)
            rows.append({**base, "kind": "line_not_projected", "model_play_prob": None,
                         "model_mean": None, "note": note})
            continue
        p = float(ppt.get((pid, r.team), pp.loc[pid, "play_prob"]))
        mu = mean.get((pid, r.market))
        if p < 0.5:
            kind = "line_model_out" if p == 0 else "line_model_doubtful"
            note = "book expects him to play"
            if pp.loc[pid, "position"] == "QB":
                note = "book lines a QB the model does not start"
            if _likely_out(rs, pr):
                note += f"; but report {rs or '-'} / practice {pr or '-'}: check news"
            else:
                sugg.append({"player": r.player, "team": r.team, "play_prob": 1.0})
            rows.append({**base, "kind": kind, "model_play_prob": p, "model_mean": mu, "note": note})
        elif p < 1.0:
            note = "book expects him to play"
            if _likely_out(rs, pr):
                note += f"; but report {rs or '-'} / practice {pr or '-'}: check news"
            else:
                sugg.append({"player": r.player, "team": r.team, "play_prob": 1.0})
            rows.append({**base, "kind": "line_model_questionable", "model_play_prob": p,
                         "model_mean": mu, "note": note})
        elif mu is None:
            rows.append({**base, "kind": "line_tiny_share", "model_play_prob": p, "model_mean": None,
                         "note": "in pool but projected ~0: role change?"})

    lined_ids = set(m["player_id"].dropna())
    n_lines = lines.groupby("team").size()
    covered = set(n_lines[n_lines >= MIN_LINES_PER_TEAM].index)
    for r in pool[pool["play_prob"] >= 0.5].itertuples(index=False):
        if r.team not in covered or r.player_id in lined_ids:
            continue
        mr, mc = mean.get((r.player_id, "rush_att"), 0.0), mean.get((r.player_id, "receptions"), 0.0)
        why = None
        if r.position == "QB":
            if r.is_starting_qb and qb_lined.get(r.team):
                others = ", ".join(pp.loc[q, "name"] for q in qb_lined[r.team])
                why = f"model starts him; book lines {others}"
                sugg.append({"player": r.name, "team": r.team, "play_prob": 0.0})
        elif mr >= STARTER_RUSH:
            why = f"projected {mr:.1f} carries"
        elif mc >= STARTER_REC:
            why = f"projected {mc:.1f} receptions"
        if why:
            rs, pr, injury = inj(r.player_id)
            if _likely_out(rs, pr):
                why += f"; report {rs or '-'} / practice {pr or '-'}"
            rows.append({"kind": "starter_no_line", "player": r.name, "team": r.team, "market": None,
                         "line": None, "model_play_prob": r.play_prob,
                         "model_mean": mr if mr >= mc else mc, "report_status": rs, "practice": pr,
                         "injury": injury, "note": why})
    flags = pd.DataFrame(rows, columns=empty.columns) if rows else empty
    order = {k: i for i, k in enumerate(["line_model_out", "line_not_projected", "line_model_doubtful",
                                         "line_model_questionable", "starter_no_line", "line_tiny_share"])}
    flags = flags.sort_values(["kind", "team", "player"], key=lambda s: s.map(order) if s.name == "kind" else s)
    sugg = pd.DataFrame(sugg, columns=["player", "team", "play_prob"]).drop_duplicates(["player", "team"])
    return flags.reset_index(drop=True), sugg.reset_index(drop=True)


def _roster_note(roster: pd.DataFrame | None, player: str, team: str) -> str:
    if roster is None or roster.empty:
        return "no usage history on this team"
    r = roster[roster["full_name"].map(normalize_name) == normalize_name(player)]
    if r.empty:
        return "not on any roster in the data: check the name"
    on_team = r[r["team"] == team]
    if on_team.empty:
        return f"on {r['team'].iloc[-1]} roster in the data, not {team}"
    return f"on roster ({on_team['status'].iloc[-1]}), no recent usage: not projected"


def merge_overrides(existing: pd.DataFrame | None, suggested: pd.DataFrame) -> pd.DataFrame:
    """Suggested overrides added to the user's; the user's own rows win."""
    if existing is None or existing.empty:
        return suggested.copy()
    key = lambda d: d["player"].map(normalize_name) + "|" + d["team"].map(normalize_team)
    s = suggested[~key(suggested).isin(set(key(existing)))]
    return pd.concat([existing, s], ignore_index=True)


def format_flags(flags: pd.DataFrame) -> list[str]:
    """One console line per player and flag (markets joined)."""
    out = []
    for (_, player, team), g in flags.groupby(["kind", "player", "team"], sort=False):
        r = g.iloc[0]
        mk = ", ".join(f"{m} {ln:g}" for m, ln in zip(g["market"], g["line"]) if isinstance(m, str))
        mk = f" {mk}" if mk else ""
        pp = "" if pd.isna(r["model_play_prob"]) else f" model p={r['model_play_prob']:.0%}"
        st = "/".join(x for x in (r["report_status"], r["practice"]) if isinstance(x, str))
        st = f" [{st}]" if st else ""
        out.append(f"  {r['kind']:<24}{player:<24}{team:>4}{mk}{pp}{st}: {r['note']}")
    return out
