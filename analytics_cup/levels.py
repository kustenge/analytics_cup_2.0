"""The three levels of the answer: the team (collective), each line or group (unit), each player (individual); and the list of
moments to watch on video. A collective value is a structure of the team (its length, how many stood behind the ball), never the
mean of individual values."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config
from analytics_cup.causes import KEYS, LABEL, LEVEL, PROCESS

PROCESSES = ("information", "decision", "execution")
TIERS = ("individual", "unit", "collective")
INDIVIDUAL = [k for k in KEYS if LEVEL[k] == "individual"]


def name(m, pid) -> str:
    if pid is None or (isinstance(pid, float) and np.isnan(pid)) or int(pid) not in m.roster.index:
        return ""
    r = m.roster.loc[int(pid)]
    num = f"{int(r['number'])} " if pd.notna(r["number"]) else ""
    return f"{num}{r['name']}"


def causes_of(r) -> str:
    return "; ".join(LABEL[k] for k in KEYS if bool(r[k]))


def funnel(m, ep: pd.DataFrame) -> pd.DataFrame:
    """Per defending team: episodes faced; the outcomes favourable to the defence, each counted on its own (an episode can have
    several, and a favourable outcome is not proof of good defending); the episodes whose outcome cannot be read; and what the
    opponent got (separate counts)."""
    rows = []
    for d in (True, False):
        g = ep[ep["def_home"] == d] if len(ep) else ep
        n = lambda c: int((g[c] == True).sum()) if len(g) else 0  # noqa: E731,E712 - None = not decidable, not False
        rows.append({"defending": m.team(d), "def_home": d, "episodes": len(g),
                     "possession_recovered": n("possession_recovered"), "progression_prevented": n("progression_prevented"),
                     "no_major_threat_conceded": n("no_major_threat_conceded"),
                     "defensive_action_success": n("defensive_action_success") if m.events is not None else np.nan,
                     "outcome_inconclusive": n("outcome_inconclusive"),
                     "won_ball": n("won_ball"), "won_after_press": n("won_after_press"), "progressed": n("progressed"),
                     "box": n("box"), "shot": n("shot"), "on_target": n("on_target"), "goal": n("goal")})
    return pd.DataFrame(rows)


def team_table(m, br: pd.DataFrame, ep: pd.DataFrame, R: dict, gaps: dict) -> pd.DataFrame:
    """The collective level: what each team conceded and won, and its structure (length, width, transitions)."""
    f = funnel(m, ep).set_index("def_home")
    rows = []
    for d in (True, False):
        g = br[br["def_home"] == d]
        row = {"def_home": d, **f.loc[d].to_dict()}
        e = ep[ep["def_home"] == d] if len(ep) else ep
        tr = e[e["phase"] == "Defensive Transition"] if len(e) else e
        row.update({"won_at_m_median": float(e.loc[e["won_ball"], "won_at_m"].median()) if len(e) and e["won_ball"].any() else np.nan,
                    "transitions": len(tr),
                    "transition_recovered": int(tr["recovery_s"].notna().sum()) if len(tr) else 0,
                    "transition_recovery_s_median": float(tr["recovery_s"].median()) if len(tr) else np.nan,
                    "length_m_median": float(e["length_m"].median()) if len(e) else np.nan,
                    "width_m_median": float(e["width_m"].median()) if len(e) else np.nan,
                    "length_m_at_breaks": float(g["block_length_m"].median()) if len(g) else np.nan,
                    "width_m_at_breaks": float(g["block_width_m"].median()) if len(g) else np.nan})
        row.update({"breaks": len(g), "middle_line": int((g["line_no"] == 2).sum()), "back_line": int((g["line_no"] == 3).sum()),
                    "by_pass": int((g["kind"] == "pass").sum()), "by_carry": int((g["kind"] == "carry").sum()),
                    "after_regain": int((g["kind"] == "regain").sum()), "breaks_to_shot": int((g["level"] >= 2).sum()),
                    "breaks_no_factor": int((g["n_factors"] == 0).sum()) if len(g) else 0,
                    "press_distance_m": R["value"], "usual_gap_m": gaps.get(d, np.nan)})
        for k in KEYS:
            row[k] = int(g[k].sum()) if len(g) else 0
        rows.append(row)
    return pd.DataFrame(rows)


def ida(br: pd.DataFrame) -> pd.DataFrame:
    """Per team, level (individual / unit / collective) and process: breaks with at least one factor of that cell present, how
    many led to a shot, and the breaks where at least one of them could be evaluated (the denominator)."""
    rows = []
    for d, g in br.groupby("defending"):
        for t in TIERS:
            for p in PROCESSES:
                ks = [k for k in KEYS if LEVEL[k] == t and PROCESS[k] == p]
                hit = g[ks].any(axis=1) if ks else pd.Series(False, index=g.index)
                ev = (g[[k + "_state" for k in ks]].isin(["present", "absent"]).any(axis=1) if ks
                      else pd.Series(False, index=g.index))
                rows.append({"defending": d, "tier": t, "process": p, "factors": ", ".join(LABEL[k] for k in ks),
                             "breaks": int(hit.sum()), "to_shot": int((hit & (g["level"] >= 2)).sum()),
                             "evaluated": int(ev.sum()), "of_breaks": len(g)})
    return pd.DataFrame(rows)


def line_table(br: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, line), g in br.groupby(["defending", "line"]):
        row = {"defending": d, "line": line, "breaks": len(g), "to_shot": int((g["level"] >= 2).sum()),
               "to_goal": int((g["level"] >= 4).sum()), "median_gap_m": float(g["gap_m"].median()),
               "median_step_m": float(g["step_m"].median()), "median_block_length_m": float(g["block_length_m"].median())}
        for k in KEYS:
            row[k] = int(g[k].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def player_table(m, br: pd.DataFrame, ep: pd.DataFrame | None = None, cp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every defender with something to show: the breaks he was involved in (as the marker of the receiver, or as the nearest
    defender to an unpressed ball) and what he won (episodes ended by his regain, his pressing actions, regains after a press).
    'Involved' is not 'guilty': a break often has several authors; an individual factor whose owner is unclear is counted apart
    (inconclusive), not on him."""
    from analytics_cup.causes import status_of
    rows = {}
    minutes = np.isfinite(m.X).sum(axis=0) / config.FPS / 60
    known = set(m.pids)

    def get(pid):
        if pid not in rows:
            rr = m.roster.loc[pid]
            rows[pid] = {"player_id": pid, "player": name(m, pid), "team": rr["team"], "position": rr["role"],
                         "minutes": round(float(minutes[m.col(pid)]), 1) if pid in known else np.nan,
                         "involved": set(), "to_shot": set(), "goals": set(), "estimated": set(),
                         "nearest_no_pressure": 0, "marker_no_factor": 0, "inconclusive": 0, "information": 0, "decision": 0,
                         "execution": 0, "potential_failures": 0, "won_ball": 0, "won_after_press": 0, "presses": 0,
                         "pressed_carriers": 0, "pressed_then_won": 0, "pressed_then_broken": 0, "pressed_with_cover": 0,
                         **{k: 0 for k in INDIVIDUAL}}
        return rows[pid]

    for bi, r in br.iterrows():
        roles = []
        if pd.notna(r["marker"]):
            roles.append((int(r["marker"]), "marker"))
        if pd.notna(r["presser"]) and r["no_pressure"]:
            roles.append((int(r["presser"]), "presser"))
        for pid, role in roles:
            if pid not in m.roster.index:
                continue
            p = get(pid)
            p["involved"].add(bi)
            if r["level"] >= 2:
                p["to_shot"].add(bi)
            if r["level"] >= 4:
                p["goals"].add(bi)
            if role != "marker":
                p["nearest_no_pressure"] += 1
                continue
            if r["estimated"]:
                p["estimated"].add(bi)
            mine = [k for k in INDIVIDUAL if bool(r[k])]
            if mine and status_of(mine[0], r) == "inconclusive":
                p["inconclusive"] += 1
                continue
            for k in mine:
                p[k] += 1
            p["marker_no_factor"] += int(not mine)
            p["potential_failures"] += int(any(status_of(k, r) == "potential_failure" for k in mine))
            for proc in PROCESSES:                                   # breaks with at least one of his factors of that kind
                p[proc] += int(any(PROCESS[k] == proc for k in mine))
    if ep is not None and len(ep):
        for r in ep[ep["won_ball"]].itertuples():
            if pd.notna(r.won_by) and int(r.won_by) in m.roster.index and bool(m.roster.loc[int(r.won_by), "is_home"]) == bool(r.def_home):
                p = get(int(r.won_by))
                p["won_ball"] += 1
                p["won_after_press"] += int(r.won_after_press)
    if cp is not None and len(cp):                                   # defensive success: the carriers he pressed
        for r in cp[cp["pressure"] == "present"].itertuples():
            if pd.notna(r.presser) and int(r.presser) in m.roster.index:
                p = get(int(r.presser))
                p["pressed_carriers"] += 1
                p["pressed_then_won"] += int(r.outcome == "ball won")
                p["pressed_then_broken"] += int(r.outcome == "line broken")
                p["pressed_with_cover"] += int(r.cover == "cover_present")
    ev = m.events
    if ev is not None and "event_subtype" in ev:
        pr = ev[(ev["event_type"] == "on_ball_engagement") & ev["event_subtype"].isin(config.PRESS_SUBTYPES)].dropna(subset=["player_id"])
        for pid, n in pr["player_id"].astype(int).value_counts().items():
            if pid in m.roster.index and not bool(m.roster.loc[pid, "gk"]):
                get(pid)["presses"] += int(n)
    out = []
    for p in rows.values():
        p = dict(p)
        for k in ("involved", "to_shot", "goals", "estimated"):
            p[k] = len(p[k])
        out.append(p)
    cols = (["team", "player", "position", "minutes", "involved", "to_shot", "goals", "information", "decision", "execution",
             "potential_failures", "inconclusive"] + INDIVIDUAL + ["nearest_no_pressure", "marker_no_factor", "estimated",
             "won_ball", "won_after_press", "presses", "pressed_carriers", "pressed_then_won", "pressed_then_broken",
             "pressed_with_cover", "player_id"])
    t = pd.DataFrame(out, columns=cols)
    return t.sort_values(["team", "involved", "to_shot", "won_ball"], ascending=[True, False, False, False]).reset_index(drop=True)


def moments(m, br: pd.DataFrame) -> pd.DataFrame:
    """The breaks that led to a shot, the most dangerous first: what to watch on video."""
    g = br[br["level"] >= 2].copy()
    if g.empty:
        return pd.DataFrame(columns=["clock", "defending", "attacking", "outcome", "line", "kind", "receiver", "marker", "factors"])
    g["attacking"] = [m.team(bool(a)) for a in g["att_home"]]
    g["receiver_name"] = [name(m, p) for p in g["receiver"]]
    g["marker_name"] = [name(m, p) for p in g["marker"]]
    g["factors"] = [causes_of(r) or "none of the measured factors" for _, r in g.iterrows()]
    g = g.sort_values(["level", "t1"], ascending=[False, True])
    return g[["clock", "defending", "attacking", "outcome", "line", "kind", "receiver_name", "marker_name", "factors"]].rename(
        columns={"receiver_name": "receiver", "marker_name": "marker"})
