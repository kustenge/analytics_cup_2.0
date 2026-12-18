"""Block height: which way of defending let the opponent through most often.

SkillCorner's phases of play say, for every phase, how the team without the ball was defending: a low, medium or high block, a
defending transition or quick break, or something else (direct play, set play, chaotic). Every break is given the block of the
moment the ball was played (t0). The exposure is the time each team spent defending in each block, so blocks are compared per
10 minutes, not in raw counts. The label is checked against the tracking: the median distance of the back line from its goal
line in each block (a high block should sit higher than a low one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import breakdown, config

GROUP = {"low_block": "low block", "medium_block": "medium block", "high_block": "high block",
         "defending_transition": "transition", "defending_quick_break": "transition"}
ORDER = ["high block", "medium block", "low block", "transition", "other"]
SAMPLE_EVERY = 10                     # frames between two looks at the back line (1 s)


PHASE = {"high block": "Organized Defence", "medium block": "Organized Defence", "low block": "Organized Defence",
         "transition": "Defensive Transition"}


def group(phase) -> str:
    return GROUP.get(str(phase), "other")


def defensive_phase(phase) -> str:
    """The defensive phase of a SkillCorner out-of-possession phase type ("unknown" without phases of play)."""
    if not phase:
        return "unknown"
    if "set_play" in str(phase):
        return "Defensive Set Pieces"
    return PHASE.get(group(phase), "other")


def phase_at(m, frame_id, att_home: bool | None = None) -> str:
    """SkillCorner's out-of-possession phase type at a frame ("" when unknown). att_home: only a phase in which that team had
    the ball (the phase of the other team's possession is not ours to read)."""
    ph = m.phases
    if ph is None or "team_out_of_possession_phase_type" not in ph:
        return ""
    w = ph[(ph["frame_start"] <= frame_id) & (ph["frame_end"] >= frame_id)]
    if att_home is not None and "team_in_possession_id" in ph:
        w = w[w["team_in_possession_id"] == m.team_id(att_home)]
    return str(w["team_out_of_possession_phase_type"].iloc[0]) if len(w) else ""


def exposure(m) -> pd.DataFrame:
    """Minutes each team defended in each block, and the median height of its back line and gap to the middle line there."""
    ph = m.phases
    cols = ["def_home", "block", "minutes", "back_line_m", "gap_m"]
    if ph is None or not {"team_in_possession_id", "team_out_of_possession_phase_type", "frame_start", "frame_end"} <= set(ph):
        return pd.DataFrame(columns=cols)
    rows = []
    for d in (True, False):
        mine = ph[ph["team_in_possession_id"] == m.team_id(not d)]
        for blk in ORDER:
            g = mine[mine["team_out_of_possession_phase_type"].map(group) == blk]
            frames = int((g["frame_end"] - g["frame_start"] + 1).clip(lower=0).sum())
            heights, gaps = [], []
            for a, b in zip(g["frame_start"], g["frame_end"]):
                for f in range(int(a), int(b) + 1, SAMPLE_EVERY):
                    i = m.idx(f)
                    if i < 0 or m.frames[i] != f:
                        continue
                    ln = breakdown.lines(m, d, i)
                    if ln is not None:
                        heights.append(ln["back"])
                        gaps.append(ln["middle"] - ln["back"])
            rows.append({"def_home": d, "block": blk, "minutes": frames / config.FPS / 60,
                         "back_line_m": float(np.median(heights)) if heights else np.nan,
                         "gap_m": float(np.median(gaps)) if gaps else np.nan})
    return pd.DataFrame(rows, columns=cols)


def table(m, br: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """Per team and block: minutes, breaks, breaks per 10 minutes, breaks that went on to a shot, goals."""
    rows = []
    for d in (True, False):
        for blk in ORDER:
            e = exp[(exp["def_home"] == d) & (exp["block"] == blk)] if len(exp) else exp
            g = br[(br["def_home"] == d) & (br["block"] == blk)] if len(br) else br
            minutes = float(e["minutes"].iloc[0]) if len(e) else np.nan
            n, shot = len(g), int((g["level"] >= 2).sum()) if len(g) else 0
            rows.append({"defending": m.team(d), "def_home": d, "block": blk, "minutes": minutes, "breaks": n, "to_shot": shot,
                         "goals": int((g["level"] >= 4).sum()) if len(g) else 0,
                         "breaks_per_10min": 10 * n / minutes if minutes and minutes > 0 else np.nan,
                         "shots_after_break_per_10min": 10 * shot / minutes if minutes and minutes > 0 else np.nan,
                         "back_line_m": float(e["back_line_m"].iloc[0]) if len(e) else np.nan,
                         "gap_m": float(e["gap_m"].iloc[0]) if len(e) else np.nan})
    t = pd.DataFrame(rows)
    return t[(t["minutes"].fillna(0) > 0) | (t["breaks"] > 0)].reset_index(drop=True)
