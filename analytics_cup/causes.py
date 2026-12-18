"""What was observed at every break: the contributing factors, measured on the positions at the pass (t0) and at the reception
(t1), each with a status, a level, a step of the process and a confidence.

The words matter. A factor is something observed at the moment the line was broken; it is not "the cause" of what followed.

  state    present            evaluated and found
           absent             evaluated and not found
           not_available      the data needed is missing (R not measured, a player or the ball not located, no usable pose);
                              absence needs every relevant player located, presence only the evidence that shows it
           not_applicable     the question does not arise at this break ("beaten one against one" on a pass, "did not go with his
                              man" when nobody was within R of the receiver, the line factors in a set piece)
           Only present and absent are counted, compared or shown as shares; the others are counted apart with their reason.

  status   vulnerability      a space or a relation the opponent could exploit (no expectation broken: being on the blind side
                              of the ball can be the right place to stand)
           potential_failure  an observed deviation from an explicit expectation, written next to the factor (EXPECT)
           confirmed_failure  a potential failure a reviewer confirmed on video (check.py, `--check` then `--score`)
           inconclusive       an individual factor whose owner cannot be named: no single defender had the receiver (below)
           not_available      the data for it is missing (no body pose, no pressing actions to measure R, no phases)
  level    individual (one player) / unit (two or more players: a line, the presser and his cover) / collective (the team:
           structures, not the mean of individual values)
  process  information (what he could know) / decision (what he chose) / execution (how he did it)

Who is involved
  marker     the defender nearest to the receiver when the pass was played (a run with the ball: the nearest defender within R
             goal-side of the ball)
  owner      the marker owns the receiver when he was the receiver's nearest defender in more than half of the frames of the
             CHECK_WINDOW_S before the pass; otherwise nobody did: the individual factors are inconclusive and the unit factor
             "no single marker" is recorded
  presser    the defender nearest to the ball when it was played

The factors (level, process, status). The only distance, R, is measured on the match (below).

  individual  information  his man on his blind side   vulnerability  ball and receiver more than 90 deg apart as seen from
                                                                         the marker (field of view 180 deg, looking at the ball)
              information  head turned away from his   vulnerability  his head more than 90 deg from the receiver at the pass
                           man (pose)
              information  head not turned to his man  potential      his head never within 90 deg of the receiver in the 3 s
                           for 3 s (pose)              failure        before the pass
                           (pose)                      failure
              execution    his man behind his body     vulnerability  the receiver more than 90 deg from his chest at the pass
                           (pose)
              decision     did not go with his man     potential      within R of the receiver at the pass, the receiver free
                                                       failure        (no defender within R) at the reception, and the marker
                                                                      did not move towards him
              execution    went with him, too late     potential      as above, but the marker did move towards him
                                                       failure
              execution    beaten one against one      potential      a run with the ball: a defender within R and goal-side
                                                       failure        of the ball at t0 is no longer goal-side at its end
  unit        decision     nobody pressed the ball     vulnerability  no defender within R of the ball when it was played
              decision     no single marker            vulnerability  no defender was the receiver's nearest for more than
                                                                      half of the 3 s before the pass (a hand-over)
              decision     pressed without cover       vulnerability  the presser within R of the ball and no teammate
                                                                      goal-side of him within R of him
              decision     lines further apart         vulnerability  middle line broken, the gap between middle and back
                                                                      line larger than this team's median when defending
              execution    runner kept onside          potential      back line broken by a pass to a player who stood
                                                       failure        between the deepest and the second-deepest defender
              execution    back line not dropping      potential      back line broken, the back line still or stepping up
                                                       failure        in the second before the pass, with nobody pressing
                                                       (vulnerability the ball (pressed: a vulnerability only)
                                                       when pressed)
              information  receiver on the blind side  vulnerability  a pass: the receiver more than 90 deg from the ball as seen
                           of his whole line                          from every player of the estimated line it broke
  collective  decision     outnumbered behind the ball vulnerability  at the reception, at least as many attackers as outfield
                                                                      defenders between the ball and our goal
              information  no head turned to the      vulnerability  none of our outfield players' heads within 90 deg of him
                           receiver (pose)                            at the pass
                           (pose)
              execution    block did not shift with    potential      a pass switched the ball SHIFT_MIN_M or more across; one
                           the ball                    failure        second after the reception the centre of our outfield
                                                                      players had moved less than SHIFT_SHARE of it that way

Where they apply. The line factors (lines apart, kept onside, not dropping) and the pressure factors (nobody pressed, no cover)
are not judged in Defensive Set Pieces (a set-piece taker is unpressed by law, the lines are not lines). A counter-attack is not
a factor: it is the phase, Defensive Transition, kept on every episode and break.

Confidence (a rule, not a score)
  high    every position the factor uses was seen by the camera (not estimated by SkillCorner) at its frames, and every
          distance it compares with R lies outside R's 90 % interval
  medium  one of the two does not hold
  low     neither holds

R, the pressing distance, is measured on the match: the distance between the presser and the ball at the start of SkillCorner's
pressing actions (on-ball engagements); R is the distance within which 9 of 10 of them start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import blocks, breakdown, config, sight

CAUSES = [
    # key, label, level, process, hidden (hard to see on a broadcast), status
    ("blind_side", "His man on his blind side", "individual", "information", True, "vulnerability"),
    ("out_of_view", "Head turned away from his man", "individual", "information", True, "vulnerability"),
    ("not_checked", "Head not turned to his man for 3 s", "individual", "information", True, "potential_failure"),
    ("body_away", "His man behind his chest", "individual", "execution", True, "vulnerability"),
    ("didnt_go", "Did not go with his man", "individual", "decision", False, "potential_failure"),
    ("too_late", "Went with his man, too late", "individual", "execution", False, "potential_failure"),
    ("beaten", "Beaten one against one", "individual", "execution", False, "potential_failure"),
    ("no_pressure", "Nobody pressed the ball", "unit", "decision", False, "vulnerability"),
    ("handover", "No single marker on the receiver", "unit", "decision", True, "vulnerability"),
    ("no_cover", "Pressed without cover", "unit", "decision", True, "vulnerability"),
    ("lines_apart", "Lines further apart than usual", "unit", "decision", True, "vulnerability"),
    ("kept_onside", "One defender kept the runner onside", "unit", "execution", True, "potential_failure"),
    ("not_dropping", "Back line not dropping at the pass", "unit", "execution", True, "potential_failure"),
    ("line_blind", "Receiver on the blind side of his whole line", "unit", "information", False, "vulnerability"),
    ("outnumbered", "Outnumbered behind the ball", "collective", "decision", False, "vulnerability"),
    ("no_shift", "Block did not shift with the ball", "collective", "execution", False, "potential_failure"),
    ("nobody_saw", "No head turned to the receiver", "collective", "information", True, "vulnerability"),
]
EXPECT = {
    "not_checked": "a marker turns his head to his man at least once in the 3 s before the ball is played to him",
    "didnt_go": "a marker within R of his man moves with him when the ball is played to him",
    "too_late": "a marker within R of his man is still within R of him at the reception",
    "beaten": "a defender within R and goal-side of a dribbler stays goal-side of him",
    "kept_onside": "the back line holds one height when a pass is played behind it",
    "not_dropping": "with nobody pressing the ball, the back line drops at the pass",
    "no_shift": f"when the ball is switched {config.SHIFT_MIN_M:.0f} m or more across, the block's centre moves at least "
                f"{config.SHIFT_SHARE:.0%} of that distance the same way by one second after the reception",
}
NOT_IN_SET_PIECES = ("no_pressure", "no_cover", "lines_apart", "kept_onside", "not_dropping")
SOURCE = {k: "tracking" for k in ("blind_side", "outnumbered", "no_shift")}
SOURCE.update({k: "tracking + events (pressing distance R)" for k in ("didnt_go", "too_late", "beaten", "no_pressure", "handover",
                                                                       "no_cover")})
SOURCE.update({k: "tracking (estimated lines)" for k in ("lines_apart", "kept_onside", "not_dropping", "line_blind")})
SOURCE.update({k: "tracking + body pose (experimental)" for k in ("out_of_view", "not_checked", "body_away", "nobody_saw")})
R_BASED = ("didnt_go", "too_late", "beaten", "no_pressure", "no_cover")
TIER_NAME = {"individual": "Individual", "unit": "Unit (coordination)", "collective": "Collective (organisation)"}
FAILURE_NAME = {"individual": "Individual failure", "unit": "Relational / coordination failure",
                "collective": "Collective / organisational failure"}
POSE_KNOWN = {"out_of_view": "head_known", "not_checked": "check_known", "body_away": "body_known", "nobody_saw": "team_known"}
KEYS = [c[0] for c in CAUSES]
LABEL = {c[0]: c[1] for c in CAUSES}
LEVEL = {c[0]: c[2] for c in CAUSES}
PROCESS = {c[0]: c[3] for c in CAUSES}
HIDDEN = {c[0]: c[4] for c in CAUSES}
STATUS = {c[0]: c[5] for c in CAUSES}
HEAD_S = 0.5


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _wilson(k: int, n: int, z: float = config.Z_90):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def press_distance(m) -> dict:
    """R: the distance within which PRESS_QUANTILE of the pressing actions of the match start, with a 90 % bootstrap interval."""
    ev = m.events
    if ev is None or "event_subtype" not in ev:
        return {"value": np.nan, "low": np.nan, "high": np.nan, "n": 0}
    e = ev[(ev["event_type"] == "on_ball_engagement") & ev["event_subtype"].isin(config.PRESS_SUBTYPES)].dropna(subset=["frame_start", "player_id"])
    d, known = [], set(m.pids)
    for r in e.itertuples():
        i = m.idx(r.frame_start)
        if i < 0 or r.player_id not in known:
            continue
        c = m.col(r.player_id)
        v = np.hypot(m.X[i, c] - m.bx[i], m.Y[i, c] - m.by[i])
        if np.isfinite(v):
            d.append(v)
    d = np.asarray(d)
    if len(d) < config.MIN_PRESSES:
        return {"value": np.nan, "low": np.nan, "high": np.nan, "n": len(d)}
    rng = np.random.default_rng(0)
    boot = np.quantile(rng.choice(d, (500, len(d))), config.PRESS_QUANTILE, axis=1)
    return {"value": float(np.quantile(d, config.PRESS_QUANTILE)), "low": float(np.quantile(boot, 0.05)),
            "high": float(np.quantile(boot, 0.95)), "n": len(d)}


def usual_gap(m, pp: pd.DataFrame, d: bool, step: int = 5) -> float:
    """Median gap (m) between the middle and the back line of team d while the opponent has the ball."""
    att = pp[pp["is_home"] != d]
    idx = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(att["i_start"], att["i_end"])] or [np.array([], int)]))
    gaps = []
    for i in idx[::step]:
        ln = breakdown.lines(m, d, int(i))
        if ln is not None:
            gaps.append(ln["middle"] - ln["back"])
    return float(np.nanmedian(gaps)) if gaps else np.nan


def _head(m, c: int, i: int, s: int) -> float:
    """Circular mean of the head direction of column c over the HEAD_S before frame i, in the defending frame (sign s)."""
    if m.head is None:
        return np.nan
    a = m.head[max(0, i - int(HEAD_S * config.FPS)):i + 1, c]
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan
    h = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    return float(wrap(h + (0.0 if s == 1 else np.pi)))


POSE_INDICATORS = ("chest_dir", "head_dir", "chest_ball_deg", "turn_s", "turn_deg_s", "turn_gap_frames", "knee_deg", "stance_m")


def owner_share(m, d: bool, rec: int, c: int, i0: int) -> float:
    """Share of the frames of the CHECK_WINDOW_S before the pass (same period, positions known) in which defender c was the
    receiver's nearest outfield defender (NaN when no frame is known)."""
    defs = np.flatnonzero(m.outfield(d))
    w = int(sight.CHECK_WINDOW_S * config.FPS)
    js = [j for j in range(max(0, i0 - w), i0 + 1) if m.period[j] == m.period[i0]]
    near = []
    for j in js:
        dd = np.hypot(m.X[j, defs] - m.X[j, rec], m.Y[j, defs] - m.Y[j, rec])
        if np.isfinite(dd).any():
            near.append(defs[int(np.nanargmin(dd))])
    return float(np.mean(np.array(near) == c)) if near else np.nan


PRESENT, ABSENT, NA, NAPP = "present", "absent", "not_available", "not_applicable"
STATES = (PRESENT, ABSENT, NA, NAPP)
PASS_KEYS = ("blind_side", "out_of_view", "not_checked", "body_away", "didnt_go", "too_late", "handover", "nobody_saw")


def cover_state(m, d: bool, i: int, cp: int, R: float):
    """Is the defender in column cp, pressing at frame i, covered? (state, metres to the nearest teammate goal-side of him, that
    teammate's id). cover_present: an outfield teammate goal-side of him (closer to our goal line) within R of him.
    cover_absent: every outfield teammate is located and none is. cover_not_available: R not measured, the presser not located,
    no teammate located, or a teammate missing (he could be the cover): absence needs complete information, presence only one
    witness."""
    X, Y, _, _ = m.norm(d, i)
    if not np.isfinite(R) or not np.isfinite(X[cp]):
        return "cover_not_available", np.nan, np.nan
    others = [c for c in np.flatnonzero(m.outfield(d)) if c != cp]
    known = [c for c in others if np.isfinite(X[c]) and np.isfinite(Y[c])]
    if not known:
        return "cover_not_available", np.nan, np.nan
    gs = {c: float(np.hypot(X[c] - X[cp], Y[c] - Y[cp])) for c in known if X[c] < X[cp]}
    near = min(gs, key=gs.get) if gs else None
    dist = gs[near] if near is not None else np.nan
    if near is not None and dist <= R:
        return "cover_present", dist, m.pids[near]
    if not m.complete(d, i):
        return "cover_not_available", dist, np.nan
    return "cover_absent", dist, np.nan


def _pose(m, group: str, known: bool, present: bool, what: str):
    ok, why = sight.pose_usable(m, group)
    if not ok:
        return NA, why
    if not known:
        return NA, f"{what} not known (joints missing or above the error limit)"
    return (PRESENT if present else ABSENT), ""


def describe(m, b: pd.DataFrame, R: float, gaps: dict, states: list | None = None) -> pd.DataFrame:
    """The indicators of every break and the state of every factor (adds columns to b): `<factor>` True when present and
    `<factor>_state` = present / absent (evaluated) / not_available (data missing) / not_applicable (the question does not arise
    at this break). states: a list that receives (break, factor, state, reason) for the diagnostics."""
    out, known = [], set(m.pids)
    Rok = bool(np.isfinite(R))
    for bi, r in b.iterrows():
        d, i0, i1, i2 = bool(r["def_home"]), int(r["t0"]), int(r["t1"]), int(r["t2"])
        kind, line_no = r["kind"], int(r["line_no"])
        s0 = m.sign(d, i0)
        X0, Y0, bx0, by0 = m.norm(d, i0)
        X1, Y1, bx1, by1 = m.norm(d, i1)
        defs = np.flatnonzero(m.outfield(d))
        atts = np.flatnonzero(m.outfield(not d))
        rec = m.col(r["receiver"]) if r["receiver"] in known else None
        st = {}

        def put(k, state, why=""):
            st[k] = (state, why)

        ph0 = blocks.phase_at(m, m.frames[i0], att_home=not d)
        row = dict(marker=np.nan, presser=np.nan, deepest=np.nan, press_m=np.nan, cover=np.nan, cover_m=np.nan, cover_by=np.nan,
                   marker_m=np.nan, free_m=np.nan, marker_speed_to_ball=np.nan, ball_man_deg=np.nan, head_man_deg=np.nan,
                   gap_m=np.nan, step_m=np.nan, line_speed=np.nan, att_behind=np.nan, def_behind=np.nan, caught_upfield=np.nan,
                   seconds_since_seen=np.nan, check_known=False, body_man_deg=np.nan, body_known=False, defenders_seeing=np.nan,
                   team_known=False, phase=ph0, block=blocks.group(ph0), phase_def=blocks.defensive_phase(ph0), estimated=False,
                   head_known=False, owner="", owner_share=np.nan, block_length_m=np.nan, block_width_m=np.nan, seen_key=False,
                   seen_all=False, not_applicable="", line_seeing=np.nan, shift_m=np.nan, switch_m=np.nan, **{k: np.nan for k in POSE_INDICATORS})
        key_cols = [] if rec is None else [rec]
        complete0, complete1 = m.complete(d, i0), m.complete(d, i1)
        ln0 = breakdown.lines(m, d, i0)
        # --- pressure on the ball at t0, and the cover of the presser -----------------------------------------------------
        dist_ball = np.hypot(X0[defs] - bx0, Y0[defs] - by0)
        cp = None
        if np.isfinite(dist_ball).any():
            k = int(np.nanargmin(dist_ball))
            cp = defs[k]
            row["presser"], row["press_m"] = m.pids[cp], float(dist_ball[k])
            if kind != "pass":
                key_cols.append(cp)
        if kind == "regain":
            put("no_pressure", NAPP, "the ball was won there: no pass or run to press")
        elif cp is None:
            put("no_pressure", NA, "ball or defenders not located")
        elif not Rok:
            put("no_pressure", NA, "pressing distance R not measured")
        elif row["press_m"] > R and not complete0:
            put("no_pressure", NA, "a defender not located: he could have been pressing")
        else:
            put("no_pressure", PRESENT if row["press_m"] > R else ABSENT)
        if st["no_pressure"][0] == ABSENT:
            cs, cm, cb = cover_state(m, d, i0, cp, R)
            row["cover"], row["cover_m"], row["cover_by"] = cs, cm, cb
            put("no_cover", {"cover_absent": PRESENT, "cover_present": ABSENT}.get(cs, NA),
                "" if cs != "cover_not_available" else "a teammate not located: he could have been covering")
        elif st["no_pressure"][0] == PRESENT:
            put("no_cover", NAPP, "nobody pressed the ball")
        else:
            put("no_cover", st["no_pressure"][0], st["no_pressure"][1])
        # --- the marker and his man (a pass) ------------------------------------------------------------------------------
        if kind != "pass":
            for k in PASS_KEYS:
                put(k, NAPP, "not a pass")
        elif rec is None or not np.isfinite(X0[rec]):
            for k in PASS_KEYS:
                put(k, NA, "receiver not located at the pass")
        else:
            dm = np.hypot(X0[defs] - X0[rec], Y0[defs] - Y0[rec])
            if not np.isfinite(dm).any():
                for k in PASS_KEYS:
                    put(k, NA, "defenders not located at the pass")
            else:
                k = int(np.nanargmin(dm))
                c = defs[k]
                row["marker"], row["marker_m"] = m.pids[c], float(dm[k])
                row["estimated"] = not (m.det[i0, c] and m.det[i1, c])
                key_cols.append(c)
                share = owner_share(m, d, rec, c, i0)
                row["owner_share"] = share
                row["owner"] = "unknown" if not np.isfinite(share) else "clear" if share > 0.5 else "unclear"
                row.update(sight.indicators(m, c, rec, i0, i2, s0))
                d1 = np.hypot(X1[defs] - X1[rec], Y1[defs] - Y1[rec])
                row["free_m"] = float(np.nanmin(d1)) if np.isfinite(d1).any() else np.nan
                # information: ball and man as seen from the marker (geometry), and his head (body pose)
                a_man = np.arctan2(Y0[rec] - Y0[c], X0[rec] - X0[c])
                if np.isfinite(bx0):
                    a_ball = np.arctan2(by0 - Y0[c], bx0 - X0[c])
                    row["ball_man_deg"] = float(np.degrees(abs(wrap(a_ball - a_man))))
                    put("blind_side", PRESENT if row["ball_man_deg"] > config.FIELD_OF_VIEW_DEG / 2 else ABSENT)
                else:
                    put("blind_side", NA, "ball not located at the pass")
                hd = _head(m, c, i0, s0) if sight.pose_usable(m, "moment")[0] else np.nan
                if np.isfinite(hd):
                    row["head_known"] = True
                    row["head_man_deg"] = float(np.degrees(abs(wrap(a_man - hd))))
                put("out_of_view", *_pose(m, "moment", row["head_known"], row["head_man_deg"] > config.FIELD_OF_VIEW_DEG / 2,
                                          "the marker's head"))
                row.update(sight.marker(m, c, rec, i0))
                row.update(sight.team(m, d, rec, i0))
                put("not_checked", *_pose(m, "window", row["check_known"], bool(row["not_checked"]), "the marker's head over the 3 s"))
                put("body_away", *_pose(m, "moment", row["body_known"], bool(row["body_away"]), "the marker's chest"))
                put("nobody_saw", *_pose(m, "moment", row["team_known"], bool(row["nobody_saw"]),
                                         "the heads of half our outfield players"))
                # decision / action: did he go with his man? (only for a marker within R of him: else he was not marking him)
                if not Rok:
                    for k in ("didnt_go", "too_late", "handover"):
                        put(k, NA, "pressing distance R not measured")
                elif dm[k] > R:
                    for k in ("didnt_go", "too_late", "handover"):
                        put(k, NAPP, "no defender within R of the receiver at the pass")
                else:
                    put("handover", NA, "ownership not measurable (positions missing in the 3 s before)") if row["owner"] == "unknown" \
                        else put("handover", PRESENT if row["owner"] == "unclear" else ABSENT)
                    dt = max((m.frames[i1] - m.frames[i0]) / config.FPS, 1 / config.FPS)
                    toward = np.nan
                    if np.isfinite(X1[c]) and np.isfinite(X1[rec]):
                        v = np.array([X1[c] - X0[c], Y1[c] - Y0[c]]) / dt
                        u = np.array([X1[rec] - X0[c], Y1[rec] - Y0[c]])
                        toward = float(v @ u / (np.linalg.norm(u) + 1e-9))
                    row["marker_speed_to_ball"] = toward
                    free = np.isfinite(row["free_m"]) and row["free_m"] > R
                    if not np.isfinite(row["free_m"]) or not np.isfinite(toward):
                        for k in ("didnt_go", "too_late"):
                            put(k, NA, "marker or receiver not located at the reception")
                    elif free and not complete1:
                        for k in ("didnt_go", "too_late"):
                            put(k, NA, "a defender not located at the reception: the receiver may not have been free")
                    elif free:
                        put("didnt_go", PRESENT if toward <= 0 else ABSENT)
                        put("too_late", PRESENT if toward > 0 else ABSENT)
                    else:
                        put("didnt_go", ABSENT)
                        put("too_late", ABSENT)
        # --- beaten one against one (a run with the ball) -------------------------------------------------------------------
        if kind != "carry":
            put("beaten", NAPP, "not a run with the ball")
        elif not Rok:
            put("beaten", NA, "pressing distance R not measured")
        elif not np.isfinite(bx0):
            put("beaten", NA, "ball not located at the start of the run")
        else:
            X2, _, bx2, _ = m.norm(d, i2)
            hb0, hb2 = bx0 + m.L / 2, bx2 + m.L / 2
            h0 = X0[defs] + m.L / 2
            near = np.isfinite(dist_ball) & (dist_ball <= R) & (h0 < hb0)
            if not near.any():
                put("beaten", NAPP if complete0 else NA, "no defender within R goal-side of the ball" if complete0 else
                    "a defender not located: he could have been in front of the dribbler")
            else:
                k = int(np.flatnonzero(near)[np.argmin(dist_ball[near])])
                c = defs[k]
                row["marker"], row["marker_m"] = m.pids[c], float(dist_ball[k])
                row["estimated"] = not (m.det[i0, c] and m.det[i2, c])
                row["owner"], row["owner_share"] = "clear", 1.0                # the defender in front of the dribbler
                key_cols.append(c)
                row.update(sight.indicators(m, c, None, i0, i2, s0))
                if np.isfinite(X2[c]) and np.isfinite(bx2):
                    put("beaten", PRESENT if X2[c] + m.L / 2 >= hb2 else ABSENT)  # at the end of the run he is behind the ball
                else:
                    put("beaten", NA, "defender or ball not located at the end of the run")
        # --- the estimated lines (geometric groups) -------------------------------------------------------------------------
        if ln0 is not None:
            row["gap_m"] = ln0["middle"] - ln0["back"]
            row["block_length_m"] = float(ln0["h"].max() - ln0["h"].min())
            ys = Y0[ln0["cols"]]
            row["block_width_m"] = float(np.nanmax(ys) - np.nanmin(ys))
            hs = np.sort(ln0["h"])
            row["deepest"] = m.pids[ln0["cols"][int(np.argmin(ln0["h"]))]]
            row["step_m"] = float(hs[1] - hs[0]) if len(hs) > 1 else np.nan
        groups_ok = ln0 is not None and complete0
        why_groups = "fewer than 5 outfield players located" if ln0 is None else "a defender not located: the groups may be wrong"
        if line_no != 2:
            put("lines_apart", NAPP, "the estimated back line was broken, not the middle one")
        elif not groups_ok:
            put("lines_apart", NA, why_groups)
        elif not np.isfinite(gaps.get(d, np.nan)):
            put("lines_apart", NA, "the usual gap of this team is not measured")
        else:
            put("lines_apart", PRESENT if row["gap_m"] > gaps[d] else ABSENT)
        if not (line_no == 3 and kind == "pass"):
            put("kept_onside", NAPP, "not a pass behind the estimated back line")
        elif not groups_ok or rec is None or not np.isfinite(X0[rec]):
            put("kept_onside", NA, why_groups if not groups_ok else "receiver not located at the pass")
        else:
            hr, hs = X0[rec] + m.L / 2, np.sort(ln0["h"])
            put("kept_onside", PRESENT if len(hs) > 1 and hs[0] < hr < hs[1] else ABSENT)
        ib = max(i0 - int(round(config.FPS)), 0)
        lp = breakdown.lines(m, d, ib) if ib < i0 and m.period[ib] == m.period[i0] else None
        if ln0 is not None and lp is not None:
            row["line_speed"] = (ln0["back"] - lp["back"]) / ((m.frames[i0] - m.frames[ib]) / config.FPS)
        if not (line_no == 3 and kind != "regain"):
            put("not_dropping", NAPP, "the estimated back line was not broken by a pass or a run")
        elif not groups_ok or not np.isfinite(row["line_speed"]) or not m.complete(d, ib):
            put("not_dropping", NA, why_groups if not groups_ok else "the back line one second before is not estimable")
        else:
            put("not_dropping", PRESENT if row["line_speed"] >= 0 else ABSENT)
        # --- the whole broken line: did any of them have the receiver on the ball side? (geometry, no pose) -----------------
        if kind != "pass":
            put("line_blind", NAPP, "not a pass")
        elif ln0 is None or rec is None or not np.isfinite(X0[rec]) or not np.isfinite(bx0):
            put("line_blind", NA, "line, receiver or ball not located at the pass")
        else:
            members = ln0["cols"][ln0["band"] == (0 if line_no == 3 else 1)]
            if not len(members):
                put("line_blind", NA, "the broken line has no member")
            elif not complete0:
                put("line_blind", NA, "a defender not located: he could have had the receiver in view")
            else:
                a_r = np.arctan2(Y0[rec] - Y0[members], X0[rec] - X0[members])
                a_b = np.arctan2(by0 - Y0[members], bx0 - X0[members])
                blind = np.degrees(np.abs(wrap(a_b - a_r))) > config.FIELD_OF_VIEW_DEG / 2
                row["line_seeing"] = int((~blind).sum())
                put("line_blind", PRESENT if blind.all() else ABSENT)
        # --- the block shifting with a switch of play ------------------------------------------------------------------------
        i3 = min(i1 + int(round(config.FPS)), len(m.frames) - 1)
        if kind != "pass" or m.period[i3] != m.period[i0]:
            put("no_shift", NAPP, "not a pass")
        elif not (np.isfinite(by0) and np.isfinite(by1)):
            put("no_shift", NA, "ball not located at the pass or the reception")
        elif abs(by1 - by0) < config.SHIFT_MIN_M:
            put("no_shift", NAPP, f"the ball moved less than {config.SHIFT_MIN_M:.0f} m across")
        elif not (complete0 and m.complete(d, i3)):
            put("no_shift", NA, "a defender not located: the centre of the block could be wrong")
        else:
            _, Y3, _, _ = m.norm(d, i3)
            move = float(np.nanmean(Y3[defs]) - np.nanmean(Y0[defs]))
            row["shift_m"], row["switch_m"] = move, float(by1 - by0)
            put("no_shift", PRESENT if move * np.sign(by1 - by0) < config.SHIFT_SHARE * abs(by1 - by0) else ABSENT)
        # --- the team at the reception --------------------------------------------------------------------------------------
        if np.isfinite(bx1):
            hb1 = bx1 + m.L / 2
            ha, hd_ = X1[atts] + m.L / 2, X1[defs] + m.L / 2
            row["att_behind"] = int(np.sum(np.isfinite(ha) & (ha < hb1)))
            row["def_behind"] = int(np.sum(np.isfinite(hd_) & (hd_ < hb1)))
            row["caught_upfield"] = int(np.sum(np.isfinite(hd_) & (hd_ >= hb1)))
        if not np.isfinite(bx1):
            put("outnumbered", NA, "ball not located at the reception")
        elif not (complete1 and m.complete(not d, i1)):
            put("outnumbered", NA, "a player not located at the reception: the count could be wrong")
        else:
            put("outnumbered", PRESENT if row["att_behind"] >= row["def_behind"] and row["att_behind"] > 0 else ABSENT)
        # --- what the camera saw, where the factors apply ---------------------------------------------------------------------
        if key_cols:
            row["seen_key"] = bool(all(m.det[i0, c_] and m.det[i1, c_] for c_ in key_cols))
        on = np.flatnonzero((m.outfield(d) | m.outfield(not d)) & np.isfinite(m.X[i0]))
        row["seen_all"] = bool(len(on) and m.det[i0, on].all() and m.det[i1, on].all())
        if row["phase_def"] == "Defensive Set Pieces":
            row["not_applicable"] = ", ".join(LABEL[k] for k in NOT_IN_SET_PIECES if st[k][0] == PRESENT)
            for k in NOT_IN_SET_PIECES:
                put(k, NAPP, "defensive set piece")
        for k in KEYS:
            state, why = st[k]
            row[k] = state == PRESENT
            row[k + "_state"] = state
            if states is not None:
                states.append((bi, k, state, why))
        out.append(row)
    cols = KEYS + [k + "_state" for k in KEYS] + [
        "marker", "presser", "deepest", "press_m", "cover", "cover_m", "cover_by", "marker_m", "free_m", "marker_speed_to_ball",
        "ball_man_deg", "head_man_deg", "gap_m", "step_m", "line_speed", "block_length_m", "block_width_m", "att_behind",
        "def_behind", "caught_upfield", "phase", "phase_def", "block", "owner", "owner_share", "estimated", "seen_key", "seen_all",
        "not_applicable", "head_known", "seconds_since_seen", "check_known", "body_man_deg", "body_known", "defenders_seeing",
        "team_known", "line_seeing", "shift_m", "switch_m"] + list(POSE_INDICATORS)
    extra = pd.DataFrame(out, index=b.index, columns=cols)
    res = pd.concat([b, extra], axis=1)
    res["n_factors"] = res[KEYS].sum(axis=1)
    res["n_evaluated"] = res[[k + "_state" for k in KEYS]].isin([PRESENT, ABSENT]).sum(axis=1)
    return res


def state_counts(br: pd.DataFrame, by: str = "defending") -> pd.DataFrame:
    """Per group and factor: how many breaks had it present, absent (both evaluated), not_available, not_applicable."""
    rows = []
    if br.empty:
        return pd.DataFrame(columns=["group", "factor", "key", "breaks", "evaluated"] + list(STATES))
    for g, x in br.groupby(by):
        for k in KEYS:
            c = x[k + "_state"].value_counts()
            rows.append({"group": g, "factor": LABEL[k], "key": k, "breaks": len(x),
                         "evaluated": int(c.get(PRESENT, 0) + c.get(ABSENT, 0)), **{s_: int(c.get(s_, 0)) for s_ in STATES}})
    return pd.DataFrame(rows)


def newcombe(k1: int, n1: int, k2: int, n2: int, z: float = config.Z_90):
    """Difference of two rates k1/n1 - k2/n2 with its Newcombe (1998, method 10) interval built from the two Wilson intervals."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = _wilson(k1, n1, z)
    l2, u2 = _wilson(k2, n2, z)
    dlt = p1 - p2
    return dlt, dlt - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), dlt + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def compare(br: pd.DataFrame, by: str | None = "defending", min_n: int | None = None) -> pd.DataFrame:
    """For each group and factor, the breaks where it was evaluated (present or absent; not_available and not_applicable are
    left out and counted): how often a shot followed with it and without it.

    With at least min_n (config.MIN_GROUP_N) evaluated breaks on each side: 90 % Wilson intervals of the two rates and the 90 %
    Newcombe interval of their difference; association = "observed association" when that interval excludes 0, else "no clear
    association". With fewer: "insufficient sample" and no interval. An association is not an effect: breaks with a factor can
    differ from the others in many other ways, and with many factors compared some associations appear by chance.
    (v1.4.0 compared the overlap of the two Wilson intervals: stricter than its 90 % label, so real differences were missed.)"""
    min_n = config.MIN_GROUP_N if min_n is None else min_n
    rows = []
    groups = br.groupby(by) if by else [("all teams", br)]
    for key, g in groups:
        for k in KEYS:
            sc = g[k + "_state"] if k + "_state" in g else np.where(g[k].astype(bool), PRESENT, ABSENT)
            sc = pd.Series(sc, index=g.index)
            w, wo = g[sc == PRESENT], g[sc == ABSENT]
            sw, swo = int((w["level"] >= 2).sum()), int((wo["level"] >= 2).sum())
            row = {"group": key, "factor": LABEL[k], "key": k, "level": LEVEL[k], "process": PROCESS[k], "status": STATUS[k],
                   "breaks": len(g), "evaluated": len(w) + len(wo), "excluded_not_available": int((sc == NA).sum()),
                   "excluded_not_applicable": int((sc == NAPP).sum()), "breaks_with": len(w), "shot_with": sw,
                   "rate_with": sw / len(w) if len(w) else np.nan, "breaks_without": len(wo), "shot_without": swo,
                   "rate_without": swo / len(wo) if len(wo) else np.nan, "low_with": np.nan, "high_with": np.nan,
                   "low_without": np.nan, "high_without": np.nan, "difference": np.nan, "diff_low": np.nan, "diff_high": np.nan}
            if len(w) >= min_n and len(wo) >= min_n:
                row["low_with"], row["high_with"] = _wilson(sw, len(w))
                row["low_without"], row["high_without"] = _wilson(swo, len(wo))
                row["difference"], row["diff_low"], row["diff_high"] = newcombe(sw, len(w), swo, len(wo))
                row["association"] = ("observed association" if row["diff_low"] > 0 or row["diff_high"] < 0
                                      else "no clear association")
            else:
                row["association"] = "insufficient sample"
            rows.append(row)
    return pd.DataFrame(rows)


def _f(v, fmt: str = ".1f", none: str = "not_available") -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return none
    return none if not np.isfinite(v) else format(v, fmt)


def evidence(k: str, r, m, R: float, usual_gap: float) -> str:
    """The values behind a factor at a break, in words."""
    from analytics_cup.levels import name
    mk, pr = name(m, r["marker"]), name(m, r["presser"])
    turn = r.get("turn_s", np.nan)
    turned = "" if not np.isfinite(turn) else ("; he had not turned by the end of the break" if np.isinf(turn)
                                                 else f"; turned to him in {turn:.1f} s")
    e = {
        "blind_side": f"ball and his man {_f(r['ball_man_deg'], '.0f')} deg apart from where {mk} stood: not both within 90 deg of "
                      "one head direction (geometry)",
        "out_of_view": f"{mk}'s head {_f(r['head_man_deg'], '.0f')} deg from his man in the 0.5 s before the pass",
        "not_checked": f"{mk}'s head never within 90 deg of his man in the 3 s before the pass (head direction, not sight)",
        "body_away": f"his man {_f(r['body_man_deg'], '.0f')} deg from {mk}'s chest at the pass{turned}",
        "didnt_go": f"{mk} {_f(r['marker_m'])} m from his man at the pass (R {_f(R)} m); man free by {_f(r['free_m'])} m at the "
                    f"reception; {mk} moved {_f(r['marker_speed_to_ball'], '+.1f')} m/s towards him",
        "too_late": f"{mk} {_f(r['marker_m'])} m from his man at the pass (R {_f(R)} m), moved {_f(r['marker_speed_to_ball'], '+.1f')} "
                    f"m/s towards him; man still free by {_f(r['free_m'])} m at the reception",
        "beaten": f"{mk} {_f(r['marker_m'])} m from the dribbler and goal-side at the start, behind the ball at the end"
                  + (f"; knees {_f(r.get('knee_deg'), '.0f')} deg, feet {_f(r.get('stance_m'), '.2f')} m apart"
                     if np.isfinite(r.get("knee_deg", np.nan)) else ""),
        "no_pressure": f"nearest defender ({pr}) {_f(r['press_m'])} m from the ball when it was played (R {_f(R)} m)",
        "handover": f"{mk} was the receiver's nearest defender in {_f(100 * r['owner_share'], '.0f')} % of the 3 s before the pass",
        "no_cover": f"{pr} pressing at {_f(r['press_m'])} m; nearest teammate goal-side of him {_f(r['cover_m'])} m away (R {_f(R)} m)",
        "lines_apart": f"gap between middle and back line {_f(r['gap_m'])} m (team median {_f(usual_gap)} m)",
        "kept_onside": f"the receiver stood between the deepest defender ({name(m, r['deepest'])}) and the next, {_f(r['step_m'])} m apart",
        "not_dropping": f"back line moving {_f(r['line_speed'], '+.1f')} m/s towards our goal (negative = dropping)"
                        + ("; nobody pressing the ball" if r["no_pressure"] else "; the ball was pressed"),
        "outnumbered": f"{_f(r['att_behind'], '.0f')} attackers v {_f(r['def_behind'], '.0f')} outfield defenders between ball and goal",
        "nobody_saw": f"{_f(r['defenders_seeing'], '.0f')} of our outfield players had their head within 90 deg of the receiver",
        "line_blind": f"{_f(r['line_seeing'], '.0f')} players of the broken line had ball and receiver within 90 deg of each other",
        "no_shift": f"ball switched {_f(abs(r['switch_m']) if pd.notna(r['switch_m']) else np.nan)} m across, block centre moved "
                    f"{_f(r['shift_m'] * np.sign(r['switch_m']) if pd.notna(r['shift_m']) else np.nan)} m that way",
    }
    return e[k]


def confidence(k: str, r, press: dict) -> str:
    """high / medium / low (see the module text)."""
    seen = bool(r["seen_all"]) if k in ("lines_apart", "kept_onside", "not_dropping", "outnumbered", "nobody_saw", "line_blind",
                                          "no_shift") else bool(r["seen_key"])
    lo, hi = press.get("low", np.nan), press.get("high", np.nan)
    clear = True
    if k in R_BASED:
        g = lambda c: float(r[c]) if pd.notna(r[c]) else np.nan  # noqa: E731
        clear = {"didnt_go": g("marker_m") < lo and g("free_m") > hi, "too_late": g("marker_m") < lo and g("free_m") > hi,
                 "beaten": g("marker_m") < lo, "no_pressure": g("press_m") > hi,
                 "no_cover": g("press_m") < lo and not (g("cover_m") <= hi)}[k]
    return "high" if seen and clear else "medium" if seen or clear else "low"


def status_of(k: str, r) -> str:
    st = STATUS[k]
    if k == "not_dropping" and not r["no_pressure"]:
        st = "vulnerability"
    if LEVEL[k] == "individual" and k != "beaten" and r.get("owner") in ("unclear", "unknown"):
        st = "inconclusive"
    return st


def findings(m, br: pd.DataFrame, press: dict, gaps: dict, review: dict | None = None) -> pd.DataFrame:
    """One row per factor observed at a break: the moment, the players, the evidence, the status, what followed and the
    confidence. review: {(frame of the pass, factor key): "confirmed" / "rejected"} from a checked sheet (check.py)."""
    from analytics_cup.levels import name
    cols = ["break", "episode", "clock", "period", "frame_pass", "defending", "attacking", "phase", "level", "process", "factor",
            "key", "status", "category", "players", "evidence", "expectation", "consequence", "link", "confidence", "source",
            "review"]
    rows, review = [], review or {}
    R = press.get("value", np.nan)
    for bi, r in br.iterrows():
        d = bool(r["def_home"])
        fp = int(m.frames[int(r["t0"])])
        cons = f"{r['line']} broken ({r['kind']})" + ("" if r["level"] < 2 else f", then {r['outcome']}")
        for k in KEYS:
            if not bool(r[k]):
                continue
            st = status_of(k, r)
            rv = review.get((fp, k), "")
            if rv == "confirmed" and st == "potential_failure":
                st = "confirmed_failure"
            who = {"individual": name(m, r["marker"]), "unit": name(m, r["presser"]) if k in ("no_pressure", "no_cover") else
                   name(m, r["marker"]) if k == "handover" else name(m, r["deepest"]) if k == "kept_onside" else
                   "back line" if k == "not_dropping" else "middle and back line", "collective": "team"}[LEVEL[k]]
            rows.append({"break": bi, "episode": r["possession"], "clock": r["clock"], "period": int(r["period"]), "frame_pass": fp,
                         "defending": m.team(d), "attacking": m.team(not d), "phase": r["phase_def"], "level": TIER_NAME[LEVEL[k]],
                         "process": PROCESS[k], "factor": LABEL[k], "key": k, "status": st,
                         "category": FAILURE_NAME[LEVEL[k]] if st in ("potential_failure", "confirmed_failure") else "",
                         "players": who, "evidence": evidence(k, r, m, R, gaps.get(d, np.nan)),
                         "expectation": EXPECT.get(k, "") if st in ("potential_failure", "confirmed_failure") else "",
                         "consequence": cons, "link": "plausible contribution", "confidence": confidence(k, r, press),
                         "source": SOURCE[k], "review": rv})
    return pd.DataFrame(rows, columns=cols)
