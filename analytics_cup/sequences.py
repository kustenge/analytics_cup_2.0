"""Defensive episodes: every possession of the opponent, seen from the team defending it, with what it gave the opponent and
how it ended (good defending included).

A possession is a run of consecutive SkillCorner player possessions of the same team in the same period (the dynamic events,
`event_type = player_possession`; in tracking-only mode, runs of the same player in the tracking's own `possession` field).

What the opponent got, kept as separate fields (an episode can have all of them):
  progressed    the ball got past our middle or back line (breakdown.py)
  box           the ball was in our penalty area while they had it (a threat)
  shot, on_target, goal

How it ended:
  won the ball  the next possession was ours, in open play
  out / stoppage the ball left the pitch, or the events record a stoppage after the last possession (game_interruption_after)
  shot          it ended with a shot (a goal included)
  end of half

The outcomes favourable to the defence, kept apart (only what the data can decide; None = cannot be decided):
  possession_recovered      the next possession was ours, in open play
  progression_prevented     no line broken, no box entry, no shot, and the ball ended the possession no closer to our goal than
                            it started it (progression_m <= 0)
  no_major_threat_conceded  no box entry and no shot (a line may have been broken)
  defensive_action_success  the ball was won right after one of our pressing actions (the winner had pressed in the episode,
                            or it was won inside the span of one of them); None without events
  outcome_inconclusive      the half ended first, or the ball was not located at the start, at the end or in more than half
                            of the frames: what the episode gave cannot be read
A favourable outcome is not proof of good defending: the opponent may simply have erred. Also kept: where the ball was won and
after how long, and after a defending transition the time until more of our outfield players than theirs stood between the
ball and our goal.

The danger ladder of a possession (`level`, used by the breaks) is unchanged:

  0  nothing        no line broken, no shot
  1  progressed     the ball got past our middle or back line (breakdown.py)
  2  shot           a player possession ended in a shot (`end_type = shot`)
  3  on target      a goal, or a shot aimed inside the posts that the defending keeper reached (derived from the ball, below)
  4  goal           a goal of the attacking team within GOAL_AFTER_SHOT_S of the possession (goals.py)

On target is not a field of the open data. It is read on the ball: the direction of the ball in the first 0.3 s after the shot,
extended to the goal line, passes inside the posts, and within SHOT_WINDOW_S the defending keeper is the next player in
possession or comes within KEEPER_REACH_M of the ball. A shot blocked by a defender is not on target (the usual convention).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config

LEVELS = {0: "nothing", 1: "progressed", 2: "shot", 3: "on target", 4: "goal"}
GOT = {0: "nothing", 1: "past a line", 2: "into the box", 3: "shot", 4: "on target", 5: "goal"}
BOX_DEPTH_M, BOX_HALF_W_M = 16.5, 20.16      # the penalty area (laws of the game)
SET_PIECE = ("corner", "free_kick", "penalty")
RESTART = ("throw_in", "goal_kick", "kick_off")
GOAL_AFTER_SHOT_S = 12.0      # SkillCorner: a possession leads to a goal when the goal comes within 10 s (+2 s: clocks differ)
POST_HALF_M = 3.66            # half the goal mouth
POST_MARGIN_M = 0.5           # ball position noise at the posts
KEEPER_REACH_M = 2.0          # a keeper's reach: arm span plus a dive
AIM_S = 0.3                   # the direction of a shot is read over its first 0.3 s
TOUCH_S = 2.0                 # v1.6: possessions of the defending team this short (together) between the attack and the goal
                              # are a deflection or a block, not a new possession: the goal stays the attack's
NOT_SEEN = "end of the last possession before the goal"      # goals.py: where a goal goes when the ball was not seen in it


def credit_goals(goals: pd.DataFrame, pp: pd.DataFrame, fps: float) -> pd.DataFrame:
    """v1.6. Every goal and the player possession (row of pp) it is credited to: the last possession of the scoring team that
    started before it, when
      - nobody else had the ball in between (and the goal came within GOAL_AFTER_SHOT_S of its end), or
      - only the defending team touched it in between, for TOUCH_S or less in all (a deflection, a block, a parry), or
      - the ball was not seen in the goal (goals.py placed it at the end of the last possession before the score changed): then
        the time since that possession does not count, the touches of the defending team still do.
    Columns: goal (index of goals), row (of pp, NaN when not credited), credited, how."""
    cols = ["goal", "row", "credited", "how"]
    if goals is None or goals.empty or pp.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for gi, g in goals.iterrows():
        f, att = int(g["frame_id"]), bool(g["is_home"])
        unseen = str(g.get("located_by", "")) == NOT_SEEN
        mine = pp[(pp["is_home"] == att) & (pp["frame_start"] <= f)]
        if mine.empty:
            out.append((gi, np.nan, False, "no possession of the scoring team before it"))
            continue
        r = mine.index[-1]
        end = int(pp.at[r, "frame_end"])
        between = pp[(pp["frame_start"] > end) & (pp["frame_start"] <= f)]
        touch = float((between["frame_end"] - between["frame_start"] + 1).sum()) / fps if len(between) else 0.0
        late = f - end > GOAL_AFTER_SHOT_S * fps
        if between.empty and (not late or unseen):
            out.append((gi, r, True, "before anyone else had the ball" if not unseen else
                        "ball not seen in the goal: the scoring team's last possession before the score changed"))
        elif late and not unseen:
            out.append((gi, np.nan, False, f"more than {GOAL_AFTER_SHOT_S:.0f} s after the scoring team's last possession"))
        elif (between["is_home"] != att).all() and touch <= TOUCH_S:
            out.append((gi, r, True, f"after a touch of the defending team ({touch:.1f} s: deflection, block or parry)"))
        else:
            out.append((gi, np.nan, False, "the other team had the ball after this possession and before the goal (own goal, "
                                           "or a keeper's error after a save?)"))
    return pd.DataFrame(out, columns=cols)


def last_touch_of(m, i_goal: int, att_home: bool, before_s: float = 8.0):
    """(frame index, player id) of the last touch of the scoring team before the goal (frame index i_goal): the latest change of
    the ball's velocity of goals.TOUCH_DV_MS or more with one of its outfield players within goals.TOUCH_M. (None, None) when
    the ball is not tracked or nobody of that team is near a change."""
    from analytics_cup import goals as G
    a = max(0, i_goal - int(before_s * config.FPS))
    while a < i_goal and m.period[a] != m.period[i_goal]:
        a += 1
    bx, by = m.bx[a:i_goal + 1], m.by[a:i_goal + 1]
    if len(bx) < 4:
        return None, None
    v = np.diff(np.c_[bx, by], axis=0) * config.FPS
    dv = np.hypot(*(v[1:] - v[:-1]).T)
    cols = np.flatnonzero(m.side(att_home))
    for k in np.flatnonzero(np.nan_to_num(dv) >= G.TOUCH_DV_MS)[::-1]:
        i = a + k + 1
        d = np.hypot(m.X[i, cols] - m.bx[i], m.Y[i, cols] - m.by[i])
        if np.isfinite(d).any() and np.nanmin(d) <= G.TOUCH_M:
            return i, int(m.pids[cols[int(np.nanargmin(d))]])
    return None, None


def finishing_touches(m, pp: pd.DataFrame) -> pd.DataFrame:
    """v1.7.1. A goal whose finish is not in the events (a first-time finish or a deflection after a cross is often no player
    possession, so the last possession of the scoring team ends in a pass): the finish is added as a player possession of
    the scorer ending in a shot (`synthetic` says so), at his last touch on the tracking, so that the shot, the break of the
    cross and the goal appear in every table and chart. Only with events and a goal credited to the scoring team."""
    if m.events is None or m.goals is None or m.goals.empty or pp.empty:
        return pp
    pp = pp.copy()
    if "synthetic" not in pp:
        pp["synthetic"] = ""
    cred = credit_goals(m.goals, pp, config.FPS)
    add = []
    for c in cred[cred["credited"]].itertuples():
        g = m.goals.loc[c.goal]
        att = bool(g["is_home"])
        r = int(c.row)
        if str(pp.at[r, "end_type"]) == "shot":
            continue
        i_goal = m.idx(int(g["frame_id"]))
        if i_goal < 0:
            continue
        i_t, pid = last_touch_of(m, i_goal, att)
        if i_t is None or i_t <= int(pp.at[r, "i_end"]):        # no later touch: his own possession was the finish
            if pd.isna(g.get("scorer_id")) or int(g["scorer_id"]) == int(pp.at[r, "player_id"]):
                pp.at[r, "end_type"] = "shot"
                pp.at[r, "synthetic"] = "ended in the goal (no shot in the events)"
            continue
        if pd.notna(g.get("scorer_id")):
            pid = int(g["scorer_id"])
        row = {k: np.nan for k in pp.columns}
        row.update(event_type="player_possession", player_id=pid, team_id=pp.at[r, "team_id"], frame_start=int(m.frames[i_t]),
                   frame_end=int(m.frames[i_t]), end_type="shot", is_home=att, i_start=i_t, i_end=i_t, period=int(m.period[i_t]),
                   synthetic="the finish of a goal, from the tracking (not in the events)")
        add.append(row)
    if add:
        pp = pd.concat([pp, pd.DataFrame(add)], ignore_index=True)
        pp = pp.sort_values(["frame_start", "frame_end"], kind="stable").reset_index(drop=True)
    return pp


def _from_tracking(m) -> pd.DataFrame:
    """Player possessions from the tracking (tracking-only mode): runs of consecutive frames with the same player in possession."""
    cols = ["event_type", "player_id", "team_id", "frame_start", "frame_end", "end_type"]
    pid = m.poss_pid if m.poss_pid is not None else np.full(len(m.frames), np.nan)
    ok = np.isfinite(pid)
    if not ok.any():
        return pd.DataFrame(columns=cols)
    new = np.r_[True, (pid[1:] != pid[:-1]) | (np.diff(m.frames) != 1) | (m.period[1:] != m.period[:-1])]
    rows = []
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:] - 1, len(pid) - 1]
    home = m.roster["is_home"].to_dict()
    for a, b in zip(starts, ends):
        if not ok[a] or int(pid[a]) not in home:
            continue
        rows.append(("player_possession", int(pid[a]), m.team_id(bool(home[int(pid[a])])), int(m.frames[a]), int(m.frames[b]), ""))
    return pd.DataFrame(rows, columns=cols)


def player_possessions(m) -> pd.DataFrame:
    """The player possessions of the dynamic events (or of the tracking), in time order, with is_home and the frame indexes."""
    ev = m.events if m.events is not None else _from_tracking(m)
    p = ev[ev["event_type"] == "player_possession"].dropna(subset=["frame_start", "frame_end", "team_id"]).copy()
    p["is_home"] = p["team_id"] == m.team_id(True)
    p["end_type"] = p["end_type"].fillna("") if "end_type" in p else ""
    p = p.sort_values(["frame_start", "frame_end"]).reset_index(drop=True)
    p["i_start"] = [m.idx(f) for f in p["frame_start"]]
    p["i_end"] = [m.idx(f) for f in p["frame_end"]]
    p = p[(p["i_start"] >= 0) & (p["i_end"] >= 0)].reset_index(drop=True)
    p["period"] = m.period[p["i_start"].to_numpy()]
    return p


def possessions(pp: pd.DataFrame) -> pd.DataFrame:
    """Runs of player possessions of one team in one period: possession, attacking is_home, first / last row of pp."""
    if pp.empty:
        return pd.DataFrame(columns=["possession", "att_home", "first", "last"])
    new = (pp["is_home"] != pp["is_home"].shift()) | (pp["period"] != pp["period"].shift())
    pp["possession"] = new.cumsum() - 1
    g = pp.groupby("possession")
    out = pd.DataFrame({"att_home": g["is_home"].first(), "first": g.apply(lambda x: x.index.min()),
                        "last": g.apply(lambda x: x.index.max())}).reset_index()
    return out


def aim_y(m, d: bool, i: int) -> float:
    """Where the ball, as it leaves the shooter at frame i, would cross the goal line of the goal `d` defends (normalised y, NaN
    when it does not travel towards that goal)."""
    k = int(round(AIM_S * config.FPS))
    j = min(i + k, len(m.frames) - 1)
    if m.period[j] != m.period[i]:
        return np.nan
    s = m.sign(d, i)
    x0, y0, x1, y1 = m.bx[i] * s, m.by[i] * s, m.bx[j] * s, m.by[j] * s
    if not np.isfinite([x0, y0, x1, y1]).all() or x1 >= x0:              # not travelling towards the goal at -L/2
        return np.nan
    return float(y0 + (-m.L / 2 - x0) * (y1 - y0) / (x1 - x0))


def _aim_inside(m, d: bool, i: int) -> bool:
    """Does the ball, as it leaves the shooter at frame i, point inside the posts of the goal `d` defends?"""
    y = aim_y(m, d, i)
    return bool(np.isfinite(y) and abs(y) <= POST_HALF_M + POST_MARGIN_M)


def shots(m, pp: pd.DataFrame) -> pd.DataFrame:
    """Every shot: row of pp, team, shooter, release frame index, goal, on target, and how on target was decided."""
    s = pp[pp["end_type"] == "shot"]
    rows = []
    goals = m.goals if m.goals is not None else pd.DataFrame(columns=["frame_id", "is_home"])
    cred = credit_goals(goals, pp, config.FPS)
    pp["goal_credited"] = ""
    goal_of_shot = {}
    for c in cred[cred["credited"]].itertuples():               # the goal goes on the last shot of its possession, if any
        pp.at[int(c.row), "goal_credited"] = c.how
        pos = pp.at[int(c.row), "possession"] if "possession" in pp else None
        seg = pp[pp["possession"] == pos] if pos is not None else pp.loc[[int(c.row)]]
        sh_rows = seg[(seg["end_type"] == "shot") & (seg.index <= int(c.row))].index
        if len(sh_rows):
            goal_of_shot[int(sh_rows[-1])] = True
    keeper_pp = pp.merge(m.roster[["gk"]], left_on="player_id", right_index=True, how="left") if len(pp) else pp
    for k, r in s.iterrows():
        att, d = bool(r["is_home"]), not bool(r["is_home"])
        i = int(r["i_end"])
        f0 = int(r["frame_end"])
        goal = bool(goal_of_shot.get(int(k), False))
        on, how = goal, "goal" if goal else ""
        if not goal and _aim_inside(m, d, i):
            w = int(config.SHOT_WINDOW_S * config.FPS)
            nxt_pp = keeper_pp[(keeper_pp["frame_start"] > f0) & (keeper_pp["frame_start"] <= f0 + w)]
            if len(nxt_pp) and bool(nxt_pp.iloc[0]["gk"]) and bool(nxt_pp.iloc[0]["is_home"]) == d:
                on, how = True, "keeper took the ball"
            else:
                gk = np.flatnonzero(m.keeper(d))
                j = slice(i, min(i + w, len(m.frames)))
                if len(gk):
                    dist = np.hypot(m.X[j][:, gk] - m.bx[j][:, None], m.Y[j][:, gk] - m.by[j][:, None])
                    if np.nanmin(dist, initial=np.inf) <= KEEPER_REACH_M:
                        on, how = True, "keeper reached the ball"
        rows.append({"row": k, "possession": r.get("possession", np.nan), "att_home": att, "shooter": r.get("player_id"), "i": i, "frame_id": f0, "goal": goal,
                     "on_target": on, "on_target_by": how, "clock": m.clock(i)})
    return pd.DataFrame(rows, columns=["row", "possession", "att_home", "shooter", "i", "frame_id", "goal", "on_target", "on_target_by",
                                       "clock"])


def ladder(m, pp, poss, sh, breaks) -> pd.DataFrame:
    """One row per opponent possession with the level it reached and its key break."""
    rows = []
    for p in poss.itertuples():
        seg = pp.loc[p.first:p.last]
        att = bool(p.att_home)
        s = sh[sh["row"].between(p.first, p.last)]
        b = breaks[breaks["possession"] == p.possession] if len(breaks) else breaks
        level = 0
        if len(b):
            level = 1
        if len(s):
            level = max(level, 2)
        if s["on_target"].any():
            level = 3
        if s["goal"].any() or ("goal_credited" in seg and (seg["goal_credited"] != "").any()):
            level = 4
        key = np.nan
        if len(b):                                       # the deepest break, the last one of that depth before the end
            deepest = b["line_no"].max()
            key = int(b[b["line_no"] == deepest].index.max())
        i0 = int(seg["i_start"].iloc[0])
        rows.append({"possession": p.possession, "att_home": att, "def_home": not att, "defending": m.team(not att),
                     "attacking": m.team(att), "period": int(m.period[i0]), "clock": m.clock(i0),
                     "frame_start": int(seg["frame_start"].iloc[0]), "frame_end": int(seg["frame_end"].iloc[-1]),
                     "player_possessions": len(seg), "breaks": len(b), "shots": len(s), "level": level,
                     "outcome": LEVELS[level], "key_break": key})
    return pd.DataFrame(rows)


def _defensive_phase(m, frame_id, first: pd.Series, att_home: bool) -> str:
    """Organized Defence, Defensive Transition, Defensive Set Pieces, Restart & Reorganization, other or unknown."""
    from analytics_cup import blocks
    how = " ".join(str(first.get(c, "")) for c in ("start_type", "game_interruption_before")).lower()
    ph = blocks.phase_at(m, frame_id, att_home=att_home)
    if "set_play" in ph or any(k in how for k in SET_PIECE):
        return "Defensive Set Pieces"
    if any(k in how for k in RESTART):
        return "Restart & Reorganization"
    return blocks.defensive_phase(ph)


def _ahead(m, d: bool, i: int):
    """(attackers, defenders) outfield between the ball and our goal at frame i (None when the ball is not known)."""
    X, _, bx, _ = m.norm(d, i)
    if not np.isfinite(bx):
        return None
    ha, hd = X[m.outfield(not d)], X[m.outfield(d)]
    return int(np.sum(np.isfinite(ha) & (ha < bx))), int(np.sum(np.isfinite(hd) & (hd < bx)))


def recovery(m, d: bool, i0: int, i1: int, step: int = 2) -> float:
    """Seconds from frame i0 until more of our outfield players than theirs stand between the ball and our goal (0 when already
    so at i0; NaN when it never happens before i1)."""
    for i in range(i0, i1 + 1, step):
        a = _ahead(m, d, i)
        if a is not None and a[1] > a[0]:
            return (m.frames[i] - m.frames[i0]) / config.FPS
    return np.nan


def _presses(m) -> pd.DataFrame:
    ev = m.events
    if ev is None or "event_subtype" not in ev:
        return pd.DataFrame(columns=["team_id", "player_id", "frame_start", "frame_end"])
    e = ev[(ev["event_type"] == "on_ball_engagement") & ev["event_subtype"].isin(config.PRESS_SUBTYPES)]
    return e.dropna(subset=["frame_start", "team_id"])[["team_id", "player_id", "frame_start", "frame_end"]]


def episodes(m, pp: pd.DataFrame, lad: pd.DataFrame) -> pd.DataFrame:
    """One row per defensive episode (= the ladder of the possession, plus what the opponent got, how it ended and the good
    defending). lad: sequences.ladder()."""
    if lad.empty:
        return lad
    presses = _presses(m)
    goals = m.goals if m.goals is not None else pd.DataFrame(columns=["frame_id", "is_home"])
    rows = []
    lad = lad.sort_values("frame_start").reset_index(drop=True)
    for k, r in lad.iterrows():
        d, att = bool(r["def_home"]), bool(r["att_home"])
        seg = pp[pp["possession"] == r["possession"]]
        first, last = seg.iloc[0], seg.iloc[-1]
        i0, i1 = int(first["i_start"]), int(last["i_end"])
        nxt = lad.iloc[k + 1] if k + 1 < len(lad) else None
        same_half = nxt is not None and int(nxt["period"]) == int(r["period"])
        # what the opponent got
        idx = np.arange(i0, i1 + 1)
        sgn = m.sign(d, i0)
        hb, yb = m.bx[idx] * sgn + m.L / 2, np.abs(m.by[idx] * sgn)
        box = bool(np.any(np.isfinite(hb) & (hb < BOX_DEPTH_M) & (hb >= 0) & (yb < BOX_HALF_W_M)))
        goal = r["level"] >= 4                                        # v1.6: credit_goals, with events or tracking only
        got = 5 if goal else 4 if r["level"] >= 3 else 3 if r["level"] >= 2 else 2 if box else 1 if r["breaks"] else 0
        h_start = float(m.bx[i0] * sgn + m.L / 2) if np.isfinite(m.bx[i0]) else np.nan
        h_end = float(m.bx[i1] * sgn + m.L / 2) if np.isfinite(m.bx[i1]) else np.nan
        progression = h_start - h_end                                 # metres the ball came closer to our goal
        # how it ended
        j_next = m.idx(int(nxt["frame_start"])) if same_half else -1
        gap = np.arange(i1, j_next + 1) if j_next > i1 else np.array([i1])
        out = bool(np.any((np.abs(m.bx[gap]) > m.L / 2) | (np.abs(m.by[gap]) > m.W / 2)))
        stop = str(last.get("game_interruption_after", "") or "").strip().lower() not in ("", "nan", "none")
        if r["shots"] or goal:
            end = "shot"
        elif not same_half:
            end = "end of half"
        elif out or stop:
            end = "out / stoppage"
        else:
            end = "won the ball"
        won = end == "won the ball"
        # the good defending
        win_h = np.nan
        winner = np.nan
        if won:
            nseg = pp[pp["possession"] == nxt["possession"]]
            winner = nseg.iloc[0]["player_id"]
            j = int(nseg.iloc[0]["i_start"])
            _, _, bxj, _ = m.norm(d, j)
            win_h = float(bxj + m.L / 2) if np.isfinite(bxj) else np.nan
        tid = m.team_id(d)
        pr = presses[(presses["team_id"] == tid) & (presses["frame_start"] >= r["frame_start"]) & (presses["frame_start"] <= r["frame_end"])]
        press_won = False
        if won and len(pr):
            fwin = int(nxt["frame_start"])
            press_won = bool(winner in set(pr["player_id"]) or ((pr["frame_start"] <= fwin) & (pr["frame_end"] >= fwin)).any())
        phase = _defensive_phase(m, int(r["frame_start"]), first, att)
        rec = recovery(m, d, i0, i1) if phase == "Defensive Transition" else np.nan
        X0, Y0, _, _ = m.norm(d, i0)
        oc = m.outfield(d) & np.isfinite(X0)
        length = float(X0[oc].max() - X0[oc].min()) if oc.sum() >= 2 else np.nan
        width = float(Y0[oc].max() - Y0[oc].min()) if oc.sum() >= 2 else np.nan
        located = float(np.isfinite(m.bx[idx]).mean()) if len(idx) else 0.0
        inconclusive = end == "end of half" or not np.isfinite(progression) or located <= 0.5
        prevented = None if not np.isfinite(progression) else bool(got == 0 and progression <= 0)
        rows.append({"phase": phase, "got_level": got, "got": GOT[got], "progressed": bool(r["breaks"]), "box": box,
                     "shot": bool(r["shots"]), "on_target": bool(r["level"] >= 3), "goal": bool(goal), "end": end,
                     "duration_s": (m.frames[i1] - m.frames[i0]) / config.FPS, "progression_m": progression,
                     "possession_recovered": won, "progression_prevented": prevented,
                     "no_major_threat_conceded": not box and not bool(r["shots"]) and not goal,
                     "defensive_action_success": (press_won if m.events is not None else None),
                     "outcome_inconclusive": bool(inconclusive), "ball_located_share": located, "won_ball": won,
                     "won_by": winner, "won_at_m": win_h, "won_after_s": (int(nxt["frame_start"]) - int(r["frame_start"])) / config.FPS if won else np.nan,
                     "presses": len(pr), "won_after_press": press_won, "recovery_s": rec,
                     "length_m": length, "width_m": width})
    return pd.concat([lad, pd.DataFrame(rows, index=lad.index)], axis=1)


SPELL_OUTCOMES = ("ball won", "kept, no line broken", "line broken", "shot", "out / stoppage", "end of half")


def carrier_pressure(m, pp: pd.DataFrame, br: pd.DataFrame, R: float) -> pd.DataFrame:
    """Defensive success: the pressure on every opponent with the ball, and the cover of the presser.

    One row per spell (a player possession of the attacking team).
      pressure          present: an outfield defender came within R of the carrier during the spell; absent: none did (every
                        defender located); not_available: R not measured, carrier or defenders not located; not_applicable:
                        a defensive set piece (the taker is not pressed by law)
      closest_m, pressure_s, presser, closing_ms
                        the closest distance, the time spent within R, the defender who came closest, and how fast the gap
                        closed from the start of the spell to that moment (m/s)
      cover             for a pressed spell, at the moment of the closest pressure: cover_present / cover_absent /
                        cover_not_available (causes.cover_state); not_applicable when not pressed
      outcome           what came next: ball won (our next possession), kept, no line broken (their next possession, no break
                        from this spell), line broken (a pass from him or his run broke our estimated middle or back line),
                        shot, out / stoppage, end of half
    A spell of a fraction of a second (a first-time pass) can only be pressed before it starts: it is kept, and its pressure
    is what the frames show."""
    from analytics_cup import blocks, causes
    cols = ["spell", "episode", "clock", "period", "defending", "def_home", "attacking", "carrier", "phase", "duration_s",
            "pressure", "reason", "closest_m", "pressure_s", "presser", "closing_ms", "cover", "cover_m", "cover_by", "outcome"]
    if pp.empty:
        return pd.DataFrame(columns=cols)
    Rok = bool(np.isfinite(R))
    known = set(m.pids)
    rows = []
    pp = pp.sort_values(["frame_start", "frame_end"])
    idx = list(pp.index)
    for n, (k, r) in enumerate(pp.iterrows()):
        att = bool(r["is_home"])
        d = not att
        i_s, i_e = int(r["i_start"]), int(r["i_end"])
        nxt = pp.loc[idx[n + 1]] if n + 1 < len(idx) else None
        same = nxt is not None and int(nxt["period"]) == int(r["period"])
        ph = blocks.defensive_phase(blocks.phase_at(m, m.frames[i_s], att_home=att))
        row = {"spell": k, "episode": r.get("possession", np.nan), "clock": m.clock(i_s), "period": int(r["period"]),
               "defending": m.team(d), "def_home": d, "attacking": m.team(att), "carrier": r["player_id"], "phase": ph,
               "duration_s": (m.frames[i_e] - m.frames[i_s]) / config.FPS, "pressure": "", "reason": "", "closest_m": np.nan,
               "pressure_s": np.nan, "presser": np.nan, "closing_ms": np.nan, "cover": "not_applicable", "cover_m": np.nan,
               "cover_by": np.nan}
        # what came next
        b = br[br["possession"] == r.get("possession")] if len(br) and "possession" in r else br.iloc[:0]
        broke = len(b) and (((b["kind"] == "pass") & (b["t0"] == i_e) & (b["passer"] == r["player_id"])) |
                            ((b["kind"] == "carry") & (b["t1"] >= i_s) & (b["t1"] <= i_e))).any()
        j_next = m.idx(int(nxt["frame_start"])) if same else -1
        gap = np.arange(i_e, j_next + 1) if j_next > i_e else np.array([i_e])
        out = bool(np.any((np.abs(m.bx[gap]) > m.L / 2) | (np.abs(m.by[gap]) > m.W / 2)))
        if str(r.get("end_type", "")) == "shot":
            row["outcome"] = "shot"
        elif broke:
            row["outcome"] = "line broken"
        elif not same:
            row["outcome"] = "end of half"
        elif out:
            row["outcome"] = "out / stoppage"
        elif bool(nxt["is_home"]) == d:
            row["outcome"] = "ball won"
        else:
            row["outcome"] = "kept, no line broken"
        # the pressure
        if ph == "Defensive Set Pieces":
            row["pressure"], row["reason"] = causes.NAPP, "defensive set piece"
        elif not Rok:
            row["pressure"], row["reason"] = causes.NA, "pressing distance R not measured"
        elif r["player_id"] not in known:
            row["pressure"], row["reason"] = causes.NA, "carrier not located"
        else:
            c = m.col(r["player_id"])
            defs = np.flatnonzero(m.outfield(d))
            fr = np.arange(i_s, i_e + 1)
            dist = np.hypot(m.X[np.ix_(fr, defs)] - m.X[fr, c][:, None], m.Y[np.ix_(fr, defs)] - m.Y[fr, c][:, None])
            ok = np.isfinite(dist).any(axis=1)
            if not ok.any():
                row["pressure"], row["reason"] = causes.NA, "carrier or defenders not located"
            else:
                near = np.where(ok, np.nanmin(np.where(np.isfinite(dist), dist, np.inf), axis=1), np.nan)
                j = int(np.nanargmin(near))
                row["closest_m"] = float(near[j])
                row["pressure_s"] = float(np.sum(near[ok] <= R) / config.FPS)
                pressed = near[j] <= R
                if not pressed and not all(m.complete(d, int(i)) for i in fr[ok]):
                    row["pressure"], row["reason"] = causes.NA, "a defender not located: he could have been pressing"
                else:
                    row["pressure"] = causes.PRESENT if pressed else causes.ABSENT
                if pressed:
                    cp = defs[int(np.nanargmin(np.where(np.isfinite(dist[j]), dist[j], np.inf)))]
                    row["presser"] = m.pids[cp]
                    if j > 0 and np.isfinite(near[0]):
                        row["closing_ms"] = round(float((near[0] - near[j]) / ((m.frames[fr[j]] - m.frames[fr[0]]) / config.FPS)), 2)
                    row["cover"], row["cover_m"], row["cover_by"] = causes.cover_state(m, d, int(fr[j]), cp, R)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def pressure_summary(cp: pd.DataFrame, by: str = "defending", min_n: int | None = None) -> pd.DataFrame:
    """Per team: spells evaluated and left out (by state), the share pressed, the time under pressure, and how often the ball
    was won next and a line was broken next, pressed v not pressed (the comparison needs min_n spells on each side), and the
    cover of the pressed spells."""
    from analytics_cup import causes
    min_n = config.MIN_GROUP_N if min_n is None else min_n
    rows = []
    for g, x in (cp.groupby(by) if len(cp) else []):
        ev = x[x["pressure"].isin([causes.PRESENT, causes.ABSENT])]
        pr, npr = ev[ev["pressure"] == causes.PRESENT], ev[ev["pressure"] == causes.ABSENT]
        row = {by: g, "spells": len(x), "evaluated": len(ev), "not_available": int((x["pressure"] == causes.NA).sum()),
               "not_applicable": int((x["pressure"] == causes.NAPP).sum()), "pressed": len(pr),
               "pressed_share": len(pr) / len(ev) if len(ev) else np.nan,
               "pressure_s_median": float(pr["pressure_s"].median()) if len(pr) else np.nan,
               "closing_ms_median": float(pr["closing_ms"].median()) if len(pr) else np.nan,
               "cover_present": int((pr["cover"] == "cover_present").sum()), "cover_absent": int((pr["cover"] == "cover_absent").sum()),
               "cover_not_available": int((pr["cover"] == "cover_not_available").sum())}
        for what in ("ball won", "line broken"):
            key = what.replace(" ", "_")
            kp, kn = int((pr["outcome"] == what).sum()), int((npr["outcome"] == what).sum())
            row[f"{key}_pressed"], row[f"{key}_not_pressed"] = kp, kn
            if len(pr) >= min_n and len(npr) >= min_n:
                dlt, lo, hi = causes.newcombe(kp, len(pr), kn, len(npr))
                row[f"{key}_association"] = "observed association" if lo > 0 or hi < 0 else "no clear association"
                row[f"{key}_diff"], row[f"{key}_diff_low"], row[f"{key}_diff_high"] = dlt, lo, hi
            else:
                row[f"{key}_association"] = "insufficient sample"
        rows.append(row)
    return pd.DataFrame(rows)


def goal_attribution(m, pp: pd.DataFrame, sh: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    """Every goal and the episode (possession) it is credited to, or why none (credit_goals)."""
    cols = ["goal_no", "frame_id", "clock", "scoring", "episode", "shot_clock", "attributed", "reason", "evidence"]
    g = m.goals if m.goals is not None else pd.DataFrame()
    if g.empty:
        return pd.DataFrame(columns=cols)
    g = g.reset_index(drop=True)
    cred = credit_goals(g, pp, config.FPS).set_index("goal")
    rows = []
    for k, r in g.iterrows():
        f, att = int(r["frame_id"]), bool(r["is_home"])
        i = m.idx(f)
        c = cred.loc[k] if k in cred.index else None
        row = {"goal_no": k + 1, "frame_id": f, "clock": m.clock(i) if i >= 0 else "", "scoring": m.team(att), "episode": np.nan,
               "shot_clock": "", "attributed": False, "reason": "" if c is None else c["how"], "evidence": r.get("evidence", "")}
        if c is not None and bool(c["credited"]):
            row["attributed"] = True
            row["episode"] = pp.at[int(c["row"]), "possession"] if "possession" in pp else np.nan
            s_ = sh[(sh["att_home"] == att) & sh["goal"] & (sh["frame_id"] <= f)] if len(sh) else sh
            row["shot_clock"] = s_.iloc[-1]["clock"] if len(s_) else ""
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)
