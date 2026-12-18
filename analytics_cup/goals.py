"""Feature `goals`: when each goal was scored, by which team and (when the events say so) by whom.

The ball is the clock of a goal: a goal is the moment the ball is across a goal line between the posts. That alone is not
enough (a shot over the bar crosses the same plane), so a crossing counts only when something else confirms it. In this order:

  score        the events carry the score at the start of every player possession (`team_score`, `opponent_team_score`,
               SkillCorner Dynamic Events specification): the score went up between two possessions, the goal is in that gap
  lead_to_goal a possession that ended in a shot has `lead_to_goal` = TRUE ("a goal within 10 seconds after the end")
  kick-off     the ball is back on the centre spot, still, a few seconds to a few minutes later (or at the start of the next
               period when the goal came at the end of one): the restart after a goal. Needs no events file at all

The ball also says which team scored (it went into the goal the other team defends), so the meaning of `goal_for` /
`goal_against` is never needed. A score change the ball cannot place (ball not detected) is kept and placed at the end of the
last possession before it, and says so (`located_by`).

v0.35, three safeguards and a better scorer:
  - when the events carry the score at all, the score decides: a crossing the score does not confirm is not a goal (a shot over
    the bar followed by the kick-off of the next half used to count);
  - a ball tracked higher than the crossbar (2.44 m, `ball_z` when the feed has it) is over the bar, not in the goal;
  - the final score of the match file, when it states one, caps the goals of each team: the weakest evidence goes first
    (score > lead_to_goal > kick-off in the same period > kick-off of the next period);
  - the scorer is the last player of the scoring team to touch the ball before it crossed the line, read on the tracking (the
    ball changes velocity by TOUCH_DV_MS or more with him within TOUCH_M of it); only without that the possession that ended in
    a shot, then the last possession of the scoring team (`scorer_by` says which).

Everything is measured in the units of the data: the pitch length of the match file, the goal mouth of 7.32 m, `cfg.fps`.
`detect(m)` runs it on a loaded match (load.Match).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from analytics_cup.load import attack_sign, clock as official_clock

POST_HALF_M = 3.66          # half the goal mouth (7.32 m)
POST_MARGIN_M = 0.5         # ball position noise at the posts
LINE_MARGIN_M = 0.10        # the ball centre must be this far across the line
MIN_RUN_S = 0.2             # shorter than this is a tracking glitch, not a ball in the net
MERGE_S = 5.0               # crossings closer than this are the same goal (the ball bounced in the net)
LOOK_BEFORE_S = 3.0         # the events and the ball do not share a clock to the frame: a crossing this much before the gap ...
LOOK_AFTER_S = 10.0         # ... or this much after the next possession started (a keeper picking the ball out) still belongs to it
MERGE_SCORE_S = 60.0        # a goal the ball confirmed by other means is the same as a score change this close to it
LEAD_S = 12.0               # a possession that ended in a shot this long before the crossing leads to the goal (spec: 10 s)
RESTART_AFTER_S = 5.0       # the ball is dead at least this long before the kick-off
RESTART_WITHIN_S = 240.0    # ... and the kick-off comes within this
RESTART_RADIUS_M = 3.0      # ball on the centre spot
RESTART_HOLD_S = 1.0        # ... for this long, and it stays within RESTART_STILL_M (a ball only passing through is not a kick-off)
RESTART_STILL_M = 1.0
NEXT_PERIOD_S = 90.0        # a goal at the end of a period is restarted at the start of the next one
CROSSBAR_M = 2.44           # the height of the crossbar ...
BAR_MARGIN_M = 0.35         # ... plus the ball's radius and the height noise: a ball higher than this went over
TOUCH_DV_MS = 6.0           # the ball's velocity changes at least this much from one frame to the next: somebody touched it
TOUCH_M = 2.0               # ... and the toucher is this close to the ball
TOUCH_BEFORE_S = 8.0        # the last touch is looked for this long before the ball crosses the line
STRENGTH = {"score": 4, "lead_to_goal": 3, "kick-off": 2, "kick-off next period": 1}

COLUMNS = ["goal_no", "period", "frame_id", "game_s", "game_min", "minute", "clock", "team", "is_home", "own_goal", "scorer_id", "scorer",
           "number", "score_home", "score_away", "evidence", "located_by", "scorer_by"]


def _bool(s: pd.Series) -> pd.Series:
    """TRUE / FALSE as read from a csv ('True', True, 1) -> bool."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


# ------------------------------------------------------------------------------------------------ the ball
def crossings(ball: pd.DataFrame, meta: dict, fps: float) -> pd.DataFrame:
    """Ball runs across a goal line between the posts: frame_id, period, side (+1 = the goal at +x), frames.

    Runs closer than MERGE_S are one crossing; runs shorter than MIN_RUN_S are dropped."""
    half = float(meta.get("pitch_length") or 105.0) / 2
    b = ball.sort_values("frame_id")
    x, y = b["ball_x"].to_numpy(float), b["ball_y"].to_numpy(float)
    inside = (np.abs(x) > half + LINE_MARGIN_M) & (np.abs(y) <= POST_HALF_M + POST_MARGIN_M)       # NaN compares False
    if "ball_z" in b:                                            # v0.35: higher than the bar is over it (no height: no say)
        z = b["ball_z"].to_numpy(float)
        inside &= ~(z > CROSSBAR_M + BAR_MARGIN_M)
    if not inside.any():
        return pd.DataFrame(columns=["frame_id", "period", "side", "frames"])
    run = np.cumsum(np.r_[True, inside[1:] != inside[:-1]])
    rows = []
    for r in np.unique(run[inside]):
        sel = np.flatnonzero(run == r)
        if len(sel) >= max(2, int(round(MIN_RUN_S * fps))):
            rows.append({"frame_id": int(b["frame_id"].iat[sel[0]]), "period": int(b["period"].iat[sel[0]]),
                         "side": int(np.sign(np.nanmedian(x[sel]))), "frames": len(sel)})
    out = pd.DataFrame(rows, columns=["frame_id", "period", "side", "frames"])
    keep, last = [], None
    for i, r in out.iterrows():                                  # the ball bouncing in the net is one goal
        if last is None or r["period"] != last["period"] or r["frame_id"] - last["frame_id"] > MERGE_S * fps or r["side"] != last["side"]:
            keep.append(i)
            last = r
    return out.loc[keep].reset_index(drop=True)


def _centre_runs(b: pd.DataFrame, fps: float) -> list:
    """[(first frame, last frame)] of the stretches where the ball rests on the centre spot: within RESTART_RADIUS_M of it and
    moving less than RESTART_STILL_M for RESTART_HOLD_S (the walk of the ball to the spot is not part of the rest)."""
    x, y, f = b["ball_x"].to_numpy(float), b["ball_y"].to_numpy(float), b["frame_id"].to_numpy()
    near = np.hypot(x, y) <= RESTART_RADIUS_M                          # NaN compares False
    need = max(2, int(round(RESTART_HOLD_S * fps)))
    out, i = [], 0
    while i < len(near):
        if not near[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(near) and near[j + 1]:
            j += 1
        if j - i + 1 >= need:
            wx, wy = sliding_window_view(x[i:j + 1], need), sliding_window_view(y[i:j + 1], need)
            still = (np.ptp(wx, axis=1) <= RESTART_STILL_M) & (np.ptp(wy, axis=1) <= RESTART_STILL_M)
            if still.any():
                s = i + int(np.argmax(still))
                out.append((int(f[s]), int(f[s + need - 1])))
        i = j + 1
    return out


def kickoff_kind(ball: pd.DataFrame, period: int, frame: int, fps: float) -> str:
    """'kick-off' (same period), 'kick-off next period' or '' (none)."""
    """Is there a kick-off (the ball resting on the centre spot) after a crossing at `frame`?

    Same period: between RESTART_AFTER_S and RESTART_WITHIN_S later. A goal at the end of a period is restarted at the start of the
    next one (the first NEXT_PERIOD_S of it): weaker evidence, since every period starts with a kick-off."""
    bp = ball[ball["period"] == period].sort_values("frame_id")
    lo, hi = frame + RESTART_AFTER_S * fps, frame + RESTART_WITHIN_S * fps
    later = bp[(bp["frame_id"] >= lo) & (bp["frame_id"] <= hi)]
    if _centre_runs(later, fps):
        return "kick-off"
    if len(bp) and bp["frame_id"].max() < hi:                    # the period ended first
        nxt = ball[ball["period"] == period + 1].sort_values("frame_id")
        if len(nxt):
            nxt = nxt[nxt["frame_id"] <= nxt["frame_id"].min() + NEXT_PERIOD_S * fps]
            return "kick-off next period" if _centre_runs(nxt, fps) else ""
    return ""


# ------------------------------------------------------------------------------------------------ the events
def _possessions(events) -> pd.DataFrame | None:
    need = {"event_type", "team_id", "frame_start", "frame_end"}
    if events is None or not need <= set(events.columns):
        return None
    p = events[events["event_type"] == "player_possession"]
    return p.sort_values("frame_start") if len(p) else None


def score_changes(events, meta: dict) -> pd.DataFrame:
    """Gaps between two possessions in which the score went up: prev_end, next_start, home, away (goals added)."""
    cols = ["prev_end", "next_start", "home", "away"]
    p = _possessions(events)
    if p is None or not {"team_score", "opponent_team_score"} <= set(p.columns):
        return pd.DataFrame(columns=cols)
    p = p.dropna(subset=["team_score", "opponent_team_score"])
    if p.empty:
        return pd.DataFrame(columns=cols)
    is_home = (p["team_id"] == meta["home_team"]["id"]).to_numpy()
    mine, theirs = p["team_score"].to_numpy(float), p["opponent_team_score"].to_numpy(float)
    hs, as_ = np.where(is_home, mine, theirs), np.where(is_home, theirs, mine)
    fs, fe = p["frame_start"].to_numpy(int), p["frame_end"].to_numpy(int)
    rows = []
    for i in range(1, len(p)):
        dh, da = hs[i] - hs[i - 1], as_[i] - as_[i - 1]
        if dh > 0 or da > 0:
            rows.append({"prev_end": int(fe[i - 1]), "next_start": int(fs[i]), "home": int(max(dh, 0)), "away": int(max(da, 0))})
    return pd.DataFrame(rows, columns=cols)


def kickoffs(events) -> pd.DataFrame:
    """frame_start and team of the possessions that restart play from a kick-off in the middle of a period (not its first
    possession): the team kicking off has just conceded."""
    p = _possessions(events)
    if p is None or "start_type" not in p.columns:
        return pd.DataFrame(columns=["frame_start", "team_id"])
    first = p.groupby("period")["frame_start"].transform("min") if "period" in p.columns else p["frame_start"].min()
    k = p[(p["start_type"].astype(str).str.lower() == "kick_off") & (p["frame_start"] > first)]
    return k[["frame_start", "team_id"]].dropna().astype(int).reset_index(drop=True)


def shots_leading_to_goal(events) -> pd.DataFrame:
    """frame_end and team of the possessions that ended in a shot with a goal within 10 s (`lead_to_goal`)."""
    p = _possessions(events)
    if p is None or not {"end_type", "lead_to_goal"} <= set(p.columns):
        return pd.DataFrame(columns=["frame_end", "team_id"])
    s = p[(p["end_type"] == "shot") & _bool(p["lead_to_goal"])]
    return s[["frame_end", "team_id"]].dropna().astype(int).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ the goals
def _team_of_side(meta, period, side) -> bool:
    """True when the home team is the one that attacks the goal at `side` (+1 / -1) in `period`."""
    return attack_sign(meta, True, period) == side


def _score_known(events) -> bool:
    """Do the events carry the score (team_score / opponent_team_score with values)? Then the score decides what is a goal."""
    p = _possessions(events)
    return p is not None and {"team_score", "opponent_team_score"} <= set(p.columns) and p["team_score"].notna().any()


def _strength(evidence: str) -> int:
    return max((STRENGTH.get(e.strip(), 0) for e in evidence.split(",")), default=0)


def _cap(found: list, meta: dict) -> list:
    """Keep at most the goals of the match file's final score for each team (when it states one): the strongest evidence first,
    then the earliest."""
    want = {True: meta.get("home_team_score"), False: meta.get("away_team_score")}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in want.values()):
        return found
    keep = []
    for home in (True, False):
        mine = [f for f in found if f["is_home"] == home]
        mine = sorted(mine, key=lambda f: (-_strength(f["evidence"]), f["frame_id"]))[:int(want[home])]
        keep += mine
    return sorted(keep, key=lambda f: f["frame_id"])


def _fill(found: list, meta: dict, events, fps: float) -> list:
    """v1.6: when the match file states more goals for a team than were found (the ball not seen in the goal, no score in the
    events), add them from the events: a possession of that team that ended in a shot with `lead_to_goal`, else a kick-off of
    the other team in the middle of a period (placed at the end of the scoring team's last possession before it)."""
    want = {True: meta.get("home_team_score"), False: meta.get("away_team_score")}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in want.values()):
        return found
    p = _possessions(events)
    home_id = meta["home_team"]["id"]
    for home in (True, False):
        short = int(want[home]) - sum(f["is_home"] == home for f in found)
        if short <= 0 or p is None:
            continue
        taken = [f["frame_id"] for f in found]
        far = lambda fr: all(abs(fr - t) > MERGE_SCORE_S * fps for t in taken)  # noqa: E731
        lead = shots_leading_to_goal(events)
        cands = [(int(r.frame_end), "lead_to_goal (ball not seen in the goal)", "end of the possession that ended in the shot")
                 for r in lead.itertuples() if (r.team_id == home_id) == home]
        for r in kickoffs(events).itertuples():
            if (r.team_id == home_id) != home:                   # the other team kicks off: we scored just before
                mine = p[((p["team_id"] == home_id) == home) & (p["frame_end"] < r.frame_start)]
                if len(mine):
                    cands.append((int(mine["frame_end"].iat[-1]), "kick-off of the other team (ball not seen in the goal)",
                                  "end of the scoring team's last possession before the kick-off"))
        for fr, ev, loc in cands:
            if short <= 0:
                break
            if far(fr):
                found.append({"frame_id": fr, "is_home": home, "own_goal": False, "evidence": ev, "located_by": loc})
                taken.append(fr)
                short -= 1
    return sorted(found, key=lambda f: f["frame_id"])


def detect(m) -> pd.DataFrame:
    """The goals of a loaded match (load.Match), with COLUMNS."""
    ball = pd.DataFrame({"frame_id": m.frames, "period": m.period, "ball_x": m.bx, "ball_y": m.by, "ball_z": m.bz})
    clk = pd.DataFrame({"frame_id": m.frames, "period": m.period, "game_s": m.game_s})
    fi, pj = np.nonzero(np.isfinite(m.X))
    home = m.roster.loc[m.pids, "is_home"].to_numpy(bool)
    players = pd.DataFrame({"frame_id": m.frames[fi], "player_id": m.pids[pj], "is_home": home[pj], "x": m.X[fi, pj], "y": m.Y[fi, pj]})
    return find(m.meta, ball, m.events, clk, 10.0, m.roster, players)


def find(meta: dict, ball: pd.DataFrame, events, clock: pd.DataFrame, fps: float, roster: pd.DataFrame | None = None,
         players: pd.DataFrame | None = None) -> pd.DataFrame:
    """The goals of a match, in time order, with COLUMNS.

    ball    frame_id, period, ball_x, ball_y (every tracking frame)
    events  the dynamic events (or None)
    clock   frame_id, period, game_s: the match clock
    roster  index player_id, columns name / number (optional, adds the scorer's name)
    players frame_id, player_id, is_home, x, y at the tracking rate (optional: the scorer from the last touch)"""
    cross = crossings(ball, meta, fps)
    authority = _score_known(events)
    sc = score_changes(events, meta)
    lead = shots_leading_to_goal(events)
    remaining = {j: [int(r["home"]), int(r["away"])] for j, r in sc.iterrows()}
    found = []

    def take(j, side, period):
        """Which team gets the next goal of score gap j: the only one with goals left, else the one attacking towards `side`."""
        h, a = remaining[j]
        home = (h > 0) if (h > 0) != (a > 0) else _team_of_side(meta, period, side)
        remaining[j][0 if home else 1] -= 1
        return home

    for c in cross.itertuples():
        ev, home, own = [], None, False
        j = next((j for j, w in sc.iterrows() if sum(remaining[j]) > 0 and w["prev_end"] - LOOK_BEFORE_S * fps <= c.frame_id <= w["next_start"] + LOOK_AFTER_S * fps), None)
        if j is not None:
            home = take(j, c.side, c.period)
            own = _team_of_side(meta, c.period, c.side) != home
            ev.append("score")
        else:
            if authority:
                continue                                         # v0.35: the events carry the score and it did not go up
            near = lead[(lead["frame_end"] <= c.frame_id) & (lead["frame_end"] >= c.frame_id - LEAD_S * fps)] if len(lead) else lead
            if len(near):
                ev.append("lead_to_goal")
            kick = kickoff_kind(ball, c.period, c.frame_id, fps)
            if kick:
                ev.append(kick)
            if not ev:
                continue                                         # a ball over the bar, not a goal
            home = _team_of_side(meta, c.period, c.side)
            ko = kickoffs(events)
            ko = ko[(ko["frame_start"] > c.frame_id) & (ko["frame_start"] <= c.frame_id + RESTART_WITHIN_S * fps)] if len(ko) else ko
            if len(near):                                        # v1.6: the team that shot scored, whatever side the ball says
                home = int(near["team_id"].iat[-1]) == meta["home_team"]["id"]
            elif kick and len(ko):                               # v1.6: the team that kicks off conceded
                home = int(ko["team_id"].iat[0]) != meta["home_team"]["id"]
        found.append({"frame_id": c.frame_id, "is_home": home, "own_goal": own, "evidence": ", ".join(ev) + ", ball in the goal",
                      "located_by": "ball across the goal line"})
    for j, w in sc.iterrows():                                   # score changes the ball could not place
        for home, n in ((True, remaining[j][0]), (False, remaining[j][1])):
            for _ in range(n):
                twin = next((f for f in found if f["is_home"] == home and "score" not in f["evidence"]
                             and w["prev_end"] - LOOK_BEFORE_S * fps <= f["frame_id"] <= w["next_start"] + MERGE_SCORE_S * fps), None)
                if twin is not None:                             # the ball found it by other means, a little off the gap: one goal
                    twin["evidence"] = "score, " + twin["evidence"]
                    continue
                found.append({"frame_id": int(w["prev_end"]), "is_home": home, "own_goal": False, "evidence": "score",
                              "located_by": "end of the last possession before the goal"})
    found = _cap(found, meta)
    found = _fill(found, meta, events, fps)
    g = pd.DataFrame(found, columns=["frame_id", "is_home", "own_goal", "evidence", "located_by"]).sort_values("frame_id", kind="stable")
    if g.empty:
        return pd.DataFrame(columns=COLUMNS)
    g = g.reset_index(drop=True)
    g["goal_no"] = np.arange(1, len(g) + 1)
    clk = clock.drop_duplicates("frame_id").sort_values("frame_id")
    g = pd.merge_asof(g, clk[["frame_id", "period", "game_s"]], on="frame_id", direction="nearest")
    g["game_min"] = g["game_s"] / 60                                   # playing time (no break): where to draw it on a chart
    starts = {int(k): float(v) for k, v in clk.groupby("period")["game_s"].min().items()}
    per_s = g["game_s"] - g["period"].map(starts)
    base = g["period"].map({1: 0, 2: 45, 3: 90, 4: 105}).fillna(0)
    length = np.where(g["period"] <= 2, 45, 15)
    # the official minute (the 12th minute is 11:00-11:59; stoppage time counts on: 45+2 is written 47 here, "45+2" in `clock`)
    g["minute"] = (np.floor(base + per_s / 60).astype(int) + 1).astype(int)
    g["clock"] = [official_clock(p_, t - starts[int(p_)]) for t, p_ in zip(g["game_s"], g["period"])]
    g["team"] = g["is_home"].map({True: meta["home_team"].get("short_name"), False: meta["away_team"].get("short_name")})
    g["score_home"] = np.cumsum(g["is_home"].to_numpy(bool))
    g["score_away"] = np.cumsum(~g["is_home"].to_numpy(bool))
    sid, by = _scorers(events, meta, g, fps, ball, players)
    g["scorer_id"] = sid
    g["scorer_by"] = by
    g["scorer"] = [(roster.at[int(p), "name"] if roster is not None and pd.notna(p) and int(p) in roster.index else None) for p in sid]
    g["number"] = [(roster.at[int(p), "number"] if roster is not None and pd.notna(p) and int(p) in roster.index else np.nan) for p in sid]
    return g[COLUMNS]


def last_touch(ball: pd.DataFrame, players: pd.DataFrame, frame: int, home: bool, fps: float):
    """The player of the scoring team (`home`) who touched the ball last before `frame` (the ball across the line): the latest frame
    in the TOUCH_BEFORE_S before it where the ball's velocity changes by TOUCH_DV_MS or more with one of them within TOUCH_M.
    None when no such touch is seen (the ball not tracked, or nobody of that team near the change)."""
    if players is None or ball is None or not len(players):
        return None
    lo = frame - int(TOUCH_BEFORE_S * fps)
    b = ball[(ball["frame_id"] >= lo) & (ball["frame_id"] <= frame)].sort_values("frame_id")
    if len(b) < 4:
        return None
    xy = b[["ball_x", "ball_y"]].to_numpy(float)
    f = b["frame_id"].to_numpy(int)
    v = np.diff(xy, axis=0) * fps
    dv = np.hypot(*(v[1:] - v[:-1]).T)                            # change of velocity at frame f[k + 1]
    hits = np.flatnonzero(dv >= TOUCH_DV_MS)[::-1]
    if not len(hits):
        return None
    mine = players[(players["is_home"].astype(bool) == home) & (players["frame_id"] >= lo) & (players["frame_id"] <= frame)]
    by_frame = {k: g for k, g in mine.groupby("frame_id")}
    for k in hits:
        at = f[k + 1]
        bx, by = xy[k + 1]
        for ff in (at, at - 1, at + 1):                            # the touch is between two frames
            g = by_frame.get(ff)
            if g is None:
                continue
            d = np.hypot(g["x"].to_numpy(float) - bx, g["y"].to_numpy(float) - by)
            if len(d) and np.nanmin(d) <= TOUCH_M:
                return int(g["player_id"].iat[int(np.nanargmin(d))])
    return None


def _scorers(events, meta, g: pd.DataFrame, fps: float, ball=None, players=None) -> tuple:
    """(scorer ids, how each was found): the last touch of the scoring team on the tracking; else the possession of the scoring
    team that ended in a shot shortly before; else its last possession. NaN for an own goal or when nothing says."""
    p = _possessions(events)
    home_id = meta["home_team"]["id"]
    out, how = [], []
    for r in g.itertuples():
        if r.own_goal:
            out.append(np.nan)
            how.append("own goal")
            continue
        t = last_touch(ball, players, int(r.frame_id), bool(r.is_home), fps)
        if t is not None:
            out.append(float(t))
            how.append("last touch on the tracking")
            continue
        if p is None or "player_id" not in p:
            out.append(np.nan)
            how.append("")
            continue
        mine = p[(p["team_id"] == home_id) == bool(r.is_home)]
        w = mine[(mine["frame_end"] <= r.frame_id + fps) & (mine["frame_end"] >= r.frame_id - LEAD_S * fps)]
        shots = w[w["end_type"] == "shot"] if "end_type" in w else w.iloc[0:0]
        if len(shots):
            out.append(float(shots["player_id"].iat[-1]))
            how.append("possession ending in a shot")
        elif len(w):
            out.append(float(w["player_id"].iat[-1]))
            how.append("last possession of the scoring team")
        else:
            out.append(np.nan)
            how.append("")
    return out, how


def final_score(goals: pd.DataFrame) -> tuple:
    return (int(goals["is_home"].sum()), int((~goals["is_home"].astype(bool)).sum())) if len(goals) else (0, 0)


def note(goals: pd.DataFrame, meta: dict) -> str:
    """One line for the run notes: how many goals, when, and whether the match file agrees (when it states a score)."""
    h, a = final_score(goals)
    when = ", ".join(f"{r.team} {r.minute}'" + (" (o.g.)" if r.own_goal else "") for r in goals.itertuples())
    s = f"goals found: {h}-{a}" + (f" ({when})" if when else "")
    if len(goals) and (goals["located_by"] != "ball across the goal line").any():
        s += "; some are placed at the end of the last possession because the ball was not seen in the goal"
    want = (meta.get("home_team_score"), meta.get("away_team_score"))
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in want) and (int(want[0]), int(want[1])) != (h, a):
        s += f"; the match file says {int(want[0])}-{int(want[1])}: check the goal detection on this match"
    return s
