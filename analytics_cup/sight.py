"""Where the defenders' heads and chests pointed and how they stood: the body-pose measures (matches 1925299 and 1996435 only).

A head direction is a proxy of where a player could look, not proof of what he saw or processed: "head to the ball" below means
the ball was within 90 deg of the direction of his head. All these measures are experimental (see pose.py for the sync).

All angles are in the pitch plane, in the raw directions of the feed (a direction to a target is compared with the head or chest
direction of the same frame, so no turning of the pitch is needed). The field of view is 180 deg: something is in view when it
is within 90 deg of where the head points.

At a break (the marker and the receiver of the pass, t0 = the pass)
  seconds_since_seen   how long before the pass the marker last had the receiver in view (looked back up to CHECK_WINDOW_S)
  not_checked          the receiver was never in his view in the CHECK_WINDOW_S before the pass (head known in at least
                       MIN_KNOWN of those frames)
  body_man_deg         angle between his chest and the receiver at the pass; body_away when above 90 deg: the man was behind
                       his body and he had to turn round to follow him
  defenders_seeing     how many of our outfield players had the receiver in view at the pass; nobody_saw when none of them
                       did (heads known for at least MIN_KNOWN of them)

The six body-pose indicators of the defender at a break (`indicators`; matches with body pose only, not_available otherwise)
  chest_dir / head_dir  trunk and head orientation at the pass (deg, in the defending frame: 0 = facing the opponent's goal,
                       180 = facing our goal)
  chest_ball_deg       angle between his chest and the ball at the pass (0 = the ball straight in front, 180 = behind his back)
  turn_s               after the pass, the time until his man is in front of his chest (within 90 deg); 0 when he already was;
                       inf when he did not turn before the end of the break (at most TURN_WINDOW_S)
  turn_deg_s           how fast he turned: the rotation of his chest during that time divided by the time (deg/s), a mean
                       over the turn (frame-to-frame rates at 10 fps are mostly noise of the shoulder joints)
  knee_deg, stance_m   stance at the pass: knee angle (180 = straight legs) and distance between the ankles

Over the whole match, every defender while the opponent had the ball
  head_to_ball_pct     share of the time the ball was in his view
  head_turns_per_min       how often he looked away from the ball (the ball out of his view for at least MIN_CHECK_S), per
                       minute: the checks of the space around and behind him
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config

HALF_VIEW = np.radians(config.FIELD_OF_VIEW_DEG / 2)
CHECK_WINDOW_S = 3.0          # how far back "has he checked his man?" looks
MIN_CHECK_S = 0.2             # a look away shorter than this is noise in the head direction, not a check
MIN_KNOWN = 0.5               # share of frames (or of players) with a known head needed to judge
BODY_S = 0.5                  # the chest direction at the pass = its mean over the last 0.5 s
MIN_SCAN_MIN = 5.0            # a defender with less than 5 minutes of known head while defending is not profiled


def pose_usable(m, group: str):
    """(usable, reason) of the body pose for an indicator of `group` (moment / window / profile / turn, see config): never
    without pose or with a sync that is invalid or not checked; with a sync warning only when the measured lag is within the
    tolerance of the indicator (config.POSE_LAG_TOLERANCE_S)."""
    ps = m.pose_sync or {}
    status = ps.get("status", "validated" if m.head is not None else "")
    if m.head is None:
        return False, f"body pose {status}: not used" if status in ("invalid", "not_checked") else "no body pose for this match"
    if status == "validated":
        return True, ""
    if status == "warning":
        lag, tol = abs(float(ps.get("best_lag_s", np.nan))), config.POSE_LAG_TOLERANCE_S[group]
        if np.isfinite(lag) and lag <= tol:
            return True, ""
        return False, f"body pose sync warning: lag {lag:.2f} s, above the {tol:.2f} s this indicator accepts"
    return False, f"body pose {status or 'not checked'}: not used"


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def circ_mean(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) if len(a) else np.nan


def _angle_to(m, c: int, i: int, x: float, y: float, direction: float) -> float:
    """Absolute angle (rad) between `direction` and the line from player c to (x, y) at frame i."""
    return float(abs(wrap(np.arctan2(y - m.Y[i, c], x - m.X[i, c]) - direction)))


def marker(m, c: int, rec: int, i0: int) -> dict:
    """The body-pose measures of the marker (column c) and the receiver (column rec) at the pass i0."""
    out = {"seconds_since_seen": np.nan, "not_checked": False, "check_known": False,
           "body_man_deg": np.nan, "body_away": False, "body_known": False}
    if m.head is None:
        return out
    if m.body is not None and pose_usable(m, "moment")[0]:
        b = circ_mean(m.body[max(0, i0 - int(BODY_S * config.FPS)):i0 + 1, c])
        if np.isfinite(b) and np.isfinite(m.X[i0, rec]):
            out["body_known"] = True
            out["body_man_deg"] = float(np.degrees(_angle_to(m, c, i0, m.X[i0, rec], m.Y[i0, rec], b)))
            out["body_away"] = out["body_man_deg"] > config.FIELD_OF_VIEW_DEG / 2
    if not pose_usable(m, "window")[0]:
        return out
    w = int(CHECK_WINDOW_S * config.FPS)
    lo = i0
    while lo > 0 and i0 - (lo - 1) <= w and m.period[lo - 1] == m.period[i0]:
        lo -= 1
    known = 0
    for j in range(i0, lo - 1, -1):
        h = m.head[j, c]
        if not np.isfinite(h) or not np.isfinite(m.X[j, rec]):
            continue
        known += 1
        if _angle_to(m, c, j, m.X[j, rec], m.Y[j, rec], h) <= HALF_VIEW:
            out["seconds_since_seen"] = (m.frames[i0] - m.frames[j]) / config.FPS
            break
    span = i0 - lo + 1
    if np.isfinite(out["seconds_since_seen"]):
        out["check_known"] = True
    elif span > 1 and known >= MIN_KNOWN * span:
        out["check_known"] = True
        out["not_checked"] = True
        out["seconds_since_seen"] = np.inf
    return out


def team(m, d: bool, rec: int, i0: int) -> dict:
    """How many of our outfield players had the receiver in view at the pass."""
    out = {"defenders_seeing": np.nan, "nobody_saw": False, "team_known": False}
    if m.head is None or not np.isfinite(m.X[i0, rec]) or not pose_usable(m, "moment")[0]:
        return out
    cols = np.flatnonzero(m.outfield(d) & np.isfinite(m.X[i0]))
    k = max(0, i0 - int(BODY_S * config.FPS))
    seeing = known = 0
    for c in cols:
        h = circ_mean(m.head[k:i0 + 1, c])
        if not np.isfinite(h):
            continue
        known += 1
        seeing += _angle_to(m, c, i0, m.X[i0, rec], m.Y[i0, rec], h) <= HALF_VIEW
    if len(cols) and known >= MIN_KNOWN * len(cols):
        out.update(defenders_seeing=seeing, nobody_saw=seeing == 0, team_known=True)
    return out


TURN_WINDOW_S = 3.0           # a turn is looked for until the end of the break, at most 3 s after the pass


def _deg_in_frame(a: float, s: int) -> float:
    """A raw pitch direction as an angle in the defending frame (0 = towards the opponent's goal, +-180 = towards ours)."""
    if not np.isfinite(a):
        return np.nan
    return float(np.degrees(wrap(a + (0.0 if s == 1 else np.pi))))


def indicators(m, c: int, target: int | None, i0: int, i_end: int, s: int) -> dict:
    """The body-pose indicators of defender c at the pass i0 (see the module text). target: his man (a column) or None for the
    ball. s: the sign of the defending frame at i0."""
    out = {"chest_dir": np.nan, "head_dir": np.nan, "chest_ball_deg": np.nan, "turn_s": np.nan, "turn_deg_s": np.nan,
           "knee_deg": np.nan, "stance_m": np.nan, "turn_gap_frames": np.nan}
    if m.head is None or not pose_usable(m, "moment")[0]:
        return out
    k = max(0, i0 - int(BODY_S * config.FPS))
    b0 = circ_mean(m.body[k:i0 + 1, c]) if m.body is not None else np.nan
    h0 = circ_mean(m.head[k:i0 + 1, c])
    out["chest_dir"], out["head_dir"] = _deg_in_frame(b0, s), _deg_in_frame(h0, s)
    if np.isfinite(b0) and np.isfinite(m.bx[i0]):
        out["chest_ball_deg"] = float(np.degrees(_angle_to(m, c, i0, m.bx[i0], m.by[i0], b0)))
    if m.knee is not None:
        out["knee_deg"] = float(np.nanmean(m.knee[k:i0 + 1, c])) if np.isfinite(m.knee[k:i0 + 1, c]).any() else np.nan
        out["stance_m"] = float(np.nanmean(m.stance[k:i0 + 1, c])) if np.isfinite(m.stance[k:i0 + 1, c]).any() else np.nan
    if m.body is None or not np.isfinite(b0) or not pose_usable(m, "turn")[0]:
        return out
    last = min(i_end, i0 + int(TURN_WINDOW_S * config.FPS), len(m.frames) - 1)
    prev, rot, gaps = b0, 0.0, 0
    for j in range(i0, last + 1):
        if m.period[j] != m.period[i0]:
            break
        bj = m.body[j, c]
        tx, ty = (m.X[j, target], m.Y[j, target]) if target is not None else (m.bx[j], m.by[j])
        if not (np.isfinite(bj) and np.isfinite(tx) and np.isfinite(m.X[j, c])):
            gaps += 1                                   # not interpolated: counted, so a long gap can be seen
            continue
        rot += abs(float(wrap(bj - prev)))
        prev = bj
        if _angle_to(m, c, j, tx, ty, bj) <= HALF_VIEW:
            t = (m.frames[j] - m.frames[i0]) / config.FPS
            out["turn_s"] = t
            out["turn_deg_s"] = float(np.degrees(rot) / t) if t > 0 else np.nan
            out["turn_gap_frames"] = gaps
            return out
    out["turn_s"] = np.inf
    out["turn_gap_frames"] = gaps
    return out


def _runs(flag: np.ndarray, valid: np.ndarray, min_len: int) -> int:
    """Number of runs of True in `flag` at least min_len long, a run being cut wherever `valid` is False."""
    n, run = 0, 0
    for f, v in zip(flag, valid):
        if v and f:
            run += 1
            continue
        if run >= min_len:
            n += 1
        run = 0
    return n + (run >= min_len)


def scanning(m, pp: pd.DataFrame) -> pd.DataFrame:
    """Every defender of a pose match: minutes defending with a known head, ball in view, checks per minute."""
    cols_out = ["team", "player_id", "player", "position", "minutes_seen", "head_to_ball_pct", "head_turns", "head_turns_per_min"]
    if m.head is None or not pose_usable(m, "profile")[0]:
        return pd.DataFrame(columns=cols_out)
    from analytics_cup.levels import name
    rows = []
    k = max(1, int(round(MIN_CHECK_S * config.FPS)))
    for d in (True, False):
        att = pp[pp["is_home"] != d]
        idx = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(att["i_start"], att["i_end"])] or [np.array([], int)]))
        if not len(idx):
            continue
        cont = np.r_[True, (np.diff(m.frames[idx]) == 1) & (np.diff(idx) == 1)]          # consecutive frames of the feed
        for c in np.flatnonzero(m.outfield(d)):
            h, x, y = m.head[idx, c], m.X[idx, c], m.Y[idx, c]
            ok = np.isfinite(h) & np.isfinite(x) & np.isfinite(m.bx[idx])
            if ok.sum() < MIN_SCAN_MIN * 60 * config.FPS:
                continue
            ang = np.abs(wrap(np.arctan2(m.by[idx] - y, m.bx[idx] - x) - h))
            away = ok & (ang > HALF_VIEW)
            valid = ok & cont
            checks = _runs(away, valid, k)
            minutes = ok.sum() / config.FPS / 60
            pid = m.pids[c]
            rows.append({"team": m.team(d), "player_id": pid, "player": name(m, pid), "position": m.roster.loc[pid, "role"],
                         "minutes_seen": round(minutes, 1), "head_to_ball_pct": 100 * float((ok & ~away).sum() / ok.sum()),
                         "head_turns": checks, "head_turns_per_min": checks / minutes})
    t = pd.DataFrame(rows, columns=cols_out)
    return t.sort_values(["team", "head_turns_per_min"], ascending=[True, False]).reset_index(drop=True)


BIN_S = 300                   # the information pages read the match in 5-minute bins
MIN_BIN_FRAMES = 30           # a bin with fewer known frames (3 s) is left blank


def _bin(period: int, game_s: float) -> int:
    """5-minute bin of the official clock; the stoppage time of a half goes in that half's last bin (45+, 90+)."""
    last = {1: 8, 2: 17, 3: 20, 4: 23}.get(int(period), 23)
    return int(min(game_s // BIN_S, last))


def bin_label(b: int) -> str:
    return {8: "40-45+", 17: "85-90+"}.get(b, f"{5 * b}-{5 * b + 5}")


def minutes(m, pp: pd.DataFrame) -> pd.DataFrame:
    """Every defender of a pose match, every 5-minute bin while the opponent had the ball: the share of frames (head or chest
    known) with the ball in view, the nearest attacker in view, both, and the ball / the nearest attacker in front of his chest."""
    cols_out = ["team", "player_id", "player", "position", "bin", "frames", "head_to_ball", "head_to_man", "head_to_both",
                "ball_in_front", "man_in_front", "height_m"]
    if m.head is None or not pose_usable(m, "profile")[0]:
        return pd.DataFrame(columns=cols_out)
    from analytics_cup.levels import name
    rows = []
    for d in (True, False):
        att = pp[pp["is_home"] != d]
        idx = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(att["i_start"], att["i_end"])] or [np.array([], int)]))
        if not len(idx):
            continue
        acols = np.flatnonzero(m.outfield(not d))
        AX, AY = m.X[np.ix_(idx, acols)], m.Y[np.ix_(idx, acols)]
        bins = np.array([_bin(m.period[i], m.game_s[i]) for i in idx])
        sgn = np.array([m.sign(d, int(i)) for i in idx])
        for c in np.flatnonzero(m.outfield(d)):
            x, y, h = m.X[idx, c], m.Y[idx, c], m.head[idx, c]
            b = m.body[idx, c] if m.body is not None else np.full(len(idx), np.nan)
            here = np.isfinite(x)
            if not here.any():
                continue
            dist = np.hypot(AX - x[:, None], AY - y[:, None])
            dist[~np.isfinite(dist)] = np.inf
            k = np.argmin(dist, axis=1)
            mx, my = AX[np.arange(len(idx)), k], AY[np.arange(len(idx)), k]
            a_ball = np.arctan2(m.by[idx] - y, m.bx[idx] - x)
            a_man = np.arctan2(my - y, mx - x)
            ball_v, man_v = np.abs(wrap(a_ball - h)) <= HALF_VIEW, np.abs(wrap(a_man - h)) <= HALF_VIEW
            ball_f, man_f = np.abs(wrap(a_ball - b)) <= HALF_VIEW, np.abs(wrap(a_man - b)) <= HALF_VIEW
            hk, bk = here & np.isfinite(h) & np.isfinite(m.bx[idx]), here & np.isfinite(b) & np.isfinite(m.bx[idx])
            height = x * sgn + m.L / 2
            pid = m.pids[c]
            for bb in np.unique(bins[here]):
                sel = bins == bb
                nh, nb = int((sel & hk).sum()), int((sel & bk).sum())
                if max(nh, nb) == 0:
                    continue
                rows.append({"team": m.team(d), "player_id": pid, "player": name(m, pid), "position": m.roster.loc[pid, "role"],
                             "bin": int(bb), "frames": nh,
                             "head_to_ball": float((ball_v & sel & hk).sum() / nh) if nh else np.nan,
                             "head_to_man": float((man_v & sel & hk).sum() / nh) if nh else np.nan,
                             "head_to_both": float((ball_v & man_v & sel & hk).sum() / nh) if nh else np.nan,
                             "ball_in_front": float((ball_f & sel & bk).sum() / nb) if nb else np.nan,
                             "man_in_front": float((man_f & sel & bk).sum() / nb) if nb else np.nan,
                             "height_m": float(np.nanmedian(height[sel & here]))})
    return pd.DataFrame(rows, columns=cols_out)


# ---------------------------------------------------------------------------------------------------- the 360 radar
def _facing(m, c: int, i0: int, s: int, d: bool):
    """(angle in the defending frame, source): his chest (body pose usable), else the direction of the ball."""
    if m.body is not None and pose_usable(m, "moment")[0]:
        b = circ_mean(m.body[max(0, i0 - int(BODY_S * config.FPS)):i0 + 1, c])
        if np.isfinite(b):
            return float(wrap(b + (0.0 if s == 1 else np.pi))), "chest (body pose)"
    X, Y, bx, by = m.norm(d, i0)
    return float(np.arctan2(by - Y[c], bx - X[c])), "towards the ball (no body pose)"


def _rot(dx, dy, phi):
    """Offsets in the defending frame -> (right, forward) of a player facing phi."""
    dx, dy = np.asarray(dx, float), np.asarray(dy, float)
    return dx * np.sin(phi) - dy * np.cos(phi), dx * np.cos(phi) + dy * np.sin(phi)


def radar(m, d: bool, c: int, rec: int, i0: int) -> dict:
    """What lay around defender c at the pass, in his own frame (forward = where he faced):
    G1 threat: the ball (and its carrier), his man (median and spread over the CHECK_WINDOW_S before the pass);
    G2 support: the nearest teammate, his neighbours in his estimated line, his cover (nearest teammate goal-side);
    G3 context: the touchline (when within RADAR_M), the direction of our goal."""
    from analytics_cup import breakdown
    s = m.sign(d, i0)
    X, Y, bx, by = m.norm(d, i0)
    phi, src = _facing(m, c, i0, s, d)
    out = {"facing": src, "items": [], "man": None, "touchline": None, "goal": None}
    if not np.isfinite(phi) or not np.isfinite(X[c]):
        return out

    def add(group, label, x, y):
        if np.isfinite(x) and np.isfinite(y):
            r_, f_ = _rot(x - X[c], y - Y[c], phi)
            out["items"].append({"group": group, "label": label, "right": float(r_), "forward": float(f_)})

    add("G1", "ball", bx, by)
    w = int(CHECK_WINDOW_S * config.FPS)
    rel = []
    for j in range(max(0, i0 - w), i0 + 1):
        if m.period[j] != m.period[i0]:
            continue
        Xj, Yj, _, _ = m.norm(d, j)
        if np.isfinite(Xj[rec]) and np.isfinite(Xj[c]):
            rel.append(_rot(Xj[rec] - Xj[c], Yj[rec] - Yj[c], phi))
    if rel:
        a = np.array(rel, float)
        out["man"] = {"right": float(np.median(a[:, 0])), "forward": float(np.median(a[:, 1])),
                      "iqr_right": float(np.subtract(*np.percentile(a[:, 0], [75, 25]))),
                      "iqr_forward": float(np.subtract(*np.percentile(a[:, 1], [75, 25]))), "frames": len(a)}
    team = [k for k in np.flatnonzero(m.outfield(d) & np.isfinite(X)) if k != c]
    if team:
        dist = {k: np.hypot(X[k] - X[c], Y[k] - Y[c]) for k in team}
        k = min(dist, key=dist.get)
        add("G2", "nearest teammate", X[k], Y[k])
        gs = [k for k in team if X[k] < X[c]]
        if gs:
            k = min(gs, key=dist.get)
            add("G2", "cover (goal-side)", X[k], Y[k])
        ln = breakdown.lines(m, d, i0)
        if ln is not None and c in list(ln["cols"]):
            band = ln["band"][list(ln["cols"]).index(c)]
            for k2, b2 in zip(ln["cols"], ln["band"]):
                if b2 == band and k2 != c:
                    add("G2", "line partner", X[k2], Y[k2])
    side = m.W / 2 - abs(Y[c])
    if side <= config.RADAR_M:
        tw = _rot(0.0, float(np.sign(Y[c]) or 1.0), phi)
        out["touchline"] = {"distance_m": float(side), "towards": (float(tw[0]), float(tw[1]))}
    g = _rot(-m.L / 2 - X[c], -Y[c], phi)
    out["goal"] = {"right": float(g[0]), "forward": float(g[1]), "distance_m": float(np.hypot(*g))}
    return out


def group_radar(m, d: bool, c: int, i0: int) -> dict:
    """The estimated line of defender c at the pass: its players around their centroid, where their heads pointed, and the
    attackers within RADAR_M of it that no head of the line pointed to (within 90 deg): the line's collective blind spots."""
    from analytics_cup import breakdown
    X, Y, _, _ = m.norm(d, i0)
    s = m.sign(d, i0)
    ln = breakdown.lines(m, d, i0)
    out = {"members": [], "attackers": [], "heads_known": False, "blind": np.nan}
    if ln is None or c not in list(ln["cols"]):
        return out
    band = ln["band"][list(ln["cols"]).index(c)]
    cols = [k for k, b in zip(ln["cols"], ln["band"]) if b == band]
    cx, cy = float(np.mean(X[cols])), float(np.mean(Y[cols]))
    use_head = m.head is not None and pose_usable(m, "moment")[0]
    heads = {}
    for k in cols:
        h = circ_mean(m.head[max(0, i0 - int(BODY_S * config.FPS)):i0 + 1, k]) if use_head else np.nan
        heads[k] = float(wrap(h + (0.0 if s == 1 else np.pi))) if np.isfinite(h) else np.nan
        out["members"].append({"player": m.pids[k], "x": float(X[k] - cx), "y": float(Y[k] - cy), "head": heads[k],
                               "is_marker": k == c})
    out["heads_known"] = bool(use_head and np.isfinite(list(heads.values())).mean() >= MIN_KNOWN)
    blind = 0
    for a in np.flatnonzero(m.outfield(not d) & np.isfinite(X)):
        if np.hypot(X[a] - cx, Y[a] - cy) > config.RADAR_M:
            continue
        seen = None
        if out["heads_known"]:
            seen = any(np.isfinite(h) and abs(wrap(np.arctan2(Y[a] - Y[k], X[a] - X[k]) - h)) <= HALF_VIEW for k, h in heads.items())
            blind += int(not seen)
        out["attackers"].append({"player": m.pids[a], "x": float(X[a] - cx), "y": float(Y[a] - cy), "head_to": seen})
    out["blind"] = blind if out["heads_known"] else np.nan
    return out
