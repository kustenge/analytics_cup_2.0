"""Where the defence broke: the moments the ball got past our estimated middle or back line.

The estimated lines of a moment are geometric groups, not the tactical lines a coach set. The outfield defenders are split, by
their distance from their own goal line, into the three bands that are the tightest (exact natural breaks for three groups: the
split with the smallest spread inside the bands). The deepest group is called the estimated back line, then the estimated middle
line, then the estimated front line. A back three, four or five comes out as it stands; nothing assumes a formation. The height of
a group is the mean distance of its players from the goal line.

Limits of the method: it always finds three groups, even when the team stands in two or in four; a player can change group from
one frame to the next (a full-back pushing up joins the middle group); a deep midfielder dropping between the centre-backs joins
the back group. `group_agreement` measures how often the groups hold the players the match sheet lists as defenders,
midfielders and forwards: a check of the geometry, not a confirmation of the tactics.

The ball is past a line when it is closer to our goal line than that line. A break is a player possession of the opponent that
puts the ball past a line it was not past before:

  pass    he received the ball past a line the ball was not past when the previous player released it
          (t0 = the release of the pass, t1 = the reception)
  carry   he ran with the ball past a line (t1 = the first frame past it, t0 = CARRY_LOOKBACK_S earlier, t2 = the end of his run)
  regain  the possession began past our middle line: they won the ball there (t0 = t1 = the first frame)

Only the middle and the back line count as progress; getting past the front line is part of normal build-up play.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from analytics_cup import config

LINES = {2: "estimated middle line", 3: "estimated back line"}   # depth reached: 0 in front, 1 past the front, 2 middle, 3 back
GROUPS = {0: "deepest group (estimated back line)", 1: "middle group (estimated middle line)",
          2: "front group (estimated front line)"}
LISTED = (("defender", 0), ("back", 0), ("midfield", 1), ("forward", 2), ("attack", 2), ("wing", 2), ("striker", 2))


def _cuts(n: int):
    lo = (2, 2, 1) if n >= 5 else (1, 1, 1)
    return [(i, j) for i, j in combinations(range(1, n), 2) if i >= lo[0] and j - i >= lo[1] and n - j >= lo[2]]


def bands(h) -> np.ndarray:
    """Line of each height: 0 back, 1 middle, 2 front (exact three-group natural breaks)."""
    h = np.asarray(h, float)
    n = len(h)
    out = np.zeros(n, int)
    if n < 3:
        return out
    order = np.argsort(h, kind="stable")
    s = h[order]
    c1, c2 = np.r_[0.0, np.cumsum(s)], np.r_[0.0, np.cumsum(s * s)]
    sse = lambda a, b: c2[b] - c2[a] - (c1[b] - c1[a]) ** 2 / (b - a)  # noqa: E731
    best, cut = np.inf, None
    for i, j in _cuts(n):
        v = sse(0, i) + sse(i, j) + sse(j, n)
        if v < best - 1e-12:
            best, cut = v, (i, j)
    if cut is None:
        return out
    i, j = cut
    lab = np.empty(n, int)
    lab[:i], lab[i:j], lab[j:] = 0, 1, 2
    out[order] = lab
    return out


def lines(m, d: bool, i: int) -> dict | None:
    """The estimated lines (geometric groups) of team `d` at frame i: heights (m from the goal line), members (columns of
    m.pids), ball height. Same as geometric_groups."""
    xs, _, bx, _ = m.norm(d, i)
    cols = np.flatnonzero(m.outfield(d) & np.isfinite(xs))
    if len(cols) < 5 or not np.isfinite(bx):
        return None
    h = xs[cols] + m.L / 2
    lab = bands(h)
    out = {"ball_h": bx + m.L / 2, "cols": cols, "h": h, "band": lab}
    for k, name in enumerate(("back", "middle", "front")):
        out[name] = float(h[lab == k].mean()) if (lab == k).any() else np.nan
    return out


geometric_groups = lines


def listed_group(role_group) -> int | None:
    """The group a player's listed position (match sheet) points to: 0 back, 1 middle, 2 front; None when it says nothing."""
    t = str(role_group or "").lower()
    for word, g in LISTED:
        if word in t:
            return g
    return None


def group_agreement(m, pp: pd.DataFrame, step: int = 10) -> pd.DataFrame:
    """Per team, while the opponent had the ball (one frame a second): how often each estimated group held the players the match
    sheet lists for it. A low agreement says the geometric groups are not the listed lines; a high one does not prove they
    are the coach's lines."""
    rows = []
    listed = {pid: listed_group(g) for pid, g in m.roster["group"].items()} if "group" in m.roster else {}
    for d in (True, False):
        att = pp[pp["is_home"] != d] if len(pp) else pp
        idx = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(att["i_start"], att["i_end"])] or [np.array([], int)]))
        hit, n, unlisted = np.zeros(3), np.zeros(3), set()
        for i in idx[::step]:
            ln = lines(m, d, int(i))
            if ln is None:
                continue
            for c, band in zip(ln["cols"], ln["band"]):
                want = listed.get(m.pids[c])
                if want is None:
                    unlisted.add(m.pids[c])
                    continue
                n[want] += 1
                hit[want] += int(band == want)
        for g in range(3):
            rows.append({"defending": m.team(d), "listed": ("defenders", "midfielders", "forwards")[g], "group": GROUPS[g],
                         "player_frames": int(n[g]), "agreement": hit[g] / n[g] if n[g] else np.nan,
                         "players_without_listed_position": len(unlisted)})
    return pd.DataFrame(rows)


def depth(ln: dict | None) -> int:
    """0 in front of all lines, 1 past the front line, 2 past the middle line, 3 past the back line (-1 unknown)."""
    if ln is None:
        return -1
    hb = ln["ball_h"]
    return int(hb < ln["front"]) + int(hb < ln["middle"]) + int(hb < ln["back"])


def _first_past(m, d: bool, a: int, b: int, target: int) -> int:
    for j in range(a, b + 1):
        if depth(lines(m, d, j)) >= target:
            return j
    return b


def find(m, pp: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    """Every break of the middle or back line, one row each."""
    rows = []
    look = int(round(config.CARRY_LOOKBACK_S * config.FPS))
    for p in poss.itertuples():
        att = bool(p.att_home)
        d = not att
        seg = pp.loc[p.first:p.last]
        prev_end = None
        for k, (_, e) in enumerate(seg.iterrows()):
            i_s, i_e = int(e["i_start"]), int(e["i_end"])
            d_s = depth(lines(m, d, i_s))
            if k == 0 and d_s >= 2:
                rows.append({"possession": p.possession, "kind": "regain", "t0": i_s, "t1": i_s, "t2": i_e, "line_no": d_s,
                             "passer": np.nan, "receiver": e["player_id"]})
            elif prev_end is not None:
                pe, d_pe = prev_end
                if d_s >= 2 and d_pe >= 0 and d_s > d_pe:
                    rows.append({"possession": p.possession, "kind": "pass", "t0": int(pe["i_end"]), "t1": i_s, "t2": i_e,
                                 "line_no": d_s, "passer": pe["player_id"], "receiver": e["player_id"]})
            d_e = depth(lines(m, d, i_e))
            if d_e >= 2 and d_s >= 0 and d_e > d_s:
                j = _first_past(m, d, i_s, i_e, d_e)
                rows.append({"possession": p.possession, "kind": "carry", "t0": max(i_s, j - look), "t1": j, "t2": i_e,
                             "line_no": d_e, "passer": np.nan, "receiver": e["player_id"]})
            prev_end = (e, d_e)
    b = pd.DataFrame(rows, columns=["possession", "kind", "t0", "t1", "t2", "line_no", "passer", "receiver"])
    if b.empty:
        return b.assign(att_home=pd.Series(dtype=bool), def_home=pd.Series(dtype=bool), line=pd.Series(dtype=str))
    att = poss.set_index("possession")["att_home"]
    b["att_home"] = b["possession"].map(att).astype(bool)
    b["def_home"] = ~b["att_home"]
    b["line"] = b["line_no"].map(LINES)
    b["clock"] = [m.clock(int(i)) for i in b["t1"]]
    b["period"] = m.period[b["t1"].to_numpy(int)]
    return b.reset_index(drop=True)


def outcome_after(b: pd.DataFrame, pp: pd.DataFrame, poss: pd.DataFrame, sh: pd.DataFrame) -> pd.DataFrame:
    """What the possession produced after each break: level 1 (nothing more), 2 shot, 3 on target, 4 goal."""
    if b.empty:
        return b.assign(level=pd.Series(dtype=int), outcome=pd.Series(dtype=str))
    from analytics_cup.sequences import LEVELS
    span = poss.set_index("possession")[["first", "last"]]
    lv = []
    for r in b.itertuples():
        first, last = span.loc[r.possession]
        s = sh[sh["row"].between(first, last) & (sh["i"] >= r.t1)]
        lv.append(4 if s["goal"].any() else 3 if s["on_target"].any() else 2 if len(s) else 1)
    b = b.copy()
    b["level"] = lv
    b["outcome"] = b["level"].map(LEVELS)
    return b
