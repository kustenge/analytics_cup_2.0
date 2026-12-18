"""How the defence covered the goal mouth: from where the ball was, how much of the goal could a shot still see?

Seen from the ball, every player between the ball and the goal line hides a part of the goal mouth. A player is a disc of the
contact radius r: half the distance two outfield players hardly ever get below (the 1st percentile of the distance from a
detected outfield player to his nearest other outfield player), measured on the match. The hidden parts are computed exactly (the
tangent lines from the ball to every disc), then read on strips of STRIP_M across the 7.32 m of the goal. Height is ignored: a
lofted ball can pass over a body.

  in shooting range   every moment the opponent had the ball within the shooting range: the distance from the goal centre
                      within which 9 of 10 shots of the match were taken. Per team: the minutes in range, the share of the goal
                      hidden by the outfield players, and by them plus the keeper, and for every strip how often it was open.
  at the shots        the same at the release of every shot, with where it was aimed (its direction in the first 0.3 s).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config, sequences

HALF = sequences.POST_HALF_M
STRIP_M = 0.25
CONTACT_Q = 0.01
SHOT_RANGE_Q = 0.90
MIN_SHOTS = 10
SAMPLE_EVERY = 2
EDGES = np.linspace(-HALF, HALF, int(round(2 * HALF / STRIP_M)) + 1)
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2


def contact_radius(m, step: int = 10) -> dict:
    """r = half the 1st percentile of the distance between a detected outfield player and his nearest other outfield player."""
    cols = np.flatnonzero(m.outfield(True) | m.outfield(False))
    nn = []
    for i in range(0, len(m.frames), step):
        x, y, det = m.X[i, cols], m.Y[i, cols], m.det[i, cols]
        ok = np.isfinite(x)
        if ok.sum() < 2:
            continue
        P = np.c_[x[ok], y[ok]]
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        np.fill_diagonal(D, np.inf)
        nn.append(D.min(axis=1)[det[ok]])
    d = np.concatenate(nn) if nn else np.array([])
    d = d[np.isfinite(d)]
    if len(d) < 100:
        return {"value": np.nan, "low": np.nan, "high": np.nan, "n": len(d)}
    rng = np.random.default_rng(0)
    boot = np.quantile(rng.choice(d, (300, min(len(d), 20000))), CONTACT_Q, axis=1) / 2
    return {"value": float(np.quantile(d, CONTACT_Q) / 2), "low": float(np.quantile(boot, 0.05)), "high": float(np.quantile(boot, 0.95)),
            "n": len(d)}


def hidden(bx: float, by: float, P: np.ndarray, gx: float, radius: float) -> np.ndarray:
    """Boolean per strip of the goal mouth: hidden from a ball at (bx, by) by discs of `radius` at P (goal line x = gx)."""
    out = np.zeros(len(CENTRES), bool)
    run = gx - bx
    R = abs(run)
    s = 1.0 if run >= 0 else -1.0
    for cx, cy in np.asarray(P, float).reshape(-1, 2):
        if not (np.isfinite(cx) and np.isfinite(cy)):
            continue
        lx, ly = s * (cx - bx), cy - by
        rho = float(np.hypot(lx, ly))
        if rho <= radius or lx <= 0 or lx > R + radius:             # on the ball, behind it, or beyond the goal line
            continue
        th, dl = np.arctan2(ly, lx), np.arcsin(min(radius / rho, 1.0))
        lo, hi = max(th - dl, -np.pi / 2 + 1e-6), min(th + dl, np.pi / 2 - 1e-6)
        y0, y1 = by + R * np.tan(lo), by + R * np.tan(hi)
        out |= (CENTRES >= y0) & (CENTRES <= y1)
    return out


def _cover(m, d: bool, i: int, r: float):
    """(hidden by the outfield players, hidden by them and the keeper) at frame i, normalised coordinates of team d."""
    X, Y, bx, by = m.norm(d, i)
    of, kp = m.outfield(d), m.keeper(d)
    a = hidden(bx, by, np.c_[X[of], Y[of]], -m.L / 2, r)
    b = a | hidden(bx, by, np.c_[X[kp], Y[kp]], -m.L / 2, r)
    return a, b


def shot_range(m, sh: pd.DataFrame) -> float:
    d = []
    for s_ in sh.itertuples():
        dd = not bool(s_.att_home)
        _, _, bx, by = m.norm(dd, int(s_.i))
        if np.isfinite(bx):
            d.append(np.hypot(bx + m.L / 2, by))
    return float(np.quantile(d, SHOT_RANGE_Q)) if len(d) >= MIN_SHOTS else np.nan


def analyse(m, pp: pd.DataFrame, sh: pd.DataFrame) -> dict:
    """Per team: the summary, the open share of every strip in shooting range, and the cover at every shot."""
    rc = contact_radius(m)
    r = rc["value"]
    rng_m = shot_range(m, sh)
    summary, profile, shots = [], [], []
    if not np.isfinite(r):
        return {"radius": rc, "range_m": rng_m, "summary": pd.DataFrame(), "profile": pd.DataFrame(), "shots": pd.DataFrame()}
    for d in (True, False):
        att = pp[pp["is_home"] != d]
        idx = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in zip(att["i_start"], att["i_end"])] or [np.array([], int)]))
        n_in, a_sum, b_sum = 0, 0.0, 0.0
        open_count = np.zeros(len(CENTRES))
        if np.isfinite(rng_m):
            for i in idx[::SAMPLE_EVERY]:
                _, _, bx, by = m.norm(d, int(i))
                if not np.isfinite(bx) or np.hypot(bx + m.L / 2, by) > rng_m or bx <= -m.L / 2:
                    continue
                a, b = _cover(m, d, int(i), r)
                n_in += 1
                a_sum += a.mean()
                b_sum += b.mean()
                open_count += ~b
        minutes = n_in * SAMPLE_EVERY / config.FPS / 60
        g = sh[sh["att_home"] != d] if len(sh) else sh
        cov_a, cov_b = [], []
        for s_ in g.itertuples():
            a, b = _cover(m, d, int(s_.i), r)
            y = sequences.aim_y(m, d, int(s_.i))
            k = int(np.argmin(np.abs(CENTRES - y))) if np.isfinite(y) and abs(y) <= HALF else -1
            X, Y, bx, by = m.norm(d, int(s_.i))
            closer, closer_m = np.nan, np.nan                     # the outfield defender nearest the line ball -> goal centre
            of = np.flatnonzero(m.outfield(d) & np.isfinite(X))
            if len(of) and np.isfinite(bx):
                gv = np.array([-m.L / 2 - bx, -by])                 # v1.6: own names (k and g were overwritten here)
                t = np.clip(((X[of] - bx) * gv[0] + (Y[of] - by) * gv[1]) / (gv @ gv), 0, 1)
                dd = np.hypot(X[of] - (bx + t * gv[0]), Y[of] - (by + t * gv[1]))
                kk = int(np.argmin(dd))
                closer, closer_m = m.pids[of[kk]], float(dd[kk])
            shots.append({"defending": m.team(d), "def_home": d, "clock": s_.clock, "frame_id": int(s_.frame_id),
                          "episode": getattr(s_, "possession", np.nan), "exposed_pct": 100 - 100 * b.mean(),
                          "nearest_to_shot_line": closer, "nearest_to_shot_line_m": closer_m,
                          "distance_m": float(np.hypot(bx + m.L / 2, by)), "hidden_outfield_pct": 100 * a.mean(),
                          "hidden_with_keeper_pct": 100 * b.mean(), "aim_y_m": y, "aimed_at_open_part": bool(k >= 0 and not b[k]),
                          "aimed_inside_posts": k >= 0, "on_target": bool(s_.on_target), "goal": bool(s_.goal)})
            cov_a.append(a.mean())
            cov_b.append(b.mean())
        summary.append({"defending": m.team(d), "def_home": d, "minutes_in_range": minutes,
                        "hidden_outfield_pct": 100 * a_sum / n_in if n_in else np.nan,
                        "hidden_with_keeper_pct": 100 * b_sum / n_in if n_in else np.nan, "shots": len(g),
                        "hidden_outfield_at_shots_pct": 100 * float(np.mean(cov_a)) if cov_a else np.nan,
                        "hidden_with_keeper_at_shots_pct": 100 * float(np.mean(cov_b)) if cov_b else np.nan})
        for k, y in enumerate(CENTRES):
            profile.append({"defending": m.team(d), "def_home": d, "y_m": round(float(y), 3),
                            "open_pct": 100 * open_count[k] / n_in if n_in else np.nan})
    return {"radius": rc, "range_m": rng_m, "summary": pd.DataFrame(summary), "profile": pd.DataFrame(profile),
            "shots": pd.DataFrame(shots)}
