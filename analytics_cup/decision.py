"""The decision step: the options a defender had when a pass broke a line, which one left the least danger, which one he chose,
and how well he carried it out. EXPERIMENTAL: a model, not an observation.

A new module because this is a model of its own (pitch control) that nothing else in the project uses or needs.

The danger of a moment (0-1)
  value(p)   how dangerous a point is: the angle under which the goal is seen from it (the main term of every xG model; no
             parameter fitted), scaled so that the best point is 1
  PC_att(p)  the chance the attackers reach point p first: every player reaches p in   t = REACT + |p - (x + v REACT)| / VMAX
             (he keeps his velocity v while he reacts, then runs straight at his top speed); with T_att and T_def the fastest of
             each team, PC_att = 1 / (1 + exp(-pi / (sqrt 3 SIGMA) (T_def - T_att)))  (Spearman 2017, simplified)
  danger     sum of value x PC_att over the cells of a 2 m grid between the ball and our goal (closer to our goal line than the
             ball at the reception), divided by the sum of value: the share of the goal-weighted space the attackers would
             reach first

The options of the marker at the pass (t0), evaluated at the reception (t1), everyone else where they really were at t1:
  0 stay        he stays where he was at t0
  A press       he runs towards the ball (the passer)
  B man         he runs towards his man (the receiver at t0)
  C cover       he runs to a point R/2 goal-side of the teammate nearest the ball (not when he is that teammate)
  D drop        he runs towards our goal
  He covers at most VMAX x (t1 - t0) metres (no acceleration phase: an upper bound).
  best          the option with the least danger
  chosen        the option closest in direction to what he really did (0 when he moved less than MOVE_MIN_M)
  decision_efficiency  (danger stay - danger chosen) / (danger stay - danger best): 1 = he chose the best; not computed when no
                       option changed the danger by MIN_GAIN or more
  execution_loss       danger with his real position at t1 - danger of the chosen option carried out at full speed (> 0: he did
                       less than the option allowed)
  group: the same for every outfield teammate, one at a time with the others where they were; the teammate who could have
         lowered the danger most, and by how much

Parameters: VMAX is measured on the match (CONFIG VMAX_QUANTILE of every outfield player's speed); REACT and SIGMA come from
the literature (Spearman 2017) and are assumptions, in config.py. Not validated: compare the model's best option with a
reviewer's judgement on video before using it."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config

OPTIONS = {"0": "stay", "A": "press the ball", "B": "go with his man", "C": "cover the presser", "D": "drop towards goal"}


def max_speed(m) -> float:
    """VMAX: the VMAX_QUANTILE of the outfield players' speeds (m/s) over the match (frames of the same period)."""
    of = m.outfield(True) | m.outfield(False)
    X, Y = m.X[:, of], m.Y[:, of]
    ok = (np.diff(m.frames) == 1) & (np.diff(m.period) == 0)
    v = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0))[ok] * config.FPS
    v = v[np.isfinite(v) & (v < 12.5)]                       # above 12.5 m/s is a tracking jump, not a run
    return float(np.quantile(v, config.VMAX_QUANTILE)) if len(v) else np.nan


class Pitch:
    """The grid and its value, in the defending frame (our goal at x = -L/2)."""

    def __init__(self, L: float, W: float, step: float = config.GRID_M):
        xs = np.arange(-L / 2 + step / 2, L / 2, step)
        ys = np.arange(-W / 2 + step / 2, W / 2, step)
        gx, gy = np.meshgrid(xs, ys)
        self.P = np.c_[gx.ravel(), gy.ravel()]
        self.value = goal_angle(self.P, L)
        self.value = self.value / self.value.max()
        self.L = L


def goal_angle(P: np.ndarray, L: float, half: float = 3.66) -> np.ndarray:
    """Angle (rad) under which the goal at x = -L/2 is seen from every point of P."""
    a = np.c_[-L / 2 - P[:, 0], half - P[:, 1]]
    b = np.c_[-L / 2 - P[:, 0], -half - P[:, 1]]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.arccos(np.clip(cos, -1, 1))


def arrival(P: np.ndarray, pos: np.ndarray, vel: np.ndarray, vmax: float) -> np.ndarray:
    """Time (s) for each player (rows of pos, vel) to reach each point of P: shape (players, points)."""
    start = pos + vel * config.REACT_S
    return config.REACT_S + np.linalg.norm(P[None, :, :] - start[:, None, :], axis=2) / vmax


def control(t_att: np.ndarray, t_def: np.ndarray) -> np.ndarray:
    """Chance the attackers reach each point first, from the fastest arrival of each team."""
    k = np.pi / (np.sqrt(3) * config.CONTROL_SIGMA_S)
    return 1 / (1 + np.exp(-k * (t_def.min(0) - t_att.min(0))))


def danger(pitch: Pitch, att: tuple, dfn: tuple, vmax: float, ball_x: float = np.nan) -> float:
    """att, dfn: (positions, velocities) of the located players. Share of the goal-weighted space between the ball and our goal
    (the cells closer to our goal line than the ball; the whole pitch when the ball is not located) the attackers reach first."""
    if len(att[0]) == 0 or len(dfn[0]) == 0:
        return np.nan
    keep = pitch.P[:, 0] < ball_x if np.isfinite(ball_x) else np.ones(len(pitch.P), bool)
    if not keep.any():
        return np.nan
    P, v = pitch.P[keep], pitch.value[keep]
    pc = control(arrival(P, *att, vmax), arrival(P, *dfn, vmax))
    return float((v * pc).sum() / v.sum())


def _state(m, d: bool, i: int, team_home: bool):
    """(columns, positions, velocities) of a team at frame i, in the frame of defending team d (located players only)."""
    X, Y, _, _ = m.norm(d, i)
    cols = np.flatnonzero(m.side(team_home) & np.isfinite(X) & np.isfinite(Y))
    pos = np.c_[X[cols], Y[cols]]
    vel = np.zeros_like(pos)
    if i > 0 and m.period[i - 1] == m.period[i] and m.frames[i] - m.frames[i - 1] == 1:
        Xp, Yp, _, _ = m.norm(d, i - 1)
        v = np.c_[X[cols] - Xp[cols], Y[cols] - Yp[cols]] * config.FPS
        vel = np.where(np.isfinite(v), v, 0.0)
    return cols, pos, vel


def targets(m, d: bool, c: int, rec: int, i0: int, R: float) -> dict:
    """Where each option sends defender column c, from the positions at t0 (defending frame)."""
    X, Y, bx, by = m.norm(d, i0)
    p = np.array([X[c], Y[c]])
    out = {"0": p}
    if np.isfinite(bx):
        out["A"] = np.array([bx, by])
    if np.isfinite(X[rec]):
        out["B"] = np.array([X[rec], Y[rec]])
    defs = np.flatnonzero(m.outfield(d) & np.isfinite(X))
    if np.isfinite(bx) and len(defs) and np.isfinite(R):
        near = defs[int(np.argmin(np.hypot(X[defs] - bx, Y[defs] - by)))]
        if near != c:
            q = np.array([X[near], Y[near]])
            g = np.array([-m.L / 2, 0.0]) - q
            out["C"] = q + g / (np.linalg.norm(g) + 1e-9) * R / 2
    out["D"] = np.array([-m.L / 2, 0.0])
    return out


def _moved(p0: np.ndarray, target: np.ndarray, reach: float) -> np.ndarray:
    g = target - p0
    n = np.linalg.norm(g)
    return p0 if n < 1e-9 else p0 + g / n * min(reach, n)


def chosen_option(p0: np.ndarray, p1: np.ndarray, tg: dict) -> str:
    """The option closest in direction to the real move p0 -> p1 ('0' when he moved less than MOVE_MIN_M)."""
    mv = p1 - p0
    if not np.all(np.isfinite(mv)) or np.linalg.norm(mv) < config.MOVE_MIN_M:
        return "0"
    best, cos_best = "0", -2.0
    for k, t in tg.items():
        if k == "0":
            continue
        g = t - p0
        if np.linalg.norm(g) < 1e-9:
            continue
        cos = float(mv @ g / (np.linalg.norm(mv) * np.linalg.norm(g)))
        if cos > cos_best:
            best, cos_best = k, cos
    return best


def evaluate(m, pitch: Pitch, d: bool, c: int, rec: int, i0: int, i1: int, R: float, vmax: float) -> dict:
    """The options of defender column c at a pass (t0 = i0) evaluated at the reception (i1)."""
    tau = max((m.frames[i1] - m.frames[i0]) / config.FPS, 1 / config.FPS)
    reach = vmax * tau
    acols, apos, avel = _state(m, d, i1, not d)
    dcols, dpos, dvel = _state(m, d, i1, d)
    X0, Y0, _, _ = m.norm(d, i0)
    _, _, bx1, _ = m.norm(d, i1)
    p0 = np.array([X0[c], Y0[c]])
    tg = targets(m, d, c, rec, i0, R)
    out = {"options": {}, "chosen": None, "best": None, "danger_real": np.nan}
    if c not in dcols or not np.all(np.isfinite(p0)):
        return out
    j = int(np.flatnonzero(dcols == c)[0])
    for k, t in tg.items():
        q = _moved(p0, t, reach)
        pos, vel = dpos.copy(), dvel.copy()
        pos[j] = q
        vel[j] = (q - p0) / tau
        out["options"][k] = danger(pitch, (apos, avel), (pos, vel), vmax, bx1)
    out["danger_real"] = danger(pitch, (apos, avel), (dpos, dvel), vmax, bx1)
    out["chosen"] = chosen_option(p0, dpos[j], tg)
    out["best"] = min(out["options"], key=out["options"].get)
    return out


def analyse(m, br: pd.DataFrame, R: float) -> pd.DataFrame:
    """One row per pass break with a marker: the danger after every option, best, chosen, the efficiencies, and the teammate who
    could have lowered the danger most (group)."""
    cols = ["break", "clock", "defending", "def_home", "marker", "danger_stay", "danger_press", "danger_man", "danger_cover",
            "danger_drop", "danger_real", "best", "chosen", "chosen_is_best", "decision_efficiency", "execution_loss",
            "group_best_player", "group_best_gain", "state", "reason"]
    vmax = max_speed(m)
    pitch = Pitch(m.L, m.W)
    rows = []
    known = set(m.pids)
    for bi, r in br.iterrows():
        row = {"break": bi, "clock": r["clock"], "defending": r["defending"], "def_home": bool(r["def_home"]),
               "marker": r["marker"], "state": "", "reason": ""}
        if r["kind"] != "pass" or pd.isna(r["marker"]) or r["receiver"] not in known:
            row.update(state="not_applicable", reason="not a pass with a marker")
            rows.append(row)
            continue
        if not (np.isfinite(vmax) and np.isfinite(R)):
            row.update(state="not_available", reason="top speed or pressing distance R not measured")
            rows.append(row)
            continue
        d, i0, i1 = bool(r["def_home"]), int(r["t0"]), int(r["t1"])
        c, rec = m.col(r["marker"]), m.col(r["receiver"])
        ev = evaluate(m, pitch, d, c, rec, i0, i1, R, vmax)
        if not ev["options"] or not np.isfinite(ev["danger_real"]):
            row.update(state="not_available", reason="marker, attackers or defenders not located")
            rows.append(row)
            continue
        o = ev["options"]
        for k, name in (("0", "stay"), ("A", "press"), ("B", "man"), ("C", "cover"), ("D", "drop")):
            row[f"danger_{name}"] = o.get(k, np.nan)
        gain_best = o["0"] - o[ev["best"]]
        row.update(state="evaluated", best=ev["best"], chosen=ev["chosen"], chosen_is_best=ev["chosen"] == ev["best"],
                   danger_real=ev["danger_real"],
                   decision_efficiency=(o["0"] - o[ev["chosen"]]) / gain_best if gain_best >= config.MIN_GAIN else np.nan,
                   execution_loss=ev["danger_real"] - o[ev["chosen"]])
        # group: every outfield teammate, one at a time
        gains = {}
        X0, _, _, _ = m.norm(d, i0)
        for c2 in np.flatnonzero(m.outfield(d) & np.isfinite(X0)):
            e2 = evaluate(m, pitch, d, c2, rec, i0, i1, R, vmax)
            if e2["options"] and np.isfinite(e2["danger_real"]):
                gains[m.pids[c2]] = e2["danger_real"] - min(e2["options"].values())
        if gains:
            p = max(gains, key=gains.get)
            row["group_best_player"], row["group_best_gain"] = p, gains[p]
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)
