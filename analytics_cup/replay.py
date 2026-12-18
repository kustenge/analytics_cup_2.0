"""Replays of the most dangerous breaks: in 3-D with every skeleton on the body-pose matches, as a top view on every match.

  python3 main.py --match 1925299 --replay 5      the 5 breaks that went furthest (a goal first, then on target, then a shot)

Each replay runs from REPLAY_BEFORE_S before the pass to REPLAY_AFTER_S after the shot (or the reception when there was no shot)
and names the part of the process on screen: information (before the pass), decision (the pass), action (the ball travels, the
reception), then what followed. The marker (blue) and the receiver (orange) are named and drawn thicker.

  3-D   (matches 1925299 and 1996435) the 29 joints of SkillCorner's skeleton for every player, stood on the pitch by the lowest
        foot joint; the camera looks from the touchline, the defended goal on the left, and follows the ball (smoothed over 1 s).
        A player without a skeleton in a frame is drawn as a plain post at his tracked position.
  top   the tracking from above around the action, our back and middle line, where every defender looked (pose matches).

Written to outputs/<match>/replays/ as mp4 (with ffmpeg) or gif. The skeletons are read in one pass over the pose file and cached.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter, PillowWriter  # noqa: E402

from analytics_cup import breakdown, config  # noqa: E402
from analytics_cup.levels import causes_of, name  # noqa: E402

JOINTS = ("nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist", "rWrist",
          "lThumb", "rThumb", "lPinky", "rPinky", "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle", "lHeel", "rHeel",
          "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
IDX = {n: i for i, n in enumerate(JOINTS)}
CHAINS = (("lEar", "lEye", "nose", "rEye", "rEar"), ("nose", "neck"), ("lShoulder", "neck", "rShoulder"), ("neck", "midHip"),
          ("lHip", "midHip", "rHip"), ("lShoulder", "lElbow", "lWrist"), ("rShoulder", "rElbow", "rWrist"),
          ("lHip", "lKnee", "lAnkle", "lHeel", "lBigToe", "lAnkle"), ("rHip", "rKnee", "rAnkle", "rHeel", "rBigToe", "rAnkle"))
BONES = np.array(sum([[IDX[n] for n in c] + [-1] for c in CHAINS], [])[:-1])
FOOT = [IDX[n] for n in ("lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe", "lAnkle", "rAnkle")]
HEAD = [IDX[n] for n in ("nose", "lEar", "rEar")]

REPLAY_BEFORE_S = 4.0
REPLAY_AFTER_S = 3.0
MAX_S = 18.0
VIEW = (30.0, 18.0)                   # metres seen by the 3-D camera (along, across the pitch)
FLOOR = "#eef3ea"
DEF_COLOR, ATT_COLOR, INK, INK2 = "#0072B2", "#E69F00", "#1f1f1f", "#5f6368"
CACHE_VERSION = 1


# ---------------------------------------------------------------------------------------------------------------------
# What to replay
# ---------------------------------------------------------------------------------------------------------------------
def pick(res, n: int) -> list:
    """The n breaks that went furthest, each with the frame indexes of its replay window."""
    m, br = res.m, res.breaks
    if br.empty or n <= 0:
        return []
    top = br.sort_values(["level", "t1"], ascending=[False, True]).head(n)
    sh = res.shots
    out = []
    for k, (_, r) in enumerate(top.iterrows(), start=1):
        i0, i1 = int(r["t0"]), int(r["t1"])
        later = sh[(sh["i"] >= i1) & (sh["att_home"] == bool(r["att_home"]))] if len(sh) else sh
        end = int(later["i"].min()) if len(later) and r["level"] >= 2 else i1
        a = max(0, i0 - int(REPLAY_BEFORE_S * config.FPS))
        b = min(len(m.frames) - 1, end + int(REPLAY_AFTER_S * config.FPS), a + int(MAX_S * config.FPS))
        while m.period[a] != m.period[i0]:
            a += 1
        while m.period[b] != m.period[i0]:
            b -= 1
        out.append({"rank": k, "row": r, "start": a, "end": b, "t0": i0, "t1": i1, "shot": end if end != i1 else None})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Skeletons
# ---------------------------------------------------------------------------------------------------------------------
def _ground(sk: dict) -> None:
    """Stand every skeleton on the pitch: z up (flipped when the heads are below the feet) and the lowest foot joint at z = 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        h = [np.nanmean(j[HEAD, 2]) - np.nanmin(j[FOOT, 2]) for frame in sk.values() for j in frame.values()]
    h = np.asarray(h, float)
    h = h[np.isfinite(h)]
    flip = bool(len(h) and np.median(h) < 0)
    for frame in sk.values():
        for j in frame.values():
            if flip:
                j[:, 2] *= -1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                f = np.nanmin(j[FOOT, 2])
            if np.isfinite(f):
                j[:, 2] -= f


def skeletons(m, frames: set, verbose: bool = True) -> dict:
    """{tracking frame id: {player id: (29, 3) joints}} for the given frames, in one pass over the pose file (cached)."""
    from analytics_cup import pose
    from analytics_cup.load import player_ids
    path = pose.find_file(m.match_id, download=False)
    if path is None or not frames:
        return {}
    key = hashlib.md5(",".join(map(str, sorted(frames))).encode()).hexdigest()[:10]
    cache = config.CACHE_DIR / f"v1_{m.match_id}_skel_c{CACHE_VERSION}_{key}.pkl"
    if cache.exists() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
        return _turn(m, pd.read_pickle(cache))
    want = {pose.pose_frame(f): int(f) for f in frames}
    last = max(want)
    ids = player_ids(m.meta)
    out: dict = {}
    if verbose:
        print(f"[match {m.match_id}] reading {len(frames)} frames of skeletons from {Path(path).name} (one pass) ...")
    beyond = 0
    with pose._open_lines(path) as fh:
        for line in fh:
            mm = pose._FRAME.search(line[:600])
            d = None
            pf = int(mm.group(1)) if mm else (d := json.loads(line)).get("frame")
            if pf not in want:
                beyond = beyond + 1 if pf is not None and pf > last else 0
                if beyond > 200:
                    break
                continue
            d = d or json.loads(line)
            frame = out.setdefault(want[pf], {})
            for p in d.get("player_data") or []:
                pid = ids.get(p.get("player_id"))
                if pid is None or not p.get("joints"):
                    continue
                j = np.full((len(JOINTS), 3), np.nan, np.float32)
                for nm, v in p["joints"].items():
                    k = IDX.get(nm)
                    xyz = v.get("xyz") if isinstance(v, dict) else None
                    if k is not None and xyz and len(xyz) >= 3 and None not in xyz[:3]:
                        j[k] = xyz[:3]
                frame[pid] = j
    _ground(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, cache)
    return _turn(m, out)


def _turn(m, sk: dict) -> dict:
    """Skeletons turned 180 deg against the tracking (pose.sync found it) are turned back."""
    if not (m.pose_sync or {}).get("turned_180"):
        return sk
    out = {}
    for f, players in sk.items():
        out[f] = {}
        for pid, j in players.items():
            j = j.copy()
            j[:, :2] *= -1
            out[f][pid] = j
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------------
def _phase(i: int, w: dict) -> str:
    if i < w["t0"] - 2:
        return "INFORMATION · before the pass"
    if i <= w["t0"] + 2:
        return "DECISION · the pass"
    if i <= w["t1"] + 2:
        return "ACTION · the ball on its way"
    if w["shot"] is not None and abs(i - w["shot"]) <= 3:
        return "THE SHOT"
    return "WHAT FOLLOWED"


def _pitch_segments(L, W) -> np.ndarray:
    hl, hw = L / 2, W / 2
    polys = [[(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)], [(0, -hw), (0, hw)],
             [(9.15 * np.cos(a), 9.15 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 49)]]
    for s in (-1, 1):
        x0 = s * hl
        polys.append([(x0, -20.16), (x0 - s * 16.5, -20.16), (x0 - s * 16.5, 20.16), (x0, 20.16)])
        polys.append([(x0, -9.16), (x0 - s * 5.5, -9.16), (x0 - s * 5.5, 9.16), (x0, 9.16)])
    segs = []
    for poly in polys:
        segs += [(poly[i], poly[i + 1]) for i in range(len(poly) - 1)]
    return np.array(segs, float)


def _clip(segs, x0, x1, y0, y1):
    """The parts of 2-D segments inside a rectangle (Liang-Barsky), as x, y arrays with NaN between segments."""
    xs, ys = [], []
    for (ax_, ay), (bx, by) in segs:
        dx, dy = bx - ax_, by - ay
        t0, t1 = 0.0, 1.0
        ok = True
        for p, q in ((-dx, ax_ - x0), (dx, x1 - ax_), (-dy, ay - y0), (dy, y1 - ay)):
            if p == 0:
                if q < 0:
                    ok = False
                    break
                continue
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
        if ok and t0 < t1:
            xs += [ax_ + t0 * dx, ax_ + t1 * dx, np.nan]
            ys += [ay + t0 * dy, ay + t1 * dy, np.nan]
    return np.array(xs), np.array(ys)


def _writer(path: Path):
    if shutil.which("ffmpeg"):
        return FFMpegWriter(fps=config.FPS, codec="libx264", extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]), path.with_suffix(".mp4")
    return PillowWriter(fps=config.FPS), path.with_suffix(".gif")


def _header(fig, m, w):
    r = w["row"]
    fig.text(0.02, 0.965, f"{r['defending']} defending · {r['clock']} · {r['outcome']} after a break of the {r['line']} ({r['kind']})",
             fontsize=12, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.925, "Observed: " + (causes_of(r) or "none of the measured factors"), fontsize=8.5, color=INK2, va="top")
    return fig.text(0.98, 0.885, "", fontsize=11, weight="bold", color=DEF_COLOR, va="top", ha="right")


def _smooth_ball(m, w, s):
    idx = np.arange(w["start"], w["end"] + 1)
    bx, by = m.bx[idx] * s, m.by[idx] * s
    bx, by = pd.Series(bx).interpolate().bfill().ffill().to_numpy(), pd.Series(by).interpolate().bfill().ffill().to_numpy()
    k = int(config.FPS)
    ker = np.ones(k) / k
    pad = lambda a: np.convolve(np.r_[np.full(k, a[0]), a, np.full(k, a[-1])], ker, "same")[k:-k]  # noqa: E731
    return idx, pad(bx), pad(by)


def render_3d(res, w: dict, sk: dict, target: Path) -> Path:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    m, r = res.m, w["row"]
    d = bool(r["def_home"])
    s = m.sign(d, w["t0"])
    idx, cxs, cys = _smooth_ball(m, w, s)
    L, W_ = m.L, m.W
    segs = _pitch_segments(L, W_)
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="white")
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_axes([-0.02, -0.66, 1.04, 2.2], projection="3d")   # mplot3d draws in a square: make it as wide as the frame
    ax.set_axis_off()
    ax.set_box_aspect((VIEW[0], VIEW[1], 5.0), zoom=0.98)
    ax.view_init(elev=26, azim=-90)
    ax.set_proj_type("persp", focal_length=0.6)          # a long lens: little distortion, the window fills the frame
    ax.computed_zorder = False                       # draw in a fixed order: floor, lines, players, ball, names
    floor = Poly3DCollection([np.zeros((4, 3))], facecolor=FLOOR, edgecolor="none", zorder=0)
    ax.add_collection3d(floor)
    phase = _header(fig, m, w)
    clock = fig.text(0.02, 0.885, "", fontsize=9, color=INK2, va="top")
    (pitch_line,) = ax.plot([], [], [], color="#9aa0a6", lw=1.0, zorder=1)
    (goal_line,) = ax.plot([], [], [], color=INK, lw=2.5, zorder=2)
    team_of = {pid: bool(m.roster.loc[pid, "is_home"]) for pid in m.pids}
    hot = {r["marker"]: DEF_COLOR, r["receiver"]: ATT_COLOR}
    artists = {}
    for pid in m.pids:
        col = DEF_COLOR if team_of[pid] == d else ATT_COLOR
        lw = 3.0 if pid in hot else 1.6
        (ln,) = ax.plot([], [], [], color=col, lw=lw, solid_capstyle="round", zorder=4 if pid in hot else 3)
        artists[pid] = ln
    labels = {pid: ax.text(0, 0, 0, name(m, pid), fontsize=8, color=INK, ha="center", zorder=7) for pid in hot
              if pd.notna(pid) and pid in team_of}
    (ball,) = ax.plot([], [], [], "o", color="white", markeredgecolor=INK, markersize=6, zorder=6)
    (shadow,) = ax.plot([], [], [], "o", color="#00000033", markersize=5, zorder=2)
    writer, path = _writer(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=100):
        for k, i in enumerate(idx):
            cx = float(np.clip(cxs[k] - 4.0, -L / 2 + VIEW[0] / 2 - 4, L / 2 - VIEW[0] / 2))
            cy = float(np.clip(cys[k], -W_ / 2 + VIEW[1] / 2 - 2, W_ / 2 - VIEW[1] / 2 + 2))
            x0, x1, y0, y1 = cx - VIEW[0] / 2, cx + VIEW[0] / 2, cy - VIEW[1] / 2, cy + VIEW[1] / 2
            px, py = _clip(segs, x0, x1, y0, y1)
            pitch_line.set_data_3d(px, py, np.zeros_like(px))
            floor.set_verts([np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float)])
            gx = -L / 2
            if x0 <= gx <= x1:
                goal_line.set_data_3d(np.array([gx, gx, gx, gx]), np.array([-3.66, -3.66, 3.66, 3.66]), np.array([0, 2.44, 2.44, 0]))
            else:
                goal_line.set_data_3d(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]))
            frame = sk.get(int(m.frames[i]), {})
            for pid, ln in artists.items():
                c = m.col(pid)
                x, y = m.X[i, c] * s, m.Y[i, c] * s
                j = frame.get(pid)
                if not (np.isfinite(x) and x0 <= x <= x1 and y0 <= y <= y1):
                    ln.set_data_3d(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]))
                    if pid in labels:
                        labels[pid].set_visible(False)
                    continue
                if j is not None and np.isfinite(j[:, :2]).sum() >= 20:
                    pts = np.where(BONES[:, None] >= 0, j[np.maximum(BONES, 0)], np.nan).astype(float)
                    jx, jy = pts[:, 0] * s, pts[:, 1] * s
                    ln.set_data_3d(jx, jy, pts[:, 2])
                    top = float(np.nanmax(pts[:, 2])) if np.isfinite(pts[:, 2]).any() else 1.8
                else:
                    ln.set_data_3d(np.array([x, x]), np.array([y, y]), np.array([0.0, 1.8]))
                    top = 1.8
                if pid in labels:
                    labels[pid].set_visible(True)
                    labels[pid].set_position_3d((x, y, top + (1.1 if pid == r["receiver"] else 0.45)))
            bxx, byy, bzz = m.bx[i] * s, m.by[i] * s, m.bz[i] if np.isfinite(m.bz[i]) else 0.11
            inside = np.isfinite(bxx) and x0 <= bxx <= x1 and y0 <= byy <= y1
            ball.set_data_3d(np.array([bxx if inside else np.nan]), np.array([byy]), np.array([max(bzz, 0.11)]))
            shadow.set_data_3d(np.array([bxx if inside else np.nan]), np.array([byy]), np.array([0.0]))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_zlim(0, 5)
            phase.set_text(_phase(i, w))
            clock.set_text(m.clock(i))
            writer.grab_frame()
    plt.close(fig)
    return path


def render_top(res, w: dict, target: Path) -> Path:
    from analytics_cup.charts import pitch
    from analytics_cup.sight import pose_usable
    m, r = res.m, w["row"]
    pose_ok = m.head is not None and pose_usable(m, "moment")[0]
    d = bool(r["def_home"])
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="white")
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.84])
    pitch(ax, m.L, m.W)
    phase = _header(fig, m, w)
    clock = fig.text(0.02, 0.885, "", fontsize=9, color=INK2, va="top")
    dm, am = m.side(d), m.side(not d)
    sd = ax.scatter([], [], s=60, color=DEF_COLOR, edgecolor="white", zorder=3)
    sa = ax.scatter([], [], s=60, color=ATT_COLOR, edgecolor="white", zorder=3)
    sb = ax.scatter([], [], s=45, color="white", edgecolor=INK, linewidth=1.6, zorder=6)
    (back,) = ax.plot([], [], color=DEF_COLOR, ls="--", lw=1)
    (mid,) = ax.plot([], [], color=DEF_COLOR, ls=":", lw=1)
    heads = [ax.plot([], [], color=DEF_COLOR, lw=1.1)[0] for _ in range(int(dm.sum()))]
    rings = {}
    for pid, col, dy in ((r["receiver"], ATT_COLOR, 2.6), (r["marker"], DEF_COLOR, -2.6)):
        if pd.notna(pid) and pid in set(m.pids):
            rings[pid] = (ax.scatter([], [], s=280, facecolor="none", edgecolor=col, linewidth=2, zorder=4),
                          ax.text(0, 0, name(m, pid), ha="center", fontsize=8, color=INK, zorder=5,
                                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8)), dy)
    _, _, bx1, by1 = m.norm(d, w["t1"])
    yc = float(np.clip(by1 if np.isfinite(by1) else 0.0, -m.W / 2 + 22, m.W / 2 - 22))
    ax.set_xlim(-m.L / 2 - 2, -m.L / 2 + 62)
    ax.set_ylim(yc - 23, yc + 23)
    writer, path = _writer(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=100):
        for i in range(w["start"], w["end"] + 1):
            X, Y, bx, by = m.norm(d, i)
            sd.set_offsets(np.c_[X[dm], Y[dm]])
            sa.set_offsets(np.c_[X[am], Y[am]])
            sb.set_offsets(np.c_[[bx], [by]])
            ln = breakdown.lines(m, d, i)
            for art, key in ((back, "back"), (mid, "middle")):
                x = ln[key] - m.L / 2 if ln is not None else np.nan
                art.set_data([x, x], [-m.W / 2, m.W / 2])
            s = m.sign(d, i)
            for art, c in zip(heads, np.flatnonzero(dm)):
                h = m.head[i, c] if pose_ok else np.nan
                if np.isfinite(h) and np.isfinite(X[c]):
                    h = h + (0.0 if s == 1 else np.pi)
                    art.set_data([X[c], X[c] + 3.5 * np.cos(h)], [Y[c], Y[c] + 3.5 * np.sin(h)])
                else:
                    art.set_data([], [])
            for pid, (ring, txt, dy) in rings.items():
                c = m.col(pid)
                ring.set_offsets(np.c_[[X[c]], [Y[c]]])
                txt.set_position((X[c], Y[c] + dy))
            phase.set_text(_phase(i, w))
            clock.set_text(m.clock(i))
            writer.grab_frame()
    plt.close(fig)
    return path


def export(res, out_dir: Path, n: int, verbose: bool = True) -> list:
    """Top-view replays of the n most dangerous breaks, plus 3-D ones on the body-pose matches."""
    m = res.m
    wins = pick(res, n)
    if not wins:
        return []
    d = Path(out_dir) / "replays"
    paths = []
    sk = {}
    from analytics_cup.sight import pose_usable
    if m.head is not None and pose_usable(m, "moment")[0]:
        frames = {int(m.frames[i]) for w in wins for i in range(w["start"], w["end"] + 1)}
        sk = skeletons(m, frames, verbose=verbose)
    for w in wins:
        r = w["row"]
        stem = f"{w['rank']:02d}_{r['clock'].replace(':', '-').replace('+', 'p')}_{r['defending']}_{r['outcome'].replace(' ', '_')}"
        paths.append(render_top(res, w, d / f"{stem}_top"))
        if sk:
            paths.append(render_3d(res, w, sk, d / f"{stem}_3d"))
        if verbose:
            print(f"  replay {w['rank']}: {stem}")
    return paths
