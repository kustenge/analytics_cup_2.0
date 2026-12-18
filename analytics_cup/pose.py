"""Head and body direction from the SkillCorner body pose (only matches 1925299 and 1996435).

The tracking has x / y only. SkillCorner publishes a separate 3-D skeleton (25 fps, a p90 error per joint) for two matches
(Hugging Face `SkillCorner/opendata-bodypose`, raw/<match>.jsonl.zip, about 600 MB). From it this reads two directions in the
pitch plane:

  head   from the midpoint of the ears to the nose: where he looks
  body   perpendicular to the line of the shoulders, on the side the head points to: where his chest faces (the head turns
         at most about 90 deg from the chest, so the side is never in doubt)

It also reads, per player and frame, the two stance features of the legs (3-D joints):

  knee     the angle at the knee between the thigh (hip-knee) and the shin (ankle-knee), mean of the two legs; 180 = straight
  stance   the distance between the two ankles on the ground (m)

A joint with a reported error above POSE_MAX_ERROR_CM is not used. Tracking frame f goes with pose frame 2.5 f (SkillCorner).

That last sentence, and that the skeleton uses the coordinates of the tracking, are checked on every match (`sync`) against
explicit criteria, all in config.py (provisional: they have not been validated on real data, so every pose indicator is
labelled experimental):

  tracking rate        measured from the tracking timestamps                       FPS +- SYNC_RATE_TOL        else warning
  pose rate            pose frames per tracking frame (2.5), and from the pose      2.5 +- SYNC_RATE_TOL        else warning
                       timestamps when the file has them
  timestamps           pose v tracking at the matched frames (when both exist)      within SYNC_TS_TOL_S        else warning
  lag                  the shift (pose frames) that brings the hips of every        |lag| <= 1 frame           else warning
                       skeleton closest to the tracking position of its player;     not at the search edge     else invalid
                       per period too (a drift between halves is a warning)
  identity             share of samples where a skeleton is closest to its own      > SYNC_IDENTITY_MIN        else invalid
                       player
  coordinates          median hips-to-tracking distance at the best lag;            <= SYNC_OFFSET_OK_M        else warning
                       a 180 deg turn of the whole skeleton set is tried            <= SYNC_OFFSET_MAX_M       else invalid
                                                                                    turned: corrected, warning
  joints               share of skeletons with a usable head                        >= SYNC_JOINTS_MIN_SHARE   else warning

  status  validated     every check passes
          warning       usable only by an indicator whose lag tolerance (config.POSE_LAG_TOLERANCE_S) covers the measured lag
          not_checked   fewer than SYNC_MIN_SAMPLES samples: not used (never presented as validated)
          invalid       not used

A lag is reported, never corrected. A joint is never interpolated: a missing or unreliable joint leaves the value unknown, and
every skeleton left out is counted with its reason.
"""
from __future__ import annotations

import json
import math
import re
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import config

CACHE_VERSION = 4
_FRAME = re.compile(rb'"frame"\s*:\s*(\d+)')
_TS = re.compile(rb'"timestamp"\s*:\s*"([^"]+)"')


def pose_frame(tracking_frame: int) -> int:
    """The 25 fps pose frame of a 10 fps tracking frame (2.5 x, a half frame rounds up)."""
    return (5 * int(tracking_frame) + 1) // 2


@contextmanager
def _open_lines(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".jsonl")]
            if not names:
                raise RuntimeError(f"{path.name} contains no .jsonl file")
            with z.open(names[0]) as fh:
                yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


def _pt(joints, name):
    v = joints.get(name)
    xyz = v.get("xyz") if isinstance(v, dict) else None
    if not xyz or len(xyz) < 2 or xyz[0] is None or xyz[1] is None:
        return None
    mae = v.get("p90_mae_cm")
    return float(xyz[0]), float(xyz[1]), float("nan") if mae is None else float(mae)


def _pt3(joints, name):
    """(x, y, z) of a joint with an error within POSE_MAX_ERROR_CM, or None."""
    v = joints.get(name)
    xyz = v.get("xyz") if isinstance(v, dict) else None
    if not xyz or len(xyz) < 3 or None in xyz[:3]:
        return None
    mae = v.get("p90_mae_cm")
    if mae is not None and float(mae) > config.POSE_MAX_ERROR_CM:
        return None
    return np.array(xyz[:3], float)


def knee_angle(hip, knee, ankle) -> float:
    """Angle (deg) at the knee between thigh and shin; 180 = a straight leg."""
    if hip is None or knee is None or ankle is None:
        return np.nan
    u, v = hip - knee, ankle - knee
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0))))


def legs_of(joints):
    """(knee angle deg: mean of the legs known, stance m: ankle to ankle on the ground)."""
    J = {n: _pt3(joints, n) for n in ("lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle")}
    ks = [knee_angle(J[s + "Hip"], J[s + "Knee"], J[s + "Ankle"]) for s in ("l", "r")]
    ks = [k for k in ks if np.isfinite(k)]
    la, ra = J["lAnkle"], J["rAnkle"]
    stance = float(np.hypot(*(la[:2] - ra[:2]))) if la is not None and ra is not None else np.nan
    return (float(np.mean(ks)) if ks else np.nan), stance


def hips_of(joints):
    """(x, y) of the middle of the hips (no error filter: used only to line the skeleton up with the tracking), or None."""
    pts = [_pt(joints, n) for n in ("lHip", "rHip")]
    pts = [q for q in pts if q] or [q for q in [_pt(joints, "midHip")] if q]
    if not pts:
        return None
    return sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)


def head_of(joints):
    """(direction in radians, worst p90 error in cm) of the head, or None."""
    nose, le, re_ = _pt(joints, "nose"), _pt(joints, "lEar"), _pt(joints, "rEar")
    if not (nose and le and re_):
        return None
    return (math.atan2(nose[1] - (le[1] + re_[1]) / 2, nose[0] - (le[0] + re_[0]) / 2), max(nose[2], le[2], re_[2]))


def body_of(joints, head):
    """(chest direction in radians, worst p90 error in cm) from the shoulders, on the side of the head, or None."""
    ls, rs = _pt(joints, "lShoulder"), _pt(joints, "rShoulder")
    if not (ls and rs) or head is None:
        return None
    axis = math.atan2(ls[1] - rs[1], ls[0] - rs[0])
    a, b = axis - math.pi / 2, axis + math.pi / 2
    near = lambda x: abs((x - head + math.pi) % (2 * math.pi) - math.pi)  # noqa: E731
    return (a if near(a) <= near(b) else b), max(ls[2], rs[2])


def find_file(match_id, download: bool):
    from analytics_cup.load import DownloadError, download_if_missing
    zpath, jpath, url = config.pose_files(match_id)
    for p in (zpath, jpath):
        if p.exists():
            return p
    if download:
        try:
            print(f"[match {int(match_id)}] downloading the body pose (about 600 MB, first time only) ...")
            return download_if_missing(url, zpath)
        except DownloadError as exc:
            print(f"body pose not downloaded: {exc}")
    return None


def parse(path, frames: np.ndarray, ids: dict):
    """(table frame_id, player_id, head, body (rad), knee (deg), stance (m) for the given tracking frames; sync samples
    frame_id, lag, player_id, hip_x, hip_y, ts; what was read: pose frames seen and the skeletons left out, by reason)."""
    frames = np.asarray(frames, int)
    want = {pose_frame(f): int(f) for f in frames}
    every = max(1, int(round(config.SYNC_EVERY_S * config.FPS)))
    lag = config.SYNC_LAG_FRAMES
    sync_want = {}
    for f in frames[::every]:
        for k in range(-lag, lag + 1):
            sync_want.setdefault(pose_frame(f) + k, (int(f), k))
    rows, samples = [], []
    seen = {"first": None, "last": None, "count": 0, "skeletons": 0, "head_ok": 0, "chest_ok": 0, "legs_ok": 0, "excluded": {}}
    ex = seen["excluded"]

    def drop(why):
        ex[why] = ex.get(why, 0) + 1

    lim = config.POSE_MAX_ERROR_CM
    with _open_lines(path) as fh:
        for line in fh:
            mt = _FRAME.search(line[:600])
            d = None
            pf = int(mt.group(1)) if mt else (d := json.loads(line)).get("frame")
            if pf is None:
                continue
            seen["first"] = pf if seen["first"] is None else min(seen["first"], pf)
            seen["last"] = pf if seen["last"] is None else max(seen["last"], pf)
            seen["count"] += 1
            if pf not in want and pf not in sync_want:
                continue
            d = d or json.loads(line)
            ts = d.get("timestamp")
            for p in d.get("player_data") or []:
                pid, joints = ids.get(p.get("player_id")), p.get("joints")
                if pf in sync_want and pid is not None and joints:
                    hp = hips_of(joints)
                    if hp is not None:
                        f, k = sync_want[pf]
                        samples.append((f, k, pid, hp[0], hp[1], ts))
                if pf not in want:
                    continue
                seen["skeletons"] += 1
                if pid is None:
                    drop("player not in the match sheet")
                    continue
                if not joints:
                    drop("skeleton without joints")
                    continue
                h = head_of(joints)
                head = h[0] if h and np.isfinite(h[1]) and h[1] <= lim else None
                if head is None:
                    drop("head: ears or nose missing" if not h else f"head: joint error above {lim:.0f} cm")
                b = body_of(joints, head)
                body = b[0] if b and np.isfinite(b[1]) and b[1] <= lim else None
                if body is None and head is not None:
                    drop("chest: shoulders missing" if not b else f"chest: joint error above {lim:.0f} cm")
                knee, stance = legs_of(joints)
                if not np.isfinite(knee):
                    drop(f"legs: hip, knee or ankle missing or above {lim:.0f} cm")
                seen["head_ok"] += head is not None
                seen["chest_ok"] += body is not None
                seen["legs_ok"] += bool(np.isfinite(knee))
                if head is not None or body is not None or np.isfinite(knee) or np.isfinite(stance):
                    rows.append((want[pf], pid, np.nan if head is None else head, np.nan if body is None else body, knee, stance))
    t = pd.DataFrame(rows, columns=["frame_id", "player_id", "head", "body", "knee", "stance"]).drop_duplicates(["frame_id", "player_id"])
    s = pd.DataFrame(samples, columns=["frame_id", "lag", "player_id", "hip_x", "hip_y", "ts"])
    return t, s, seen


def _lag_fit(s: pd.DataFrame, m, sg: float):
    """(best lag, median distance per lag, identity share at the best lag, samples) of the hips v the tracking."""
    tx, ty = m.X[s["i"], s["c"]], m.Y[s["i"], s["c"]]
    dist = np.hypot(sg * s["hip_x"].to_numpy(float) - tx, sg * s["hip_y"].to_numpy(float) - ty)
    med = s.assign(dist=dist).dropna(subset=["dist"]).groupby("lag")["dist"].median()
    if med.empty:
        return None
    lag = int(min(med.index[med <= med.min() + 0.01], key=abs))          # the smallest lag within 1 cm of the best
    z = s[s["lag"] == lag]
    own = n = 0
    for r, hx, hy in zip(z.itertuples(), sg * z["hip_x"].to_numpy(float), sg * z["hip_y"].to_numpy(float)):
        dd = np.hypot(m.X[r.i] - hx, m.Y[r.i] - hy)
        if not np.isfinite(dd[r.c]):
            continue
        n += 1
        own += int(np.nanargmin(dd) == r.c)
    return lag, med, (own / n if n else np.nan), n


def sync(m, samples: pd.DataFrame, seen: dict) -> dict:
    """The sync of the body pose with the tracking: every check, its value and result, and the status (see the module text)."""
    from analytics_cup.load import _ts_to_sec
    C = config
    out = {"status": "not_checked", "reasons": [], "checks": [], "samples": 0, "best_lag_frames": np.nan, "best_lag_s": np.nan,
           "lag_by_period": {}, "identity_share": np.nan, "median_offset_m": np.nan, "median_offset_best_lag_m": np.nan,
           "turned_180": False, "tracking_hz": np.nan, "pose_frames_per_tracking_frame": np.nan, "pose_hz_timestamps": np.nan,
           "median_timestamp_diff_s": np.nan, "head_share": np.nan, "chest_share": np.nan, "legs_share": np.nan,
           "skeletons_read": seen.get("skeletons", 0), "excluded": dict(seen.get("excluded", {}))}
    checks = out["checks"]

    def check(name, value, criterion, result):
        checks.append({"check": name, "value": value, "criterion": criterion, "result": result})
        if result in ("warning", "invalid"):
            out["reasons"].append(f"{name}: {value} ({criterion})")

    # tracking rate (timestamps of consecutive frames of the same period)
    if m.t_sec is not None and np.isfinite(m.t_sec).sum() > 2:
        ok = (np.diff(m.frames) == 1) & (np.diff(m.period) == 0)
        dt = np.diff(m.t_sec)[ok]
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt):
            out["tracking_hz"] = float(1 / np.median(dt))
    hz = out["tracking_hz"]
    check("tracking rate (Hz)", "not in the tracking" if not np.isfinite(hz) else round(hz, 2), f"{C.FPS:.0f} +- {100 * C.SYNC_RATE_TOL:.0f} %",
          "not checked" if not np.isfinite(hz) else "pass" if abs(hz / C.FPS - 1) <= C.SYNC_RATE_TOL else "warning")
    span = m.frames[-1] - m.frames[0] if len(m.frames) > 1 else 0
    if seen.get("first") is not None and span > 0:
        out["pose_frames_per_tracking_frame"] = (seen["last"] - seen["first"]) / span
    r_ = out["pose_frames_per_tracking_frame"]
    check("pose frames per tracking frame", "no pose frame" if not np.isfinite(r_) else round(r_, 3), f"2.5 +- {C.SYNC_RATE_TOL}",
          "not checked" if not np.isfinite(r_) else "pass" if abs(r_ - 2.5) <= C.SYNC_RATE_TOL else "warning")
    n_sk = max(seen.get("skeletons", 0), 1)
    out["head_share"], out["chest_share"], out["legs_share"] = (seen.get("head_ok", 0) / n_sk, seen.get("chest_ok", 0) / n_sk,
                                                                 seen.get("legs_ok", 0) / n_sk)
    check("skeletons with a usable head", f"{100 * out['head_share']:.0f} %", f">= {100 * C.SYNC_JOINTS_MIN_SHARE:.0f} %",
          "pass" if out["head_share"] >= C.SYNC_JOINTS_MIN_SHARE else "warning")
    s = samples[samples["player_id"].isin(m.pids) & samples["frame_id"].isin(m.frames)].copy() if len(samples) else samples
    if s is None or s.empty:
        out["reasons"].append("no sync sample: no skeleton at the sampled frames")
        return out
    s["i"] = np.searchsorted(m.frames, s["frame_id"].to_numpy())
    s["c"] = np.searchsorted(m.pids, s["player_id"].to_numpy())
    fits = {turn: _lag_fit(s, m, -1.0 if turn else 1.0) for turn in (False, True)}
    fits = {k: v for k, v in fits.items() if v is not None}
    if not fits:
        out["reasons"].append("no sync sample with a located player")
        return out
    turn = max(fits, key=lambda k: np.nan_to_num(fits[k][2]))
    lag, med, share, n = fits[turn]
    out.update(turned_180=bool(turn), best_lag_frames=lag, best_lag_s=lag / (2.5 * C.FPS), identity_share=share, samples=n,
               median_offset_m=float(med.get(0, np.nan)), median_offset_best_lag_m=float(med[lag]))
    for per in sorted(set(m.period[s["i"]])):                               # a drift: a different lag in each period
        f = _lag_fit(s[m.period[s["i"].to_numpy()] == per], m, -1.0 if turn else 1.0)
        if f is not None:
            out["lag_by_period"][int(per)] = f[0]
    z = s[(s["lag"] == 0) & s["ts"].notna()]
    if len(z) and m.t_sec is not None:
        tsec = np.array([_ts_to_sec(v) if isinstance(v, str) else np.nan for v in z["ts"]], float)
        if np.isfinite(tsec).any():
            out["median_timestamp_diff_s"] = float(np.nanmedian(np.abs(tsec - m.t_sec[z["i"].to_numpy()])))
        zz = s[s["ts"].notna()].drop_duplicates(["frame_id", "lag"]).sort_values(["frame_id", "lag"])
        ts2 = np.array([_ts_to_sec(v) if isinstance(v, str) else np.nan for v in zz["ts"]], float)
        same = np.diff(zz["frame_id"].to_numpy()) == 0                      # pose frames around the same tracking frame
        dl, dts = np.diff(zz["lag"].to_numpy())[same], np.diff(ts2)[same]
        ok = np.isfinite(dts) & (dts > 0) & (dl > 0)
        if ok.any():
            out["pose_hz_timestamps"] = float(dl[ok].sum() / dts[ok].sum())           # pose frames per second of timestamp
    # the verdict
    if n < C.SYNC_MIN_SAMPLES:
        check("sync samples", n, f">= {C.SYNC_MIN_SAMPLES}", "not checked")
        out["status"] = "not_checked"
        out["reasons"].append(f"only {n} sync samples (at least {C.SYNC_MIN_SAMPLES} needed)")
        return out
    check("sync samples", n, f">= {C.SYNC_MIN_SAMPLES}", "pass")
    check("identity: skeleton closest to its own player", f"{100 * np.nan_to_num(share):.0f} %",
          f"> {100 * C.SYNC_IDENTITY_MIN:.0f} %", "pass" if share > C.SYNC_IDENTITY_MIN else "invalid")
    edge = abs(lag) >= C.SYNC_LAG_FRAMES
    check("lag (pose frames)", lag, "|lag| <= 1; at the search edge the lag is not established",
          "invalid" if edge else "pass" if abs(lag) <= 1 else "warning")
    lp = out["lag_by_period"]
    if len(lp) > 1:
        check("lag by period (drift)", lp, "the same within 1 frame", "pass" if max(lp.values()) - min(lp.values()) <= 1 else "warning")
    off = out["median_offset_best_lag_m"]
    check("hips to tracking position (m)", round(off, 2), f"<= {C.SYNC_OFFSET_OK_M} (warning), <= {C.SYNC_OFFSET_MAX_M} (else invalid)",
          "pass" if off <= C.SYNC_OFFSET_OK_M else "warning" if off <= C.SYNC_OFFSET_MAX_M else "invalid")
    check("coordinates turned 180 deg", bool(turn), "not turned (turned: corrected, verified by the identity check)",
          "warning" if turn else "pass")
    tdiff = out["median_timestamp_diff_s"]
    check("timestamps pose v tracking (s)", "not in the pose file" if not np.isfinite(tdiff) else round(tdiff, 3),
          f"<= {C.SYNC_TS_TOL_S}", "not checked" if not np.isfinite(tdiff) else "pass" if tdiff <= C.SYNC_TS_TOL_S else "warning")
    res = [c["result"] for c in checks]
    out["status"] = "invalid" if "invalid" in res else "warning" if "warning" in res else "validated"
    return out


def head_directions(m, verbose: bool = True, path=None):
    """(head, body, knee, stance): arrays frames x players (head and body: raw pitch directions in radians; NaN where unknown),
    or None without a pose file. Sets m.pose_sync. Returns (None, None, None, None) when the sync is invalid or not checked:
    such a pose is not used."""
    from analytics_cup.load import player_ids
    if path is None:
        path = find_file(m.match_id, download=m.match_id in config.POSE_MATCHES)
    if path is None:
        return None
    cache = config.CACHE_DIR / f"v1_{m.match_id}_{Path(path).name.split('.')[0]}_pose_c{CACHE_VERSION}.pkl"
    if cache.exists() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
        t, samples, seen = pd.read_pickle(cache)
    else:
        if verbose:
            print(f"[match {m.match_id}] reading the body pose from {Path(path).name} (a few minutes the first time) ...")
        t, samples, seen = parse(path, m.frames, player_ids(m.meta))
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((t, samples, seen), cache)
    m.pose_sync = ps = sync(m, samples, seen)
    m.notes.append(f"body pose sync: {ps['status']}" + (f" ({'; '.join(ps['reasons'])})" if ps["reasons"] else "")
                   + " - see diagnostics.md")
    if ps["status"] in ("invalid", "not_checked"):
        m.notes.append(f"body pose not used ({ps['status']}): every pose indicator is not_available")
        return None, None, None, None
    t = t[t["player_id"].isin(m.pids) & t["frame_id"].isin(m.frames)]
    if t.empty:
        return None
    fi, pj = np.searchsorted(m.frames, t["frame_id"].to_numpy()), np.searchsorted(m.pids, t["player_id"].to_numpy())
    H, B, K, S = (np.full(m.X.shape, np.nan) for _ in range(4))
    turn = np.pi if ps["turned_180"] else 0.0
    H[fi, pj], B[fi, pj] = t["head"].to_numpy(float) + turn, t["body"].to_numpy(float) + turn
    K[fi, pj], S[fi, pj] = t["knee"].to_numpy(float), t["stance"].to_numpy(float)
    H, B = (H + np.pi) % (2 * np.pi) - np.pi, (B + np.pi) % (2 * np.pi) - np.pi
    ex = sum(ps["excluded"].values())
    m.notes.append(f"body pose (experimental): {ps['skeletons_read']:,} skeletons read, head usable in {100 * ps['head_share']:.0f} %, "
                   f"chest {100 * ps['chest_share']:.0f} %, legs {100 * ps['legs_share']:.0f} %; {ex:,} joint groups left out "
                   "(reasons in diagnostics.md); no joint is interpolated")
    return H, B, K, S
