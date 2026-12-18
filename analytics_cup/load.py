"""Reading one match: download the SkillCorner files once, parse the tracking, and keep everything as arrays per frame.

What a match holds after `load_match`:
  frames      every tracking frame with a period, in order; positions in metres as in the feed
  X, Y, det   players x frames: position and whether SkillCorner saw the player (False = position estimated off camera)
  bx, by, bz  the ball
  poss_pid    the player in possession at every frame, from the tracking itself (NaN: nobody, the ball in the air)
  events      SkillCorner dynamic events (player possessions, shots, pressing actions); None in tracking-only mode
  phases      SkillCorner phases of play (when present; None in tracking-only mode)
  head, body  head and chest direction from the body pose (only matches 1925299 and 1996435), else None
  goals       the goals (see goals.py)

Directions: `norm(team, i)` turns the positions of frame i so that `team` defends the goal at x = -L/2. In that frame the
attackers attack towards -x and `height` = x + L/2 is the distance from the defended goal line.
"""
from __future__ import annotations

import json
import os
import ssl
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import config

CACHE_VERSION = 2                 # 2: the player in possession of every frame (tracking-only mode)


class DownloadError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------
def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def _is_lfs_pointer(path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(40).startswith(b"version https://git-lfs")


def download_if_missing(urls, path) -> Path:
    """Download `path` from the first working url; a Git LFS pointer counts as missing."""
    path = Path(path)
    if path.exists() and not _is_lfs_pointer(path):
        return path
    urls = [urls] if isinstance(urls, str) else urls
    path.parent.mkdir(parents=True, exist_ok=True)
    ctx, last = _ssl_context(), None
    for url in urls:
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            print(f"downloading {url} ...")
            with urllib.request.urlopen(url, context=ctx, timeout=60) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if _is_lfs_pointer(tmp):
                raise DownloadError("got a Git LFS pointer instead of the data")
            os.replace(tmp, path)
            return path
        except Exception as exc:                                     # noqa: BLE001 - any failure means: try the next url
            last = exc
            tmp.unlink(missing_ok=True)
    raise DownloadError(f"could not download {path.name}: {last}")


def ensure_file(match_id, kind: str, required: bool = True):
    path, urls = config.match_files(match_id)[kind]
    try:
        return download_if_missing(urls, path)
    except DownloadError:
        if required:
            raise
        return None


def open_match_ids(timeout: int = 30) -> list:
    """The match ids of the SkillCorner open data (GitHub index, cached), plus those already in data/raw."""
    import re
    local = {int(mm.group(1)) for p in config.RAW_DIR.glob("*_match.json") if (mm := re.match(r"(\d+)_match\.json$", p.name))}
    cache = config.CACHE_DIR / "match_index.json"
    remote = []
    try:
        req = urllib.request.Request(config.MATCH_INDEX_URL, headers={"User-Agent": "analytics-cup"})
        with urllib.request.urlopen(req, context=_ssl_context(), timeout=timeout) as resp:
            remote = sorted(int(i["name"]) for i in json.load(resp) if i.get("type") == "dir" and str(i["name"]).isdigit())
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(remote))
    except Exception:                                                # noqa: BLE001 - offline: the cached index, if any
        if cache.exists():
            remote = json.loads(cache.read_text())
    return sorted(local | set(remote))


def _ts_to_sec(ts):
    """'00:17:34.48' -> seconds (None when missing)."""
    try:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except (AttributeError, ValueError):
        return None


def player_ids(meta) -> dict:
    """Any id the tracking uses for a player (`id` or `trackable_object`) -> the SkillCorner player id of match.json."""
    out = {}
    for p in meta["players"]:
        for key in (p["id"], p.get("trackable_object")):
            if key is not None:
                out[key] = p["id"]
    return out


def parse_tracking(path, meta):
    """(frame table, player rows) from the tracking jsonl. Frames without a period (before kick-off, half time) are skipped."""
    ids = player_ids(meta)
    frames, rows = [], []
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("period") is None or not d.get("player_data"):
                continue
            fid = d["frame"]
            b = d.get("ball_data") or {}
            poss = d.get("possession") or {}
            group = poss.get("group")
            holder = ids.get(poss.get("player_id"))
            frames.append((fid, d["period"], _ts_to_sec(d.get("timestamp")),
                           b.get("x", np.nan) if b.get("x") is not None else np.nan,
                           b.get("y", np.nan) if b.get("y") is not None else np.nan,
                           b.get("z", np.nan) if b.get("z") is not None else np.nan,
                           1.0 if group == "home team" else 0.0 if group == "away team" else np.nan,
                           np.nan if holder is None else float(holder)))
            for p in d["player_data"]:
                pid = ids.get(p.get("player_id"))
                if pid is not None and p.get("x") is not None:
                    rows.append((fid, pid, p["x"], p["y"], bool(p.get("is_detected", False))))
    fr = pd.DataFrame(frames, columns=["frame_id", "period", "t_sec", "ball_x", "ball_y", "ball_z", "poss_home", "poss_pid"])
    pl = pd.DataFrame(rows, columns=["frame_id", "player_id", "x", "y", "detected"])
    if fr.empty or pl.empty:
        raise RuntimeError(f"no frames parsed from {Path(path).name}: if it starts with 'version https://git-lfs', delete it and run again")
    return fr.drop_duplicates("frame_id").sort_values("frame_id").reset_index(drop=True), pl.drop_duplicates(["frame_id", "player_id"])


def roster(meta) -> pd.DataFrame:
    """One row per player of match.json: name, number, team, is_home, role, position group, goalkeeper."""
    home_id = meta["home_team"]["id"]
    names = {meta["home_team"]["id"]: meta["home_team"].get("short_name") or meta["home_team"].get("name"),
             meta["away_team"]["id"]: meta["away_team"].get("short_name") or meta["away_team"].get("name")}
    rows = []
    for p in meta["players"]:
        role = p.get("player_role") or {}
        name = p.get("short_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x) or str(p["id"])
        rows.append({"player_id": p["id"], "name": name, "number": p.get("number"), "is_home": p["team_id"] == home_id,
                     "team": names.get(p["team_id"]), "role": role.get("acronym"), "group": role.get("position_group"),
                     "gk": role.get("acronym") == "GK" or role.get("position_group") == "Goalkeeper"})
    return pd.DataFrame(rows).set_index("player_id")


def attack_sign(meta, is_home: bool, period) -> int:
    """+1 if the team attacks towards +x in this period, -1 towards -x (from meta['home_team_side'])."""
    sides = meta.get("home_team_side") or []
    p = int(period)
    if len(sides) >= p:
        home = 1 if sides[p - 1] == "left_to_right" else -1
    elif sides:
        base = 1 if sides[0] == "left_to_right" else -1
        home = base if p % 2 == 1 else -base
    else:
        warnings.warn("match.json has no home_team_side: assuming the home team attacks left to right in odd periods")
        home = 1 if p % 2 == 1 else -1
    return home if is_home else -home


PERIOD_START_MIN = {1: 0, 2: 45, 3: 90, 4: 105}
PERIOD_LENGTH_MIN = {1: 45, 2: 45, 3: 15, 4: 15}


def clock(period: int, period_s: float) -> str:
    """The official clock of a moment: '23:15', or '45+2:10' in stoppage time."""
    if not np.isfinite(period_s):
        return ""
    p = int(period)
    base, length = PERIOD_START_MIN.get(p, 0), PERIOD_LENGTH_MIN.get(p, 45)
    if period_s >= length * 60:
        extra = period_s - length * 60
        return f"{base + length}+{int(extra // 60)}:{int(extra % 60):02d}"
    s = base * 60 + period_s
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


# ---------------------------------------------------------------------------------------------------------------------
# The match
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Match:
    match_id: int
    meta: dict
    roster: pd.DataFrame
    frames: np.ndarray
    period: np.ndarray
    period_s: np.ndarray            # seconds since the start of the frame's period
    game_s: np.ndarray              # official match seconds (45:00 at the start of the second half)
    bx: np.ndarray
    by: np.ndarray
    bz: np.ndarray
    poss_home: np.ndarray
    pids: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    det: np.ndarray
    events: pd.DataFrame | None
    phases: pd.DataFrame | None
    poss_pid: np.ndarray | None = None
    t_sec: np.ndarray | None = None         # the tracking timestamp of every frame (s since the start of its period)
    head: np.ndarray | None = None
    body: np.ndarray | None = None
    knee: np.ndarray | None = None          # knee angle (deg, 180 = straight leg), mean of the two legs (body pose)
    stance: np.ndarray | None = None        # distance between the ankles (m) (body pose)
    pose_sync: dict | None = None           # how the body pose lines up with the tracking (pose.sync)
    mode: str = "tracking + events"
    goals: pd.DataFrame | None = None
    notes: list = field(default_factory=list)

    @property
    def L(self) -> float:
        return float(self.meta.get("pitch_length") or 105.0)

    @property
    def W(self) -> float:
        return float(self.meta.get("pitch_width") or 68.0)

    def team(self, is_home: bool) -> str:
        t = self.meta["home_team" if is_home else "away_team"]
        return t.get("short_name") or t.get("name") or ("home" if is_home else "away")

    def team_id(self, is_home: bool):
        return self.meta["home_team" if is_home else "away_team"]["id"]

    def idx(self, frame_id) -> int:
        """Index of a frame id (the nearest frame at or after it; -1 when outside the match)."""
        i = int(np.searchsorted(self.frames, frame_id))
        if i >= len(self.frames):
            return -1
        return i

    def sign(self, is_home: bool, i: int) -> int:
        return attack_sign(self.meta, is_home, self.period[i])

    def _mask(self, key, is_home: bool) -> np.ndarray:
        cache = self.__dict__.setdefault("_masks", {})
        if (key, bool(is_home)) not in cache:
            r = self.roster.loc[self.pids]
            team = r["is_home"].to_numpy(bool) == bool(is_home)
            gk = r["gk"].to_numpy(bool)
            cache[(key, bool(is_home))] = {"side": team, "outfield": team & ~gk, "keeper": team & gk}[key]
        return cache[(key, bool(is_home))]

    def side(self, is_home: bool) -> np.ndarray:
        """Boolean mask over `pids`: the players of a team."""
        return self._mask("side", is_home)

    def outfield(self, is_home: bool) -> np.ndarray:
        return self._mask("outfield", is_home)

    def keeper(self, is_home: bool) -> np.ndarray:
        return self._mask("keeper", is_home)

    def norm(self, defending_home: bool, i: int):
        """(x, y of every player, ball x, y) of frame i, turned so that `defending_home` defends x = -L/2."""
        s = self.sign(defending_home, i)
        return self.X[i] * s, self.Y[i] * s, self.bx[i] * s, self.by[i] * s

    def velocity(self, i: int):
        """(vx, vy) of every player at frame i, raw directions, over +-VELOCITY_S (NaN at gaps and period edges)."""
        k = max(1, int(round(config.VELOCITY_S * config.FPS)))
        a, b = max(i - k, 0), min(i + k, len(self.frames) - 1)
        if self.period[a] != self.period[i] or self.period[b] != self.period[i] or a == b:
            return np.full(len(self.pids), np.nan), np.full(len(self.pids), np.nan)
        dt = (self.frames[b] - self.frames[a]) / config.FPS
        return (self.X[b] - self.X[a]) / dt, (self.Y[b] - self.Y[a]) / dt

    def clock(self, i: int) -> str:
        return clock(self.period[i], self.period_s[i])

    def complete(self, is_home: bool, i: int) -> bool:
        """Are all the outfield players of a team located at frame i? As many as the most located at any frame within
        COMPLETE_WINDOW_S: a substitute off the pitch is not missing, a player with no position for a moment is."""
        cache = self.__dict__.setdefault("_complete", {})
        if bool(is_home) not in cache:
            n = np.isfinite(self.X[:, self.outfield(is_home)]).sum(axis=1)
            w = int(round(config.COMPLETE_WINDOW_S * config.FPS))
            most = pd.Series(n).rolling(2 * w + 1, center=True, min_periods=1).max().to_numpy()
            cache[bool(is_home)] = n >= most
        return bool(cache[bool(is_home)][i])

    def col(self, pid) -> int:
        return int(np.searchsorted(self.pids, pid))


def _period_seconds(fr: pd.DataFrame) -> np.ndarray:
    out = np.full(len(fr), np.nan)
    for per in fr["period"].unique():
        m = (fr["period"] == per).to_numpy()
        t = fr.loc[m, "t_sec"].astype(float)
        frames = (fr.loc[m, "frame_id"] - fr.loc[m, "frame_id"].min()).to_numpy(float) / config.FPS
        out[m] = (t - t.min()).to_numpy() if t.notna().all() else frames
    return out


def _cache_path(match_id) -> Path:
    major = lambda v: v.split(".")[0]  # noqa: E731
    return config.CACHE_DIR / f"v1_{int(match_id)}_tracking_c{CACHE_VERSION}_np{major(np.__version__)}_pd{major(pd.__version__)}.pkl"


def load_match(match_id, use_cache: bool = True, pose: bool = True, verbose: bool = True, events: bool = True) -> Match:
    """Everything the analysis needs for one match (files downloaded on first use, parsed tracking cached).

    events=False (or no events file): tracking-only mode. The player possessions come from the tracking's own `possession`
    field; there are no shots, no pressing actions and no phases of play, and what needs them says `not_available`."""
    from analytics_cup import goals as goals_mod, pose as pose_mod
    mid = int(match_id)
    with open(ensure_file(mid, "match")) as fh:
        meta = json.load(fh)
    raw = ensure_file(mid, "tracking")
    cache = _cache_path(mid)
    if use_cache and cache.exists() and cache.stat().st_mtime >= Path(raw).stat().st_mtime:
        fr, pl = pd.read_pickle(cache)
    else:
        if verbose:
            print(f"[match {mid}] parsing the tracking file (cached afterwards) ...")
        fr, pl = parse_tracking(raw, meta)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle((fr, pl), cache)
    ev_path = ensure_file(mid, "events", required=False) if events else None
    ph_path = ensure_file(mid, "phases", required=False) if events else None
    ev = pd.read_csv(ev_path, low_memory=False) if ev_path else None
    phases = pd.read_csv(ph_path) if ph_path else None
    if "poss_pid" not in fr:
        fr = fr.assign(poss_pid=np.nan)

    ros = roster(meta)
    frames = fr["frame_id"].to_numpy(int)
    pl = pl[pl["player_id"].isin(ros.index) & pl["frame_id"].isin(frames)]
    pids = np.sort(pl["player_id"].unique())
    fi = np.searchsorted(frames, pl["frame_id"].to_numpy(int))
    pj = np.searchsorted(pids, pl["player_id"].to_numpy())
    X = np.full((len(frames), len(pids)), np.nan)
    Y = np.full_like(X, np.nan)
    det = np.zeros(X.shape, bool)
    X[fi, pj], Y[fi, pj], det[fi, pj] = pl["x"].to_numpy(float), pl["y"].to_numpy(float), pl["detected"].to_numpy(bool)
    ps = _period_seconds(fr)
    per = fr["period"].to_numpy(int)
    game_s = np.array([PERIOD_START_MIN.get(int(p), 0) * 60 for p in per]) + ps
    m = Match(mid, meta, ros, frames, per, ps, game_s, fr["ball_x"].to_numpy(float), fr["ball_y"].to_numpy(float),
              fr["ball_z"].to_numpy(float), fr["poss_home"].to_numpy(float), pids, X, Y, det, ev, phases,
              poss_pid=fr["poss_pid"].to_numpy(float), t_sec=fr["t_sec"].to_numpy(float))
    if ev is None:
        m.mode = "tracking only"
        m.notes.append("tracking-only mode: player possessions read from the tracking; no shots, pressing actions or phases of "
                       "play, so what needs them is not_available" + ("" if not events else " (no dynamic events file)"))
    if pose:
        hb = pose_mod.head_directions(m, verbose=verbose)
        if hb is not None:
            m.head, m.body, m.knee, m.stance = hb
            if m.head is not None:
                m.mode += " + body pose"
        if m.head is None and mid in config.POSE_MATCHES:
            m.notes.append("body pose exists for this match but is not on disk: put the file from huggingface.co/datasets/"
                           f"{config.POSE_REPO} (raw/{mid}.jsonl.zip) in data/raw/bodypose to add the head direction")
    m.goals = goals_mod.detect(m)
    return m
