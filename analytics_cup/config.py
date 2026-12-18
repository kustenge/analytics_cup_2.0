"""Folders, SkillCorner file locations and the few fixed settings of the method (each with its reason)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # files downloaded from SkillCorner (reused between runs)
CACHE_DIR = DATA_DIR / "cache"        # parsed tracking and pose, safe to delete
OUT_DIR = ROOT / "outputs"            # one folder per match

DEFAULT_MATCH_ID = 1925299            # Brisbane Roar v Perth Glory, 2024-12-21 (has body pose)
POSE_MATCHES = (1925299, 1996435)     # the only open-data matches with a body-pose file
POSE_REPO = "SkillCorner/opendata-bodypose"
REPO = "SkillCorner/opendata"
_BASE = f"{REPO}/master/data/matches"
MATCH_INDEX_URL = f"https://api.github.com/repos/{REPO}/contents/data/matches"   # one folder per match

FPS = 10.0                            # SkillCorner tracking rate

# ---- settings of the method (definitions, not thresholds on behaviour; every one is listed in the README) -----------------
FIELD_OF_VIEW_DEG = 180.0             # what a player sees: 90 deg either side of where his head points
PRESS_QUANTILE = 0.90                 # the pressing distance = the distance within which 9 of 10 pressing actions start
MIN_PRESSES = 20                      # fewer pressing actions than this: the pressing distance is not measured
CARRY_LOOKBACK_S = 1.0                # a line broken by a run with the ball: the defenders are read this long before
SHOT_WINDOW_S = 3.0                   # a shot is followed this long to see whether the keeper got it
VELOCITY_S = 0.2                      # speeds are taken over +-0.2 s (two frames either side)
PRESS_SUBTYPES = ("pressing", "counter_press", "pressure")   # SkillCorner on-ball engagements that are pressing actions

# ---- statistics ----------------------------------------------------------------------------------------------------------
Z_90 = 1.645                          # 90 % intervals (Wilson for a rate, Newcombe for the difference of two rates)
MIN_GROUP_N = 10                      # fewer evaluated breaks with (or without) a factor: no interval, no comparison. At n = 10 a
                                      # 90 % Wilson interval around 50 % already spans 27-73 %: below that it says almost nothing
COMPLETE_WINDOW_S = 10.0              # a team is complete at a frame when as many of its outfield players are located as at any
                                      # frame within 10 s (players off the pitch are not missing; a gap in the data is)

# ---- body pose: acceptance of the sync with the tracking (provisional: not yet validated on real data) -------------------
POSE_MAX_ERROR_CM = 15.0              # a joint whose reported p90 error is larger is not used (SkillCorner: 7-15 cm when good)
SYNC_EVERY_S = 30.0                   # one sync sample every 30 s of tracking
SYNC_LAG_FRAMES = 10                  # pose frames searched before and after each sample (0.4 s at 25 fps)
SYNC_MIN_SAMPLES = 20                 # fewer player-samples: not_checked
SYNC_IDENTITY_MIN = 0.5               # skeletons closest to their own tracked player in at most half the samples: invalid
SYNC_OFFSET_OK_M = 1.0                # median hips-to-tracking distance at the best lag: above it a warning ...
SYNC_OFFSET_MAX_M = 3.0               # ... above this invalid (another coordinate system)
SYNC_RATE_TOL = 0.05                  # pose frames per tracking frame 2.5 +- 0.05, tracking rate FPS +- 5 %: else a warning
SYNC_TS_TOL_S = 0.1                   # pose and tracking timestamps further apart than one tracking frame: a warning
SYNC_JOINTS_MIN_SHARE = 0.5           # under half the skeletons with a usable head: a warning
# With a warning, an indicator is computed only when the measured lag is within its tolerance: half the window it averages
# over (moment: 0.5 s at the pass; window: the 3 s check; profile: minutes), one tracking frame for the turning time.
POSE_LAG_TOLERANCE_S = {"moment": 0.25, "window": 1.5, "profile": 1.5, "turn": 0.1}


def match_files(match_id) -> dict:
    """Local path and candidate download URLs of each file of a match (tracking via Git LFS, the rest as plain files)."""
    mid = int(match_id)
    raw = f"https://raw.githubusercontent.com/{_BASE}/{mid}"
    lfs = f"https://media.githubusercontent.com/media/{_BASE}/{mid}"
    csv = lambda name: [f"{raw}/{mid}_{name}.csv", f"{lfs}/{mid}_{name}.csv"]  # noqa: E731
    return {
        "match": (RAW_DIR / f"{mid}_match.json", [f"{raw}/{mid}_match.json"]),
        "tracking": (RAW_DIR / f"{mid}_tracking_extrapolated.jsonl", [f"{lfs}/{mid}_tracking_extrapolated.jsonl"]),
        "events": (RAW_DIR / f"{mid}_dynamic_events.csv", csv("dynamic_events")),
        "phases": (RAW_DIR / f"{mid}_phases_of_play.csv", csv("phases_of_play")),
    }


def pose_files(match_id) -> tuple:
    """(zip path, jsonl path, download url) of the body-pose file of a match (about 600 MB zipped)."""
    mid = int(match_id)
    return (RAW_DIR / "bodypose" / f"{mid}.jsonl.zip", RAW_DIR / "bodypose" / f"{mid}.jsonl",
            f"https://huggingface.co/datasets/{POSE_REPO}/resolve/main/raw/{mid}.jsonl.zip")

# ---- the decision model (decision.py; EXPERIMENTAL: REACT_S and CONTROL_SIGMA_S are taken from the literature, not measured) ---
VMAX_QUANTILE = 0.99                  # top speed = this quantile of every outfield player's speed in the match (measured)
REACT_S = 0.7                         # reaction time before a player changes direction (Spearman 2017)
CONTROL_SIGMA_S = 0.45                # spread of arrival times in the control model (Spearman 2017)
GRID_M = 2.0                          # the pitch grid of the danger
MOVE_MIN_M = 1.0                      # a marker who moved less than this between pass and reception "stayed"
MIN_GAIN = 0.005                      # no option changed the danger by half a point: no decision efficiency
RADAR_M = 20.0                        # the 360 radar shows what lies within 20 m of the defender

# v1.6: the block shifting with a switch of play
SHIFT_MIN_M = 10.0          # a pass that moves the ball this far across is a switch
SHIFT_SHARE = 0.25          # ... and the block's centre should follow at least this share of it within 1 s of the reception
