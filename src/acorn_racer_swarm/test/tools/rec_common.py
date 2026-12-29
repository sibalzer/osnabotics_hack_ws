#!/usr/bin/env python3
# Provenance: vendored VERBATIM from the swarm-failure-recorder worktree
# (HEAD 3bb3118), test/tools/rec_common.py.  No functional changes.  It is
# the pure-numpy capture-format module (v1 6-tuple / v2 10-tuple frames,
# save/load, run manifest) that test/failure_regress/replay_driver.py and
# the total-fail scene replay (test_return_totalfail_scenes.py) consume.
"""Shared capture format for acorn_racer_swarm dev recordings.

Pure numpy, no ROS.  Two generation versions of the on-disk format share
one loader:

v1 (record_standstill.py / test/debug/replay_capture.py)
    one .npz with key ``frames`` = object array of 6-tuples
    ``(t, xyz float32 (N,3) sensor frame, odom (x,y,yaw), cmd (v,w),
    cmd_t, mode)`` plus a sidecar ``.manifest.json``.

v2 (test/tools/record_topics.py)
    same 6 slots first (so v1 loaders keep working), then 4 appended
    slots:  ``(t, xyz, odom, cmd, cmd_t, mode, imu10, imu_t, wall_offset,
    nan_count)`` where
      imu10        = (qw,qx,qy,qz, wx,wy,wz, ax,ay,az) f64, NaN if the
                     latest /imu/data was missing at frame time
      imu_t        = sim seconds of that /imu/data (NaN if missing)
      wall_offset  = time.monotonic() - start, at frame capture (the
                     overhead/RTF analysis key, see overhead_check.py)
      nan_count    = number of NaN rows inside xyz
    plus small plain (non-pickled) arrival arrays per segment:
      cloud_t / cloud_wall      every received /ouster/points (sim s, wall s)
      cmd_t / cmd_wall / cmd_v / cmd_w   every received /cmd_vel
      clock_t / clock_wall    downsampled /clock pairs (RTF baseline)
    and key ``manifest`` = the segment metadata as JSON bytes.

Recordings are DEV data only.  The controller (scripts/) never reads
them; nothing in this package publishes them or feeds them into a scored
run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

V1_SLOTS = 6
V2_SLOTS = 10
FRAME_KEY = "frames"
MANIFEST_KEY = "manifest"


def frame_to_dict(fr: Any, index: int = 0) -> dict:
    """Normalize a stored frame (v1 or v2 tuple) to a plain dict.

    Missing slots (v1) come back as ``None`` (imu/imu_t/wall_offset/
    nan_count) so callers never need to special-case the version.
    """
    fr = tuple(fr)
    if len(fr) < V1_SLOTS:
        raise ValueError(f"frame {index} is malformed "
                          f"({len(fr)} slots < {V1_SLOTS})")
    t = float(fr[0])
    xyz = np.asarray(fr[1], dtype=np.float64).reshape(-1, 3)
    odom = np.asarray(fr[2], dtype=np.float64).reshape(3)
    cmd = np.asarray(fr[3], dtype=np.float64).reshape(2)
    cmd_t = float(fr[4]) if fr[4] == fr[4] else None
    mode = str(fr[5])
    d = {"t": t, "xyz": xyz, "odom": odom, "cmd": cmd, "cmd_t": cmd_t,
         "mode": mode}
    if len(fr) > 6:
        imu = np.asarray(fr[6], dtype=np.float64).reshape(10)
        d["imu"] = None if not np.any(np.isfinite(imu)) else imu
        d["imu_t"] = float(fr[7]) if fr[7] == fr[7] else None
        d["wall_offset"] = float(fr[8]) if fr[8] == fr[8] else None
        d["nan_count"] = int(fr[9]) if len(fr) > 9 and fr[9] == fr[9] \
            else None
    else:
        d["imu"] = None
        d["imu_t"] = None
        d["wall_offset"] = None
        d["nan_count"] = None
    return d


def frame_to_tuple(frame: dict) -> tuple:
    """Normalize a dict frame (from load_capture) to the v2 10-tuple."""
    xyz = np.ascontiguousarray(frame["xyz"], dtype=np.float32)
    odom = np.asarray(frame["odom"], dtype=np.float64).reshape(3)
    cmd = np.asarray(frame["cmd"], dtype=np.float64).reshape(2)
    cmd_t = float(frame["cmd_t"]) if frame.get("cmd_t") is not None \
        else float("nan")
    imu = frame.get("imu")
    imu10 = np.asarray(imu, dtype=np.float64).reshape(10) if imu is not None \
        else np.full(10, np.nan)
    imu_t = float(frame["imu_t"]) if frame.get("imu_t") is not None \
        else float("nan")
    wall = float(frame["wall_offset"]) if frame.get("wall_offset") \
        is not None else float("nan")
    nan_count = frame.get("nan_count")
    nan_count = float(nan_count) if nan_count is not None else float("nan")
    return (float(frame["t"]), xyz, odom, cmd, cmd_t, str(frame["mode"]),
            imu10, imu_t, wall, nan_count)


def estimate_uncompressed_bytes(frame: dict) -> int:
    """Approximate in-memory size of one frame (float32 xyz + metadata)."""
    n = int(frame.get("n_points", 0))
    if n == 0 and frame.get("xyz") is not None:
        n = int(frame["xyz"].shape[0])
    return int(n * 12) + 256


def save_capture(path: str | Path, frames: list[dict], meta: dict,
                 extra: dict[str, np.ndarray] | None = None) -> Path:
    """Write one capture .npz (compressed) plus nothing else.

    ``extra`` holds the plain per-segment arrival arrays (cloud_t, cmd_*,
    clock_*); the segment ``meta`` dict is embedded as JSON bytes under
    ``MANIFEST_KEY``.  Returns the written path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tuples = [frame_to_tuple(f) for f in frames]
    z: dict[str, Any] = {FRAME_KEY: np.array(tuples, dtype=object)}
    for k, arr in (extra or {}).items():
        z[k] = np.asarray(arr)
    z[MANIFEST_KEY] = json.dumps(meta, sort_keys=True).encode("utf-8")
    np.savez_compressed(p, **z)
    return p


def load_capture(path: str | Path) -> tuple[list[dict], dict, dict]:
    """Load a v1/v2 capture.

    Returns ``(frames, meta, extra)`` where ``extra`` maps array names to
    1-D numpy arrays (v1 captures have empty ``meta``/``extra``).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"recorded capture not found: {p}")
    z = np.load(p, allow_pickle=True)
    if FRAME_KEY not in z.files:
        raise ValueError(f"capture {p} has no '{FRAME_KEY}' array")
    frames = [frame_to_dict(f, i) for i, f in enumerate(z[FRAME_KEY])]
    meta: dict = {}
    if MANIFEST_KEY in z.files:
        meta = json.loads(bytes(z[MANIFEST_KEY]).decode("utf-8"))
    extra = {k: z[k] for k in z.files
              if k not in (FRAME_KEY, MANIFEST_KEY)}
    return frames, meta, extra


def read_run_manifest(run_dir: str | Path) -> dict:
    """Read the run-level manifest.json a recorder writes beside its
    segments ({} when absent)."""
    p = Path(run_dir) / "manifest.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def itertuples(frames: list[dict], start: int = 0, every: int = 1,
                max_frames: int | None = None):
    """Yield frames ``start, start+every, ...`` (bounded by max_frames)."""
    n = 0
    for i in range(start, len(frames)):
        if (i - start) % max(1, int(every)):
            continue
        yield frames[i]
        n += 1
        if max_frames is not None and n >= max_frames:
            return


def is_finite_pair(*vals: float) -> bool:
    """True when every value is a finite number (NaN/inf checks)."""
    return all(v is not None and math.isfinite(float(v)) for v in vals)
