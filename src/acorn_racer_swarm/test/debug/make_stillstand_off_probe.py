#!/usr/bin/env python3
"""Generate the T7 off-probe fixture: the regime-integration baseline
(56e247b; default-off path bit-identical to the pinned 6ac3f0a
sheep-contact-fix characterization harness) controller's (v, w) +
last_debug trajectory on the T1 stall scene, captured with the two
feature flags OFF (the defaults).  The fixture is byte-exact reference
data for ``test_stillstand_hold1.py::T7``: with
start_escape_guard/hold_short_enable OFF the controller must reproduce
it bit-for-bit.

Deterministic: fixed scene, no RNG, OMP/OPENBLAS/... single-threaded.
Scene: dense crown wall in front (all arcs closed, free ~0.5), open rear,
fixed odom (lock-up), path_distance 150 m (>100 m early boundary), and
single-frame corridor flickers at t in (2.0, 9.5, 19.5, 29.5, 39.5) that
trigger the base's mid-hold cancel (the re-arm anomaly of run_09: the
first flicker lands inside the first 9 s hold, the rest cancel each
re-armed hold; the base logs no reverse at all in 40 s).
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "scripts"))
import core  # noqa: E402

DT = 0.1
T_END = 40.0
FLICKER = (2.0, 9.5, 19.5, 29.5, 39.5)


def ground():
    xs = np.arange(-2.0, 9.0 + 1e-9, 0.5)
    ys = np.arange(-4.0, 4.0 + 1e-9, 0.5)
    xv, yv = np.meshgrid(xs, ys)
    return np.column_stack((xv.ravel(), yv.ravel(), np.zeros_like(xv).ravel()))


def wall():
    pts = []
    for x in np.arange(0.7, 2.8 + 1e-9, 0.08):
        for y in np.arange(-8.0, 8.0 + 1e-9, 0.4):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def cloud(t):
    c = [ground()]
    if not any(abs(t - f) < DT / 2.0 for f in FLICKER):
        c.append(wall())
    return np.vstack(c)


def mount_sensor_points(robot_points):
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def main():
    params = core.ControllerParams()
    ctrl = core.ControllerCore(core.LidarMount(), params)
    pose = np.zeros(3)
    out = {"meta": {
        "dt": DT, "t_end": T_END, "pose": [0.0, 0.0, 0.0],
        "path_distance": 150.0, "flicker": list(FLICKER),
        "params": dataclasses.asdict(params),
    }, "frames": []}
    i = 0
    while True:
        t = round(i * DT, 10)
        if t > T_END + 1e-9:
            break
        v, w = ctrl.process(mount_sensor_points(cloud(t)), t,
                            pose=pose, path_distance=150.0)
        dbg = [[k, repr(val)] for k, val in ctrl.last_debug.items()]
        out["frames"].append({
            "t": t, "v": repr(v), "w": repr(w), "dbg": dbg,
            "path": ctrl.last_behavior_path,
        })
        i += 1
    dest = PKG / "test" / "fixtures" / "stillstand_off_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    rhold = sum(1 for f in out["frames"]
                if dict(f["dbg"]).get("rhold") == "1")
    rec = sum(1 for f in out["frames"] if dict(f["dbg"]).get("rec") == "1")
    print("frames=%d rhold_frames=%d rec_frames=%d -> %s"
          % (len(out["frames"]), rhold, rec, dest))


if __name__ == "__main__":
    main()
