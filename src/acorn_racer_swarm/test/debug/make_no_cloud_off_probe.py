#!/usr/bin/env python3
"""Generate the NO_CLOUD-freeze off-probe fixture: the default-off
controller's (v, w) + last_debug trajectory on the stall-with-dropouts
scene, captured with the freeze switch OFF (the constructor default).
The fixture is byte-exact reference data for
``test_no_cloud_freeze.py::T1OffProbe``: with
``no_cloud_freeze_enable`` OFF the controller must reproduce it
bit-for-bit (the OFF bit-identity proof for the synthetic scene, in
the same convention as ``make_stillstand_off_probe.py``).

Deterministic: fixed scene, no RNG, OMP/OPENBLAS/... single-threaded.
Scene: dense crown wall in front (all arcs closed, free ~0.5), open
rear, fixed odom (lock-up), path_distance 150 m (>100 m early
boundary) -- the base's static stall regime (stuck -> 9 s hold ->
bounded reverse cycles).  On top of that the lidar stream drops to
empty (NO_CLOUD) in three windows: a 2.5 s window (12.0..14.5) inside
the first hold, a single-frame blip (25.0) inside a reverse cycle, and
a 2.0 s window (32.0..34.0) in the later cycling phase -- so the
fixture pins the OFF path through the fallback on short and long
dropouts alike.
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
# Half-open NO_CLOUD windows (start, end).
GAPS = ((12.0, 14.5), (25.0, 25.1), (32.0, 34.0))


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


def is_dropout(t):
    return any(a <= t < b for a, b in GAPS)


def cloud(t):
    if is_dropout(t):
        return np.empty((0, 3))
    return np.vstack((ground(), wall()))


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
        "path_distance": 150.0, "gap": [list(g) for g in GAPS],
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
    dest = PKG / "test" / "fixtures" / "no_cloud_off_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    n_fallback = sum(1 for f in out["frames"]
                      if f["path"] is None)
    rhold = sum(1 for f in out["frames"]
                 if dict(f["dbg"]).get("rhold") == "1")
    rec = sum(1 for f in out["frames"] if dict(f["dbg"]).get("rec") == "1")
    print("frames=%d fallback_frames=%d rhold_frames=%d rec_frames=%d -> %s"
          % (len(out["frames"]), n_fallback, rhold, rec, dest))


if __name__ == "__main__":
    main()
