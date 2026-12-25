#!/usr/bin/env python3
"""Baseline signature probe for the start-escape fixtures (scratch tool).

Runs the LIVE worktree core (no guard) on each manifest's start cloud,
prints the t0 signature (k0, free_straight, n, lgs, L/R) and a coarse
trajectory (x, y, yaw at 1/2/3/4 s) so the manifest geometry can be tuned
against the logged signatures.  Pinned env required (see plan).
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent / "scripts"))
sys.path.insert(0, str(_HERE))

import core  # type: ignore  # noqa: E402
import fixture_gen as fg  # type: ignore  # noqa: E402


def signature(mount, params, sensor_pts, now):
    p = params
    pts = core.transform_lidar_points(sensor_pts, mount)
    coeff = core.estimate_ground_plane(pts, p.ground_range, p.ground_cell_size)
    gh = None
    if p.local_ground_enable and coeff is not None:
        misf = core.plane_terrain_misfit(
            pts, coeff, p.ground_range, p.ground_cell_size)
        if misf is None or misf > p.local_ground_planar_tol:
            gnd = core.estimate_local_ground(
                pts, p.local_ground_range, p.local_ground_cell,
                p.local_ground_z_min, p.local_ground_min_support_cells,
                p.local_ground_support_points, p.local_ground_fill_iters)
            if gnd is not None:
                gh = core.local_ground_heights(pts, gnd, p.local_ground_surface_band)
    obs = core.extract_obstacles(
        pts, coeff, p.max_range, p.min_height, p.max_height, ground_heights=gh)
    if obs.size:
        curv, free, scores = core.plan_corridor_arcs(obs, p)
        return (float(curv[int(__import__("numpy").argmax(scores))]),
                float(free[len(curv) // 2]), int(obs.shape[0]))
    return (0.0, float(p.plan_range_m), 0)


def main():
    mount = core.LidarMount(x=0.03839, y=0.0, z=0.49122, roll=0.0,
                            pitch=0.3490658504, yaw=0.0)
    params = fg.extract_node_params(_HERE.parent.parent / "scripts" / "racer.py")
    dt = 0.1
    for f in sorted(_HERE.glob("manifest_*.json")):
        m = __import__("json").loads(f.read_text())
        world = fg.make_cloud(m)
        c = core.ControllerCore(mount, params)
        pose, dist, rows = [0.0, 0.0, 0.0], 0.0, []
        t0 = None
        for i in range(45):
            now = i * dt
            sensor = fg.to_sensor_frame(fg.world_to_base(world, pose), mount)
            cmd = c.process(sensor, now, pose=pose, path_distance=dist)
            d = dict(c.last_debug)
            if i == 0:
                k0, freestr, n = signature(mount, params, sensor, now)
                t0 = (d.get("n"), d.get("L"), d.get("R"), d.get("k"),
                      d.get("kc"), d.get("free"), d.get("v"),
                      d.get("lgs"), k0, freestr, n)
            v, w = float(cmd[0]), float(cmd[1])
            import math
            my = pose[2] + 0.5 * w * dt
            pose = [pose[0] + v * math.cos(my) * dt,
                    pose[1] + v * math.sin(my) * dt,
                    pose[2] + w * dt]
            dist += abs(v) * dt
            rows.append(pose)
        sig = m["log_signature"]
        print("== %s  (t0 n,L,R,k,kc,free,v,lgs | k0,free_straight,n_obs)"
              % m["label"])
        print("   " + " ".join("%s" % (round(t, 3) if isinstance(t, float) else t)
                              for t in t0))
        print("   want k0 in %s free_straight %s L/R~%.2f lgs=%s"
              % (sig["k0_window"], sig["free_straight_window"],
                 sig["lr_target"], sig["lgs"]))
        for j in (10, 20, 30, 40):
            p = rows[j]
            print("   t=%4.1f x=%7.2f y=%7.2f yaw=%7.3f" % (j * dt, p[0], p[1], p[2]))


if __name__ == "__main__":
    main()
