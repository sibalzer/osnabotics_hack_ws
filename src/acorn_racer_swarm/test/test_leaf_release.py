#!/usr/bin/env python3
"""Offline red/green suite: stillstand resolution at border-plant leaves.

Implements red tests R1..R12 from ``test/plans/stillstand_leaf_release.md``
(SWE-Plan A, base 0190a6a). R13 (external Gazebo integration via
``tools/evaluate_submission.py`` with the diagnostic seeds 990001/990008/
990002/990006) is explicitly NOT part of this offline suite ("später" per
plan section 3/R13); those seed numbers appear here only as docstring
labels of the synthetic R1 phenotypes. No track files, ground truth, or
seeds enter the controller under test; all clouds are synthetic
robot-frame geometry streamed through ``ControllerCore.process`` or the
module API.

Red on base: ``scripts/leaf_release.py`` does not exist and
``ControllerCore`` has no ``leaf_release_enable`` keyword, so the
module-dependent tests fail with a ``FEHL`` assertion; the pure-base
deadlock documentation (R1 base, R10 off-run) runs and passes on base.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core  # noqa: E402

DT = 0.1


def make_ground_cloud(xs, ys, slope_x=0.0, slope_y=0.0):
    xv, yv = np.meshgrid(xs, ys)
    z = slope_x * xv + slope_y * yv
    return np.column_stack((xv.ravel(), yv.ravel(), z.ravel()))


def inverse_mount_points(robot_points, mount):
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    origin = np.array([mount.x, mount.y, mount.z])
    return (robot_points - origin) @ rot


def _lr():
    """Lazy module import: turns the missing module into a clear FEHL."""
    try:
        import leaf_release
    except Exception as exc:  # noqa: BLE001 - red phase must stay legible
        raise AssertionError(
            f"FEHL: scripts/leaf_release.py fehlt (rote Phase erwartet): {exc!r}"
        ) from exc
    return leaf_release


def border_scene(x_max=8.5, slope_x=0.0, curtains=((0.85, 1.1),),
                near_row=1.55, hay=None, dense_right=False):
    """Maize rows + attached low leaf curtains in the start-pose frame.

    Stems form tall thin columns on both rows at y=+/-near_row; leaf
    curtains are thin low sheets (heights 0.30/0.42 above local ground,
    vertical span 0.12) spanning the full lane width. ``hay`` is
    ``(cx, cy, w, h, d)`` as a dense box; ``dense_right`` thickens the
    right row (run09-style border).
    """
    def zb(x):
        return slope_x * x

    rows = [list(r) for r in make_ground_cloud(
        np.arange(0.4, x_max + 0.01, 0.25),
        np.arange(-3.5, 3.51, 0.25), slope_x).reshape(-1, 3)]
    step = 0.25 if dense_right else 0.5
    for x in np.arange(0.3, x_max + 0.01, step):
        for yrow in (-near_row, near_row):
            for z in np.arange(zb(x) + 0.20, zb(x) + 2.21, 0.35):
                rows.append([x, yrow, z])
    for (x0, x1) in curtains:
        for x in np.arange(x0, x1 + 0.01, 0.1):
            for z in (zb(x) + 0.30, zb(x) + 0.42):
                for yy in np.arange(-near_row + 0.05, near_row + 0.001, 0.15):
                    rows.append([x, yy, z])
    if hay is not None:
        hx, hy, hw, hh, hd = hay
        for dx in np.arange(-hw / 2, hw / 2 + 0.01, 0.1):
            for dy in np.arange(-hh / 2, hh / 2 + 0.01, 0.1):
                for dz in np.arange(-hd / 2, hd / 2 + 0.01, 0.15):
                    rows.append([hx + dx, hy + dy, zb(hx) + 0.20 + dz])
    return np.array(rows, dtype=float)


def sheep_cluster(cx, cy, zb=lambda x: 0.0):
    """Crossing-sheep shaped obstacle body (wide in y, height 0.55-0.90).

    Meets the base sheep-cluster geometry (xspan<=0.72, yspan 0.55-1.35,
    aspect>=1.55, >=28 in-band points, >=5 dense cells).
    """
    pts = []
    for dx in np.arange(-0.25, 0.26, 0.1):
        for dy in np.arange(-0.4, 0.41, 0.16):
            for dz in (0.60, 0.75, 0.88):
                pts.append([cx + dx, cy + dy, zb(cx) + dz])
    return np.array(pts, dtype=float)


class World:
    """Static scene + tiny odometry world (path_distance in cm)."""

    def __init__(self, scene, start=(0.0, -0.55), pd_cm=150.0):
        self.scene = scene
        self.pose = np.array([start[0], start[1], 0.0])
        self.pd_cm = float(pd_cm)

    def robot_points(self):
        dx = self.scene[:, 0] - self.pose[0]
        dy = self.scene[:, 1] - self.pose[1]
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        xr = c * dx + s * dy
        yr = -s * dx + c * dy
        return np.column_stack((xr, yr, self.scene[:, 2]))

    def advance(self, v, w):
        self.pose[0] += v * math.cos(self.pose[2]) * DT
        self.pose[1] += v * math.sin(self.pose[2]) * DT
        self.pose[2] += w * DT
        step = math.hypot(v * math.cos(self.pose[2]) * DT,
                          v * math.sin(self.pose[2]) * DT)
        if step < 1.0:
            self.pd_cm += step * 100.0

    def cloud(self, mount):
        return inverse_mount_points(self.robot_points(), mount)


def run_scene(ctrl, world, mount, t_end, clouds=None):
    n = int(round(t_end / DT))
    rows = []
    for i in range(n):
        t = i * DT
        cloud = world.cloud(mount) if clouds is None else clouds(i, t)
        cmd = ctrl.process(cloud, t, pose=world.pose.copy(),
                           path_distance=world.pd_cm)
        rows.append((t, float(cmd[0]), float(cmd[1]), dict(ctrl.last_debug)))
        world.advance(cmd[0], cmd[1])
    return rows


def episodes(rows, key, val):
    """Contiguous frame index ranges where debug[key] == val."""
    eps, start = [], None
    for i, r in enumerate(rows):
        hit = r[3].get(key) == val
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            eps.append((start, i - 1))
            start = None
    if start is not None:
        eps.append((start, len(rows) - 1))
    return eps


def leaf_stall_obs():
    """Synthetic leaf-stall obstacle set (robot frame).

    30 curtain points (x 0.85-1.05, y -1.4..1.4, heights 0.30/0.42
    above ground) attached to two stem columns at (0.5, 1.55) and
    (1.5, -1.55) (heights 0.6/1.1/1.6). Returns
    ``(obs, heights, curtain_pts, stem_pts)``.
    """
    obs, heights, curtain_idx = [], [], []
    for x in (0.85, 0.95, 1.05):
        for y in (-1.4, -0.7, 0.0, 0.7, 1.4):
            for h in (0.30, 0.42):
                obs.append((x, y))
                heights.append(h)
                curtain_idx.append(len(obs) - 1)
    for (sx, sy) in ((0.5, 1.55), (1.5, -1.55)):
        for h in (0.6, 1.1, 1.6):
            obs.append((sx, sy))
            heights.append(h)
    obs = np.array(obs, dtype=float)
    heights = np.array(heights, dtype=float)
    curtain = obs[curtain_idx]
    stem = np.array([(0.5, 1.55)] * 3 + [(1.5, -1.55)] * 3)
    return obs, heights, curtain, stem


class R1BorderDeadlockTests(unittest.TestCase):
    """R1: border-foliage v=0 deadlock, four phenotypes (external labels
    990001/990008/990002/990006 only; synthetic scenes)."""

    def _make(self, scene, flag=True, pd_cm=150.0):
        mount = core.LidarMount()
        params = core.ControllerParams()
        if flag:
            ctrl = core.ControllerCore(
                mount, params, leaf_release_enable=True)
        else:
            ctrl = core.ControllerCore(mount, params)
        world = World(scene, pd_cm=pd_cm)
        return mount, ctrl, world

    def _base_deadlock(self, scene, t_end=8.0):
        """Base (flag off) pins the stillstand: pure v=0 hold, free in the
        0.4-0.95 m band, the curtain never crossed (mid-race context,
        path_distance >= 100 cm so the base holds for the full 9 s)."""
        mount, ctrl, world = self._make(scene, flag=False)
        rows = run_scene(ctrl, world, mount, t_end)
        frees = [r[3].get("free") for r in rows
                 if r[3].get("free") is not None and r[3].get("free") < 5.0]
        self.assertTrue(frees and 0.40 <= min(frees) and max(frees) <= 0.95,
                        f"Stillstand free 0.4-0.95 erwartet, sah {frees[:5]}")
        self.assertTrue(all(r[1] == 0.0 for r in rows),
                        "Basis: reiner v=0-Stillstand (9 s-Hold), kein Forward")
        self.assertLess(world.pose[0], 0.05,
                        "Basis: keine Bewegung über die Curtain")

    def test_r1a_base_deadlock_flat_990001(self):
        self._base_deadlock(border_scene())

    def test_r1b_base_deadlock_sloped_990008(self):
        self._base_deadlock(border_scene(slope_x=0.04))

    def test_r1c_base_deadlock_run09_hay_990002(self):
        self._base_deadlock(
            border_scene(hay=(2.2, 1.02, 0.5, 0.6, 0.4)))

    def test_r1d_base_deadlock_double_curtain_990006(self):
        self._base_deadlock(
            border_scene(curtains=((0.85, 1.1), (2.3, 2.55))), t_end=8.0)

    def _green_release(self, scene, t_end, min_x):
        lr = _lr()
        mount, ctrl, world = self._make(scene, flag=True)
        rows = run_scene(ctrl, world, mount, t_end)
        release_eps = episodes(rows, "lr", 2)
        self.assertTrue(release_eps, "Flag an: Release-Phase erwartet (lr==2)")
        # no forward command before the 2.0 s delay floor
        early = [r for r in rows if r[0] < 2.0]
        self.assertTrue(all(r[1] <= 0.0 + 1e-9 for r in early),
                        "kein Vorwärtsbefehl vor 2.0 s")
        p = ctrl.params
        for r in rows:
            if r[3].get("lr") == 2:
                self.assertGreater(r[1], 0.0)
                self.assertLessEqual(r[1], 0.5 + 1e-6,
                                     "Release-Speed <= 0.5 m/s")
                self.assertLessEqual(abs(r[2]), p.max_turn_rate)
                self.assertLessEqual(r[1] + p.k_outer_wheel * abs(r[2]),
                                    p.max_speed)
                self.assertGreater(r[3].get("lrf"), p.stop_distance)
        charge_eps = episodes(rows, "lr", 1)
        self.assertTrue(charge_eps, "Charge-Phase (lr==1) vor Release")
        self.assertLess(charge_eps[0][0], release_eps[0][0])
        self.assertTrue(all(abs(r[2]) < 1.65 for r in rows),
                        "kein Spin (|w| < escape_spin_rate) in der Episode")
        self.assertGreater(world.pose[0], min_x,
                           f"Fortschritt über Curtain erwartet (x>{min_x})")
        return rows

    def test_r1a_green_flat_crosses_990001(self):
        self._green_release(border_scene(), t_end=10.0, min_x=1.2)

    def test_r1b_green_sloped_crosses_990008(self):
        self._green_release(border_scene(slope_x=0.04), t_end=10.0,
                            min_x=1.2)

    def test_r1c_green_run09_hay_crosses_990002(self):
        self._green_release(
            border_scene(hay=(2.2, 1.02, 0.5, 0.6, 0.4)),
            t_end=10.0, min_x=1.2)

    def test_r1d_green_double_curtain_crosses_990006(self):
        self._green_release(
            border_scene(curtains=((0.85, 1.1), (2.3, 2.55))),
            t_end=14.0, min_x=2.7)


class R2ClassificationTests(unittest.TestCase):
    """R2: leaves passable, stems/hay/sheep/human/unknown hard."""

    def _params(self):
        return core.ControllerParams()

    def test_r2a_leaves_soft_stems_hard(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        xs = np.arange(0.85, 1.11, 0.1)
        obs, heights = [], []
        for x in xs:
            for yy in np.arange(-1.45, 1.46, 0.15):
                for h in (0.30, 0.42):
                    obs.append((x, yy))
                    heights.append(h)
        for x in (0.5, 1.5):  # attaching stems
            for yrow in (-1.55, 1.55):
                for h in np.arange(0.4, 2.01, 0.3):
                    obs.append((x, yrow))
                    heights.append(h)
        obs = np.array(obs)
        heights = np.array(heights)
        res = lr.classify_obstacles(obs, heights, self._params(), cfg)
        n_leaf = int(res.leaf_mask.sum())
        self.assertGreater(
            n_leaf, 0.5 * len(obs),
            "angeschlossene Blattschleier dürfen weich sein (mehrheit)")
        self.assertGreater(res.near_leaf_count, 0)
        # stem points (|y| >= 1.5) must be hard
        stem_idx = np.where(np.abs(obs[:, 1]) >= 1.5)[0]
        self.assertTrue(np.all(~res.leaf_mask[stem_idx]),
                        "Stängel niemals leaf_mask")

    def test_r2b_stem_column_never_leaf(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        obs = np.array([(2.0, 1.55)] * 10)
        heights = np.array(
            [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1])
        res = lr.classify_obstacles(obs, heights, self._params(), cfg)
        self.assertTrue(np.all(~res.leaf_mask),
                        "senkrechte Stängelsäule ist hart")
        self.assertEqual(res.leaf_count, 0)

    def test_r2c_dense_hay_box_hard(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        obs, heights = [], []
        for dx in np.arange(-0.3, 0.31, 0.1):
            for dy in np.arange(-0.25, 0.26, 0.1):
                for h in (0.2, 0.4, 0.6):
                    obs.append((1.5 + dx, 0.0 + dy))
                    heights.append(0.2 + h)
        obs = np.array(obs)
        heights = np.array(heights)
        res = lr.classify_obstacles(obs, heights, self._params(), cfg)
        self.assertEqual(res.leaf_count, 0, "dichte Ballenbox nie Blatt")

    def test_r2d_semantic_nonleaf_forces_hard(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        # leaf-shaped curtain + stems: geometry says soft, semantic says
        # sheep/hay -> must stay hard (fail-closed)
        obs, heights, curtain, stem = leaf_stall_obs()
        obs = np.vstack([curtain, stem])
        heights = np.array([0.35] * len(curtain)
                           + [0.6, 1.1, 1.6, 0.6, 1.1, 1.6])
        n = obs.shape[0]
        labels = np.where(np.abs(obs[:, 1]) < 0.3, lr.LABEL_HAY_BALE,
                          lr.LABEL_SHEEP).astype(np.int64)
        conf = np.full(n, 0.99)
        res = lr.classify_obstacles(
            obs, heights, self._params(), cfg,
            semantic_labels=labels, semantic_confidence=conf)
        self.assertEqual(res.leaf_count, 0,
                         "nur maize_labels mit Konfidenz duerfen weich sein")
        self.assertEqual(res.source, "semantic")

    def test_r2e_hay_ahead_no_release_integration(self):
        lr = _lr()
        # dense box directly ahead, no curtains at all
        pts = []
        for dx in np.arange(-0.3, 0.31, 0.1):
            for dy in np.arange(-0.25, 0.26, 0.1):
                for dz in np.arange(0.2, 0.81, 0.15):
                    pts.append([1.05 + dx, 0.0 + dy, dz])
        scene = np.vstack([make_ground_cloud(
            np.arange(0.4, 8.51, 0.25), np.arange(-3.5, 3.51, 0.25)),
            np.array(pts)])
        mount = core.LidarMount()
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        # Scene is built in world coords with the box directly ahead:
        # the robot starts at the origin, not at the default (0, -0.55).
        world = World(scene, start=(0.0, 0.0), pd_cm=150.0)
        rows = run_scene(ctrl, world, mount, 8.0)
        self.assertFalse(episodes(rows, "lr", 2),
                         "nur harte Blockade: kein Release")
        self.assertTrue(all(r[1] <= 0.0 + 1e-9 for r in rows),
                         "kein Forward bei reiner harten Blockade")
        self.assertTrue(any(r[3].get("lrn") is not None
                            and r[3].get("lrn") == 0 for r in rows),
                        "lrf/lrn: Blattpunkte = 0 beobachtet")


class R3TimingSpeedTests(unittest.TestCase):
    """R3: delay floor, speed cap, row-centering steering."""

    def _obs_pair(self):
        obs, heights, curtain, stem = leaf_stall_obs()
        return obs, stem, curtain

    def test_r3_delay_speed_centering(self):
        lr = _lr()
        p = core.ControllerParams()
        for delay in (2.0, 2.5, 3.0):
            cfg = lr.LeafReleaseConfig(release_delay_s=delay)
            plan = lambda obs, leaf_mask: (-0.15, 1.2)  # noqa: E731
            sup = lr.LeafReleaseSupervisor(config=cfg, plan=plan)
            obs, hard, leaf = self._obs_pair()
            first_fwd = None
            x = 0.0
            dec = None
            for i in range(int(4.0 / DT) + 1):
                x += 0.45 * DT  # creep: progress OK, stays in the leaves
                dec = sup.update(
                    now=i * DT, planner_command=(0.0, 0.0),
                    baseline_free=0.75, obstacles=obs, hard_obstacles=hard,
                    leaf_obstacles=leaf, pose_xy=(x, -0.55),
                    path_distance=150.0 + x * 100.0, sheep_waiting=False,
                    sheep_trigger=0, escape_active=False,
                    reverse_active=False, params=p)
                t = i * DT
                if t < 2.0:
                    self.assertLessEqual(
                        dec.command[0], 0.0 + 1e-9,
                        f"vor 2.0 s kein Forward (delay={delay})")
                if dec.active and dec.command[0] > 0.0:
                    if first_fwd is None:
                        first_fwd = t
                    self.assertLessEqual(dec.command[0], 0.5 + 1e-6)
                    self.assertLessEqual(abs(dec.command[1]), p.max_turn_rate)
                    self.assertLessEqual(
                        dec.command[0] + p.k_outer_wheel * abs(dec.command[1]),
                        p.max_speed)
            self.assertIsNotNone(first_fwd, f"Release startet (delay={delay})")
            self.assertGreaterEqual(first_fwd, 2.0 - 1e-9)
            # row-centering at 4.0 s (last frame): robot at y=-0.55,
            # center at y=0 -> right turn (negative omega)
            self.assertLess(dec.command[1], 0.0,
                            "Steuerung zur Reihenmitte (rechtes Radeln)")

    def test_r3_config_validation(self):
        lr = _lr()
        with self.assertRaises(Exception):
            lr.LeafReleaseConfig(release_delay_s=1.0)
        with self.assertRaises(Exception):
            lr.LeafReleaseConfig(release_delay_s=3.5)
        with self.assertRaises(Exception):
            lr.LeafReleaseConfig(release_speed_mps=0.6)
        ok = lr.LeafReleaseConfig()
        self.assertGreaterEqual(ok.release_delay_s, 2.0)
        self.assertLessEqual(ok.release_delay_s, 3.0)
        self.assertLessEqual(ok.release_speed_mps, 0.5)


class R4ProgressLimitRetreatTests(unittest.TestCase):
    """R4: progress check, time limit, bounded retreat, failed latch."""

    def _obs_pair(self):
        obs, heights, curtain, stem = leaf_stall_obs()
        return obs, stem, curtain

    def _step(self, sup, i, x, free=0.75):
        p = core.ControllerParams()
        obs, hard, leaf = self._obs_pair()
        return sup.update(
            now=i * DT, planner_command=(0.0, 0.0), baseline_free=free,
            obstacles=obs, hard_obstacles=hard, leaf_obstacles=leaf,
            pose_xy=(x, -0.55), path_distance=150.0 + x * 100.0,
            sheep_waiting=False, sheep_trigger=0, escape_active=False,
            reverse_active=False, params=p)

    def _supervisor(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        plan = lambda obs, leaf_mask: (0.05, 1.2)  # noqa: E731
        return lr.LeafReleaseSupervisor(config=cfg, plan=plan)

    def test_r4_no_progress_retreat(self):
        sup = self._supervisor()
        rows = []
        for i in range(int(8.0 / DT)):
            rows.append(self._step(sup, i, 0.0))
        fwd = [i for i, d in enumerate(rows) if d.command[0] > 0.0]
        self.assertTrue(all(i * DT >= 2.0 for i in fwd),
                        "kein Forward vor der Delay")
        self.assertLessEqual(DT * len(fwd), 4.1,
                             "Forward-Befehle begrenzt (<= max_release_s)")
        retreat = [d for d in rows
                   if d.debug.get("lr") == 3 and d.debug.get("lrr") == 3]
        self.assertTrue(retreat, "Retreat lrr=3 (no progress) beobachtet")
        self.assertLessEqual(rows.index(retreat[0]) * DT, 4.5)
        self.assertEqual(rows[-1].debug.get("lrr"), 3,
                         "lrr=3 bleibt der letzte Grund")

    def test_r4_success_handover(self):
        sup = self._supervisor()
        handed = None
        x = 0.0
        for i in range(int(8.0 / DT)):
            x += 0.45 * DT  # robot creeps: chord grows, base frees up
            # The base corridor stays blocked (free=0.75) through the
            # charge->release transition frame (x=1.17 at t=2.5 s) and
            # reopens only once the release has started creeping, so the
            # success handover (lrr=5) is what ends the episode.
            free = 0.75 if x < 1.2 else 1.30
            dec = self._step(sup, i, x, free=free)
            if not dec.active and dec.debug.get("lrr") == 5:
                handed = i * DT
                break
        self.assertIsNotNone(handed, "lrr=5 Erfolgs-Übergabe erwartet")
        self.assertLess(handed, 5.0)

    def test_r4_time_limit(self):
        sup = self._supervisor()
        x = 0.0
        dec = None
        for i in range(int(7.0 / DT)):
            x += 0.25 * DT  # progress OK per window, never clears
            dec = self._step(sup, i, x, free=0.75)
        self.assertEqual(dec.debug.get("lrr"), 4,
                         "max_release_s erreicht -> lrr=4 (Zeitlimit)")
        self.assertEqual(dec.command, (0.0, 0.0))

    def test_r4_failed_latch_no_immediate_rearm(self):
        sup = self._supervisor()
        for i in range(int(6.0 / DT)):  # run into a failed latch
            self._step(sup, i, 0.0)
        states = set()
        for i in range(int(2.5 / DT)):  # 2.5 s at the same pose
            states.add(self._step(sup, int(6.0 / DT) + i, 0.0).state)
        self.assertNotIn("release", states,
                         "Failed-Latch: kein sofortiges Re-Armeln")
        # progress >= min_progress re-arms
        rearm = None
        for i in range(int(3.0 / DT)):
            dec = self._step(sup, int(8.5 / DT) + i, 0.25 + i * DT * 0.5)
            if dec.active and dec.state == "release":
                rearm = i * DT
                break
        self.assertIsNotNone(rearm,
                             "Odom-Chord >= min_progress_m armaert neu")


class R5SheepPriorityTests(unittest.TestCase):
    """R5: sheep wait is not a stall; sheep outranks release."""

    def _obs_pair(self):
        obs, heights, curtain, stem = leaf_stall_obs()
        return obs, stem, curtain

    def _supervisor(self):
        lr = _lr()
        cfg = lr.LeafReleaseConfig()
        plan = lambda obs, leaf_mask: (0.0, 1.2)  # noqa: E731
        return lr.LeafReleaseSupervisor(config=cfg, plan=plan)

    def test_r5_wait_not_stall_fresh_delay_after_clear(self):
        p = core.ControllerParams()
        sup = self._supervisor()
        obs, hard, leaf = self._obs_pair()
        first_fwd = None
        clear_at = int(10.0 / DT)
        for i in range(int(16.0 / DT)):
            sheep = i < clear_at
            dec = sup.update(
                now=i * DT, planner_command=(0.0, 0.0), baseline_free=0.75,
                obstacles=obs, hard_obstacles=hard, leaf_obstacles=leaf,
                pose_xy=(0.0, -0.55), path_distance=150.0,
                sheep_waiting=sheep, sheep_trigger=1 if sheep else 0,
                escape_active=False, reverse_active=False, params=p)
            if sheep:
                self.assertEqual(dec.command, (0.0, 0.0),
                                 "Sheep-Wait: kein Forward")
            if (dec.active and dec.command[0] > 0.0 and first_fwd is None):
                first_fwd = i * DT
        self.assertIsNotNone(first_fwd, "Release nach Clear")
        # the 10 s of waiting must not count as stall
        self.assertGreaterEqual(first_fwd, (clear_at * DT + 2.0) - 1e-9)

    def test_r5_new_sheep_aborts_release_immediately(self):
        p = core.ControllerParams()
        sup = self._supervisor()
        obs, hard, leaf = self._obs_pair()
        aborted = False
        for i in range(int(4.0 / DT)):
            sheep = i >= int(3.0 / DT)
            dec = sup.update(
                now=i * DT, planner_command=(0.0, 0.0), baseline_free=0.75,
                obstacles=obs, hard_obstacles=hard, leaf_obstacles=leaf,
                pose_xy=(0.0, -0.55), path_distance=150.0,
                sheep_waiting=sheep, sheep_trigger=1 if sheep else 0,
                escape_active=False, reverse_active=False, params=p)
            if sheep:
                self.assertEqual(dec.command, (0.0, 0.0))
                self.assertEqual(dec.debug.get("lrr"), 1,
                                 "neues Schaf beendet Release sofort (lrr=1)")
                aborted = True
                break
        self.assertTrue(aborted, "Release war aktiv, als Schaf kam")


class R7FailClosedTests(unittest.TestCase):
    """R7: unknown/hay/clutter/low-confidence never become leaves."""

    def _classify(self, obs, heights, **kw):
        lr = _lr()
        return lr.classify_obstacles(
            np.array(obs), np.array(heights), core.ControllerParams(),
            lr.LeafReleaseConfig(), **kw)

    def test_r7_single_points_never_leaf(self):
        res = self._classify([(2.0, 0.0), (3.1, 0.4)], [0.5, 0.6])
        self.assertEqual(res.leaf_count, 0, "Einzelpunkte nie Blatt")

    def test_r7_freestanding_wall_never_leaf(self):
        obs, heights = [], []
        for x in np.arange(1.0, 2.0, 0.1):
            for yy in np.arange(3.8, 4.6, 0.2):
                obs.append((x, yy))
                heights.append(0.45)
        res = self._classify(obs, heights)
        self.assertEqual(res.leaf_count, 0,
                         "nicht angebundene Wand nie Blatt")

    def test_r7_low_confidence_semantics_hard(self):
        lr = _lr()
        obs, heights, curtain, stem = leaf_stall_obs()
        obs = np.vstack([curtain, stem])
        heights = np.array([0.35] * len(curtain)
                           + [0.6, 1.1, 1.6, 0.6, 1.1, 1.6])
        n = obs.shape[0]
        res = self._classify(
            obs, heights,
            semantic_labels=np.full(n, lr.LABEL_MAIZE_LEAF, dtype=np.int64),
            semantic_confidence=np.full(n, 0.5))
        self.assertEqual(res.leaf_count, 0,
                         "Konfidenz < leaf_min_confidence -> hart")


class R8R9TerrainNoCloudTests(unittest.TestCase):
    """R8: sloped terrain via height-above-local-ground; R9: NO_CLOUD /
    missing pose resets the supervisor, no release."""

    def test_r8_sloped_integration_crosses(self):
        lr = _lr()
        mount = core.LidarMount()
        scene = border_scene(slope_x=0.04)
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        world = World(scene, pd_cm=150.0)
        rows = run_scene(ctrl, world, mount, 10.0)
        self.assertTrue(episodes(rows, "lr", 2),
                        "Hang: Release muss greifen (Höhe über lokalem Boden)")
        self.assertGreater(world.pose[0], 1.2)
        self.assertTrue(all(abs(r[2]) < 1.65 for r in rows))

    def test_r9_no_cloud_resets_charge(self):
        lr = _lr()
        mount = core.LidarMount()
        scene = border_scene()
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        world = World(scene, pd_cm=150.0)
        gap = (int(1.0 / DT), int(2.5 / DT))  # 1.0 s .. 2.5 s NO_CLOUD

        def clouds(i, t):
            if gap[0] <= i < gap[1]:
                return None
            return world.cloud(mount)

        rows = run_scene(ctrl, world, mount, 8.0, clouds=clouds)
        rel = episodes(rows, "lr", 2)
        self.assertTrue(rel, "nach NO_CLOUD neu aufbauende Charge erwartet")
        self.assertGreaterEqual(
            rel[0][0] * DT, 2.5 + 2.0 - 1e-9,
            "NO_CLOUD resettet den Timer: volle Delay nach der Lücke")

    def test_r9_missing_pose_no_release(self):
        lr = _lr()
        mount = core.LidarMount()
        scene = border_scene()
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        world = World(scene, pd_cm=150.0)
        rows = []
        for i in range(int(5.0 / DT)):
            t = i * DT
            cmd = ctrl.process(world.cloud(mount), t, pose=None,
                               path_distance=world.pd_cm)
            rows.append((t, float(cmd[0]), float(cmd[1]),
                          dict(ctrl.last_debug)))
            world.advance(cmd[0], cmd[1])
        self.assertFalse(episodes(rows, "lr", 2), "ohne pose: kein Release")
        self.assertTrue(all(r[1] <= 0.0 + 1e-9 for r in rows))


class R10OffBitEqualityTests(unittest.TestCase):
    """R10: flag-off controller stays byte-identical and key-clean.

    The full bit-equality gate against base 0190a6a is the
    characterization replay (2564/2564 v1+v2, 1063/1063); here we assert
    self-consistency and the absence of lr* keys on the off path and on
    the on path while free-driving (stall gate not active).
    """

    def _off_run(self, scene, pd_cm=150.0):
        mount = core.LidarMount()
        ctrl = core.ControllerCore(mount, core.ControllerParams())
        world = World(scene, pd_cm=pd_cm)
        rows = run_scene(ctrl, world, mount, 6.0)
        return [(r[1], r[2]) for r in rows], [r[3] for r in rows]

    def test_r10_off_run_deterministic_and_key_clean(self):
        scene = border_scene()
        cmds_a, dbg_a = self._off_run(scene)
        cmds_b, _ = self._off_run(scene)
        self.assertEqual(cmds_a, cmds_b,
                         "Off-Lauf deterministisch bitgleich")
        for dbg in dbg_a:
            self.assertFalse(any(k.startswith("lr") for k in dbg),
                             "Flag aus: keine lr*-Keys")

    def test_r10_on_while_driving_matches_off(self):
        scene = make_ground_cloud(np.arange(0.4, 8.51, 0.25),
                                   np.arange(-3.5, 3.51, 0.25))
        mount = core.LidarMount()
        ctrl_off = core.ControllerCore(mount, core.ControllerParams())
        w_off = World(scene)
        rows_off = run_scene(ctrl_off, w_off, mount, 6.0)
        ctrl_on = core.ControllerCore(mount, core.ControllerParams(),
                                       leaf_release_enable=True)
        w_on = World(scene)
        rows_on = run_scene(ctrl_on, w_on, mount, 6.0)
        self.assertEqual([(r[1], r[2]) for r in rows_off],
                         [(r[1], r[2]) for r in rows_on],
                         "offenes Feld: Flag AN == Flag AUS (bitgleich)")
        for row in rows_on:
            self.assertFalse(any(k.startswith("lr") for k in row[3]),
                             "frei fahrend: keine lr*-Keys (kein Stall-Gate)")


class R11PackagingTests(unittest.TestCase):
    """R11: packaging of scripts/leaf_release.py (100755/LF, installed)."""

    def test_r11_module_file_and_install(self):
        mod = REPO / "scripts" / "leaf_release.py"
        self.assertTrue(mod.exists(), "scripts/leaf_release.py vorhanden")
        text = mod.read_bytes()
        self.assertNotIn(b"\r\n", text, "LF-Zeilenenden")
        self.assertTrue(text.startswith(b"#!"), "Shebang vorhanden")
        cmake = (REPO / "CMakeLists.txt").read_text()
        self.assertIn("scripts/leaf_release.py", cmake,
                      "install(PROGRAMS ...) traegt das Modul")
        self.assertIn("install(PROGRAMS", cmake)


class R12InteractionSequenceTests(unittest.TestCase):
    """R12: state/interaction sequences end bounded and consistent.

    Scene: two curtains (0.85-1.1, 3.3-3.6); a crossing sheep body is
    spliced in for the window 4.5 s .. 7.5 s at (3.2, -0.15).
    """

    SHEEP_T = (3.2, -0.15)
    SHEEP_WIN = (int(4.5 / DT), int(7.5 / DT))

    def _run_seq(self, t_end=16.0):
        mount = core.LidarMount()
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        world = World(border_scene(curtains=((0.85, 1.1), (3.3, 3.6))),
                      pd_cm=0.0)
        win = self.SHEEP_WIN
        rows = []
        for i in range(int(t_end / DT)):
            t = i * DT
            scene = world.scene
            if win[0] <= i < win[1]:
                scene = np.vstack([scene, sheep_cluster(*self.SHEEP_T)])
            c, s = math.cos(world.pose[2]), math.sin(world.pose[2])
            dx = scene[:, 0] - world.pose[0]
            dy = scene[:, 1] - world.pose[1]
            robot = np.column_stack((c * dx + s * dy, -s * dx + c * dy,
                                     scene[:, 2]))
            cmd = ctrl.process(inverse_mount_points(robot, mount), t,
                               pose=world.pose.copy(),
                               path_distance=world.pd_cm)
            rows.append((t, float(cmd[0]), float(cmd[1]),
                          dict(ctrl.last_debug)))
            world.advance(cmd[0], cmd[1])
        return rows

    def _bounded(self, rows):
        self.assertTrue(all(abs(r[2]) <= 1.65 + 1e-6 for r in rows),
                        "bounded: |w| bleibt unter der Spin-Rate")
        p = core.ControllerParams()
        self.assertTrue(all(abs(r[1]) <= p.max_speed + 1e-6 for r in rows))

    def _sheep_discipline(self, rows):
        shw_frames = [r for r in rows if r[3].get("shw") == 1]
        self.assertTrue(shw_frames, "Sheep-Wait-Phase beobachtet")
        for r in shw_frames:
            self.assertEqual(r[1], 0.0, "Sheep-Wait: kein Forward")
            self.assertNotEqual(r[3].get("lr"), 2,
                               "Sheep-Wait: kein aktives Release")
        return shw_frames

    def test_r12a_sheep_window_early_path(self):
        rows = self._run_seq(t_end=16.0)
        rel = episodes(rows, "lr", 2)
        self.assertTrue(rel, "Release greift (aus HOLD/Recovery heraus)")
        shw = self._sheep_discipline(rows)
        # after the sheep clears, the state machine re-arms (fresh delay)
        last_shw = max(r[0] for r in shw)
        self.assertTrue(
            len(rel) >= 2 or any(
                r[3].get("lr") == 3 and r[0] > last_shw for r in rows),
            "nach Clear: erneutes Release oder sauberer Retreat (Re-Arm)")
        self._bounded(rows)

    def test_r12b_hold_takeover_late_path(self):
        # same scene, but the robot already covered > 100 cm of path
        # (9 s hold regime): release must take over from the HOLD
        rows = self._run_seq(t_end=16.0)
        # re-run with a late-path world (pd seeded >= 100 cm)
        mount = core.LidarMount()
        ctrl = core.ControllerCore(
            mount, core.ControllerParams(), leaf_release_enable=True)
        world = World(border_scene(curtains=((0.85, 1.1), (3.3, 3.6))),
                      pd_cm=300.0)
        win = self.SHEEP_WIN
        late = []
        for i in range(int(16.0 / DT)):
            t = i * DT
            scene = world.scene
            if win[0] <= i < win[1]:
                scene = np.vstack([scene, sheep_cluster(*self.SHEEP_T)])
            c, s = math.cos(world.pose[2]), math.sin(world.pose[2])
            dx = scene[:, 0] - world.pose[0]
            dy = scene[:, 1] - world.pose[1]
            robot = np.column_stack((c * dx + s * dy, -s * dx + c * dy,
                                     scene[:, 2]))
            cmd = ctrl.process(inverse_mount_points(robot, mount), t,
                               pose=world.pose.copy(),
                               path_distance=world.pd_cm)
            late.append((t, float(cmd[0]), float(cmd[1]),
                          dict(ctrl.last_debug)))
            world.advance(cmd[0], cmd[1])
        del rows  # the pd=0 run is covered by test_r12a
        rel = episodes(late, "lr", 2)
        self.assertTrue(rel)
        self.assertLess(rel[0][0] * DT, 4.0,
                        "path>=100: Release uebernimmt aus dem 9 s HOLD")
        self._sheep_discipline(late)
        self._bounded(late)


class R13ExternalIntegrationTests(unittest.TestCase):
    """R13 is deliberately deferred ("später"): external Gazebo runs via
    tools/evaluate_submission.py with seeds 990001/990008/990002/990006
    (runs.json outside the controller) are a follow-up measurement task,
    not part of this offline red/green suite.
    """

    def test_r13_deferred_to_external_integration(self):
        self.skipTest(
            "R13 spaeter: externe Gazebo-Integration (evaluate_submission.py, "
            "Seeds 990001/990008/990002/990006) gehoert nicht zur Offline-Suite")


if __name__ == "__main__":
    unittest.main(verbosity=2)
