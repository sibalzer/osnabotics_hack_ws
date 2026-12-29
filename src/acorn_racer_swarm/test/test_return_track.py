#!/usr/bin/env python3
"""RED tests for the Return-to-track guard (v0.6, Issue #57).

STATUS: RED on the v0.6 base -- ``core.ReturnTrackGuard`` / the
``return_track_guard`` constructor keyword, ``behavior._return_track_observe``
/ ``_return_track_step`` and the return-aware ``_fallback`` do not exist
there, and the ON behaviour pinned below (trigger exactly ``t_gc + 1.0 s``,
bounded reverse on the own odometry trace, terminal halt without retry,
NO_CLOUD "message without finite points" vs "no message" distinction, the
``rt/rtd/rta`` debug keys) is absent.  Green after the guard lands.

Contract (spec: ``return_track_v06_spec.md``):

* Gate: ``C = sd=1 and rowok=0 and L > 4.5 and R > 4.5 and |cmd_v| > 0.05``
  (4.5 m = the existing ``rowok_dist_max_m``, exact, NOT weakened),
  sustained ``lost_confirm_s = 1.0 s`` (the existing
  ``recovery_stuck_time`` value) -> trigger owns the frame and issues the
  return: ``v = -return_speed_mps`` (-0.5 m/s), ``|w| <= escape_spin_rate``
  (1.6 rad/s), ``return_kp = 2.0`` -- all EXISTING start-guard values.
* Return runs slowly BACKWARDS on the robot's own odometry trace
  (``_rt_trace`` observed in ``core.process`` before ``perception.update``),
  target waypoint >= ``lost_lat_m`` (1.0 m, the existing tolerance) behind,
  bounds ``return_max_m`` 20.0 m / ``return_max_s`` 40.0 s, rear-abort with
  the EXISTING ``recovery_rear_*`` envelope (0.29/0.15/0.15/0.25), terminal
  halt (``rt=2``, owned ``(0,0)``, ``rta`` code) until a ``rowok=1`` frame
  lifts it -- no endless retry.
* rta codes: 0 none, 1 time, 2 distance, 3 rear obstacle, 4 invalid odom /
  jump > 1.0 m, 5 sensor gap / no message / empty input, 6 path end / no
  target / no trace.  rt: 0 none, 1 reverse, 2 halt (owned), 3 heal
  handback (``("RETURN","reacquired")``, planner command handed back,
  ``prev_kappa`` seeded from the latched trigger curvature).
* NO_CLOUD: a message WITHOUT finite points continues the active return on
  the trace (no rear clearance measurable -> inf); an empty / None array or
  a gap > ``stale_timeout`` (0.6 s) halts (``rta=5``); a fresh all-NaN
  startup (no prior real C frame) never starts a return.
* Switch: ``return_track_enable`` default False, declared OUTSIDE the
  ``ControllerParams(...)`` block (the pinned 89-field asdict and the 20
  start-guard fields stay unchanged); the log suffix `` rt=%s rtd=%s rta=%s``
  is appended only when the switch is active.  OFF is bit-identical.

Data (no threshold weakened; fixtures verbatim from real 1-Hz debug logs,
provenance only -- no GT/track/seed value is read by the controller):

* the 13 breakout fixtures in ``test/return_track/fixtures/`` (+ manifest
  with SHA-256 provenance), 10-Hz resampled exactly like
  ``test/test_startfix_lost_v2.py`` (linear pose/L-R, step-hold cmd/rowok/sd/k);
  side obstacles reconstructed as one plant per side at 70 deg with the
  logged nearest distance (in-sector, in the forward gate) plus a clear rear
  plant 5 m behind (outside the stuck-recovery rear band),
* the real NO_CLOUD capture ``fr_stall_950_990054`` (frames 184/185/191-201,
  0 finite points, ``t_sim`` 40.136-42.008),
* the K1 single-frame transient window (cand r2 run_91, t_log 70.4), the
  true-curve window (run_23) and the pre-``sd=1`` lost window (run_06).

The T7 early speed-cap hypothesis is NOT part of this suite: it was
evaluated offline (``tools``) and rejected -- a
pure forward cap does not heal any of the 13 breakouts.

Run (offline, CPU discipline):
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_return_track.py -v
"""

import ast
import dataclasses
import json
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "scripts"))

import behavior  # noqa: E402  (scripts/)
import core  # noqa: E402  (scripts/)

_DT = 0.1
_GATE_ANGLE_DEG = 70.0  # test-side reconstruction bearing (see _obs_from_LR)
_CLEAR = 12.0  # side_distances' empty-sector value = params.max_range
_C = math.cos(math.radians(_GATE_ANGLE_DEG))
_S = math.sin(math.radians(_GATE_ANGLE_DEG))
_FIX = _HERE / "return_track" / "fixtures"
_NPZ = _HERE / "return_track" / "fr_stall_zero_finite_alt.npz"
_MANIFEST = json.loads((_FIX / "manifest.json").read_text())

# The closed 13-breakout corpus (spec 7): exactly these names, no more.
# Neutral fixture file names (fxNN_run_MM.json); the series/run/seed
# provenance of each file lives in the manifest values and in the
# fixture meta blocks (provenance only, never read by the controller).
_EXPECTED_FIXTURES = {
    "fx01_run_86.json",
    "fx02_run_48.json",
    "fx03_run_14.json",
    "fx04_run_48.json",
    "fx05_run_48.json",
    "fx06_run_91.json",
    "fx07_run_12.json",
    "fx08_run_25.json",
    "fx09_run_01.json",
    "fx10_run_09.json",
    "fx11_run_25.json",
    "fx12_run_25.json",
    "fx13_run_35.json",
}
# The two breakouts that are physically too late to return in the remaining
# log time (spec 3 / plan 8.5): the guard must trigger and keep a safe
# bounded reverse, but they do not heal inside the log window.
_LATE_FIXTURES = {
    "fx11_run_25.json",
    "fx13_run_35.json",
}
# Fixed fallback debug key order (existing _fallback dict, start guard ON).
_FALLBACK_KEYS = ["n", "g", "gs", "k", "free", "v", "w", "lgs",
                  "rowok", "cb", "lost", "ret", "sd"]
# Fixed open-branch planner debug key order (characterization-pinned).
_OPEN_KEYS = ["n", "g", "gs", "k", "free", "v", "w", "lgs",
              "shw", "shsw", "shc", "shb", "rec"]


def _load_fixture(name):
    return json.loads((_FIX / name).read_text())


def _obs_from_LR(L, R):
    """Reconstruct the side sectors from logged nearest distances: one
    plant per side at 70 deg (inside the 15-100 deg side sector and the
    x > 0.10 m forward gate for every logged value), plus a CLEAR rear
    plant 5 m behind (outside the stuck-recovery rear band -> fail-open).
    A logged 12.0 / None (empty-sector sentinel) reconstructs as nothing."""
    pts = [(-5.0, 0.0, 0.5)]
    if L is not None and 0.0 < L < _CLEAR:
        pts.append((L * _C, L * _S, 0.5))
    if R is not None and 0.0 < R < _CLEAR:
        pts.append((R * _C, -R * _S, 0.5))
    return np.array(pts, dtype=float)


def _resample_10hz(frames):
    """Resample a 1-Hz log window onto a clean 10 Hz grid (the
    test_startfix_lost_v2 pattern, extended with the k/sd columns the
    return gate reads: pose x/y and L/R interpolate LINEARLY; yaw
    unwraps and interpolates; cmd/rowok/sd/k STEP-HOLD (a logged frame is
    a 1 s snapshot of the 10-Hz loop).  A missing L/R ("-") is the
    empty-sector sentinel."""
    t0 = frames[0]["t"]
    n = int(round((frames[-1]["t"] - t0) / _DT))
    grid_t = [t0 + i * _DT for i in range(n + 1)]
    ts = [f["t"] for f in frames]
    xs = [f["pose"][0] for f in frames]
    ys = [f["pose"][1] for f in frames]
    uy = [frames[0]["pose"][2]]
    for i in range(1, len(frames)):
        uy.append(uy[-1] + math.atan2(
            math.sin(frames[i]["pose"][2] - uy[-1]),
            math.cos(frames[i]["pose"][2] - uy[-1])))
    Ls = [_CLEAR if f.get("L") is None else float(f["L"])
          for f in frames]
    Rs = [_CLEAR if f.get("R") is None else float(f["R"])
          for f in frames]

    def interp(vals, tau):
        if tau <= ts[0]:
            return vals[0]
        if tau >= ts[-1]:
            return vals[-1]
        lo, hi = 0, len(ts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ts[mid] <= tau:
                lo = mid
            else:
                hi = mid
        frac = (tau - ts[lo]) / (ts[hi] - ts[lo])
        return vals[lo] + frac * (vals[hi] - vals[lo])

    def stephold(vals, tau):
        if tau >= ts[-1]:
            return vals[-1]
        for i in range(len(ts) - 1, -1, -1):
            if tau >= ts[i]:
                return vals[i]
        return vals[0]

    return [{
        "t": tau,
        "x": interp(xs, tau), "y": interp(ys, tau), "yaw": interp(uy, tau),
        "L": interp(Ls, tau), "R": interp(Rs, tau),
        "cmd": stephold([tuple(f["cmd"]) for f in frames], tau),
        "rowok": stephold([int(f["rowok"]) for f in frames], tau),
        "sd": stephold([int(f.get("sd", 0)) for f in frames], tau),
        "k": stephold([float(f.get("k", 0.0)) for f in frames], tau),
        "dist": interp([f["dist"] for f in frames], tau),
    } for tau in grid_t]


def _is_C(fr):
    """The breakout gate condition C on a real (finite-point) frame:
    start guard disarmed (sd=1), no bilateral rows, BOTH side sectors
    clear beyond the EXISTING 4.5 m rowok band edge, planner moving."""
    g = core.StartEscapeGuard()
    return (fr["sd"] == 1 and fr["rowok"] == 0
            and fr["L"] > g.rowok_dist_max_m
            and fr["R"] > g.rowok_dist_max_m
            and abs(fr["cmd"][0]) > 0.05)


def _new_core(on=False, start_on=True, return_guard=None):
    g = core.StartEscapeGuard() if start_on else None
    if return_guard is None:
        return_guard = core.ReturnTrackGuard() if on else None
    return core.ControllerCore(
        core.LidarMount(), core.ControllerParams(),
        start_escape_guard=g, hold_short_enable=True,
        return_track_guard=return_guard)


def _integrate(x, y, yaw, v, w, dt=_DT):
    """Differential-drive odometry step (test-side only; the unit seams do
    not integrate)."""
    return (x + v * math.cos(yaw) * dt,
              y + v * math.sin(yaw) * dt,
              math.atan2(math.sin(yaw + w * dt),
                          math.cos(yaw + w * dt)))


def _pt_polyline_dist(x, y, pts):
    """Distance from a point to a polyline (min over segments)."""
    best = math.hypot(x - pts[0][0], y - pts[0][1]) if pts else 0.0
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0.0 else max(0.0, min(1.0,
                                               ((x - ax) * dx
                                                + (y - ay) * dy) / l2))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def _arc_len(pts):
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1])
                     for a, b in zip(pts[:-1], pts[1:])))


def _to_sensor(robot_pts, mount=None):
    """Base-frame points back into the lidar frame (inverse mount)."""
    mount = mount or core.LidarMount()
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    origin = np.array([mount.x, mount.y, mount.z])
    return (robot_pts - origin) @ rot


def _robot_grid(x0, x1, y0, y1, step, z=0.0):
    xv = np.arange(x0, x1 + 1e-9, step)
    yv = np.arange(y0, y1 + 1e-9, step)
    X, Y = np.meshgrid(xv, yv)
    return np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, z)))


def _ground_cloud(mount=None):
    """Flat z=0 ground (0.5-8 m ahead, +/-4 m lateral) in the sensor
    frame: a clean plane fit, no obstacle in the 0.30-3.0 m band."""
    return _to_sensor(_robot_grid(0.5, 8.0, -4.0, 4.0, 0.5), mount)


def _wall_cloud(x0=2.0, x1=6.0, z0=0.4, z1=2.8, mount=None):
    """A wall face spanning z0..z1: its upper returns stand well above
    the local surface band, so obstacle extraction keeps them."""
    xv = np.arange(x0, x1 + 1e-9, 0.25)
    yv = np.arange(-0.5, 0.5 + 1e-9, 0.25)
    zv = np.arange(z0, z1 + 1e-9, 0.2)
    X, Y, Z = np.meshgrid(xv, yv, zv)
    return _to_sensor(
        np.column_stack((X.ravel(), Y.ravel(), Z.ravel())), mount)


def _build_trace(c, confirm, trigger, step=0.3, now0=0.0, pd0=0.0):
    """Record a straight confirm->trigger trace through the production
    observe seam (one call per step increment; the last entry is the
    trigger pose, the first the confirmed pose)."""
    span = math.hypot(trigger[0] - confirm[0], trigger[1] - confirm[1])
    n = max(1, int(round(span / step)))
    for j in range(n + 1):
        x = confirm[0] + (trigger[0] - confirm[0]) * j / n
        y = confirm[1] + (trigger[1] - confirm[1]) * j / n
        behavior._return_track_observe(
            c, (x, y, confirm[2]), pd0 + j * step, now0 + j * _DT, True)


def _c_frame(c, now, pose, cmd=(3.0, 0.0), obs=None, rowok=0, kappa=0.0):
    """One idle-phase gate frame through the production step seam: the
    planner's write (last_command, prev_kappa) and the rowok latch are
    mimicked, then behavior_step's reserved guard position runs."""
    c._seg_rowok = rowok
    c.prev_kappa = kappa
    c.last_command = cmd
    if obs is None:
        obs = _obs_from_LR(_CLEAR, _CLEAR)
    return behavior._return_track_step(
        c, cmd, obs, now, (pose[0], pose[1]), pose[2])


# ---------------------------------------------------------------------------
# The 13-breakout closed replay (T3/T4): pre-trigger frames feed the REAL
# logged pose / L-R / rowok / cmd / sd / k; from the successor of the first
# RETURN-owned frame the pose switches to odometry integration of the
# ISSUED commands (differential model).  Perception mimicry: rowok=1 frames
# re-latch _seg_confirmed; the rows "reappear" (rowok_sim) only once the
# robot has physically returned within lost_lat_m of the confirmed pose
# (straight breakouts keep |lat| small -- plan 8.1), with the logged rows
# of the last rowok=1 frame as obstacle set.
# ---------------------------------------------------------------------------

_REPLAY_CACHE = {}


def _replay(name, on=True):
    key = (name, on)
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    data = _load_fixture(name)
    frames = data["frames"]
    meta = data["meta"]
    grid = _resample_10hz(frames)
    i_gc = next(i for i, fr in enumerate(grid) if _is_C(fr))
    trig_i = i_gc + int(round(core.ReturnTrackGuard().lost_confirm_s / _DT)) \
        if on else None
    # Data pin: the gate condition holds over the full confirmation window
    # [t_gc, t_gc + 1.0 s] (11 grid frames) in every fixture.
    if on:
        for j in range(11):
            assert _is_C(grid[i_gc + j]), (name, i_gc, j)
    # Ground truth: the pose the simulated world ACTUALLY latches as the
    # confirmed pose -- the production re-latch (below) runs on EVERY
    # rowok=1 grid frame, and the 10-Hz step-hold keeps rowok=1 across
    # the whole 1-Hz interval after the last logged rowok=1 sample while
    # the pose interpolates on (~0.9 s / ~2.5-3 m past the 1-Hz meta
    # pose).  The 1-Hz meta["last_rowok1_pose"] is the log-resolution
    # anchor of that same observation; centering the heal ball on the
    # 1-Hz pose would demand a return to a point the simulated robot
    # never visited (the production path-end release fires at the
    # latched pose, ~2.5-3 m further on the driven path).
    _i_row1 = max(i for i, fr in enumerate(grid) if fr["rowok"] == 1)
    confirmed = (grid[_i_row1]["x"], grid[_i_row1]["y"],
                 grid[_i_row1]["yaw"])
    c = _new_core(on=on, start_on=True)
    lr1 = meta["last_rowok1_i"]
    rows_lr1 = (float(frames[lr1]["L"] if frames[lr1].get("L") is not None
                       else _CLEAR),
                float(frames[lr1]["R"] if frames[lr1].get("R") is not None
                       else _CLEAR))
    x = y = None
    yaw = 0.0
    integrating = False
    heal_i = None
    records = []
    for i, fr in enumerate(grid):
        now = i * _DT
        gx, gy, gyaw = fr["x"], fr["y"], fr["yaw"]
        if on and integrating:
            x, y, yaw = _integrate(x, y, yaw,
                                   records[-1]["issued"][0],
                                   records[-1]["issued"][1])
        else:
            x, y, yaw = gx, gy, gyaw
        cmd = (float(fr["cmd"][0]), float(fr["cmd"][1]))
        if on:
            behavior._return_track_observe(
                c, (x, y, yaw), fr["dist"], now, True)
            c.last_update_time = now
        # perception mimicry: the rowok latch + the confirmed re-latch on
        # rowok frames (the start guard ON maintains these post-sd=1 too).
        rowok_sim = (on and i > (trig_i or 10 ** 9) and heal_i is None
                    and math.hypot(x - confirmed[0], y - confirmed[1])
                    <= core.StartEscapeGuard().lost_lat_m)
        c._seg_rowok = 1 if (fr["rowok"] or rowok_sim) else 0
        if c._seg_rowok:
            c._seg_confirmed = (x, y, yaw)
        # planner mimicry: last_command write + prev_kappa (the open branch
        # decays the heading memory after the trigger).
        c.last_command = cmd
        c.prev_kappa = fr["k"] if i <= (trig_i if on else 10 ** 9) else 0.0
        if i < trig_i if on else True:
            obs = _obs_from_LR(fr["L"], fr["R"])
        elif rowok_sim:
            obs = _obs_from_LR(rows_lr1[0], rows_lr1[1])
        else:
            obs = _obs_from_LR(fr["L"], fr["R"])
        issued = behavior.behavior_step(
            c, cmd, obs, np.zeros((0, 3)), None, now, (x, y), yaw, fr["dist"])
        pair = c.last_behavior_path
        rec = {
            "i": i, "now": now, "pair": pair,
            "issued": (float(issued[0]), float(issued[1])),
            "sent": (float(c.last_command[0]), float(c.last_command[1])),
            "rt": c.last_debug.get("rt"),
            "rtd": c.last_debug.get("rtd"),
            "rta": c.last_debug.get("rta"),
            "x": x, "y": y, "yaw": yaw,
            "d_conf": math.hypot(x - confirmed[0], y - confirmed[1]),
            "prev_kappa": None, "rt_path": None,
            "rt_last_kappa": None, "rt_start_t": None,
        }
        if on and pair is not None and pair[0] == "RETURN":
            integrating = True
            if pair == ("RETURN", "trace") and rec["rt_path"] is None \
                    and records and records[-1]["now"] == now - 0 \
                    and all(r["pair"] is None or r["pair"][0] != "RETURN"
                            for r in records):
                pass
            if i == trig_i:
                rec["rt_path"] = [tuple(p) for p in c._rt_path]
                rec["rt_last_kappa"] = c._rt_last_kappa
                rec["rt_start_t"] = c._rt_start_t
            if pair == ("RETURN", "reacquired"):
                rec["prev_kappa"] = c.prev_kappa
                rec["rt_last_kappa"] = c._rt_last_kappa
                heal_i = i
        records.append(rec)
        if not on:
            assert rec["rt"] is None and rec["rtd"] is None \
                and rec["rta"] is None, (name, i)
    out = {"core": c, "records": records, "i_gc": i_gc, "trig_i": trig_i,
           "confirmed": confirmed, "grid": grid, "meta": meta}
    _REPLAY_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------
# 1:1-cadence window driver (WindowNegativeTests): the 1-Hz windows are
# driven at their REAL logged cadence (one step-seam call per frame), NOT
# 10-Hz resampled: resampling would smear K1's single-frame transient into
# a >1.0 s C-window and fabricate a trigger the guard must not raise.
# ---------------------------------------------------------------------------


def _drive_window(c, frames):
    recs = []
    for fr in frames:
        cmd, owns = _c_frame(c, fr["t"], tuple(fr["pose"]),
                             cmd=tuple(fr["cmd"]),
                             obs=_obs_from_LR(fr["L"], fr["R"]),
                             rowok=int(fr["rowok"]), kappa=float(fr["k"]))
        recs.append({"owns": bool(owns),
                     "cmd": (float(cmd[0]), float(cmd[1])),
                     "pair": c.last_behavior_path,
                     "loss": c._rt_loss_since})
    return recs


_K1 = _HERE / "return_track" / "transient_window_k1.json"
_RUN23 = _HERE / "start_escape" / "run23_curve_window.json"
_RUN06 = _HERE / "start_escape" / "run06_lost_window.json"


def _is_F(fr):
    """The breakout condition F (spec 1, data level): no bilateral rows,
    both side sectors clear beyond the EXISTING 4.5 m rowok band, planner
    moving, no NO_CLOUD frame.  (No sd clause: F marks the logged breakout,
    the gate C adds sd=1 at control level.)"""
    l = _CLEAR if fr.get("L") is None else float(fr["L"])
    r = _CLEAR if fr.get("R") is None else float(fr["R"])
    return (fr["rowok"] == 0 and l > core.StartEscapeGuard().rowok_dist_max_m
            and r > core.StartEscapeGuard().rowok_dist_max_m
            and abs(float(fr["cmd"][0])) > 0.05
            and int(fr.get("cb", 0)) == 0)


class FixtureCorpusTests(unittest.TestCase):
    """T1: the closed 13-breakout corpus + NO_CLOUD capture pins."""

    def test_manifest_pins(self):
        self.assertEqual(_MANIFEST["schema"],
                         "acorn-racer-swarm.return-fixtures.v1")
        fx = _MANIFEST["fixtures"]
        self.assertIsInstance(fx, dict)
        self.assertEqual(set(fx), _EXPECTED_FIXTURES)
        for name, entry in fx.items():
            self.assertEqual(set(entry), {
                "back_dist_m", "first_bothclear_i", "first_bothclear_t_log",
                "label", "last_rowok1_i", "n_frames", "role",
                "rowok1_after_F", "run", "seed", "series", "source",
                "source_sha256", "track_length"})
            self.assertEqual(entry["rowok1_after_F"], 0)
            self.assertGreaterEqual(entry["back_dist_m"], 1.0)
            data = _load_fixture(name)
            meta = data["meta"]
            self.assertTrue(set(entry) <= set(meta), name)
            self.assertEqual(entry["n_frames"], len(data["frames"]), name)
            self.assertEqual(meta["n_frames"], len(data["frames"]), name)
            self.assertIn("last_rowok1_pose", meta, name)
            self.assertEqual(len(meta["last_rowok1_pose"]), 3)
            self.assertIsInstance(meta["first_bothclear_i"], int)
            # no corridor evidence (rowok=1) after F: the corpus is
            # "left the field and never came back"
            frames = data["frames"]
            f_i = meta["first_bothclear_i"]
            self.assertGreaterEqual(len(frames), f_i + 1)
            self.assertTrue(all(fr["rowok"] == 0
                                 for fr in frames[f_i + 1:]), name)

    def test_F_holds_exactly_at_first_bothclear(self):
        for name in sorted(_EXPECTED_FIXTURES):
            with self.subTest(name=name):
                frames = _load_fixture(name)["frames"]
                f_i = _load_fixture(name)["meta"]["first_bothclear_i"]
                for i in range(f_i):
                    self.assertFalse(_is_F(frames[i]), (name, i))
                self.assertTrue(_is_F(frames[f_i]), name)

    def test_no_cloud_capture_npz(self):
        z = np.load(str(_NPZ), allow_pickle=True)
        self.assertEqual(sorted(z.keys()),
                         ["cmd2", "frame_idx", "points", "pose3",
                          "provenance_json", "t_sim", "t_sim2"])
        pts = z["points"]
        self.assertEqual(pts.shape, (13, 16384, 3))
        self.assertEqual(pts.dtype, np.float32)
        for k in range(13):
            self.assertEqual(int(np.isfinite(pts[k]).sum()), 0)
        np.testing.assert_allclose(
            z["frame_idx"],
            [184, 185, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201])
        np.testing.assert_allclose(
            z["t_sim"],
            [40.136, 40.344, 40.968, 41.072, 41.176, 41.28, 41.384,
             41.488, 41.592, 41.696, 41.8, 41.904, 42.008])
        prov = json.loads(str(z["provenance_json"]))
        self.assertEqual(prov["label"], "fr_stall_950_990054")
        self.assertEqual(
            prov["source_sha256"],
            "8485e98ea53dacba45aa9b21e077860441d2bfcd84a5aac07015fce6e36c95b8")
        self.assertEqual(prov["frame_idx"],
                         [184, 185, 191, 192, 193, 194, 195, 196, 197,
                          198, 199, 200, 201])
        self.assertEqual(list(prov["t_sim_span"]), [40.136, 42.008])

    def test_no_gt_track_seed_access_in_controller(self):
        scripts = _HERE.parent / "scripts"
        banned = ("track_layout", "track_centerline",
                  "ground_truth", "ground-truth")
        for py in sorted(scripts.glob("*.py")):
            text = py.read_text().lower()
            for token in banned:
                self.assertNotIn(token, text, (py.name, token))


class GateThresholdTests(unittest.TestCase):
    """T2: the breakout gate C + the exact 1.0 s sustained confirmation."""

    def _gate_core(self, start_done=True):
        c = _new_core(on=True)
        c._seg_start_done = start_done
        c._seg_confirmed = (0.0, 0.0, 0.0)
        _build_trace(c, (-3.0, 2.0, 0.0), (0.0, 2.0, 0.0))
        return c

    def _drive_gate(self, c, L, R, n=15, rowok=0, cmd=(3.0, 0.0)):
        obs = _obs_from_LR(L, R)
        recs = []
        for i in range(n):
            out, owns = _c_frame(c, i * _DT, (10.0, 2.0, 0.0),
                                  cmd=cmd, obs=obs, rowok=rowok)
            recs.append({"owns": bool(owns),
                         "cmd": (float(out[0]), float(out[1])),
                         "pair": c.last_behavior_path})
        return recs

    def test_449_never_triggers_and_no_streak(self):
        c = self._gate_core()
        recs = self._drive_gate(c, 4.49, _CLEAR)
        self.assertFalse(any(r["owns"] for r in recs))
        for r in recs:
            self.assertTrue(r["pair"] is None or r["pair"][0] != "RETURN")
        self.assertIsNone(c._rt_loss_since)

    def test_451_triggers_exactly_after_1_0_s(self):
        c = self._gate_core()
        recs = self._drive_gate(c, 4.51, _CLEAR)
        for i in range(10):
            self.assertFalse(recs[i]["owns"])
        r = recs[10]  # now = 1.0 s: first C frame at now 0.0
        self.assertTrue(r["owns"])
        self.assertEqual(r["cmd"][0], -0.5)
        self.assertLessEqual(abs(r["cmd"][1]), 1.6)
        self.assertEqual(r["pair"], ("RETURN", "trace"))
        self.assertEqual(c.last_debug["rt"], 1)
        self.assertLessEqual(c.last_debug["rtd"], 0.05)
        self.assertEqual(c.last_debug["rta"], 0)
        for i in range(11, 15):
            self.assertTrue(recs[i]["owns"])
            self.assertEqual(recs[i]["cmd"][0], -0.5)
            self.assertLessEqual(abs(recs[i]["cmd"][1]), 1.6)

    def test_confirmation_resets_on_any_non_C_frame(self):
        c = self._gate_core()
        for i in range(9):
            _, owns = _c_frame(c, i * _DT, (10.0, 2.0, 0.0),
                                obs=_obs_from_LR(4.51, _CLEAR))
            self.assertFalse(owns)
        self.assertEqual(c._rt_loss_since, 0.0)
        # a rowok=1 frame (rows visible again) breaks the streak
        _c_frame(c, 0.9, (10.0, 2.0, 0.0), obs=_obs_from_LR(1.5, 1.5),
                 rowok=1)
        self.assertIsNone(c._rt_loss_since)
        for i in range(9):
            _, owns = _c_frame(c, 1.0 + i * _DT, (10.0, 2.0, 0.0),
                               obs=_obs_from_LR(4.51, _CLEAR))
            self.assertFalse(owns)
        self.assertEqual(c._rt_loss_since, 1.0)

    def test_gate_preconditions_never_trigger(self):
        cases = {
            "rowok1": dict(rowok=1, obs=_obs_from_LR(1.5, 1.5)),
            "cmd_zero": dict(cmd=(0.0, 0.0),
                             obs=_obs_from_LR(_CLEAR, _CLEAR)),
            "cmd_005_not_gt": dict(cmd=(0.05, 0.0),
                                   obs=_obs_from_LR(_CLEAR, _CLEAR)),
            "sd_zero": dict(start_done=False,
                           obs=_obs_from_LR(_CLEAR, _CLEAR)),
        }
        for label, kw in cases.items():
            with self.subTest(label=label):
                c = self._gate_core(start_done=kw.pop("start_done", True))
                for i in range(15):
                    _, owns = _c_frame(c, i * _DT, (10.0, 2.0, 0.0),
                                       obs=kw["obs"],
                                       rowok=kw.get("rowok", 0),
                                       cmd=kw.get("cmd", (3.0, 0.0)))
                    self.assertFalse(owns)
                self.assertIsNone(c._rt_loss_since)


class WindowNegativeTests(unittest.TestCase):
    """The three negative windows at 1:1 logged cadence: K1's
    single-frame transient and the pre-sd=1 start-region windows must
    never own a frame, never issue a RETURN, and leave the loss window
    empty."""

    def test_k1_single_frame_transient_never_triggers(self):
        data = json.loads(_K1.read_text())
        frames = data["frames"]
        meta = data["meta"]
        self.assertEqual(meta["kind"], "transient_window")
        self.assertEqual(meta["transient_i"], 4)
        self.assertEqual(meta["window_frames"], [62, 70])
        # data pin: exactly ONE 1-Hz frame satisfies C (frame 4)
        c_frames = [i for i, fr in enumerate(frames)
                    if fr["sd"] == 1 and _is_F(fr)]
        self.assertEqual(c_frames, [4])
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = tuple(frames[0]["pose"])
        recs = _drive_window(c, frames)
        self.assertFalse(any(r["owns"] for r in recs))
        for r in recs:
            self.assertTrue(r["pair"] is None or r["pair"][0] != "RETURN")
        self.assertIsNone(c._rt_loss_since)

    def test_run23_curve_window_start_guard_region(self):
        data = json.loads(_RUN23.read_text())
        frames = data["frames"]
        # data pins: sd never latched in the window, both sectors stay
        # inside the 4.5 m rowok band, v1-guard evidence in the log
        self.assertTrue(all(fr.get("sd", 0) == 0 for fr in frames))
        self.assertLessEqual(max(float(fr["L"]) for fr in frames), 2.03)
        self.assertLessEqual(max(float(fr["R"]) for fr in frames), 2.86)
        self.assertEqual([round(v, 3) for v in frames[7]["cmd"]],
                         [-0.5, -0.58])
        c = _new_core(on=True)
        c._seg_start_done = False  # start region: sd not latched yet
        first_lost = next(i for i, fr in enumerate(frames)
                          if fr.get("lost") == 1)
        confirmed = max(i for i in range(first_lost)
                        if frames[i]["rowok"] == 1)
        c._seg_confirmed = tuple(frames[confirmed]["pose"])
        recs = _drive_window(c, frames)
        self.assertFalse(any(r["owns"] for r in recs))
        for r in recs:
            self.assertTrue(r["pair"] is None or r["pair"][0] != "RETURN")
        self.assertIsNone(c._rt_loss_since)

    def test_run06_lost_window_pre_sd_never_owns(self):
        data = json.loads(_RUN06.read_text())
        frames = data["frames"]
        self.assertTrue(all(fr.get("sd", 0) == 0 for fr in frames))
        self.assertEqual(int(frames[0]["rowok"]), 1)
        self.assertAlmostEqual(float(frames[11]["dist"]), 16.5, places=1)
        c = _new_core(on=True)
        c._seg_start_done = False
        first_lost = next(i for i, fr in enumerate(frames)
                          if fr.get("lost") == 1)
        confirmed = max(i for i in range(first_lost)
                        if frames[i]["rowok"] == 1)
        self.assertEqual(confirmed, 0)
        c._seg_confirmed = tuple(frames[confirmed]["pose"])
        recs = _drive_window(c, frames)
        self.assertFalse(any(r["owns"] for r in recs))
        for r in recs:
            self.assertTrue(r["pair"] is None or r["pair"][0] != "RETURN")
        self.assertIsNone(c._rt_loss_since)


class BreakoutReplayTests(unittest.TestCase):
    """T3/T4: the 13 closed breakouts trigger exactly t_gc + 1.0 s and
    the 11 returnable ones heal within the 20 m / 40 s bounds on their
    own odometry trace; the 2 late ones never heal inside the log."""

    def test_trigger_exactly_one_s_after_first_C(self):
        for name in sorted(_EXPECTED_FIXTURES):
            with self.subTest(name=name):
                r = _replay(name, True)
                recs = r["records"]
                trig = r["trig_i"]
                self.assertEqual(trig, r["i_gc"] + 10)
                for i in range(trig):
                    pair = recs[i]["pair"]
                    self.assertTrue(pair is None or pair[0] != "RETURN")
                rec = recs[trig]
                self.assertEqual(rec["pair"], ("RETURN", "trace"))
                self.assertEqual(rec["issued"][0], -0.5)
                self.assertLessEqual(abs(rec["issued"][1]), 1.6)
                self.assertEqual(rec["sent"], rec["issued"])
                self.assertEqual(rec["rt"], 1)
                self.assertLessEqual(rec["rtd"], 0.05)
                self.assertEqual(rec["rta"], 0)
                self.assertTrue(rec["rt_path"])
                self.assertIsNotNone(rec["rt_start_t"])

    def test_eleven_returnable_cases_heal_within_bounds(self):
        for name in sorted(_EXPECTED_FIXTURES - _LATE_FIXTURES):
            with self.subTest(name=name):
                r = _replay(name, True)
                recs = r["records"]
                trig = r["trig_i"]
                heal = next(i for i, rec in enumerate(recs)
                            if rec["pair"] == ("RETURN", "reacquired"))
                self.assertGreater(heal, trig)
                h = recs[heal]
                self.assertEqual(h["rt"], 3)
                self.assertEqual(h["rta"], 0)
                # heal hands back to the planner (the logged command)
                self.assertEqual(
                    h["issued"],
                    (float(r["grid"][heal]["cmd"][0]),
                     float(r["grid"][heal]["cmd"][1])))
                # the curvature memory is seeded from the trigger latch
                self.assertEqual(h["prev_kappa"],
                                 recs[trig]["rt_last_kappa"])
                self.assertLessEqual(h["d_conf"], 1.0)
                span = recs[trig:heal + 1]
                for i in range(trig, heal):
                    self.assertEqual(recs[i]["issued"][0], -0.5)
                    self.assertLessEqual(abs(recs[i]["issued"][1]), 1.6)
                    self.assertEqual(recs[i]["sent"], recs[i]["issued"])
                # distance to the confirmed pose sinks monotonically
                for a, b in zip(span[:-1], span[1:]):
                    self.assertLessEqual(b["d_conf"], a["d_conf"] + 0.05)
                travel = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"])
                             for a, b in zip(span[:-1], span[1:]))
                self.assertLessEqual(travel, 20.0)
                self.assertLessEqual(h["now"] - recs[trig]["now"], 40.0)

    def test_two_late_cases_keep_safe_reverse_to_log_end(self):
        for name in sorted(_LATE_FIXTURES):
            with self.subTest(name=name):
                r = _replay(name, True)
                recs = r["records"]
                trig = r["trig_i"]
                self.assertFalse(
                    any(rec["pair"] == ("RETURN", "reacquired")
                        for rec in recs))
                for i in range(trig, len(recs)):
                    self.assertEqual(recs[i]["issued"][0], -0.5)
                    self.assertLessEqual(abs(recs[i]["issued"][1]), 1.6)
                self.assertGreater(recs[-1]["rtd"], 0.0)
                self.assertGreater(recs[-1]["d_conf"], 1.0)
                self.assertEqual(recs[-1]["rt"], 1)

    def test_off_replays_stay_bit_off(self):
        for name in sorted(_EXPECTED_FIXTURES):
            with self.subTest(name=name):
                r = _replay(name, False)
                self.assertIsNone(r["trig_i"])
                for rec in r["records"]:
                    self.assertTrue(math.isfinite(rec["issued"][0])
                                    and math.isfinite(rec["issued"][1]))
                    pair = rec["pair"]
                    self.assertTrue(pair is None or pair[0] != "RETURN")


def _trigger_frames(c, pose, kappa=0.0, obs=None):
    """10 gate-C frames (now 0..0.9) + the trigger frame at now=1.0:
    loss_since latches at now 0.0, the 1.0 s confirmation lands on the
    11th frame."""
    for i in range(10):
        _c_frame(c, i * _DT, pose, rowok=0, kappa=kappa, obs=obs)
    return _c_frame(c, 1.0, pose, rowok=0, kappa=kappa, obs=obs)


class ReturnPathClosedLoopTests(unittest.TestCase):
    """T4/T6 units: bounded reverse on the own trace, the rta codes
    (1 time / 2 distance / 3 rear / 4 odom / 6 path end or no target),
    the terminal-halt latch (no endless retry until rowok=1) and the
    heal handback with the latched curvature."""

    def _mk(self, confirm, trigger):
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = tuple(confirm)
        _build_trace(c, tuple(confirm), tuple(trigger))
        return c

    def _rear_plant(self, x):
        return np.array([(x, 0.0, 0.5)])

    def test_time_limit_halts_rta1(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (3.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (-0.5, 0.0))
        self.assertEqual(c.last_behavior_path, ("RETURN", "trace"))
        for j in range(1, 400):  # static pose: travel stays 0
            cmd, owns = _c_frame(c, 1.0 + j * _DT, (3.0, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd, (-0.5, 0.0))
            self.assertEqual(c.last_debug["rt"], 1)
        cmd, owns = _c_frame(c, 41.0, (3.0, 0.0, 0.0))  # now - t0 = 40.0 s
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 1)
        self.assertEqual(c.last_behavior_path, ("RETURN", "halt"))
        for j in range(200):  # terminal halt latches: no retry, no reverse
            cmd, owns = _c_frame(c, 41.0 + (j + 1) * _DT, (3.0, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd, (0.0, 0.0))
            self.assertEqual(c.last_debug["rt"], 2)
            self.assertEqual(c.last_debug["rta"], 1)

    def test_distance_limit_halts_rta2(self):
        c = self._mk((0.0, 0.0, 0.0), (25.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (25.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd[0], -0.5)
        x = 25.0
        # v0.6 RED pin: 40 frames -- but 40 frames at the issued
        # (v=-0.5 m/s, dt=0.1 s) integrate only 2.0 m, not 20.0, so the
        # 20.0 m cap can never trip: the pin is arithmetically
        # unreachable.  Productionized on v0.7.1 as 400 frames: at the
        # final frame (now 41.0 s) the odom chord travel is exactly 20.0 m
        # AND the elapsed time exactly 40.0 s -- the tie is broken by the
        # distance-first bound check -> rta=2 (the spec's own tie rule).
        for j in range(1, 400):
            x -= 0.05  # integrate the issued (v=-0.5, w=0)
            cmd, owns = _c_frame(c, 1.0 + j * _DT, (x, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd[0], -0.5)
            self.assertLessEqual(abs(cmd[1]), 1.6)
            self.assertEqual(c.last_debug["rt"], 1)
            self.assertGreater(c.last_debug["rtd"], 0.0)
        x -= 0.05  # j = 400, now 41.0 s: travel 20.0 m / 40.0 s tie
        cmd, owns = _c_frame(c, 41.0, (x, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 2)
        self.assertEqual(c.last_behavior_path, ("RETURN", "halt"))
        self.assertAlmostEqual(x, 5.0, places=6)
        for j in range(5):  # latched
            cmd, owns = _c_frame(c, 41.1 + j * _DT, (x, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd, (0.0, 0.0))
            self.assertEqual(c.last_debug["rta"], 2)

    def test_path_end_halts_rta6_at_le_lost_lat(self):
        c = self._mk((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (2.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd[0], -0.5)
        x = 2.0
        for j in range(1, 20):
            x -= 0.05
            cmd, owns = _c_frame(c, 1.0 + j * _DT, (x, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd[0], -0.5)
            self.assertLessEqual(abs(cmd[1]), 1.6)
        x -= 0.05  # j = 20, now 3.0 s, x = 1.0 m from the confirmed pose
        cmd, owns = _c_frame(c, 3.0, (x, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 6)
        self.assertEqual(c.last_behavior_path, ("RETURN", "halt"))
        self.assertAlmostEqual(x, 1.0, places=6)
        # path-end is a terminal halt too: latched, no retrigger
        for j in range(5):
            cmd, owns = _c_frame(c, 3.1 + j * _DT, (x, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd, (0.0, 0.0))
            self.assertEqual(c.last_debug["rta"], 6)

    def test_odom_jump_halts_rta4(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (3.0, 0.0, 0.0))
        self.assertTrue(owns)
        behavior._return_track_observe(c, (4.4, 0.0, 0.0), 3.4, 1.1, True)
        cmd, owns = _c_frame(c, 1.2, (4.4, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 4)
        self.assertEqual(c.last_behavior_path, ("RETURN", "halt"))

    def test_nan_pose_halts_rta4(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (3.0, 0.0, 0.0))
        self.assertTrue(owns)
        behavior._return_track_observe(
            c, (float("nan"), 0.0, 0.0), 3.1, 1.1, True)
        cmd, owns = _c_frame(c, 1.2, (3.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 4)

    def test_no_target_triggers_halt_rta6(self):
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = None  # no confirmed pose AND an empty trace:
        # the trigger frame itself is the halt, not a 3 m/s continuation
        for i in range(10):
            _c_frame(c, i * _DT, (10.0, 0.0, 0.0))
        cmd, owns = _c_frame(c, 1.0, (10.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 6)
        self.assertEqual(c.last_behavior_path, ("RETURN", "halt"))

    def test_rear_block_at_trigger(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        for i in range(10):
            _c_frame(c, i * _DT, (3.0, 0.0, 0.0))
        # plant 0.30 m behind: in the rear band, residual clearance
        # 0.30 - 0.29 - 0.15 < 0.15 m min move -> abort, no reverse
        cmd, owns = _c_frame(c, 1.0, (3.0, 0.0, 0.0),
                            obs=self._rear_plant(-0.30))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 3)

    def test_rear_block_mid_return(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (3.0, 0.0, 0.0))
        self.assertTrue(owns)
        self.assertEqual(cmd[0], -0.5)
        x = 3.0
        for j in range(1, 12):
            x -= 0.05
            cmd, owns = _c_frame(c, 1.0 + j * _DT, (x, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd[0], -0.5)
        # a rear plant appears 0.40 m behind mid-return
        x -= 0.05
        cmd, owns = _c_frame(c, 1.0 + 12 * _DT, (x, 0.0, 0.0),
                            obs=self._rear_plant(-0.40))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 3)

    def test_terminal_halt_no_retry_until_rowok1(self):
        c = self._mk((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        for i in range(10):
            _c_frame(c, i * _DT, (3.0, 0.0, 0.0), kappa=0.35)
        cmd, owns = _c_frame(c, 1.0, (3.0, 0.0, 0.0), kappa=0.35,
                            obs=self._rear_plant(-0.30))
        self.assertTrue(owns)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 3)
        # 200 frames (20 s) of rowok=0: the halt latches, no endless retry
        for j in range(200):
            cmd, owns = _c_frame(c, 1.0 + (j + 1) * _DT, (0.0, 0.0, 0.0))
            self.assertTrue(owns)
            self.assertEqual(cmd, (0.0, 0.0))
            self.assertEqual(c.last_debug["rt"], 2)
            self.assertEqual(c.last_debug["rta"], 3)
        # a rowok=1 frame within lost_lat_m of the confirmed pose lifts the
        # halt and hands back (the pose teleport is deliberate: the step
        # seam reads the passed pose + _seg_rowok, perception mimicry is
        # the replays' job)
        cmd, owns = _c_frame(c, 22.1, (0.4, 0.0, 0.0), cmd=(3.0, 0.0),
                             obs=_obs_from_LR(1.5, 1.5), rowok=1)
        self.assertFalse(owns)
        self.assertEqual(cmd, (3.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 3)
        self.assertEqual(c.last_behavior_path, ("RETURN", "reacquired"))
        self.assertEqual(c.prev_kappa, 0.35)

    def test_heal_closed_loop_straight(self):
        c = self._mk((0.0, 0.0, 0.0), (5.0, 0.0, 0.0))
        cmd, owns = _trigger_frames(c, (5.0, 0.0, 0.0), kappa=0.25)
        self.assertTrue(owns)
        self.assertEqual(cmd, (-0.5, 0.0))
        px, py, yaw = 5.0, 0.0, 0.0
        travel = 0.0
        heal = None
        for j in range(1, 401):
            rowok = 1 if math.hypot(px, py) <= 1.0 else 0
            cmd, owns = _c_frame(c, 1.0 + j * _DT, (px, py, yaw),
                                 rowok=rowok)
            if not owns and c.last_behavior_path == ("RETURN",
                                                      "reacquired"):
                heal = j
                self.assertEqual(cmd, (3.0, 0.0))
                self.assertEqual(c.last_debug["rt"], 3)
                break
            self.assertTrue(owns)
            self.assertEqual(cmd[0], -0.5)
            self.assertLessEqual(abs(cmd[1]), 1.6)
            nx, ny, nyaw = _integrate(px, py, yaw, cmd[0], cmd[1])
            travel += math.hypot(nx - px, ny - py)
            px, py, yaw = nx, ny, nyaw
        self.assertIsNotNone(heal, "no heal within 400 frames")
        self.assertLessEqual(travel, 20.0)
        self.assertLessEqual(heal * _DT, 40.0)
        self.assertEqual(c.prev_kappa, 0.25)
        self.assertEqual(c._rt_last_kappa, 0.25)
        # one frame after the handback the chain owns again
        cmd, owns = _c_frame(c, 1.0 + (heal + 1) * _DT, (px, py, yaw))
        self.assertFalse(owns)
        self.assertEqual(cmd, (3.0, 0.0))

    def test_heal_closed_loop_curved_arc(self):
        # R = 4.0 m, sweep 1.2 rad, 17 trace points at 0.3 m arc spacing
        r_arc, step = 4.0, 0.3
        arc = []
        for j in range(17):
            th = (j * step) / r_arc
            arc.append((r_arc * math.sin(th),
                        r_arc * (1.0 - math.cos(th)), th))
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = arc[0]
        for j, (x, y, th) in enumerate(arc):
            behavior._return_track_observe(c, (x, y, th), j * step,
                                           j * _DT, True)
        trig = arc[-1]
        for i in range(10):
            _c_frame(c, 1.7 + i * _DT, trig)
        cmd, owns = _c_frame(c, 2.7, trig)  # 1.0 s after the first C
        self.assertTrue(owns)
        self.assertEqual(cmd[0], -0.5)
        self.assertLessEqual(abs(cmd[1]), 1.6)
        px, py, yaw = trig
        travel = 0.0
        poses = [(px, py)]
        heal = None
        for j in range(1, 401):
            d0 = math.hypot(px - arc[0][0], py - arc[0][1])
            rowok = 1 if d0 <= 1.0 else 0
            cmd, owns = _c_frame(c, 2.7 + j * _DT, (px, py, yaw),
                                 rowok=rowok)
            if not owns and c.last_behavior_path == ("RETURN",
                                                      "reacquired"):
                heal = j
                break
            self.assertTrue(owns)
            self.assertEqual(cmd[0], -0.5)
            self.assertLessEqual(abs(cmd[1]), 1.6)
            nx, ny, nyaw = _integrate(px, py, yaw, cmd[0], cmd[1])
            travel += math.hypot(nx - px, ny - py)
            poses.append((nx, ny))
            px, py, yaw = nx, ny, nyaw
        self.assertIsNotNone(heal)
        self.assertLessEqual(travel, 20.0)
        self.assertLessEqual(heal * _DT, 40.0)
        # the reversed robot stays within the own-trace envelope
        line = [(a[0], a[1]) for a in arc]
        for qx, qy in poses:
            self.assertLessEqual(_pt_polyline_dist(qx, qy, line), 0.25)


class NoCloudProcessTests(unittest.TestCase):
    """T5: the "message without finite points" vs "no message"
    distinction through the real core.process facade."""

    def test_open_field_then_all_nan_continues_return(self):
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = (6.0, 0.0, 0.0)
        z = np.load(str(_NPZ), allow_pickle=True)
        pts = z["points"]
        # 11 open-field C frames: the gate counts the full 1.0 s and the
        # trigger frame is the 11th (now = 1.0)
        for i in range(11):
            c.process(_ground_cloud(), i * _DT,
                      pose=np.array([6.0 + 0.3 * i, 0.0, 0.0]),
                      path_distance=0.3 * i)
        self.assertEqual((float(c.last_command[0]),
                          float(c.last_command[1])), (-0.5, 0.0))
        self.assertEqual(c.last_debug["rt"], 1)
        self.assertEqual(c.last_debug["rta"], 0)
        self.assertEqual(c.last_behavior_path, ("RETURN", "trace"))
        # the real 13 zero-finite-point frames: the return CONTINUES on
        # the trace (no rear clearance measurable -> inf), travel keeps
        # accumulating, the fallback pair stays None (NO_CLOUD semantics)
        x, y, yaw = 9.0, 0.0, 0.0  # the trigger frame pose
        for k in range(13):
            v, w = c.process(pts[k], 1.1 + k * _DT,
                             pose=np.array([x, y, yaw]),
                             path_distance=3.0 + 0.05 * (k + 1))
            self.assertEqual(v, -0.5)
            self.assertLessEqual(abs(w), 1.6)
            self.assertIsNone(c.last_behavior_path)
            self.assertEqual(c.last_debug["rt"], 1)
            self.assertEqual(c.last_debug["rta"], 0)
            self.assertEqual((float(c.last_command[0]),
                              float(c.last_command[1])), (v, w))
            self.assertEqual(c.last_debug["rtd"], round(0.05 * (k + 1), 2))
            x, y, yaw = _integrate(x, y, yaw, v, w)

    def test_empty_or_none_halts_rta5_and_latches(self):
        bads = (np.zeros((0, 3), dtype=np.float64), None)
        for bad in bads:
            with self.subTest(bad=type(bad).__name__):
                c = _new_core(on=True)
                c._seg_start_done = True
                c._seg_confirmed = (6.0, 0.0, 0.0)
                for i in range(10):
                    c.process(_ground_cloud(), i * _DT,
                              pose=np.array([6.0 + 0.3 * i, 0.0, 0.0]),
                              path_distance=0.3 * i)
                v, w = c.process(bad, 1.0,
                                 pose=np.array([9.0, 0.0, 0.0]),
                                 path_distance=3.0)
                self.assertEqual((v, w), (0.0, 0.0))
                self.assertEqual(c.last_debug["rt"], 2)
                self.assertEqual(c.last_debug["rta"], 5)
                self.assertIsNone(c._rt_loss_since)
                self.assertIsNone(c.last_behavior_path)
                # the terminal halt latches: no retrigger, no reverse
                for i in range(10):
                    v, w = c.process(_ground_cloud(), 1.1 + i * _DT,
                                     pose=np.array(
                                         [9.0 + 0.3 * i, 0.0, 0.0]),
                                     path_distance=3.0 + 0.3 * i)
                    self.assertEqual((v, w), (0.0, 0.0))
                    self.assertEqual(c.last_debug["rt"], 2)
                    self.assertEqual(c.last_debug["rta"], 5)

    def test_stale_gap_halts_rta5_and_latches(self):
        c = _new_core(on=True)
        c._seg_start_done = True
        c._seg_confirmed = (6.0, 0.0, 0.0)
        for i in range(10):
            c.process(_ground_cloud(), i * _DT,
                      pose=np.array([6.0 + 0.3 * i, 0.0, 0.0]),
                      path_distance=0.3 * i)
        c.last_update_time = 1.0 - 0.7  # a 0.7 s hole > stale_timeout 0.6
        v, w = c.process(_ground_cloud(), 1.0,
                         pose=np.array([9.0, 0.0, 0.0]),
                         path_distance=3.0)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertEqual(c.last_debug["rt"], 2)
        self.assertEqual(c.last_debug["rta"], 5)
        self.assertIsNone(c._rt_loss_since)
        self.assertIsNone(c.last_behavior_path)
        for i in range(10):
            v, w = c.process(_ground_cloud(), 1.1 + i * _DT,
                             pose=np.array([9.0 + 0.3 * i, 0.0, 0.0]),
                             path_distance=3.0 + 0.3 * i)
            self.assertEqual((v, w), (0.0, 0.0))
            self.assertEqual(c.last_debug["rt"], 2)
            self.assertEqual(c.last_debug["rta"], 5)

    def test_fresh_all_nan_never_starts_return(self):
        # OFF core (the default constructor, no return guard at all): a
        # fresh all-NaN startup without any prior real C frame must never
        # start a return; the fallback stays the existing (0,0).
        c = core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                                start_escape_guard=core.StartEscapeGuard(),
                                hold_short_enable=True)
        z = np.load(str(_NPZ), allow_pickle=True)
        for k in range(13):
            v, w = c.process(z["points"][k], 0.1 * k,
                             pose=np.array([0.0, 0.0, 0.0]),
                             path_distance=0.1 * k)
            self.assertEqual((v, w), (0.0, 0.0))
            self.assertIsNone(c.last_behavior_path)
            self.assertNotIn("rt", c.last_debug)
            self.assertNotIn("rtd", c.last_debug)
            self.assertNotIn("rta", c.last_debug)


class SwitchAndOffPinTests(unittest.TestCase):
    """T8: the switch lives OUTSIDE ControllerParams, the reused
    thresholds are unchanged, explicit-None is bit-identical to the
    default, and the debug key orders stay pinned."""

    def test_controller_params_91_fields_unchanged(self):
        # v0.6 RED pin: 89 fields on the v0.6 base.  Productionized on
        # v0.7.1, where ControllerParams carries 91 fields (two swarm
        # fields landed upstream).  The CONTRACT is unchanged: the
        # return switch stays OUTSIDE ControllerParams (no
        # return_track_enable field here), so the pinned field count
        # only tracks the base.
        names = [f.name for f in dataclasses.fields(core.ControllerParams)]
        self.assertEqual(len(names), 91)
        self.assertNotIn("return_track_enable", names)

    def test_start_guard_20_fields_and_reused_thresholds(self):
        self.assertEqual(len(dataclasses.fields(core.StartEscapeGuard)), 20)
        g = core.StartEscapeGuard()
        self.assertEqual(g.rowok_dist_max_m, 4.5)
        self.assertEqual(g.lost_lat_m, 1.0)
        self.assertEqual(g.return_speed_mps, 0.5)
        self.assertEqual(g.return_kp, 2.0)
        p = core.ControllerParams()
        self.assertEqual(p.escape_spin_rate, 1.6)
        self.assertEqual(p.recovery_rear_extent_m, 0.29)
        self.assertEqual(p.recovery_rear_margin_m, 0.15)
        self.assertEqual(p.recovery_rear_min_move_m, 0.15)
        self.assertEqual(p.recovery_rear_half_width_m, 0.25)
        self.assertEqual(p.stale_timeout, 0.6)
        self.assertEqual(p.recovery_stuck_time, 1.0)

    def test_return_track_guard_three_fields(self):
        rg = core.ReturnTrackGuard()
        self.assertEqual(len(dataclasses.fields(rg)), 3)
        self.assertEqual(rg.lost_confirm_s,
                         core.ControllerParams().recovery_stuck_time)
        self.assertEqual(rg.return_max_s, 40.0)
        self.assertEqual(rg.return_max_m, 20.0)

    def test_explicit_none_guard_bitidentical_to_default(self):
        a = _new_core(on=False)  # default: return_track_guard is None
        b = core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                                start_escape_guard=core.StartEscapeGuard(),
                                hold_short_enable=True,
                                return_track_guard=None)
        frames = (_ground_cloud(),
                  np.full((5, 3), np.nan),
                  np.zeros((0, 3), dtype=np.float64),
                  _ground_cloud(),
                  None)
        for i, cloud in enumerate(frames):
            pa = np.array([0.3 * i, 0.0, 0.0])
            va, wa = a.process(cloud, 0.1 * i, pose=pa,
                               path_distance=0.3 * i)
            vb, wb = b.process(cloud, 0.1 * i, pose=pa.copy(),
                               path_distance=0.3 * i)
            self.assertEqual((va, wa), (vb, wb))
            self.assertEqual(a.last_command, b.last_command)
            self.assertEqual(a.last_debug, b.last_debug)
            self.assertEqual(a.last_behavior_path, b.last_behavior_path)
            for key in ("rt", "rtd", "rta"):
                self.assertNotIn(key, a.last_debug)
                self.assertNotIn(key, b.last_debug)

    def test_open_branch_debug_key_order(self):
        c = core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                                start_escape_guard=core.StartEscapeGuard(),
                                hold_short_enable=True)
        c.process(_ground_cloud(), 0.0, pose=np.array([0.0, 0.0, 0.0]))
        self.assertEqual([k for k in c.last_debug if k in _OPEN_KEYS],
                         _OPEN_KEYS)

    def test_fallback_debug_key_order_exactly(self):
        c = core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                                start_escape_guard=core.StartEscapeGuard(),
                                hold_short_enable=True)
        c.process(np.full((5, 3), np.nan), 0.0,
                  pose=np.array([0.0, 0.0, 0.0]))
        self.assertEqual(list(c.last_debug.keys()), _FALLBACK_KEYS)


import test_racer_node as _trn  # noqa: E402  (same test dir, fake ROS)


class RacerSwitchAndLogTests(unittest.TestCase):
    """T8 node level: the switch declaration (AST), the guard wiring and
    the conditional `` rt= rtd= rta=`` log suffix (OFF bit-identical)."""

    @classmethod
    def setUpClass(cls):
        cls.saved, cls.fakes = _trn.install_fakes()
        cls.rmod = __import__("racer")

    @classmethod
    def tearDownClass(cls):
        _trn.uninstall_fakes(cls.saved, cls.fakes)

    def _make(self, overrides=None):
        node = self.rmod.SwarmRacer.__new__(self.rmod.SwarmRacer)
        _trn.FakeNode.__init__(node, "acorn_racer_swarm")
        node._params = dict(overrides or {})
        self.rmod.SwarmRacer.__init__(node)
        return node

    def test_racer_declares_switch_outside_controller_params(self):
        src = (_HERE.parent / "scripts" / "racer.py").read_text()
        tree = ast.parse(src)
        declared = None
        cp_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            # v0.6 skeleton pin: a bare ``declare_parameter(...)`` Name
            # call.  Every parameter in this file is declared through
            # the node's ``self.declare_parameter`` attribute (the
            # file-wide style, and the only style ROS 2 nodes use), so
            # the matcher accepts the Attribute form as well.  The
            # CONTRACT is unchanged: the switch is declared, the
            # default is False, and it stays OUTSIDE the
            # ControllerParams block (checked below).
            _is_declare = (
                isinstance(f, ast.Name) and f.id == "declare_parameter"
                or isinstance(f, ast.Attribute)
                and f.attr == "declare_parameter")
            if _is_declare:
                if (node.args and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value == "return_track_enable"):
                    declared = node
            if isinstance(f, ast.Attribute) and f.attr == "ControllerParams":
                cp_calls.append(node)
        self.assertIsNotNone(
            declared, "declare_parameter(\"return_track_enable\", ...) "
                      "not found in racer.py")
        self.assertIsInstance(declared.args[1], ast.Constant)
        self.assertIs(declared.args[1].value, False)
        self.assertTrue(cp_calls)
        for call in cp_calls:
            for kw in call.keywords:
                self.assertNotEqual(kw.arg, "return_track_enable")
            for arg in call.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value,
                                                                 str):
                    self.assertNotEqual(arg.value, "return_track_enable")

    def test_node_default_off_guard_none(self):
        node = self._make()
        self.assertFalse(node._return_track_active)
        self.assertIsNone(node.controller.return_track_guard)

    def test_node_on_creates_guard(self):
        node = self._make({"return_track_enable": True})
        self.assertTrue(node._return_track_active)
        self.assertIsInstance(node.controller.return_track_guard,
                              core.ReturnTrackGuard)

    def test_startguard_off_makes_return_inactive_with_warning(self):
        node = self._make({"return_track_enable": True,
                           "start_escape_guard_enable": False})
        self.assertFalse(node._return_track_active)
        self.assertIsNone(node.controller.return_track_guard)
        self.assertGreaterEqual(node.logger.count(level="warning"), 1)

    def test_off_log_format_unchanged(self):
        _trn.good_cloud_decoder()
        node = self._make()
        _trn.feed(node, clouds=[node._sim_time_s])
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertIn(" sd=", line)
        self.assertNotIn(" rt=", line)
        self.assertRegex(line, r" sd=\d$")

    def test_on_log_suffix(self):
        _trn.good_cloud_decoder()
        node = self._make({"return_track_enable": True})
        _trn.feed(node, clouds=[node._sim_time_s])
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r" rt=\S+ rtd=\S+ rta=\S+$")
        # the _maybe_log inside _cloud_callback consumed the 1 s wall
        # throttle; re-arm it and log an armed state: the suffix renders
        # the live rt/rtd/rta values
        node._throttle_wall["cmd_log"] = 0.0
        node.controller.last_debug = dict(node.controller.last_debug)
        node.controller.last_debug.update({"rt": 1, "rtd": 0.5, "rta": 0})
        node._maybe_log()
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r" rt=1 rtd=0.5 rta=0$")


if __name__ == "__main__":
    unittest.main(verbosity=2)
