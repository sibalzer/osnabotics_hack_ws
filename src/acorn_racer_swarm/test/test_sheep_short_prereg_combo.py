#!/usr/bin/env python3
"""Interaction test: sheep short release (candidate v0.7) combined with
the pre-alert (preregistration) switch.

The v0.7 candidate integrates two reviewed, independently switchable
behaviours onto one controller (both default OFF, both constructor
keywords + ROS parameters declared OUTSIDE ControllerParams):

  * ``sheep_prereg_enable``      (v0.6-corr line, 682377e): a dense
    single in-band frame arms a pre-alert that holds v=0 at the existing
    clear line (free < sheep_release_free) for 20 sensor frames; it
    never latches a wait by itself (tier-1 2-frame confirm only).
  * ``sheep_short_release_enable`` (shortwait line, b86bb14,
    corrected by the run_85 fix): a latched wait may release early
    (non-timeout, no cooldown) once the PERSISTENT interval "no
    trigger-band cluster (shc == 0) AND no blocking-band candidate
    (shb == 0) AND free >= sheep_release_free" has held for
    SHEEP_SHORT_CLEAR_S = 1.0 s, evaluated only in the existing else
    branch (release frame has shb == 0 by branch structure).  The
    interval is keyed to BOTH bands: every blocking-band candidate
    resets it (a body with |cy| in (1.2, 1.35] delays the release as
    much as a trigger-band cluster).

What this suite pins (the interaction surface):

  C1  the persistent free interval exists and starts ONLY while the
      switch is ON and a wait is latched (no pre-latch credit; the
      run_85-corrected rule resets it on every blocking-band
      candidate, so no credit accrues while the body dwells in the
      blocking band; no state at all when OFF); a pre-latch dense
      frame arms the pre-alert, which the tier-1 latch disarms (no
      lingering state across the latch).
  C2  with both ON the wait is frame-identical to short-only-ON: the
      pre-alert is behaviourally inert to the wait path (arm at frame
      0, disarmed at the latch); release frame has shb == 0 and
      free >= 3.5 m.
  C3  the interval does NOT mature while a body dwells in the
      blocking band (run_85 fix: keyed to BOTH bands, reset on every
      blocking-band candidate); the release fires only after the band
      has been empty for a full 1.0 s; the 15 s timeout is untouched.
  C4  timeout + cooldown unchanged with both ON: a static in-band
      look-alike costs exactly one 15 s timeout, no re-latch during
      the 8 s cooldown, and the pre-alert hold is never claimed (the
      wait owns the stop).
  C5  no new latch path / no new contact: a single dense frame only
      arms (hold, v=0 at the clear line, never below the contact zone),
      the wait latches only from the second in-band sighting (tier-1),
      the pre-alert is disarmed at the latch, and the wait's release
      timing is identical with the pre-alert switch ON or OFF.
  C6  OFF bit-identity of the COMBINED construction: default
      construction (no keywords) vs explicit both-OFF is frame-identical
      in (v, w), debug key lists (in order) and regime paths; neither
      run writes ``sfr`` or ``shpr``.

RED on the v0.6-corr base (682377e): every scenario that constructs
``ControllerCore`` with ``sheep_short_release_enable=...`` raises
``TypeError`` (no such constructor keyword) -- the suite exercises the
new wiring, not an import.  GREEN on the candidate.  No threshold value
is asserted beyond the existing parameters; all scene geometry is
synthetic and deterministic (10 Hz, closed loop from the issued
command).  References no GT, no track file, no seed.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_short_prereg_combo.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import core  # noqa: E402  (scripts/core.py)

DT = 0.1                      # 10 Hz synthetic clock
LANE_HALF = 0.45              # 0.9 m lane (the narrow scored tracks)
STOP_ZONE = 0.75              # measured contact zone free distance
RELEASE_FREE = 3.5            # sheep_release_free = slow_distance


# ---------------------------------------------------------------------------
# Scene builders (WORLD frame; z = height above the flat ground at z = 0)
# ---------------------------------------------------------------------------

def ground_world(pose, x_max=9.0, y_max=7.0, step=0.4) -> np.ndarray:
    """Flat ground grid around the robot's current world position."""
    xs = np.arange(pose[0] - x_max, pose[0] + x_max + 1e-9, step)
    ys = np.arange(pose[1] - y_max, pose[1] + y_max + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(),
                            np.zeros_like(gx.ravel())))


def lane_walls_world() -> np.ndarray:
    """Lane boundary strips at y = +-LANE_HALF (x -2 .. 22 m).

    Long in x, so they can never form a sheep cluster (xspan gate);
    heights below the cluster window [0.55, 0.90] so a wall line cannot
    share a cluster cell with a box edge.  They stay full obstacles and
    constrain the corridor arcs the way a real 0.9 m lane does.
    """
    pts = []
    for z in (0.35, 0.50):
        for y in (LANE_HALF, -LANE_HALF):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def sheep_box_world(cx: float, cy: float, x_span=0.65,
                   y_span=1.05) -> np.ndarray:
    """A sheep-shaped box centred at (cx, cy): 3 height layers on a
    0.05 x 0.075 m grid -- passes every cluster gate (xspan 0.65 <=
    0.72, yspan in [0.55, 1.35], aspect >= 1.55*xspan, height window
    0.55-0.90, >= 28 points / 5 cells / 3 per cell) and is DENSE
    (n >= 42, the pre-alert arm minimum)."""
    xs = np.arange(cx - x_span / 2.0, cx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(cy - y_span / 2.0, cy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def barrier_world(cx: float, cy: float, x_span: float,
                  y_span: float) -> np.ndarray:
    """A low (z = 0.35) wide in-lane barrier: NOT a cluster (single
    layer below the 0.55 m cluster window) but a full obstacle, so the
    planner's free distance along the corridor stays small -- the B1
    free gate (free >= sheep_release_free) is closed by geometry, not
    by a sheep body."""
    xs = np.arange(cx - x_span / 2.0, cx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(cy - y_span / 2.0, cy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack(
        (sx.ravel(), sy.ravel(), np.full(sx.size, 0.35)))


def world_to_sensor(world: np.ndarray, pose, mount) -> np.ndarray:
    """World-frame points -> sensor frame (inverse mount transform)."""
    if world.size == 0:
        return np.empty((0, 3))
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    base = np.empty_like(world, dtype=np.float64)
    base[:, 0] = world[:, 0] - x
    base[:, 1] = world[:, 1] - y
    base[:, 2] = world[:, 2]
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = base[:, 0], base[:, 1]
        base[:, 0] = c * bx + s * by
        base[:, 1] = -s * bx + c * by
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    return (base - np.array([mount.x, mount.y, mount.z])) @ rot


# ---------------------------------------------------------------------------
# Scenario runner (fresh controller, 10 Hz, pose integrated from the
# ISSUED command; both candidate switches explicit)
# ---------------------------------------------------------------------------

def run_scenario(scen: dict, prereg_on: bool = False,
                 short_on: bool = False) -> list:
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    ctrl = core.ControllerCore(
        mount, params,
        sheep_prereg_enable=bool(prereg_on),
        sheep_short_release_enable=bool(short_on))
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(scen["n_frames"]):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        extra = scen["scene_fn"](i, t)
        if extra is not None:
            world = np.vstack((world, extra))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        regime = ctrl.last_behavior_path
        dbg = ctrl.last_debug
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "regime": None if regime is None else tuple(regime),
            "free": dbg.get("free"),
            "shw": int(dbg.get("shw", 0)),
            "shb": int(dbg.get("shb", 0)),
            "shc": int(dbg.get("shc", 0)),
            "shpr": dbg.get("shpr", None),
            "keys": list(dbg.keys()),
            "free_since": getattr(ctrl, "_sheep_free_since", None),
            "prereg": getattr(ctrl, "_sheep_prereg", "NO-ATTR"),
            "pose": pose.copy(),
        })
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        step = math.hypot(v * DT, 0.0)
        if step < 1.0:
            path_distance += step
    return records


def wait_frames(recs) -> list:
    return [r["i"] for r in recs
            if r["regime"] is not None and r["regime"][0] == "SHEEP_WAIT"]


def release_frame(recs) -> int | None:
    """First non-wait frame after the latch (None when the wait never
    ends inside the capture)."""
    wf = wait_frames(recs)
    if not wf:
        return None
    last = wf[-1]
    nxt = last + 1
    if nxt < len(recs) and recs[nxt]["regime"] is not None \
            and recs[nxt]["regime"][0] != "SHEEP_WAIT":
        return nxt
    return None


def fmt_trace(recs, i0: int, i1: int) -> str:
    rows = []
    for r in recs:
        if not (i0 <= r["i"] <= i1):
            continue
        reg = r["regime"][0] if r["regime"] else "-"
        free = "-" if r["free"] is None else "%.2f" % r["free"]
        rows.append("  i=%3d t=%5.1f v=%5.2f free=%-4s "
                     "shw/shb/shc=%d/%d/%d shpr=%s %s"
                     % (r["i"], r["t"], r["v"], free, r["shw"], r["shb"],
                        r["shc"], r["shpr"], reg))
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

# C1/C2 scene: the body is in-band (4.5, 0) for the tier-1 2-frame
# confirm (frames 0..1, latch at frame 1), then dwells at (4.5, 1.25)
# -- OUTSIDE the trigger band (1.2 m) but INSIDE the blocking band
# (1.35 m), corridor measured free -- for frames 2..9, then gone from
# frame 10 on.  Under the run_85-corrected interval rule the
# persistent free interval (shc == 0 AND shb == 0 AND free >= 3.5) is
# reset by every blocking-band candidate, so it starts at frame 10
# (the first frame with both bands empty; no pre-latch credit is
# possible: the tracker runs only inside a latched wait) and matures
# 1.0 s later (frame 20); the release is evaluated only in the else
# branch, so it fires on the first frame that is both mature and
# non-blocking (shb == 0): ON at frame 20, OFF on the 2.5 s absence
# tail from clear start (frame 10 -> frame 35).
def _c1_scene(i, t):
    if i <= 1:
        return sheep_box_world(4.5, 0.0)
    if i <= 9:
        return sheep_box_world(4.5, 1.25)
    return None


SCEN_C1 = dict(name="C1_combo_release", n_frames=80, scene_fn=_c1_scene)

# C3 scene: as C1 but the body dwells in the blocking band until frame
# 39 (2.9 s of blocking with the corridor free): under the
# run_85-corrected rule the interval may NOT mature while the body
# dwells in the blocking band (every blocking-band candidate resets it)
# -- it starts at frame 40 (first both-bands-empty frame) and matures
# at frame 50, so ON releases ~frame 50; the OFF run pays the full
# 2.5 s absence tail from clear start (frame 40 -> frame 65).
def _c3_scene(i, t):
    if i <= 1:
        return sheep_box_world(4.5, 0.0)
    if i <= 39:
        return sheep_box_world(4.5, 1.25)
    return None


SCEN_C3 = dict(name="C3_blocking_band_holds", n_frames=90, scene_fn=_c3_scene)

# C4 scene: a static in-lane body visible on EVERY frame (shc >= 1
# throughout): the interval can never start, the wait latches at frame
# 1, only the 15 s timeout releases (frame 151), and the 8 s trigger
# cooldown forbids a re-latch inside the 20 s capture.
SCEN_C4 = dict(name="C4_static_timeout_cooldown", n_frames=200,
               scene_fn=lambda i, t: sheep_box_world(4.0, 0.0))

# C5 scene: the pre-alert hold scene.  A low in-lane barrier (frames
# 0..59) keeps the corridor free < 3.5 m, so the robot creeps to the
# generic stop line (free ~0.9 m, above the 0.75 m contact zone) and
# stands.  ONE dense in-band frame at frame 20 arms the pre-alert (the
# 20-frame window then holds v=0 while free < 3.5 -- never a wait);
# the window expires quietly.  The SECOND in-band sighting (frames
# 50..51) confirms through the unchanged tier-1 and latches a wait at
# frame 51; the pre-alert is disarmed at the latch.  While the barrier
# lasts (free < 3.5) neither the short interval nor the B1 tail can
# release; the barrier goes at frame 60 -> ON release on the first
# mature frame (70), OFF on the 2.5 s tail from clear start (frame 52
# -> frame 77).
def _c5_scene(i, t):
    pts = None
    if i <= 59:
        pts = barrier_world(2.0, 0.0, 1.5, 0.6)
    if i in (20, 50, 51):
        box = sheep_box_world(4.5, 0.0)
        pts = box if pts is None else np.vstack((pts, box))
    return pts


SCEN_C5 = dict(name="C5_prereg_hold_no_new_latch", n_frames=100,
               scene_fn=_c5_scene)


class SheepShortPreregComboTests(unittest.TestCase):
    """Interaction pins for the combined v0.7 sheep candidate."""

    def _run(self, scen, prereg_on=False, short_on=False):
        recs = run_scenario(scen, prereg_on=prereg_on, short_on=short_on)
        print("\n=== %s (prereg=%r short=%r) ==="
              % (scen["name"], prereg_on, short_on))
        wf = wait_frames(recs)
        rel = release_frame(recs)
        print("  wait frames: %s; release frame: %s"
              % ((wf[0], wf[-1], len(wf)) if wf else "none", rel))
        return recs

    # -- C1 ---------------------------------------------------------------
    def test_C1_interval_starts_only_on_and_latched(self):
        """The persistent free interval (the short-release timer) must
        exist and accumulate ONLY when the switch is ON and a wait is
        latched: OFF keeps ``_sheep_free_since`` at None for every
        frame; ON leaves it None before the latch (no pre-latch credit),
        resets it while the body dwells in the blocking band (the
        run_85-corrected rule), starts it on the first frame with BOTH
        bands empty and the corridor free, and clears it on the
        release frame.  The pre-alert armed by the dense pre-latch frame
        is disarmed by the tier-1 latch (no lingering state across the
        latch)."""
        on = self._run(SCEN_C1, prereg_on=True, short_on=True)
        off = self._run(SCEN_C1, prereg_on=False, short_on=False)
        rel_on = release_frame(on)
        wf_on = wait_frames(on)
        self.assertTrue(wf_on, "C1/ON: the sheep wait never latched")
        self.assertEqual(wf_on[0], 1,
                         "C1/ON: latch at frame %d, expected 1 "
                         "(tier-1 2-frame confirm)" % wf_on[0])
        # Timer OFF: no state at all (base core has no attribute; the
        # runner reports None via getattr).
        for r in off:
            self.assertIsNone(
                r["free_since"],
                "C1/OFF: _sheep_free_since=%r at i=%d -- the timer "
                "must not exist when the switch is off"
                % (r["free_since"], r["i"]))
        # Timer ON: None before the latch, and None on EVERY frame of
        # the blocking-band dwell (frames 2..9: shb >= 1 resets the
        # interval, the run_85 fix); it starts on the first frame with
        # both bands empty and the corridor free (frame 10), and is
        # cleared on the release frame.
        self.assertIsNone(on[0]["free_since"],
                          "C1/ON: free_since=%r at i=0 (no wait yet) -- "
                          "the interval must not start pre-latch"
                          % on[0]["free_since"])
        self.assertIsNone(on[1]["free_since"],
                          "C1/ON: free_since=%r at the latch frame -- "
                          "the latch must hand over a fresh interval"
                          % on[1]["free_since"])
        for i in range(2, 10):
            self.assertIsNone(
                on[i]["free_since"],
                "C1/ON: the interval accumulated (free_since=%r) at "
                "i=%d although the body dwells in the blocking band "
                "(shb >= 1) -- the run_85-corrected rule must reset it "
                "on every blocking-band candidate"
                % (on[i]["free_since"], i))
            self.assertGreaterEqual(
                on[i]["shb"], 1,
                "C1/ON: fixture sanity -- frame %d must still be "
                "blocked (body at |cy| = 1.25 m)" % i)
        self.assertEqual(
            on[10]["shb"], 0,
            "C1/ON: fixture sanity -- the body must be gone (shb == 0) "
            "by frame 10 (it leaves the blocking band at t = 1.0 s)")
        self.assertLessEqual(
            on[10]["shc"], 0,
            "C1/ON: fixture sanity -- no trigger-band cluster at "
            "frame 10")
        self.assertIsNotNone(
            on[10]["free_since"],
            "C1/ON: the interval never started although both bands "
            "have been empty with the corridor free since frame 10")
        self.assertAlmostEqual(
            on[10]["free_since"], on[10]["t"], places=6,
            msg="C1/ON: the interval must start on the first "
                "satisfied frame (free_since != t at frame 10)")
        self.assertIsNotNone(
            rel_on,
            "C1/ON: the wait never released -- the interval matured "
            "and the body is gone, so the short release must fire")
        self.assertGreaterEqual(
            rel_on, 19,
            "C1/ON: release at frame %d -- the 1.0 s interval started "
            "at frame 10 (first both-bands-empty frame, run_85 "
            "fix), so nothing may release before frame 20"
            % rel_on)
        self.assertLessEqual(
            rel_on, 21,
            "C1/ON: release at frame %d -- the interval matured at "
            "frame 20 and the body is already gone (shb == 0)"
            % rel_on)
        self.assertIsNone(
            on[rel_on]["free_since"],
            "C1/ON: the release frame must clear the interval state")
        # Release frame properties (shb == 0 is a branch guarantee; pin
        # it).
        self.assertEqual(on[rel_on]["shb"], 0,
                         "C1/ON: release frame i=%d has shb=%d -- the "
                         "short release is only evaluated once the body "
                         "is no longer a blocking sighting"
                         % (rel_on, on[rel_on]["shb"]))
        self.assertGreaterEqual(
            on[rel_on]["free"], RELEASE_FREE,
            "C1/ON: release frame i=%d has free %r < %.1f m"
            % (rel_on, on[rel_on]["free"], RELEASE_FREE))
        # The dense pre-latch frame armed the pre-alert (shpr == 1 at
        # frame 0); the tier-1 latch disarmed it (shpr == 0 from frame
        # 1 on) -- no armed pre-alert may survive the latch.
        self.assertEqual(on[0]["shpr"], 1,
                         "C1/ON: the dense in-band frame 0 must arm the "
                         "pre-alert (shpr=1 expected)")
        for r in on[1:]:
            self.assertEqual(
                r["shpr"], 0,
                "C1/ON: pre-alert still armed (shpr=1) at i=%d -- the "
                "latch must have disarmed it" % r["i"])
        # OFF run: the same scene on the plain base path releases on
        # the 2.5 s absence tail from clear start (frame 10 -> frame 35).
        rel_off = release_frame(off)
        self.assertIsNotNone(rel_off, "C1/OFF: the wait never released")
        self.assertGreaterEqual(rel_off, 33,
                               "C1/OFF: release at frame %d -- the base "
                               "waits the 2.5 s tail from clear start "
                               "(t = 1.0 s), i.e. ~frame 35" % rel_off)
        self.assertLessEqual(rel_off, 40,
                            "C1/OFF: release at frame %d, expected the "
                            "2.5 s tail (frames 33-40)" % rel_off)
        print("  ON release window:",
              fmt_trace(on, max(0, rel_on - 3), rel_on + 2))
        print("  OFF release window:",
              fmt_trace(off, max(0, rel_off - 3), rel_off + 2))

    # -- C2 ---------------------------------------------------------------
    def test_C2_combo_identical_to_short_only(self):
        """With the same scene, both switches ON must be frame-identical
        in (v, w) to short-only-ON (the pre-alert is behaviourally inert
        to the wait path: armed by the dense pre-latch frame, disarmed
        by the latch) and must beat both OFF constructions; the release
        frame carries shb == 0 and free >= 3.5 m.  The only telemetry
        difference between combo-ON and short-only-ON is the ON-only
        ``shpr`` debug key."""
        combo = self._run(SCEN_C1, prereg_on=True, short_on=True)
        shortonly = self._run(SCEN_C1, prereg_on=False, short_on=True)
        shortoff = self._run(SCEN_C1, prereg_on=False, short_on=False)
        preregoff = self._run(SCEN_C1, prereg_on=True, short_on=False)
        for i in range(min(len(combo), len(shortonly))):
            self.assertEqual(
                (combo[i]["v"], combo[i]["w"]),
                (shortonly[i]["v"], shortonly[i]["w"]),
                "C2: (v, w) differ at i=%d -- the pre-alert must not "
                "move the wait path against short-only" % i)
        rel_combo = release_frame(combo)
        rel_shortonly = release_frame(shortonly)
        rel_shortoff = release_frame(shortoff)
        rel_preregoff = release_frame(preregoff)
        self.assertEqual(rel_combo, rel_shortonly,
                         "C2: combo released at %d but short-only at "
                         "%d -- the pre-alert must not move the release "
                         "frame" % (rel_combo, rel_shortonly))
        self.assertIsNotNone(rel_combo, "C2: combo wait never released")
        self.assertEqual(combo[rel_combo]["shb"], 0,
                        "C2: release frame i=%d has shb=%d"
                        % (rel_combo, combo[rel_combo]["shb"]))
        self.assertGreaterEqual(
            combo[rel_combo]["free"], RELEASE_FREE,
            "C2: release frame i=%d has free %r < %.1f m"
            % (rel_combo, combo[rel_combo]["free"], RELEASE_FREE))
        self.assertGreater(
            rel_shortoff, rel_combo,
            "C2: short-OFF released at %d, combo at %d -- the short "
            "release must shave the 2.5 s tail"
            % (rel_shortoff, rel_combo))
        self.assertGreater(
            rel_preregoff, rel_combo,
            "C2: prereg-only-OFF released at %d, combo at %d"
            % (rel_preregoff, rel_combo))
        # The ONLY difference between combo-ON and short-only-ON is the
        # ON-only shpr debug key (present on every frame when the
        # pre-alert switch is on); sfr is present in the waiting frames
        # of both ON runs.
        for i in range(min(len(combo), len(shortonly))):
            kc = list(combo[i]["keys"])
            ks = list(shortonly[i]["keys"])
            self.assertEqual(
                set(kc), set(ks) | {"shpr"},
                "C2: the ONLY key difference between combo-ON and "
                "short-only-ON must be the ON-only 'shpr' key "
                "(i=%d): combo %r vs short-only %r" % (i, kc, ks))
            self.assertNotIn("shpr", ks,
                             "C2: shpr written with the pre-alert switch "
                             "off (i=%d)" % i)
        for name, recs in (("combo", combo), ("short-only", shortonly)):
            for i in wait_frames(recs):
                r = recs[i]
                self.assertIn("sfr", r["keys"],
                              "C2/%s: missing ON-only sfr key on waiting "
                              "frame i=%d" % (name, r["i"]))
        print("  combo release window:",
              fmt_trace(combo, max(0, rel_combo - 3), rel_combo + 2))

    # -- C3 ---------------------------------------------------------------
    def test_C3_blocking_band_holds(self):
        """The interval is keyed to BOTH bands (the run_85 fix): it
        does NOT mature while a body dwells in the blocking band
        (outside the trigger band, corridor free) -- every blocking-
        band candidate resets it.  The release therefore fires only
        after the band has been empty for a full 1.0 s (band exit
        frame 40 -> release ~frame 50), with the OFF run paying the
        full 2.5 s tail after the blocking stops."""
        on = self._run(SCEN_C3, prereg_on=True, short_on=True)
        off = self._run(SCEN_C3, prereg_on=False, short_on=False)
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        wf_on = wait_frames(on)
        self.assertTrue(wf_on, "C3/ON: the sheep wait never latched")
        self.assertEqual(wf_on[0], 1,
                         "C3/ON: latch at frame %d, expected 1" % wf_on[0])
        # The body dwells in the blocking band on frames 2..39: the
        # interval is reset on every one of those frames (run_85 fix)
        # and may only mature 1.0 s after the band is empty (frame 40).
        self.assertGreaterEqual(
            rel_on, 48,
            "C3/ON: release at frame %d -- the body still blocks the "
            "lane (shb >= 1 through frame 39), the interval may only "
            "mature 1.0 s AFTER the band is empty, so the release "
            "cannot happen before t = 5.0 s (and not while a blocking "
            "sighting is present)" % rel_on)
        self.assertLessEqual(
            rel_on, 52,
            "C3/ON: release at frame %d -- the band emptied at frame "
            "40, so the 1.0 s interval matures at frame 50 and the "
            "release must fire there" % rel_on)
        self.assertEqual(on[rel_on]["shb"], 0,
                         "C3/ON: release frame i=%d has shb=%d -- the "
                         "release requires a clear blocking band"
                         % (rel_on, on[rel_on]["shb"]))
        # The interval did NOT keep running across the block (the
        # run_85 fix): it is None while the body dwells in the
        # blocking band and only starts at the first both-bands-empty
        # frame (40).
        for i in range(2, 40):
            self.assertIsNone(
                on[i]["free_since"],
                "C3/ON: the interval accumulated (free_since=%r) at "
                "i=%d although the body dwells in the blocking band "
                "(shb >= 1) -- the run_85-corrected rule must reset it "
                "on every blocking-band candidate"
                % (on[i]["free_since"], i))
        self.assertGreaterEqual(on[39]["shb"], 1,
                                "C3/ON: fixture sanity -- frame 39 must "
                                "still be blocked")
        self.assertIsNotNone(
            on[40]["free_since"],
            "C3/ON: the interval did not start at the first "
            "both-bands-empty frame (free_since None at i=40)")
        self.assertAlmostEqual(
            on[40]["free_since"], on[40]["t"], places=6,
            msg="C3/ON: the interval must start on the first "
                "satisfied frame (free_since != t at frame 40)")
        self.assertIsNotNone(
            rel_off, "C3/OFF: the wait never released")
        self.assertGreaterEqual(
            rel_off, rel_on + 15,
            "C3: OFF released at %d, ON at %d -- the OFF run must pay "
            "the full 2.5 s absence tail after the block ends while "
            "the ON run gets the 1.0 s interval (~1.5 s = 15 frames "
            "later than ON, run_85-corrected gain)" % (rel_off, rel_on))
        print("  ON release window:",
              fmt_trace(on, max(0, rel_on - 3), rel_on + 2))
        print("  OFF release window:",
              fmt_trace(off, max(0, rel_off - 3), rel_off + 2))

    # -- C4 ---------------------------------------------------------------
    def test_C4_timeout_cooldown_unchanged(self):
        """Static in-band look-alike (shc >= 1 on every frame) with BOTH
        switches ON: the interval can never start, only the 15 s
        timeout releases, and the 8 s trigger cooldown forbids a
        re-latch; the pre-alert hold is never claimed (the wait owns the
        stop from frame 1 on), and there is exactly one wait episode
        (no new false wait) with no contact (free never below the
        0.75 m contact zone)."""
        on = self._run(SCEN_C4, prereg_on=True, short_on=True)
        rel_on = release_frame(on)
        wf_on = wait_frames(on)
        self.assertTrue(wf_on, "C4/ON: the sheep wait never latched")
        self.assertEqual(wf_on[0], 1,
                         "C4/ON: latch at frame %d, expected 1" % wf_on[0])
        self.assertIsNotNone(
            rel_on, "C4/ON: the wait never released (timeout expected)")
        self.assertGreaterEqual(
            rel_on, 148,
            "C4/ON: release at frame %d -- the body is in the trigger "
            "band on EVERY frame, so the interval never starts and only "
            "the 15 s timeout may release" % rel_on)
        self.assertLessEqual(
            rel_on, 154,
            "C4/ON: release at frame %d, expected the 15 s timeout "
            "(frames 148-154)" % rel_on)
        # Exactly one wait episode (no new false wait / re-latch during
        # the 8 s cooldown inside the 20 s capture).
        self.assertEqual(
            len(wf_on), rel_on - 1,
            "C4/ON: %d wait frames vs release frame %d -- the episode "
            "must be contiguous (no re-latch, no split)"
            % (len(wf_on), rel_on))
        for r in on[rel_on:]:
            self.assertEqual(r["shw"], 0,
                             "C4/ON: re-latched at i=%d during the "
                             "trigger cooldown" % r["i"])
        # The pre-alert armed by the dense frame 0 is disarmed by the
        # latch and never claims a hold (the wait owns the stop): no
        # SHEEP_PREREG regime on any frame, and the contact zone is
        # never entered during the wait.
        for r in on:
            self.assertNotEqual(
                r["regime"], ("SHEEP_PREREG", "prereg_stop"),
                "C4/ON: the pre-alert hold was claimed at i=%d although "
                "the wait owns the stop" % r["i"])
        frees = [r["free"] for r in on[wf_on[0]:rel_on + 1]
                 if r["free"] is not None]
        self.assertTrue(frees and min(frees) >= STOP_ZONE,
                        "C4/ON: free dipped to %r m during the wait -- "
                        "the contact zone (0.75 m) must never be "
                        "entered" % (min(frees) if frees else None))
        print("  ON timeout release:",
              fmt_trace(on, rel_on - 2, rel_on + 3))

    # -- C5 ---------------------------------------------------------------
    def test_C5_prereg_hold_no_new_latch_no_contact(self):
        """Pre-alert hold scene: ONE dense in-band frame (20) arms --
        hold at the clear line (v=0, free < 3.5, never below the 0.75 m
        contact zone), expires with no effect; the SECOND in-band
        sighting (frames 50..51) latches through tier-1 (frame 51) and
        disarms the pre-alert; the wait's release timing is identical
        with the pre-alert switch ON or OFF (ON: first mature frame 70
        after the barrier goes; OFF: 2.5 s tail, frame 77).  Exactly
        one wait episode in every variant (the single frame never
        latches: no new latch path)."""
        combo = self._run(SCEN_C5, prereg_on=True, short_on=True)
        shortonly = self._run(SCEN_C5, prereg_on=False, short_on=True)
        shortoff = self._run(SCEN_C5, prereg_on=False, short_on=False)
        # Exactly one wait episode, latched at frame 51 (tier-1 from the
        # second sighting; the single frame 20 never latched).
        for name, recs in (("combo", combo), ("short-only", shortonly),
                           ("short-OFF", shortoff)):
            wf = wait_frames(recs)
            self.assertEqual(
                len(wf), release_frame(recs) - wf[0],
                "C5/%s: the wait episode must be contiguous" % name)
            self.assertEqual(
                wf[0], 51,
                "C5/%s: latch at frame %d, expected 51 -- the single "
                "dense frame 20 must arm only (no new latch path), the "
                "tier-1 confirm latches on the second sighting"
                % (name, wf[0]))
        # The pre-alert hold is claimed exactly in the first arm window
        # (frames 20..39: window 20 frames, free < 3.5) and on the
        # re-arm frame 50 (the latch at 51 owns the stop afterwards):
        # no SHEEP_PREREG before 20, none between 40..49 (window
        # expired), none from 51 on (disarmed at the latch).
        hold = [r["i"] for r in combo
                if r["regime"] == ("SHEEP_PREREG", "prereg_stop")]
        self.assertEqual(
            hold, list(range(20, 40)) + [50],
            "C5/combo: SHEEP_PREREG hold frames %r -- expected the "
            "first arm window 20..39 plus the re-arm frame 50" % hold)
        # The hold never creeps into the contact zone: while holding,
        # free stays above the 0.75 m contact line.
        holdfrees = [combo[i]["free"] for i in hold
                     if combo[i]["free"] is not None]
        self.assertTrue(holdfrees and min(holdfrees) >= STOP_ZONE,
                        "C5/combo: free dipped to %r m during the "
                        "pre-alert hold -- the hold must keep the "
                        "robot above the contact zone"
                        % (min(holdfrees) if holdfrees else None))
        # The pre-alert is disarmed at the latch: shpr falls to 0 at the
        # latch frame and stays 0 (no armed pre-alert survives the
        # wait; the arm flag itself is None afterwards).
        self.assertEqual(combo[51]["shpr"], 0,
                         "C5/combo: the latch frame must report a "
                         "disarmed pre-alert")
        self.assertTrue(
            all(r["shpr"] == 0 for r in combo[51:]),
            "C5/combo: the pre-alert re-armed after the latch")
        self.assertIsNone(combo[51]["prereg"],
                          "C5/combo: _sheep_prereg=%r at the latch "
                          "frame -- the latch must clear the armed "
                          "counter (no state race across the latch)"
                          % combo[51]["prereg"])
        # Release timing: the pre-alert switch does not move the wait's
        # release frame.  ON: the barrier keeps free < 3.5 until frame
        # 59, so the interval starts at frame 60 and the first mature
        # frame is 70 (shb == 0, free >= 3.5).  OFF: the 2.5 s tail
        # from clear start (frame 52) -> frame 77.
        rel_combo = release_frame(combo)
        rel_shortonly = release_frame(shortonly)
        rel_shortoff = release_frame(shortoff)
        self.assertEqual(
            rel_combo, rel_shortonly,
            "C5: combo released at %d but short-only at %d -- the "
            "pre-alert switch must not move the release frame"
            % (rel_combo, rel_shortonly))
        self.assertIsNotNone(rel_combo, "C5/combo: wait never released")
        self.assertGreaterEqual(
            rel_combo, 69,
            "C5/combo: release at frame %d -- the barrier keeps free "
            "< 3.5 until frame 59, so the interval cannot mature "
            "before frame 70" % rel_combo)
        self.assertLessEqual(
            rel_combo, 72,
            "C5/combo: release at frame %d -- the interval matured at "
            "frame 70 with a clear blocking band" % rel_combo)
        self.assertEqual(combo[rel_combo]["shb"], 0,
                         "C5/combo: release frame i=%d has shb=%d"
                         % (rel_combo, combo[rel_combo]["shb"]))
        self.assertGreaterEqual(
            rel_shortoff, rel_combo + 5,
            "C5: short-OFF released at %d, combo at %d -- the 2.5 s "
            "tail must cost at least the difference"
            % (rel_shortoff, rel_combo))
        # No lingering interval state after the release (no state race
        # on the post-release frames): the interval is cleared at the
        # release frame.
        self.assertIsNone(
            combo[rel_combo]["free_since"],
            "C5/combo: the release frame must clear the interval "
            "state (no stale maturity can re-fire)")
        print("  combo release window:",
              fmt_trace(combo, max(0, rel_combo - 3), rel_combo + 2))
        print("  hold window:", fmt_trace(combo, 18, 22))

    # -- C6 ---------------------------------------------------------------
    def test_C6_off_identity_combined(self):
        """Combined OFF bit-identity: the default construction (no
        candidate keywords at all) and the explicit both-OFF
        construction must be frame-identical in (v, w), debug key
        LISTS (same order) and regime paths on the richest C5 scene;
        neither run may write ``sfr`` or ``shpr``, and both release on
        the identical 2.5 s tail frame."""
        default_off = run_scenario(
            SCEN_C5, prereg_on=False, short_on=False)
        explicit_off = self._run(SCEN_C5, prereg_on=False, short_on=False)
        n = min(len(default_off), len(explicit_off))
        for i in range(n):
            a, b = default_off[i], explicit_off[i]
            self.assertEqual(
                (a["v"], a["w"]), (b["v"], b["w"]),
                "C6: (v, w) differ at i=%d: %r vs %r"
                % (i, (a["v"], a["w"]), (b["v"], b["w"])))
            self.assertEqual(
                a["keys"], b["keys"],
                "C6: debug key list differs at i=%d: %r vs %r"
                % (i, a["keys"], b["keys"]))
            self.assertEqual(
                a["regime"], b["regime"],
                "C6: regime path differs at i=%d" % i)
        for name, recs in (("default-OFF", default_off),
                          ("explicit-OFF", explicit_off)):
            for r in recs:
                self.assertNotIn(
                    "sfr", r["keys"],
                    "C6/%s: ON-only debug key 'sfr' at i=%d although "
                    "the switch is off" % (name, r["i"]))
                self.assertNotIn(
                    "shpr", r["keys"],
                    "C6/%s: ON-only debug key 'shpr' at i=%d although "
                    "the switch is off" % (name, r["i"]))
        rel_d = release_frame(default_off)
        rel_e = release_frame(explicit_off)
        self.assertIsNotNone(rel_d, "C6: the default-OFF wait never "
                                    "released")
        self.assertEqual(rel_d, rel_e,
                         "C6: release frames differ (%d vs %d) between "
                         "the two OFF constructions" % (rel_d, rel_e))
        self.assertGreaterEqual(
            rel_d, 75,
            "C6: release at frame %d -- with the short release off the "
            "wait must pay the 2.5 s tail from clear start (frame 52 "
            "-> ~frame 77)" % rel_d)
        print("  default-OFF release window:",
              fmt_trace(default_off, rel_d - 2, rel_d + 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
