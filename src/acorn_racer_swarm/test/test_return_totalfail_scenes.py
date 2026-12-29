#!/usr/bin/env python3
"""Replay regression for the two "Totalausfall" wedge-stall scenes.

These are the only two runs of the v0.7 filler series in which the robot
ended a 180 s race in a full stall (score ~50 / ~64, progress ~55 / ~69 m):
it wedged between the border maize rows and then looped in the stuck
recovery (bounded reverse / escape spin / hold) until the clock ran out.
The scenes are replayed from a FRESH ~9 Hz topic recording (the
Failure-Recorder toolchain: ``record_topics.py`` + ``gt_logger.py``, see
``test/tools/protocol/``) through the LIVE v0.7.1 core of THIS worktree,
so the test exercises the exact return-guard code that is about to ship.

The two fixtures (stored OUTSIDE git, under ``$ACORN_FIXTURES_DIR`` /
``fixtures``) are:

    fr_totalfail_narrow_a    the 0.98 m wide / cd 7.0 / 2-sheep scene
    fr_totalfail_narrow_b    the 0.86 m wide / cd 5.9 / 1-sheep scene

Each fixture window is a compact slice around the rowok-loss event (a few
seconds of pre-loss driving + the following stall); the full recording
stays external and is the integrity anchor (``manifest_sha256``).  No
seed / results-label / absolute path appears in this file: the fixtures
are addressed by label only, exactly like the other failure regressions.

What is asserted (no threshold weakened):

* OFF (the v0.7.1 node with the return switch OFF -- i.e. the code that
  produced the Totalausfall) reproduces the pathology on the fresh
  recording: the robot drove in the row, then after the rowok loss it
  issues the wedge-stall recovery signature (escape spin and/or bounded
  reverse), and the stall persists to the window end -- measured as
  (almost) zero NET progress over the tail: the issued command may
  creep or reverse (a wedged robot keeps issuing), but the odom chord
  over the last 30 s stays ~0, where any driving robot covers >= 30 m
  over the same span.  OFF never writes the ``rt`` / ``rtd`` / ``rta``
  keys (bit-identical baseline).

* ON (the same node with ``return_track_enable`` ON, so the
  ``ReturnTrackGuard`` is live) honours its contract.  The guard's gate C
  (start region done, ``rowok=0``, BOTH side sectors clear beyond the
  existing 4.5 m rowok band edge, planner moving, sustained 1.0 s) is a
  BREAKOUT gate: it only fires when the robot has broken OUT of the row
  into open ground.  In both scenes the robot is wedged BETWEEN the rows
  (side distances stay well inside the band), so the guard must stay
  IDLE: ``rt=0`` on every frame, no ``("RETURN", ...)`` path, and the
  issued stream bit-identical to OFF.  If -- against the 1-Hz evidence --
  the fresh recording shows the guard latch, the test instead asserts the
  spec return signature (bounded reverse on the own trace, ``|w| <=
  escape_spin_rate``, a terminal halt or heal).  Either way the outcome is
  a real contract assertion; it is never relaxed to make the suite pass.

Data is external (fixtures + their source recording under
``local.``); when absent the test SKIPS (analogous to
``test/failure_regress/test_replay_log_compare.py``).  With the fixtures
present it is MANDATORY.

Run (offline, single-threaded BLAS, CPU discipline):
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_return_totalfail_scenes.py -v
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "scripts"))
sys.path.insert(0, str(_HERE / "tools"))
sys.path.insert(0, str(_HERE / "failure_regress"))

import core  # noqa: E402  (scripts/ of THIS worktree)
import replay_driver as rd  # noqa: E402  (vendored, provenance header)

# The two neutral fixture labels (no seed / results label / path here).
_LABELS = ("fr_totalfail_narrow_a", "fr_totalfail_narrow_b")

# Net-progress bound for the persistent-stall tail assertion: a driving
# robot covers >= 30 m over 30 s (even a 1 m/s crawl covers 30 m); a
# wedged robot measured < 1 m over the same span in both scenes.
_TAIL_PROGRESS_M = 10.0
_SPIN_W = 1.0  # |w| of an escape-spin frame (the log's spin signature)


def _core():
    """The LIVE core module of this worktree (the guard under test)."""
    return rd.load_live_core()


def _base_kwargs():
    """The v0.7.1 node wiring (racer.py defaults) with the return switch
    OFF: start guard + hold-short + the sheep switches, exactly as the
    production node constructs ``ControllerCore`` -- minus the guard."""
    c = _core()
    return dict(
        start_escape_guard=c.StartEscapeGuard(),
        hold_short_enable=True,
        sheep_prereg_enable=True,
        sheep_static_rehold_enable=True,
        sheep_static_rehold_window=90.0,
        sheep_static_rehold_radius=1.0,
        sheep_static_rehold_rest_enable=True,
        sheep_edge_confirm_enable=True,
        sheep_timeout_decay_enable=True,
        sheep_timeout_decay_reset_path=20.0,
    )


def _on_kwargs():
    """The v0.7.1 node wiring with ``return_track_enable`` ON: the only
    difference from :func:`_base_kwargs` is the live ``ReturnTrackGuard``."""
    kw = _base_kwargs()
    kw["return_track_guard"] = _core().ReturnTrackGuard()
    return kw


_REPLAY_CACHE = {}


def _replay(label, on):
    key = (label, on)
    if key not in _REPLAY_CACHE:
        _REPLAY_CACHE[key] = rd.replay_fixture(
            label, core_kwargs=(_on_kwargs() if on else _base_kwargs()))
    return _REPLAY_CACHE[key]


def _ready_labels():
    """Fixture label -> manifest, for the fixtures whose source (the full
    recording / capture) is also present.  Absent -> the test skips."""
    fix = rd.fixture_root(None)
    ready = {}
    for label in _LABELS:
        fix_dir = fix / label
        man_path, npz = fix_dir / "manifest.json", fix_dir / "fixture.npz"
        if not (man_path.is_file() and npz.is_file()):
            continue
        man = json.loads(man_path.read_text(encoding="utf-8"))
        src = Path(man["source"]["path"])
        ok = src.is_dir() if man["source"].get("kind") == "recording" \
            else src.is_file()
        if ok:
            ready[label] = man
    return ready


def _num(x):
    """last_debug values are stored as-is; coerce to float or None."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _gate_evidence(recs):
    """The gate-C side evidence from the recorded per-frame fields: over
    the frames that carry the full gate-C precondition (``rowok=0``,
    ``sd=1`` (start region done) and the planner moving, |v| > 0.05 --
    the guard's own literals), the best (max) of ``min(L, R)``.  Gate C
    needs BOTH sides clear beyond ``rowok_dist_max_m`` (4.5 m) -- so this
    is the single number that says whether the breakout gate could ever
    have held."""
    c = _core()
    band = float(c.StartEscapeGuard().rowok_dist_max_m)
    best = None
    n_gate_pre = 0
    for r in recs:
        rowok, sd = _num(r["dbg"]["rowok"]), _num(r["dbg"]["sd"])
        L, R = _num(r["dbg"]["L"]), _num(r["dbg"]["R"])
        v = _num(r["v"])
        if (rowok == 0 and sd == 1
                and v is not None and abs(v) > 0.05):
            n_gate_pre += 1
            if L is not None and R is not None:
                best = max(best or 0.0, min(L, R))
    return {"max_min_side_m": best,
            "n_gate_pre_frames": n_gate_pre,
            "band_m": band,
            "gate_side_clear": bool(best is not None and best > band)}


class OffPathologyTests(unittest.TestCase):
    """OFF (the code that produced the Totalausfall) reproduces the
    wedge-stall pathology on the fresh 10-15 Hz recording."""

    def test_off_reproduces_wedge_stall(self):
        ready = _ready_labels()
        if not ready:
            self.skipTest("total-fail fixtures not present under "
                          "$ACORN_FIXTURES_DIR (external data)")
        for label, man in ready.items():
            with self.subTest(fixture=label):
                recs, meta = _replay(label, on=False)
                t_event = float(man["t_event_sim"])
                n = len(recs)
                self.assertGreater(n, 50, "window too short to replay")
                self.assertTrue(meta["t0"] < t_event < meta["t1"])
                pre = [r for r in recs if r["t"] < t_event]
                post = [r for r in recs if r["t"] >= t_event]
                self.assertTrue(pre and post,
                                "window does not straddle the rowok loss")

                # (1) the robot was driving in the row before the loss
                pre_drive = sum(1 for r in pre if r["v"] > 0.2)
                self.assertGreaterEqual(pre_drive, 1,
                                         "no forward drive in the pre-loss "
                                         "prelude (scene not captured)")

                # (2) after the loss the wedge-stall recovery signature
                #     appears: escape spin and/or bounded reverse
                spins = [r for r in post
                         if abs(r["v"]) < 0.1 and abs(r["w"]) >= _SPIN_W]
                reverses = [r for r in post if r["v"] < -0.05]
                self.assertTrue(spins or reverses,
                                "no spin/reverse recovery after the rowok "
                                "loss (no wedge-stall signature)")

                # (3) the stall persists to the window end: (almost) no
                #     NET progress over the tail.  The issued command may
                #     creep or reverse (a wedged robot keeps issuing), but
                #     the odom chord over the tail stays ~0.
                tail = [r for r in post
                        if r["t"] >= post[-1]["t"] - min(30.0,
                                                         0.5 * (post[-1]["t"]
                                                               - post[0]["t"]))]
                if len(tail) >= 10:
                    p0, p1 = tail[0]["odom"], tail[-1]["odom"]
                    chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    self.assertLess(chord, _TAIL_PROGRESS_M,
                                    "the robot is still making net "
                                    "progress over the tail (%.1f m) -- no "
                                    "persistent stall" % chord)

                # (4) OFF is the bit-identical baseline: the guard's debug
                #     keys are NEVER written
                for r in recs:
                    self.assertIsNone(r["dbg"]["rt"])
                    self.assertIsNone(r["dbg"]["rtd"])
                    self.assertIsNone(r["dbg"]["rta"])


class OnGuardContractTests(unittest.TestCase):
    """ON (``return_track_enable`` ON): the live ``ReturnTrackGuard``
    honours its contract in both scenes -- idle when the robot is wedged
    (gate C cannot hold), the issued stream bit-identical to OFF; the
    spec return signature if it does latch."""

    def test_on_guard_contracts(self):
        ready = _ready_labels()
        if not ready:
            self.skipTest("total-fail fixtures not present under "
                          "$ACORN_FIXTURES_DIR (external data)")
        for label, man in ready.items():
            with self.subTest(fixture=label):
                on_recs, on_meta = _replay(label, on=True)
                off_recs, off_meta = _replay(label, on=False)
                self.assertEqual(len(on_recs), len(off_recs))
                self.assertEqual(on_meta["t0"], off_meta["t0"])

                rts = [_num(r["dbg"]["rt"]) for r in on_recs]
                # ON always writes the guard's keys (never OFF)
                self.assertTrue(all(rt is not None for rt in rts),
                                "the guard did not write rt on every frame")
                latched = any(rt in (1, 2, 3) for rt in rts)

                if not latched:
                    # --- the wedge scenes: the guard stays IDLE ----------
                    # (a) rt=0 (idle/confirming) and rta=0 on every frame
                    for r, rt in zip(on_recs, rts):
                        self.assertEqual(rt, 0)
                        self.assertEqual(_num(r["dbg"]["rta"]), 0)
                    # (b) no return behaviour is ever taken
                    for r in on_recs:
                        self.assertTrue(r["beh"] is None
                                        or r["beh"][0] != "RETURN",
                                        "the guard took a RETURN path in a "
                                        "wedged (non-breakout) scene")
                    # (c) the issued stream is BIT-IDENTICAL to OFF
                    for r_on, r_off in zip(on_recs, off_recs):
                        self.assertEqual(r_on["v"], r_off["v"])
                        self.assertEqual(r_on["w"], r_off["w"])
                        self.assertEqual(r_on["beh"], r_off["beh"])
                    # (d) why it is idle: the breakout gate's side-clearance
                    #     condition never held (both sides stayed inside the
                    #     rowok band while rowok=0 & sd=1)
                    gate = _gate_evidence(on_recs)
                    self.assertFalse(gate["gate_side_clear"],
                                     "gate-C side clearance held but the "
                                     "guard stayed idle")
                    # record for the report (not asserted above)
                    self._gate = gate
                else:
                    # --- the guard latched: assert the spec return -------
                    act = [r for r in on_recs
                           if _num(r["dbg"]["rt"]) == 1]
                    self.assertTrue(act, "latched but no active frame")
                    # bounded reverse on the own trace at ~return_speed
                    self.assertLessEqual(min(r["v"] for r in act), -0.4)
                    self.assertTrue(all(abs(r["w"]) <= 1.6 + 1e-9
                                        for r in act),
                                    "active return exceeded the spin budget")
                    # and it resolves by a terminal halt or a heal
                    self.assertTrue(any(_num(r["dbg"]["rt"]) in (2, 3)
                                        for r in on_recs),
                                    "the return neither halted nor healed")

    def test_off_is_bit_identical_baseline(self):
        """OFF never carries the guard's debug keys and, where ON stayed
        idle, reproduces the identical issued stream (the OFF-proof)."""
        ready = _ready_labels()
        if not ready:
            self.skipTest("total-fail fixtures not present under "
                          "$ACORN_FIXTURES_DIR (external data)")
        for label, man in ready.items():
            with self.subTest(fixture=label):
                off_recs, _ = _replay(label, on=False)
                on_recs, _ = _replay(label, on=True)
                rts = [_num(r["dbg"]["rt"]) for r in on_recs]
                if not any(rt in (1, 2, 3) for rt in rts):
                    # idle guard -> the two streams are the same commands
                    for r_on, r_off in zip(on_recs, off_recs):
                        self.assertEqual((r_on["v"], r_on["w"]),
                                          (r_off["v"], r_off["w"]))
                for r in off_recs:
                    self.assertIsNone(r["dbg"]["rt"])
                    self.assertIsNone(r["dbg"]["rtd"])
                    self.assertIsNone(r["dbg"]["rta"])


if __name__ == "__main__":
    unittest.main()
