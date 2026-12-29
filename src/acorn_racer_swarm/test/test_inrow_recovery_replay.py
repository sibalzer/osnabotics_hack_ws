#!/usr/bin/env python3
"""Replay contract for the in-row recovery escalation (Q-OUTAGE2-01).

Open-loop replay of the 11 external failure/stall fixtures through the
LIVE worktree core, ON and OFF.  The escalation is a candidate-only,
default-OFF behaviour (``core.InRowRecoveryEscalation`` via the
``ControllerCore`` constructor keyword): after repeated failed
base-recovery cycles in a true in-row stall it runs ONE bounded,
rear-gated reverse-breadcrumb maneuver (<= 20 m / <= 40 s, healed by a
confirmed clean re-acquire -- rowok==1 continuously for at least
``confirm_s`` closed by DRIVE forward with odometry progress; the
reverse-counter deltas count FIRST on every inrow-running frame, the
trigger runs on an explicit rowok==0 frame with the base rear envelope
passable right now), no retry storm, no infinite halt.

Fixture classes (the labels are the ONLY provenance carried here -- no
seeds, track lengths or run ids are asserted; the O1-O3 decision,
inrow_contradiction_decision.md, fixes this taxonomy):

* TRIGGER (a true in-row stall must SHOW the maneuver, exactly once;
  the pin is the first-green deterministic time of the O1 bookkeeping
  rule -- measured, never estimated):
  fr_totalfail_narrow_a / fr_totalfail_narrow_b / fr_outageA_10
  (h86: the class-A wedge stall; its old pin 98.5 s was an unmeasured
  design estimate -- the O1 re-pin is the measured 116.288 s).
* OPTIONAL-TRIGGER (class-A / contact contexts -- a trigger is the
  ALLOWED positive effect, NOT an F0 false positive; the deterministic
  replay adjudicates the outcome: if it triggers, the full maneuver
  safety contract + pin apply; if it does not, it stays NO-trigger and
  bit-identical to the OFF stream): fr_maize_950_990001 (maize contact
  / constrained corridor -- its own safety/penalty class, not
  F0-clean), fr_outageA_12, fr_outageA_04 (class-A outages -- NOT
  F0-clean negative controls).
* NO-TRIGGER (strict: 0 triggers; the true F0-clean / sheep / non-stall
  contexts must stay BIT-IDENTICAL to the OFF stream -- the escalation
  writes telemetry only, it changes nothing unless it triggers):
  fr_stall_800_43, fr_stall_950_990054, fr_plant_980_990004,
  fr_sheep_780_990003, fr_sheep_980_990004.  (0-trigger on real
  F0-clean cohorts stays the Q6/F8 measurement duty; these fixtures
  are context-labelled controls, not a proof for that duty.)

OFF signature pins: per-fixture SHA-256 over the per-frame line
``%.3f|%.6f|%.6f|%s|%.4f`` (t, v, w, behavior path, path distance),
captured from the PRE-CHANGE released core (v0.7: start-escape guard and
all sheep switches ON) -- the post-change OFF replay must reproduce the
stream bit-for-bit (that is the release bit-identity proof).  The ON
replay of a never-triggering fixture must reproduce the same stream, and
must reproduce it UP TO the trigger frame for the trigger fixtures.

Conventions (shared with the other replay tests): fixtures live outside
git under ``ACORN_FIXTURES_DIR`` (default ``fixtures``); a
missing fixture SKIPS its tests, a present fixture with a broken
contract FAILS.  Pose = recorded odom ``(x, y, yaw)`` with yaw = the
third odom slot if finite else 0.0; ``path_distance`` accumulates an odom
step only when the odom is finite and the step is < 1.0 m (the node's
literal rule).  Single-threaded BLAS (determinism of the hash pins).

Run (no ROS, no Gazebo):

    python3 test/test_inrow_recovery_replay.py
"""

from __future__ import annotations

import hashlib
import json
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


# ---------------------------------------------------------------------------
# Fixture set and pins
# ---------------------------------------------------------------------------

# Per-fixture OFF signature: (window (t0, t1), n_frames, SHA-256 of the
# pre-change OFF (t, v, w, behavior path, path distance) stream).
OFF_SIG = {
    "fr_totalfail_narrow_a":
        ((6.8, 78.768), 638,
         "53737a35f87760bcd20f92910431542c52020e41b685435c4918dd84cceefecb"),
    "fr_totalfail_narrow_b":
        ((11.952, 83.816), 671,
         "63376de25705c980f2c3e463d63d497bdac7d8a92fbee1874ad549157382e2ed"),
    "fr_outageA_10":
        ((6.88, 129.704), 1055,
         "3549bd45351eabb89a08f2b9afa1169f982ed72d1f616e253f4c8b79d0f762ff"),
    "fr_outageA_12":
        ((4.408, 79.184), 652,
         "689628acb827a6cb0798632945125a83ad4418d860c812b03956b8a7de7950f2"),
    "fr_outageA_04":
        ((81.272, 135.144), 485,
         "0c0627cc0d65d21e3ed443bfc7b4f562dee35d65c318a1c298210b72206fb0a1"),
    "fr_stall_800_43":
        ((81.184, 103.024), 211,
         "111511de1d4ce27fdb8871e06c25ec480be1427bf8abb6b333248f137ad29c2d"),
    "fr_stall_950_990054":
        ((20.168, 42.008), 202,
         "9a0ba2b3f06f64ccafd5add29322163b46b5d48f1eeff5b5a21df204a7383447"),
    "fr_plant_980_990004":
        ((51.88, 73.512), 118,
         "ed55f76ac7622b1bcb7035c9e8c89b73709aaa089c211aba0d3684a553ce7a2b"),
    "fr_sheep_780_990003":
        ((58.288, 80.128), 126,
         "a528046ba72e4c3bf781f1f419fae35897c75061ef7d88ad9746defa071fb2fc"),
    "fr_sheep_980_990004":
        ((178.656, 200.6), 112,
         "66d022996e37a1f1674122b30ef5e9e42ba736e373ba7091c9802690f8667643"),
    "fr_maize_950_990001":
        ((31.832, 53.672), 211,
         "f9bacf789885df7a59040c41dc1b777db8eb250e4f56c22a3e2a94bc668041f3"),
}

# Fixture classes per the O1-O3 decision (inrow_contradiction_decision.md)
# -- shorthands in parentheses:
MUST_TRIGGER = (
    "fr_totalfail_narrow_a",  # d14
    "fr_totalfail_narrow_b",  # d15
    "fr_outageA_10",         # h86
)

# Measured deterministic first-ire==1 frame time of the O1 bookkeeping
# rule, per fixture that triggers (tolerance +-TRIGGER_PIN_TOL_S, never
# widened).  MUST-trigger pins:
#   d14: the frozen-code pin 50.17 s was a bookkeeping artifact; the
#   first candidate 31.66 s is correctly REJECTED by the pre-trigger
#   rear gate (rc=0.50 < 0.59), and the O1 rule fires at the measured
#   36.440 s where the envelope is passable.
#   d15: unchanged by O1 (clean forward run to ~24.5 s, then cycles);
#   observed 43.984 on the O1 replay, pin 43.98 kept.
#   h86: the old pin 98.5 s was an unmeasured design estimate ("third
#   reverse start"); the O1 clean-forward reacquire (100.17-101.21)
#   closes the episode, then cycles 4/5/6 fire the trigger at the
#   measured 116.288 s.
# The two optional-class fixtures that DID trigger on the deterministic
# O1 replay are pinned the same way (see OPTIONAL_TRIGGER):
TRIGGER_PIN_S = {
    "fr_totalfail_narrow_a": 36.44,
    "fr_totalfail_narrow_b": 43.98,
    "fr_outageA_10": 116.29,
    "fr_maize_950_990001": 50.344,  # rowok0/sd=1/no-sheep, rc=1.00
    "fr_outageA_12": 42.992,        # a05
}
TRIGGER_PIN_TOL_S = 0.5

# OPTIONAL-TRIGGER (class-A / contact contexts -- O3: a trigger is the
# ALLOWED positive effect, NOT an F0 false positive; the deterministic
# replay adjudicates: trigger -> full safety contract + pin, no
# trigger -> strict 0-trigger + bit-identical OFF):
OPTIONAL_TRIGGER = (
    "fr_maize_950_990001",  # maize contact / constrained corridor
    "fr_outageA_12",         # a05, class-A outage
    "fr_outageA_04",         # e95, class-A outage
)

# STRICT NO-TRIGGER: the true F0-clean / sheep / non-stall contexts
# (0 triggers; the bit-identical assertion is unconditional for every
# fixture whose ON replay never triggers).
STRICT_NO_TRIGGER = (
    "fr_stall_800_43", "fr_stall_950_990054", "fr_plant_980_990004",
    "fr_sheep_780_990003", "fr_sheep_980_990004")

# Fixture-set invariants: the classes partition the 11-fixture set and
# every MUST-trigger fixture carries a measured pin.
assert set(OFF_SIG) == (set(MUST_TRIGGER) | set(OPTIONAL_TRIGGER)
                        | set(STRICT_NO_TRIGGER))
assert set(MUST_TRIGGER) <= set(TRIGGER_PIN_S)


# ---------------------------------------------------------------------------
# Self-contained fixture loader (no rec_common / replay_driver in this
# worktree): the fixture npz IS the replay window for this fixture set
# (verified: every npz spans exactly its manifest window), so the source
# capture is not needed.
# ---------------------------------------------------------------------------

def fixture_root() -> Path:
    return Path(os.environ.get("ACORN_FIXTURES_DIR")
                or (Path.home() / "acorn" / "fixtures"))


def load_fixture(label: str) -> tuple[list, dict]:
    """Fixture frames (t, xyz, odom) + manifest (FileNotFoundError if the
    fixture is not stored externally)."""
    fix_dir = fixture_root() / label
    man_path = fix_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            "fixture %r not found under %s (stored outside git)"
            % (label, fix_dir))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    frames = np.load(fix_dir / "fixture.npz", allow_pickle=True)["frames"]
    out = []
    for fr in frames:
        fr = tuple(fr)
        out.append((float(fr[0]),
                    np.asarray(fr[1], dtype=np.float64).reshape(-1, 3),
                    np.asarray(fr[2], dtype=np.float64).reshape(3)))
    return out, man


def _controller(escalation):
    """The v0.7 released controller config (start-escape guard and all
    sheep switches ON) plus, for the ON variant, the escalation switch."""
    mount, params = core.LidarMount(), core.ControllerParams()
    kwargs = dict(
        start_escape_guard=core.StartEscapeGuard(),
        hold_short_enable=True,
        sheep_prereg_enable=True,
        sheep_static_rehold_enable=True,
        sheep_static_rehold_window=90.0,
        sheep_static_rehold_radius=1.0,
        sheep_edge_confirm_enable=True,
        sheep_timeout_decay_enable=True,
        sheep_timeout_decay_reset_path=20.0)
    if escalation is not None:
        kwargs["inrow_recovery_escalation"] = escalation
    return core.ControllerCore(mount, params, **kwargs)


def _beh_str(beh) -> str:
    return "None" if beh is None else "%s/%s" % (beh[0], beh[1])


def _stream_hash(recs) -> str:
    h = hashlib.sha256()
    for r in recs:
        h.update(("%.3f|%.6f|%.6f|%s|%.4f"
                  % (r["t"], r["v"], r["w"], _beh_str(r["beh"]),
                     r["dist"])).encode())
    return h.hexdigest()


_REPLAY_CACHE: dict = {}


def replay(label: str, escalation) -> list:
    """One open-loop replay (cached per (fixture, mode))."""
    key = (label, "on" if escalation is not None else "off")
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    frames, _man = load_fixture(label)
    ctrl = _controller(escalation)
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    recs = []
    for (t, xyz, odom) in frames:
        yaw = float(odom[2]) if math.isfinite(float(odom[2])) else 0.0
        if np.isfinite(odom).all():
            if last_odom is not None:
                step = math.hypot(float(odom[0]) - last_odom[0],
                                  float(odom[1]) - last_odom[1])
                if step < 1.0:
                    path_distance += step
            last_odom = (float(odom[0]), float(odom[1]))
            pose[:] = [float(odom[0]), float(odom[1]), yaw]
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        recs.append({
            "t": float(t),
            "v": float(v),
            "w": float(w),
            "beh": ctrl.last_behavior_path,
            "dbg": dict(ctrl.last_debug),
            "dist": float(path_distance),
        })
    _REPLAY_CACHE[key] = recs
    return recs


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------

class InRowRecoveryReplayTests(unittest.TestCase):
    """Per-fixture ON/OFF contracts over the 11 external fixtures."""

    IR_KEYS = ("ire", "ired", "iren", "irea", "irrc")

    # -- shared ----------------------------------------------------------

    def _window_check(self, label, recs):
        window, n_frames, _hash = OFF_SIG[label]
        self.assertEqual(len(recs), n_frames,
                         "%s: replayed frame count moved" % label)
        self.assertAlmostEqual(recs[0]["t"], window[0], delta=1e-9)
        self.assertAlmostEqual(recs[-1]["t"], window[1], delta=1e-9)

    def _off_contract(self, label):
        recs = replay(label, None)
        self._window_check(label, recs)
        window, n_frames, want = OFF_SIG[label]
        got = _stream_hash(recs)
        self.assertEqual(
            got, want,
            "%s: OFF (default) stream is not bit-identical to the "
            "pre-change baseline (first frame t=%.3f)"
            % (label, recs[0]["t"]))
        # OFF: no escalation telemetry anywhere, no INROW regime.
        for r in recs:
            for k in self.IR_KEYS:
                self.assertNotIn(k, r["dbg"],
                                 "%s: OFF must not write %r" % (label, k))
            self.assertNotEqual(
                _beh_str(r["beh"]).split("/")[0], "INROW",
                "%s: OFF must never take the INROW regime" % label)

    def _on_common_contract(self, label, recs):
        self._window_check(label, recs)
        # Telemetry invariant (frozen): the escalation keys are written
        # ALL-OR-NOTHING per frame -- on every inrow-running frame (the
        # behaviour layer ran on it) and on a NO_CLOUD frame only as the
        # code-4 abort of an ACTIVE maneuver (there are no obstacles to
        # rear-gate, so no irrc); claim frames and NO_CLOUD fallback
        # frames without an active maneuver carry none of them.
        for r in recs:
            d = r["dbg"]
            partial = [k for k in ("ire", "ired", "iren", "irea", "irrc")
                       if k in d]
            has = all(k in d for k in ("ire", "ired", "iren", "irea"))
            self.assertTrue(has or not partial,
                            "%s: frame t=%.3f carries only PART of the "
                            "escalation telemetry (%s)"
                            % (label, r["t"], partial))
            if not has:
                continue
            self.assertIn(d["ire"], (0, 1))
            self.assertGreaterEqual(d["ired"], 0.0)
            self.assertGreaterEqual(d["iren"], 0)
            self.assertIn(d["irea"], (0, 1, 2, 3, 4))
            if "irrc" in d:
                self.assertGreaterEqual(d["irrc"], 0.08)
            if r["beh"] is None:
                # A NO_CLOUD frame with escalation telemetry is exactly
                # the active-maneuver code-4 abort.
                self.assertEqual(d["irea"], 4,
                                 "%s: NO_CLOUD frame t=%.3f must be the "
                                 "code-4 abort" % (label, r["t"]))
                self.assertNotIn("irrc", d)

    def _on_no_trigger_contract(self, label, recs):
        self._on_common_contract(label, recs)
        for r in recs:
            d = r["dbg"]
            self.assertNotEqual(d.get("ire"), 1,
                                 "%s (NO-TRIGGER): the escalation must "
                                 "never activate (frame t=%.3f)"
                                 % (label, r["t"]))
            self.assertEqual(d.get("iren", 0), 0,
                             "%s (NO-TRIGGER): no trigger may be counted"
                             % label)
            self.assertNotEqual(_beh_str(r["beh"]).split("/")[0], "INROW")
            self.assertNotIn("irrc", d)
        # No trigger at all => the ON stream is bit-identical to the OFF
        # stream (the escalation writes telemetry only until it fires,
        # and it never fires here).  Unconditional: it covers the strict
        # NO-TRIGGER fixtures AND any optional-class fixture whose
        # deterministic replay does not trigger.
        off = replay(label, None)
        self.assertEqual(_stream_hash(recs), _stream_hash(off),
                         "%s: ON-but-never-triggering must be "
                         "bit-identical to the OFF stream" % label)

    def _on_trigger_contract(self, label, recs):
        self._on_common_contract(label, recs)
        active = [r for r in recs if r["dbg"].get("ire") == 1]
        self.assertIn(label, TRIGGER_PIN_S,
                      "%s: triggered but has no measured pin" % label)
        if not active:
            self.fail(
                "%s (MUST-TRIGGER): no INROW maneuver ran -- the O1 "
                "bookkeeping rule must fire exactly one bounded "
                "maneuver (measured pin t=%.3f s)"
                % (label, TRIGGER_PIN_S[label]))
        # Exactly one contiguous maneuver (one per episode, no retry storm).
        idx = [i for i, r in enumerate(recs) if r["dbg"].get("ire") == 1]
        self.assertEqual(idx, list(range(idx[0], idx[0] + len(idx))),
                         "%s: the maneuver must be one contiguous block"
                         % label)
        # Bounded reverse on every active frame.
        for r in active:
            self.assertAlmostEqual(r["v"], -1.2,
                                   msg="%s: the breadcrumb is the bounded "
                                       "reverse speed" % label,
                                   delta=1e-9)
            self.assertLessEqual(abs(r["w"]), 1.6 + 1e-9,
                                 "%s: the breadcrumb rate is clamped to "
                                 "the spin budget" % label)
        # Budget (the abort frame's telemetry carries the consumption
        # counter: accumulate-then-abort lets it pass the cap by at most
        # one 10-Hz frame of reverse; the commanded frames themselves stay
        # strictly inside the cap).
        self.assertLessEqual(
            max(r["dbg"].get("ired", 0.0) for r in recs),
            20.0 + 1.2 * 0.11 + 1e-9,
            "%s: travel budget (cap + one frame of the consumption "
            "counter)" % label)
        self.assertLess(max(r["dbg"]["ired"] for r in active), 20.0,
                        "%s: no commanded frame reaches the travel cap"
                        % label)
        # One trigger per episode, latched.
        self.assertLessEqual(max(r["dbg"].get("iren", 0) for r in recs), 1,
                             "%s: one maneuver per episode" % label)
        self.assertEqual(min(r["dbg"]["iren"] for r in active), 1)
        # Release: the frame after the block hands back with the code
        # latched, and nothing re-activates.
        i = idx[-1]
        if i + 1 < len(recs):
            self.assertGreater(recs[i + 1]["dbg"]["irea"], 0,
                                "%s: the release code must be latched on "
                                "the frame after the maneuver" % label)
        for r in recs[idx[-1] + 1:]:
            self.assertNotEqual(r["dbg"].get("ire"), 1,
                                 "%s: no retry after release" % label)
        # Pin: first INROW frame at the measured deterministic time
        # (tolerance unchanged at +-0.5 s, never widened).
        t_pin = active[0]["t"]
        if abs(t_pin - TRIGGER_PIN_S[label]) > TRIGGER_PIN_TOL_S:
            self.fail(
                "%s: trigger at t=%.2f outside pin %.2f +/-%.1f s (rowok/"
                "sd/shw trace around the candidate: %s)"
                % (label, t_pin, TRIGGER_PIN_S[label], TRIGGER_PIN_TOL_S,
                   [(r["t"], r["dbg"].get("rowok"), r["dbg"].get("sd"),
                     r["dbg"].get("shw"), r["dbg"].get("rn"))
                    for r in recs if abs(r["t"] - TRIGGER_PIN_S[label])
                    <= 2.0][-12:]))
        # Up to the trigger the ON stream is bit-identical to OFF (the
        # escalation is inert before it fires).
        off = replay(label, None)
        i0 = idx[0]
        self.assertEqual(_stream_hash(recs[:i0]), _stream_hash(off[:i0]),
                         "%s: the pre-trigger stream must stay "
                         "bit-identical to OFF" % label)

    # -- per-fixture methods (generated) --------------------------------

    def _skip_if_missing(self, label):
        try:
            load_fixture(label)
        except FileNotFoundError as exc:
            self.skipTest(str(exc))

    def _run_off(self, label):
        self._skip_if_missing(label)
        self._off_contract(label)


# Generate one OFF + one ON test per fixture.  The ON variant constructs
# the escalation instance in the test body, so the RED state (class
# absent) fails with AttributeError exactly where the switch is built.
def _make_off(label):
    def test(self):
        self._run_off(label)
    return test


def _make_on(label):
    def test(self):
        self._skip_if_missing(label)
        esc = core.InRowRecoveryEscalation()
        recs = replay(label, esc)
        if label in MUST_TRIGGER:
            # A true in-row stall must SHOW the maneuver (O1: the
            # bookkeeping rule fires exactly one bounded maneuver).
            self._on_trigger_contract(label, recs)
        elif label in OPTIONAL_TRIGGER:
            # Class-A / contact context (O3): the deterministic replay
            # adjudicates the outcome -- a trigger is the allowed
            # positive effect (full safety contract + measured pin), a
            # no-trigger stays strict (0 triggers, bit-identical OFF).
            if any(r["dbg"].get("ire") == 1 for r in recs):
                self._on_trigger_contract(label, recs)
            else:
                self._on_no_trigger_contract(label, recs)
        else:
            self._on_no_trigger_contract(label, recs)
    return test


for _label in OFF_SIG:
    setattr(InRowRecoveryReplayTests,
             "test_off_%s" % _label, _make_off(_label))
    setattr(InRowRecoveryReplayTests,
             "test_on_%s" % _label, _make_on(_label))


if __name__ == "__main__":
    unittest.main(verbosity=2)
