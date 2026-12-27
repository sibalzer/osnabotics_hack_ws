#!/usr/bin/env python3
"""Part-A characterization runner.

Pins the behaviour of the pinned controller (see make_harness.py /
COVERAGE.md) and runs the six bit-exact checks -- every tool once in
PINNED mode (replay of the pinned harness core) and once in --LIVE
mode (replay of the current worktree core, i.e. the refactored code):

  v1       replay_reference.py     issued (v, w) commands, 4 captures
  v2       replay_reference_v2.py  per frame: commands + last_debug (keys,
                                   order, float bits) + flags + regime pair
  synthetic synthetic_scenarios.py 10 deterministic gap-covering scenarios

The live checks are the guard against a broken refactor: pinned mode alone
would stay green even if behavior.py/core.py regressed, because it only
replays the pinned harness code.

Fast mode (ACORN_CHAR_FAST=1) skips the six replays (~240 s total) and
only verifies the pins, references and tool files.  The replays run as
subprocesses with the single-threaded determinism env, exactly like the
tools are run standalone.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Pins (see make_harness.py / temp/harness/manifest.txt / COVERAGE.md)
# ---------------------------------------------------------------------------

EXPECTED_HARNESS = {
    "commit": "3e6dae6cc31f883318dfabd3695549422c1a65ee",
    "files": {
        "scripts/core.py": "217bcf358ddc1309d1f33ac764e1415750a4eff8",
        "scripts/behavior.py": "4c166c8a208861907d9884dde26edfedaae040e2",
        "scripts/racer.py": "edc2df01b395d210f7a7e803bea5109ba258e0ce",
        "test/debug/replay_capture.py": "5e34b6415d01dab953ed3891ad8a9baf12e4b2e2",
    },
}

# name -> (expected top-level keys, n_frames/n_commands, per-frame counts)
CAPTURES = ("clouds_900.npz", "clouds_1000.npz",
            "clouds_run07.npz", "clouds_run11.npz")
SCENARIOS = (
    "S1_sheep_latch_release", "S2_sheep_timeout_cooldown",
    "S3_hold_end_long", "S4_hold_end_early_start_fence",
    "S5_rear_abort_streak_spin", "S6_spin_cancel_via_gap",
    "S7_orbit_stuck_chord", "S8_orbit_yaw_multiscale",
    "S9_empty_cloud_fallback", "S10_hold_cancel_via_gap",
)
PER_CAPTURE = {"clouds_900.npz": 251, "clouds_1000.npz": 362,
              "clouds_run07.npz": 962, "clouds_run11.npz": 989}
TOTAL_V1 = 2564
TOTAL_V2 = 2564
TOTAL_SYN = 1063

_FAST = os.environ.get("ACORN_CHAR_FAST") == "1"


def _load(ref_name: str) -> dict:
    path = _HERE / ref_name
    if not path.is_file():
        raise AssertionError("reference missing: %s" % path)
    return json.loads(path.read_text())


class CharacterizationTests(unittest.TestCase):
    # -- pins ---------------------------------------------------------------

    def test_harness_pins(self):
        for ref_name in ("replay_reference_v2.json", "synthetic_reference.json"):
            ref = _load(ref_name)
            got = ref.get("generated", {}).get("harness")
            self.assertEqual(
                got, EXPECTED_HARNESS,
                "%s: generated.harness != expected pins:\n got %r\nwant %r"
                % (ref_name, got, EXPECTED_HARNESS))
        # The v1 reference predates the harness pin (generated at 7443d8a);
        # its pin is the sha256 of each capture file.
        v1 = _load("replay_reference.json")
        self.assertEqual(len(v1.get("captures", [])), 4)
        for c in v1["captures"]:
            self.assertIn("sha256", c, "v1 capture entry missing sha256")
        man = _HERE / "temp/harness/manifest.txt"
        if not man.is_file():
            self.skipTest("temp/harness/manifest.txt absent (fresh clone?); "
                          "the reference generated-blocks still pin the harness")
        lines = man.read_text().splitlines()
        self.assertEqual(
            lines[0], "harness commit: %s" % EXPECTED_HARNESS["commit"],
            "manifest commit line changed")
        for line in lines[1:]:
            if not line.strip():
                continue
            sha256, blob, path = line.split()
            self.assertEqual(
                blob, "blob:%s" % EXPECTED_HARNESS["files"][path],
                "manifest blob for %s changed" % path)
            actual = (man.parent / path).read_bytes()
            import hashlib
            self.assertEqual(hashlib.sha256(actual).hexdigest(), sha256,
                              "harness file %s does not hash to the manifest"
                              % path)
        self.assertEqual(set(EXPECTED_HARNESS["files"]),
                         {l.split()[-1] for l in lines[1:] if l.strip()})

    # -- reference integrity (cheap; full pinning is the checks below) -------

    def test_v1_reference_integrity(self):
        ref = _load("replay_reference.json")
        self.assertEqual(ref.get("schema"), 1)
        self.assertEqual(ref.get("n_commands"), TOTAL_V1)
        caps = ref.get("captures", [])
        self.assertEqual([c.get("name") for c in caps], list(CAPTURES))
        self.assertEqual({c["name"]: c["n_frames"] for c in caps}, PER_CAPTURE)
        for c in caps:
            for key in ("sha256", "t0", "t1", "path_distance_end"):
                self.assertIn(key, c, "capture entry missing %r" % key)
        cmds = ref.get("commands", [])
        self.assertEqual(len(cmds), TOTAL_V1)
        for i, cmd in enumerate(cmds):
            self.assertEqual(len(cmd), 2,
                             "command %d is not a (v, w) hex pair" % i)

    def test_v2_reference_integrity(self):
        ref = _load("replay_reference_v2.json")
        self.assertEqual(ref.get("schema"), 2)
        self.assertEqual(ref.get("n_frames"), TOTAL_V2)
        frames = ref.get("frames", [])
        self.assertEqual(len(frames), TOTAL_V2)
        seen: list = []
        per_cap: dict = {}
        for i, rec in enumerate(frames):
            for key in ("cap", "i", "t", "pd", "cmd", "empty", "rebound",
                        "no_cloud", "regime", "debug"):
                self.assertIn(key, rec, "frame %d missing %r" % (i, key))
            self.assertEqual(len(rec["cmd"]), 2)
            self.assertIsInstance(rec["debug"], list)
            cap = rec["cap"]
            if cap not in per_cap:
                per_cap[cap] = []
                seen.append(cap)
            per_cap[cap].append(rec["i"])
        self.assertEqual(seen, list(CAPTURES), "capture order changed")
        self.assertEqual(per_cap,
                         {c: list(range(n)) for c, n in PER_CAPTURE.items()},
                         "per-capture frame indices changed")

    def test_synthetic_reference_integrity(self):
        ref = _load("synthetic_reference.json")
        self.assertEqual(ref.get("schema"), 2)
        self.assertEqual(ref.get("n_frames"), TOTAL_SYN)
        frames = ref.get("frames", {})
        self.assertEqual(tuple(frames), SCENARIOS)
        self.assertEqual(set(ref.get("scenarios", {})), set(SCENARIOS))
        n = 0
        for scen, recs in frames.items():
            self.assertGreater(len(recs), 0, "%s has no frames" % scen)
            self.assertEqual(ref["scenarios"][scen]["n_frames"], len(recs))
            for i, rec in enumerate(recs):
                for key in ("cap", "i", "t", "pd", "cmd", "empty", "rebound",
                            "no_cloud", "regime", "debug"):
                    self.assertIn(key, rec, "%s[%d] missing %r"
                                  % (scen, i, key))
                self.assertEqual(rec["cap"], scen)
                n += 1
        self.assertEqual(n, TOTAL_SYN)
        self.assertEqual(
            ref.get("generated", {}).get("tool"),
            "test/characterization/synthetic_scenarios.py")

    # -- the six bit-exact checks: pinned + live (skipped in fast mode) ----

    def _run_tool(self, tool: str, extra_args: tuple = (),
                  timeout: int = 900):
        env = dict(os.environ)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS"):
            env.setdefault(key, "1")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, str(_HERE / tool), *extra_args],
            cwd=str(_HERE), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = (proc.stdout or "").strip().splitlines()
        tail = tail[-25:] if tail else []
        self.assertEqual(
            proc.returncode, 0,
            "%s exited %d:\n%s" % (tool, proc.returncode, "\n".join(tail)))
        self.assertIn("PASS", proc.stdout or "",
                      "%s: no PASS marker in output:\n%s"
                      % (tool, "\n".join(tail)))
        return proc.stdout or ""

    def test_v1_check_commands(self):
        if _FAST:
            self.skipTest("ACORN_CHAR_FAST=1: skipping the v1 command replay")
        self._run_tool("replay_reference.py")

    def test_v2_check_commands_debug_regime(self):
        if _FAST:
            self.skipTest("ACORN_CHAR_FAST=1: skipping the v2 per-frame replay")
        out = self._run_tool("replay_reference_v2.py")
        self.assertIn("PASS: %d/%d frames bit-exact" % (TOTAL_V2, TOTAL_V2),
                      out)

    def test_synthetic_check_scenarios(self):
        if _FAST:
            self.skipTest("ACORN_CHAR_FAST=1: skipping the scenario replay")
        out = self._run_tool("synthetic_scenarios.py")
        self.assertIn("PASS: %d/%d scenario frames bit-exact"
                      % (TOTAL_SYN, TOTAL_SYN), out)

    # -- the live checks: current worktree core vs the same references -----
    # (the guard that keeps this suite red if the refactor regresses)

    def test_v1_check_commands_live(self):
        if _FAST:
            self.skipTest(
                "ACORN_CHAR_FAST=1: skipping the v1 live command replay")
        out = self._run_tool("replay_reference.py", ("--live",))
        self.assertIn("PASS: %d/%d commands bit-exact" % (TOTAL_V1, TOTAL_V1),
                      out)

    def test_v2_check_commands_debug_regime_live(self):
        if _FAST:
            self.skipTest(
                "ACORN_CHAR_FAST=1: skipping the v2 live per-frame replay")
        out = self._run_tool("replay_reference_v2.py", ("--live",))
        self.assertIn("PASS: %d/%d frames bit-exact" % (TOTAL_V2, TOTAL_V2),
                      out)

    def test_synthetic_check_scenarios_live(self):
        if _FAST:
            self.skipTest(
                "ACORN_CHAR_FAST=1: skipping the scenario live replay")
        out = self._run_tool("synthetic_scenarios.py", ("--live",))
        self.assertIn("PASS: %d/%d scenario frames bit-exact"
                      % (TOTAL_SYN, TOTAL_SYN), out)


def main() -> None:
    """Standalone entry point: ``python3 test_characterization.py``."""
    unittest.main(module=__name__, verbosity=2)


if __name__ == "__main__":
    main()
