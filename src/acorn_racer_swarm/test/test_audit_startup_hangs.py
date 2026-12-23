#!/usr/bin/env python3
"""Offline tests for test/audit_startup_hangs.py segmentation/classification.

Builds a synthetic results tree in a temp dir covering: swarm startup hangs
(1 cmd line + timeout, and 0 cmd lines with an open end), healthy swarm runs,
physics-crash runs (ODE + gz-1 death) that must NOT be counted as hangs,
environment noise (depth_image_converter death, exit 127) that must NOT be a
crash, a foreign-node ``cmd=(...)`` status line that must NOT count as racer
telemetry, template runs (no cmd telemetry: classified on the evaluator's
"first /cmd_vel received"), and a multi-run eval_run.log with ``=== Run N/M ===``
segments plus a container-creation preamble.

Run: python3 test/test_audit_startup_hangs.py  (or under pytest)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "test"))

import audit_startup_hangs as audit  # noqa: E402

SWARM_READY = ("[racer.py-8] [INFO] [1798024695.914814251] [acorn_racer_swarm]: "
               "Swarm racer ready (speed<=3.00 m/s, lidar range 12.0 m, "
               "filter 0.55, sheep_wait=True)")
OLD_SWARM_READY = ("[racer.py-8] [INFO] [1797892562.116690046] "
                   "[acorn_racer_swarm]: Wall-centreline racer ready "
                   "(speed<=3.00 m/s, lidar range 12.0 m, look 3.0 m)")
TEMPLATE_STARTED = ("[freespace_racer.py-8] [INFO] [1797975008.925504006] "
                   "[freespace_racer]: Freespace racer started "
                   "(max_speed=1.00 m/s, max_turn_rate=1.00 rad/s)")
CMD_LINE = ("[racer.py-8] [INFO] [1798024778.225219640] [acorn_racer_swarm]: "
            "cmd=(3.00, 0.00) pose=(0.00, 0.00, 0.00) dbg n=3393 L=0.83 "
            "R=0.83 k=0.0 kc=0.0 free=10.0 v=3.0 w=0.0 gs=1 shw=0 shsw=0 "
            "shc=0 shb=0 rec=0 rn=- rhold=- rb=- rc=- roy=- esc=- escx=- "
            "shd=- dist=0.0")
FOREIGN_CMD_LINE = ("[INFO] [1797997273.180702456] [standstill_capture]: "
                    "status: wall=43.9s clouds=0 frames=0 "
                    "cmd=(0.00, 0.00) odom=(nan, nan, nan) recording=True")
EVAL_STARTED = ("[gz-1] (2026-12-23 11:35:31.633) [info] "
                "[acorn_race_evaluator.cc:172] RaceEvaluator: "
                "first /cmd_vel received, timing started")
EVAL_FINISHED = ("[gz-1] (2026-12-23 11:38:54.874) [info] "
                 "[acorn_race_evaluator.cc:614] RaceEvaluator finished "
                 "(time_limit): elapsed=180.00 s, progress=409.44 / 780.00 m")
ODE_CRASH = ("[gz-1] ODE INTERNAL ERROR 1: assertion "
             '"aabbBound >= dMinIntExact && aabbBound < dMaxIntExact" '
             "failed in collide() [collision_space.cpp:460]")
GZ_DIED = ("[ERROR] [gz-1]: process has died [pid 39, exit code -6, "
           "cmd '/usr/bin/gz sim /tmp/acorn_race_track/field.sdf']")
DEPTH_NOISE = ("[ERROR] [depth_image_converter.py-6]: process has died "
               "[pid 44, exit code 127, cmd "
               "'/workspaces/x/install/depth_image_converter.py --ros-args']")
TIMEOUT = ("error: Command '['ros2', 'launch', 'acorn_maize_racer_gazebo', "
           "'acorn_race_eval.launch.py', 'sim_config:=/x/y_sim.yaml', "
           "'racer_package:=acorn_racer_swarm']' timed out after 660.0 seconds")
PRE_AMBLE = [
    " Container acorn-eval-x Creating ",
    " Container acorn-eval-x Created ",
]


def swarm_hang_segment():
    return [
        *PRE_AMBLE,
        "=== Run 1/1 ===",
        SWARM_READY,
        CMD_LINE,
        TIMEOUT,
    ]


def swarm_normal_segment():
    return [
        *PRE_AMBLE,
        "=== Run 1/1 ===",
        SWARM_READY,
        *(CMD_LINE for _ in range(3)),
        EVAL_STARTED,
        EVAL_FINISHED,
        "[INFO] [racer.py-8]: process has finished cleanly [pid 140]",
    ]


def swarm_crash_segment():
    return [
        *PRE_AMBLE,
        "=== Run 1/1 ===",
        SWARM_READY,
        *(CMD_LINE for _ in range(3)),
        ODE_CRASH,
        GZ_DIED,
    ]


def swarm_zero_cmd_open_segment():
    # A_practice180_v6.log shape: one cmd line, then the log just ends.
    return [
        SWARM_READY,
        CMD_LINE,
        "[gz-1] (2026-12-22 01:16:20.390) [debug] [ImuSensor.cc:150] IMU data "
        "for [acorn::base_footprint::imu] advertised on [/model/acorn/imu/data]",
    ]


def swarm_old_controller_segment():
    # Pre-swarm wall-centreline variant (same node name in logs).
    return [
        OLD_SWARM_READY,
        CMD_LINE,
        CMD_LINE,
        EVAL_STARTED,
        EVAL_FINISHED,
    ]


def template_ok_segment():
    return [
        TEMPLATE_STARTED,
        EVAL_STARTED,
        EVAL_FINISHED,
    ]


def template_hang_segment():
    return [
        TEMPLATE_STARTED,
        "[gz-1] (2026-12-22 21:31:09.047) [info] [acorn_race_evaluator.cc:172]"
        " something else entirely",
    ]


def template_crash_segment():
    return [
        TEMPLATE_STARTED,
        EVAL_STARTED,
        ODE_CRASH,
    ]


class AuditToolTests(unittest.TestCase):
    def _write_tree(self, root: Path) -> None:
        def put(rel, lines):
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")

        put("logs/swarm_hang.log", swarm_hang_segment())
        put("logs/swarm_normal.log", swarm_normal_segment())
        put("logs/swarm_crash.log", swarm_crash_segment())
        put("logs/swarm_zero_cmd.log", swarm_zero_cmd_open_segment())
        put("logs/swarm_old_controller.log", swarm_old_controller_segment())
        put("logs/template_ok.log", template_ok_segment())
        put("logs/template_hang.log", template_hang_segment())
        put("logs/template_crash.log", template_crash_segment())
        put(
            "logs/record_only.log",
            [FOREIGN_CMD_LINE] * 5 + ["[INFO] recording 12 frames"],
        )
        put(
            "evals/multi.log",
            [
                *PRE_AMBLE,
                "=== Run 1/3 ===",
                *swarm_normal_segment()[3:],  # skip preamble + own marker
                "=== Run 2/3 ===",
                SWARM_READY,
                CMD_LINE,
                TIMEOUT,
                "=== Run 3/3 ===",
                TEMPLATE_STARTED,
                ODE_CRASH,
                GZ_DIED,
            ],
        )

    def _audit(self, root: Path):
        segments = audit.audit_tree(root)
        return segments, audit.summarize(segments)

    def test_segmentation_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tree(root)
            segments = audit.audit_tree(root)
            labels = {(s.file, s.label) for s in segments}
            # marker file splits into preamble + 1/1
            self.assertIn(("logs/swarm_hang.log", "preamble"), labels)
            self.assertIn(("logs/swarm_hang.log", "1/1"), labels)
            # multi-run file splits into 3 runs + preamble
            for label in ("preamble", "1/3", "2/3", "3/3"):
                self.assertIn(("evals/multi.log", label), labels)
            # marker-free files are single whole-file segments
            self.assertIn(("logs/swarm_zero_cmd.log", "whole-file"), labels)
            self.assertIn(("logs/record_only.log", "whole-file"), labels)
            preambles = [s for s in segments if s.label == "preamble"]
            self.assertEqual(len(preambles), 4)  # 3 swarm singles + multi
            for seg in preambles:
                self.assertEqual(seg.controller, "none")
                self.assertEqual(seg.cmd_lines, 0)

    def test_swarm_hang_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tree(root)
            segments, summary = self._audit(root)
            by = summary["by_controller"]
            self.assertEqual(by["swarm"]["runs"], 7)  # 5 single + 2 in multi
            self.assertEqual(by["swarm"]["startup_hang"], 3)
            self.assertEqual(by["swarm"]["physics_crash"], 1)
            self.assertEqual(by["swarm"]["finished"], 3)
            self.assertEqual(by["swarm"]["cmd_lines_total"] > 0, True)
            hangs = {h["file"] for h in summary["hangs"] if h["controller"] == "swarm"}
            self.assertEqual(
                hangs,
                {
                    "logs/swarm_hang.log",
                    "logs/swarm_zero_cmd.log",
                    "evals/multi.log",
                },
            )

    def test_crash_is_not_a_hang_and_noise_is_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tree(root)
            segments, _ = self._audit(root)
            crash = next(
                s for s in segments
                if s.file == "logs/swarm_crash.log" and s.label == "1/1"
            )
            self.assertTrue(crash.physics_crash)
            self.assertFalse(crash.startup_hang)
            self.assertEqual(crash.end_reason, "physics_crash")
            # depth_image_converter death (exit 127) is environment noise:
            noise = next(
                s for s in segments
                if s.file == "logs/swarm_normal.log" and s.label == "1/1"
            )
            self.assertFalse(noise.physics_crash)
            self.assertTrue(noise.startup_hang is False)
            self.assertEqual(noise.end_reason, "finished")

    def test_template_has_no_cmd_telemetry_and_own_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tree(root)
            _, summary = self._audit(root)
            by = summary["by_controller"]
            # template_ok + template_hang + template_crash + multi.log 3/3
            self.assertEqual(by["template"]["runs"], 4)
            self.assertEqual(by["template"]["startup_hang"], 1)
            self.assertEqual(by["template"]["physics_crash"], 2)
            self.assertEqual(by["template"]["cmd_lines_total"], 0)
            # hang list contains the template hang and no template crash
            t_hangs = [h for h in summary["hangs"] if h["controller"] == "template"]
            self.assertEqual([h["file"] for h in t_hangs], ["logs/template_hang.log"])

    def test_foreign_node_cmd_line_does_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True)
            (root / "logs" / "record_only.log").write_text(
                "\n".join([FOREIGN_CMD_LINE] * 5) + "\n"
            )
            segments = audit.audit_tree(root)
            (seg,) = segments
            self.assertEqual(seg.controller, "none")
            self.assertEqual(seg.cmd_lines, 0)

    def test_max_cmd_threshold_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True)
            lines = ["=== Run 1/1 ===", SWARM_READY,
                     *(CMD_LINE for _ in range(5)), TIMEOUT]
            (root / "logs" / "many_cmd.log").write_text("\n".join(lines) + "\n")
            segments = audit.audit_tree(root, max_cmd=2)
            (seg,) = segments
            self.assertEqual(seg.cmd_lines, 5)
            self.assertFalse(seg.startup_hang)  # > max_cmd: not a hang
            audit.audit_tree(root, max_cmd=10)
            segments = audit.audit_tree(root, max_cmd=10)
            (seg,) = segments
            self.assertTrue(seg.startup_hang)

    def test_old_wall_centreline_variant_counts_as_swarm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tree(root)
            _, summary = self._audit(root)
            # swarm runs: hang, normal, crash, zero_cmd, old_controller,
            # multi 1/3, multi 2/3 = 7
            self.assertEqual(summary["by_controller"]["swarm"]["runs"], 7)

    def test_missing_root_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                audit.audit_tree(Path(tmp) / "does_not_exist")

    def test_main_cli_writes_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            self._write_tree(root)
            report = Path(tmp) / "report.json"
            rc = audit.main([str(root), "--report", str(report)])
            self.assertEqual(rc, 0)
            data = json.loads(report.read_text())
            # 7 swarm + 4 template + 1 controller-less run
            self.assertEqual(data["total_runs"], 12)
            self.assertEqual(len(data["hangs"]), 4)  # 3 swarm + 1 template

    def test_main_cli_missing_root_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = audit.main([str(Path(tmp) / "nope")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
