#!/usr/bin/env python3
"""Offline tests for test/run_eval_resumable.py (no docker, no ROS).

Covers: report validity rules, skip/resume semantics (incl. legacy flat
``run_<N>.json`` series and mixed flat/nested final counts), retries and
attempt logging (timeout / no_report / exit_code / physics_crash reasons,
retained full logs and parsed crash metadata), live crash fast-abort with
own-container cleanup, per-run report dirs and materialized single-run
configs, dry-run docker command shape (fresh
``docker compose run --rm sim`` per attempt, unique ``--name``,
``--skip-build`` evaluator invocation), timeout override, live status
metadata lifecycle (``live_status.json``), and the final
count check.

Run: python3 test/test_run_eval_resumable.py  (or under pytest)
"""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "test"))
import run_eval_resumable as rer

VALID_REPORT = {"score": 123.0, "progress_m": 10.0, "elapsed_time": 30.0}
NAME_RE = r"^acorn-eval-acorn_racer_swarm-r\d{2}-a\d-\d{8}T\d{6}$"


def find_index(cmd):
    """Batch run index addressed by the single-run config inside cmd."""
    match = re.search(r"single_configs/run_(\d{2})\.json", " ".join(cmd))
    assert match is not None, f"no single-run config in cmd: {' '.join(cmd)}"
    return int(match.group(1))


class FakeAttemptFn:
    """Stands in for rer.run_docker_attempt to simulate attempt outcomes.

    ``behavior`` maps a run index (or ``"default"``) to
    callable(attempt_no) -> (report, status, exit_code); the report is
    written to the per-run dir whenever it is not None.
    """

    def __init__(self, behavior, report_dir):
        self.behavior = behavior
        self.report_dir = Path(report_dir)
        self.calls = []

    def __call__(self, cmd, timeout, container, index=None, attempt=None,
                 report_dir=None, report_ok=None):
        if index is None:
            index = find_index(cmd)
        attempt_no = sum(1 for c in self.calls if c["index"] == index) + 1
        self.calls.append({"cmd": cmd, "timeout": timeout,
                           "container": container, "index": index,
                           "attempt": attempt, "report_ok": report_ok is not None})
        behavior = self.behavior.get(
            index, self.behavior.get("default", lambda a: (None, "ok", 0)))
        report, status, exit_code = behavior(attempt_no)
        if report is not None:
            path = rer.run_report_path(self.report_dir, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report))
        return rer.AttemptResult(status, exit_code, 1.25, container,
                                  "fake container log tail")


class LiveStatusSpy:
    """Records every live_status payload (and keeps the file in sync)."""

    def __init__(self):
        self.payloads = []
        self._original = rer.write_live_status

    def __enter__(self):
        def spy(report_dir, payload):
            self.payloads.append(payload)
            self._original(report_dir, payload)

        rer.write_live_status = spy
        return self

    def __exit__(self, *exc):
        rer.write_live_status = self._original


class RunEvalResumableTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.compose = self.ws / "docker-compose.yml"
        self.compose.write_text("services:\n  sim: {}\n", encoding="utf-8")
        self.report_dir = self.ws / "results"

    def tearDown(self):
        self._tmp.cleanup()

    def make_runs(self, n, seed_base=1):
        return [{"seed": seed_base + i, "label": f"lab{i + 1}"}
                for i in range(n)]

    def run_batch_quiet(self, runs, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return rer.run_batch(
                runs, self.report_dir, package="acorn_racer_swarm",
                workspace=self.ws, compose_file=self.compose,
                project_name="testproj", **kwargs)

    def pre_write_valid(self, indices):
        for i in indices:
            path = rer.run_report_path(self.report_dir, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(VALID_REPORT))

    def pre_write_valid_flat(self, indices):
        for i in indices:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            (self.report_dir / f"run_{i}.json").write_text(
                json.dumps(VALID_REPORT))

    def read_attempts(self):
        log = self.report_dir / "eval_attempts.jsonl"
        if not log.is_file():
            return []
        return [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]

    # -- report validity ----------------------------------------------------
    def test_report_is_valid_rules(self):
        path = rer.run_report_path(self.report_dir, 1)
        self.assertFalse(rer.report_is_valid(path))
        path.parent.mkdir(parents=True)
        for content in ("not json", json.dumps({"progress_m": 1.0}),
                        json.dumps([1, 2]), json.dumps("str")):
            with self.subTest(content=content[:12]):
                path.write_text(content)
                self.assertFalse(rer.report_is_valid(path))
        path.write_text(json.dumps(VALID_REPORT))
        self.assertTrue(rer.report_is_valid(path))

    # -- skip / resume --------------------------------------------------------
    def test_existing_valid_reports_are_skipped(self):
        runs = self.make_runs(3)
        self.pre_write_valid([1, 2])
        fake = FakeAttemptFn({"default": lambda a: (VALID_REPORT, "ok", 0)},
                             self.report_dir)
        valid, missing, planned, interrupted = self.run_batch_quiet(
            runs, attempt_fn=fake)
        self.assertEqual(valid, [1, 2, 3])
        self.assertEqual(missing, [])
        self.assertFalse(interrupted)
        self.assertEqual([c["index"] for c in fake.calls], [3])

    def test_resumable_after_interruption(self):
        runs = self.make_runs(3)
        first = FakeAttemptFn({
            1: lambda a: (VALID_REPORT, "ok", 0),
            2: lambda a: (VALID_REPORT, "ok", 0),
            3: lambda a: (None, "error", 1),
        }, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=first)
        self.assertEqual(valid, [1, 2])
        self.assertEqual(missing, [3])
        self.assertEqual(len(first.calls), 5)  # 1 + 1 + 3 attempts
        second = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=second)
        self.assertEqual(valid, [1, 2, 3])
        self.assertEqual(missing, [])
        self.assertEqual([c["index"] for c in second.calls], [3])

    def test_invalid_report_is_retried(self):
        runs = self.make_runs(1)
        path = rer.run_report_path(self.report_dir, 1)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"progress_m": 1.0}))  # invalid: no score
        fake = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(valid, [1])
        self.assertEqual(missing, [])
        self.assertEqual(len(fake.calls), 1)

    # -- legacy flat layout -----------------------------------------------------
    def test_flat_existing_report_is_skipped(self):
        runs = self.make_runs(3)
        self.pre_write_valid_flat([1, 2])
        fake = FakeAttemptFn({"default": lambda a: (VALID_REPORT, "ok", 0)},
                             self.report_dir)
        valid, missing, planned, interrupted = self.run_batch_quiet(
            runs, attempt_fn=fake)
        self.assertEqual(valid, [1, 2, 3])
        self.assertEqual(missing, [])
        self.assertFalse(interrupted)
        self.assertEqual([c["index"] for c in fake.calls], [3])
        # skipped flat runs get no new nested per-run dirs
        self.assertFalse((self.report_dir / "run_01").exists())
        self.assertFalse((self.report_dir / "run_02").exists())

    def test_mixed_flat_and_nested_count(self):
        runs = self.make_runs(3)
        self.pre_write_valid_flat([1])   # legacy flat
        self.pre_write_valid([2])        # new nested
        fake = FakeAttemptFn({"default": lambda a: (VALID_REPORT, "ok", 0)},
                             self.report_dir)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            valid, missing, _, _ = rer.run_batch(
                runs, self.report_dir, package="acorn_racer_swarm",
                workspace=self.ws, compose_file=self.compose,
                project_name="testproj", attempt_fn=fake)
        self.assertEqual(valid, [1, 2, 3])
        self.assertEqual(missing, [])
        self.assertIn("Final check: 3/3 run reports present and valid",
                      buffer.getvalue())
        self.assertEqual([c["index"] for c in fake.calls], [3])

    def test_invalid_flat_report_is_retried(self):
        runs = self.make_runs(1)
        flat = self.report_dir / "run_1.json"
        flat.parent.mkdir(parents=True, exist_ok=True)
        flat.write_text(json.dumps({"progress_m": 1.0}))  # invalid: no score
        fake = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(valid, [1])
        self.assertEqual(missing, [])
        self.assertEqual(len(fake.calls), 1)
        # retry result lands in the new nested layout; flat file untouched
        self.assertTrue(rer.report_is_valid(
            self.report_dir / "run_01" / "run_1.json"))
        self.assertEqual(json.loads(flat.read_text(encoding="utf-8")),
                         {"progress_m": 1.0})

    # -- live crash monitoring (real run_docker_attempt, local fake process) ----

    def local_cmd(self, body, exit_code=0):
        """Local stand-in for the container: a python process printing lines."""
        script = "import sys, time\n" + body + f"\nsys.exit({exit_code})\n"
        return [sys.executable, "-c", script]

    def test_crash_line_detection(self):
        self.assertTrue(rer.is_physics_crash_line(
            "[ERROR] [gz-1]: process has died"))
        self.assertTrue(rer.is_physics_crash_line(
            "blah ODE INTERNAL ERROR: bad state blah"))
        self.assertFalse(rer.is_physics_crash_line(
            "[ERROR] [depth_image_converter.py-6]: process has died"))
        self.assertFalse(rer.is_physics_crash_line(
            "[ERROR] [gz-sim2]: process has died"))

    def test_crash_marker_fast_aborts_with_own_cleanup(self):
        body = (
            "print('line before', flush=True)\n"
            "print('[ERROR] [gz-1]: process has died', flush=True)\n"
            "time.sleep(30)\n"
            "print('AFTER-CRASH (must not appear)', flush=True)\n"
        )
        calls = []
        result = rer.run_docker_attempt(
            self.local_cmd(body), 300, "own-container", index=1, attempt=1,
            report_dir=self.report_dir, report_ok=lambda: False,
            cleanup_fn=calls.append)
        self.assertEqual(result.status, "physics_crash")
        # crash-path force-remove + idempotent final safety net, own container only
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(name == "own-container" for name in calls))
        self.assertLess(result.elapsed_s, 5.0)  # fast abort, not the 30 s sleep
        log = Path(result.log_path)
        self.assertTrue(log.is_file())
        self.assertEqual(log.parent, self.report_dir / "logs")
        self.assertRegex(log.name, r"^run_01_attempt_1_\d{8}T\d{9}Z\.log$")
        text = log.read_text(encoding="utf-8")
        self.assertIn("line before", text)
        self.assertIn("[ERROR] [gz-1]: process has died", text)
        self.assertNotIn("AFTER-CRASH", text)  # process was stopped
        self.assertIn(result.log_tail, text)  # tail comes from the full log

    def test_depth_image_converter_death_not_crash(self):
        body = (
            "print('[ERROR] [depth_image_converter.py-6]: process has died', flush=True)\n"
            "time.sleep(0.2)\n"
            "print('still running', flush=True)\n"
            "print('done', flush=True)\n"
        )
        calls = []
        result = rer.run_docker_attempt(
            self.local_cmd(body), 60, "conv-container", index=2, attempt=1,
            report_dir=self.report_dir, report_ok=lambda: False,
            cleanup_fn=calls.append)
        self.assertEqual(result.status, "ok")  # ran to completion, no abort
        text = Path(result.log_path).read_text(encoding="utf-8")
        self.assertIn("done", text)
        self.assertEqual(calls, ["conv-container"])  # final safety net only

    def test_valid_report_suppresses_crash_abort(self):
        body = (
            "print('before', flush=True)\n"
            "print('[ERROR] [gz-1]: process has died', flush=True)\n"
            "time.sleep(0.3)\n"
            "print('after-crash (proves no abort)', flush=True)\n"
        )
        calls = []
        result = rer.run_docker_attempt(
            self.local_cmd(body), 60, "suppressed", index=1, attempt=2,
            report_dir=self.report_dir, report_ok=lambda: True,
            cleanup_fn=calls.append)
        self.assertEqual(result.status, "ok")
        text = Path(result.log_path).read_text(encoding="utf-8")
        self.assertIn("after-crash (proves no abort)", text)
        self.assertEqual(calls, ["suppressed"])  # no crash-path cleanup

    def test_ode_crash_full_log_and_metadata(self):
        body = (
            "print('[12:00:00.000] [INFO] [gz-sim1]: RaceEvaluator: ready', flush=True)\n"
            "print('[12:00:02.500] [INFO] [gz-sim1]: RaceEvaluator: first "
            "/cmd_vel received, timing started', flush=True)\n"
            "print('[12:00:05.000] [INFO] [gz-sim1]: RaceEvaluator: touched "
            "maize maize_12', flush=True)\n"
            "print('[12:00:10.250] [ERROR] [gz-1]: ODE INTERNAL ERROR: bad "
            "joint state', flush=True)\n"
            "time.sleep(30)\n"
        )
        result = rer.run_docker_attempt(
            self.local_cmd(body), 300, "ode-container", index=3, attempt=1,
            report_dir=self.report_dir, report_ok=lambda: False,
            cleanup_fn=lambda name: None)
        self.assertEqual(result.status, "physics_crash")
        text = Path(result.log_path).read_text(encoding="utf-8")
        meta = rer.parse_crash_metadata(text)
        self.assertTrue(meta["physics_crash"])
        self.assertEqual(meta["crash_elapsed_s"], 7.75)  # 10.250 - 2.500
        self.assertEqual(meta["crash_wall_time"], "12:00:10.250")
        self.assertIsNone(meta["crash_progress_m"])  # no dist= in log
        self.assertIsNone(meta["crash_score"])      # no finished line
        self.assertTrue(meta["crash_after_maize_touch"])
        self.assertEqual(meta["crash_maize_touched"], "maize_12")

    def test_crash_metadata_epoch_timestamps_progress_and_score(self):
        text = (
            "[INFO] [1735283402.500] [RaceEvaluator]: first /cmd_vel received, "
            "timing started\n"
            "[INFO] [1735283405.000] [acorn_racer_swarm]: cmd=(1.00, 0.00) "
            "dist=12.3\n"
            "[INFO] [1735283407.750] [acorn_racer_swarm]: cmd=(0.50, 0.10) "
            "dist=18.9\n"
            "[1735283409.100] [ERROR] [gz-1]: process has died\n"
        )
        meta = rer.parse_crash_metadata(text)
        self.assertTrue(meta["physics_crash"])
        self.assertEqual(meta["crash_elapsed_s"], 6.6)  # 409.100 - 402.500
        self.assertEqual(meta["crash_progress_m"], 18.9)  # last dist= pre-crash
        self.assertFalse(meta["crash_after_maize_touch"])
        self.assertIsNone(meta["crash_score"])
        self.assertIsNotNone(meta["crash_wall_time"])
        # Real Gazebo server format (date-time in parentheses) must parse too.
        gz_log = (
            "[gz-1] (2026-12-22 20:03:37.761) [info] "
            "[acorn_race_evaluator.cc:172] RaceEvaluator: first /cmd_vel "
            "received, timing started\n"
            "[gz-1] (2026-12-22 20:04:15.240) [info] "
            "[acorn_race_evaluator.cc:422] RaceEvaluator: touched maize "
            "border_plant_00000\n"
            "[gz-1] ODE INTERNAL ERROR 1: assertion failed\n")
        gmeta = rer.parse_crash_metadata(gz_log, status="physics_crash")
        self.assertAlmostEqual(gmeta["crash_elapsed_s"], 37.479, places=3)
        self.assertEqual(gmeta["crash_wall_time"], "20:04:15.240")
        self.assertTrue(gmeta["crash_after_maize_touch"])
        self.assertEqual(gmeta["crash_maize_touched"], "border_plant_00000")
        self.assertIsNone(gmeta["crash_score"])
        # Mixed timestamp kinds: an epoch ROS launch line must not hide the
        # last Gazebo wall-clock event before the crash (real template logs
        # interleave acorn_drive_node/parameter_bridge epoch lines).
        mixed = (
            "[gz-1] (2026-12-22 22:13:27.911) [info] RaceEvaluator: first "
            "/cmd_vel received, timing started\n"
            "[acorn_drive_node-5] [INFO] [1797977613.927638506] "
            "[acorn_drive_node]: AcornDifferentialDriver started\n"
            "[gz-1] (2026-12-22 22:13:33.897) [debug] [ImuSensor.cc:150] IMU\n"
            "[parameter_bridge-4] [INFO] [1797977613.948367217] bridge\n"
            "[gz-1] ODE INTERNAL ERROR 1: assertion failed\n")
        mmeta = rer.parse_crash_metadata(mixed, status="physics_crash")
        self.assertAlmostEqual(mmeta["crash_elapsed_s"], 5.986, places=3)
        self.assertEqual(mmeta["crash_wall_time"], "22:13:33.897")
        self.assertFalse(mmeta["crash_after_maize_touch"])
        self.assertIsNone(mmeta["crash_score"])
        # score is only taken when the evaluator "finished" line precedes crash
        with_score = text.replace(
            "[1735283409.100] [ERROR] [gz-1]: process has died",
            "[INFO] [1735283408.000] [gz-sim1]: RaceEvaluator finished "
            "(time_limit): elapsed=6.00 s, progress=18.90 / 500.00 m, "
            "score=123.45, penalty=0.00\n"
            "[1735283409.100] [ERROR] [gz-1]: process has died")
        self.assertEqual(
            rer.parse_crash_metadata(with_score)["crash_score"], 123.45)

    def test_physics_crash_reason_in_attempts_log(self):
        runs = self.make_runs(1)
        body = (
            "print('ODE INTERNAL ERROR: boom', flush=True)\n"
            "time.sleep(30)\n"
        )
        calls = []
        # real attempt runner / real run_batch, but the docker command is
        # swapped for a local fake process (no real docker in tests)
        def local_attempt(cmd, timeout, container, **kwargs):
            return rer.run_docker_attempt(
                self.local_cmd(body), timeout, container,
                cleanup_fn=calls.append, **kwargs)

        valid, missing, _, _ = self.run_batch_quiet(
            runs, attempt_fn=local_attempt, retry_delay=0.0)
        self.assertEqual(valid, [])
        self.assertEqual(missing, [1])
        self.assertEqual(len(calls), 6)  # 3 attempts x 2 (crash + safety net)
        self.assertTrue(all(name.startswith("acorn-eval-") for name in calls))
        recs = self.read_attempts()
        self.assertEqual(len(recs), 3)  # 3 attempts, each fast-aborts
        for rec in recs:
            with self.subTest(attempt=rec["attempt"]):
                self.assertEqual(rec["reason"], "physics_crash")
                self.assertEqual(rec["status"], "physics_crash")
                self.assertIsNotNone(rec["log_path"])
                self.assertTrue(Path(rec["log_path"]).is_file())
                self.assertTrue(rec["crash"]["physics_crash"])
                self.assertIsNone(rec["crash"]["crash_elapsed_s"])
                self.assertFalse(rec["crash"]["crash_after_maize_touch"])
        log_names = {Path(r["log_path"]).name for r in recs}
        self.assertEqual(len(log_names), 3)  # unique even within invocation

    def test_success_attempt_full_log_saved(self):
        body = (
            "print('alpha', flush=True)\n"
            "print('beta', flush=True)\n"
        )
        result = rer.run_docker_attempt(
            self.local_cmd(body), 60, "ok-container", index=1, attempt=1,
            report_dir=self.report_dir, report_ok=lambda: False,
            cleanup_fn=lambda name: None)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.exit_code, 0)
        text = Path(result.log_path).read_text(encoding="utf-8")
        self.assertIn("alpha", text)
        self.assertIn("beta", text)
        self.assertFalse(rer.parse_crash_metadata(text)["physics_crash"])

    # -- retries / attempts log ------------------------------------------------
    def test_missing_report_retried_until_success(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn({
            "default": lambda a: (VALID_REPORT, "ok", 0) if a >= 2
                                  else (None, "error", 1),
        }, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(valid, [1])
        self.assertEqual(missing, [])
        self.assertEqual(len(fake.calls), 2)
        recs = self.read_attempts()
        self.assertEqual(len(recs), 1)  # only the failed attempt is logged
        rec = recs[0]
        self.assertEqual(rec["reason"], "exit_code")
        self.assertEqual(rec["exit_code"], 1)
        self.assertEqual(rec["run"], 1)
        self.assertEqual(rec["attempt"], 1)
        self.assertEqual(rec["label"], "lab1")
        self.assertEqual(rec["elapsed_s"], 1.25)
        self.assertTrue(rec["log_tail"].endswith("fake container log tail"))
        self.assertTrue(rec["container"].startswith("acorn-eval-"))
        self.assertIn("ts", rec)

    def test_all_attempts_fail_lists_missing(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn({"default": lambda a: (None, "error", 7)},
                             self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(valid, [])
        self.assertEqual(missing, [1])
        self.assertEqual(len(fake.calls), 3)  # 3 attempts, then give up
        recs = self.read_attempts()
        self.assertEqual([r["attempt"] for r in recs], [1, 2, 3])
        self.assertTrue(all(r["reason"] == "exit_code" and
                            r["exit_code"] == 7 for r in recs))

    def test_exit_zero_without_report_is_no_report(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn({"default": lambda a: (None, "ok", 0)},
                             self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(valid, [])
        self.assertEqual(missing, [1])
        recs = self.read_attempts()
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(r["reason"] == "no_report" and
                            r["exit_code"] == 0 for r in recs))

    def test_timeout_attempt_logged_with_reason(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn(
            {"default": lambda a: (None, "timeout", None)}, self.report_dir)
        valid, missing, _, _ = self.run_batch_quiet(runs, attempt_fn=fake)
        self.assertEqual(missing, [1])
        recs = self.read_attempts()
        self.assertEqual(len(recs), 3)
        self.assertTrue(all(r["reason"] == "timeout" and
                            r["exit_code"] is None for r in recs))

    # -- single-run config / layout ---------------------------------------------
    def test_single_run_config_materialized(self):
        runs = [{"seed": 7, "time_limit": 30.0, "label": "s7"}]
        fake = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        self.run_batch_quiet(runs, attempt_fn=fake)
        cfg = self.report_dir / "single_configs" / "run_01.json"
        self.assertTrue(cfg.is_file())
        self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")),
                         {"runs": [runs[0]]})

    def test_per_run_report_dir_layout(self):
        runs = self.make_runs(2)
        fake = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        self.run_batch_quiet(runs, attempt_fn=fake)
        for i in (1, 2):
            with self.subTest(run=i):
                self.assertTrue(rer.report_is_valid(
                    self.report_dir / f"run_{i:02d}" / "run_1.json"))

    # -- dry run / docker command shape -------------------------------------------
    def test_dry_run_plans_fresh_containers_without_side_effects(self):
        runs = self.make_runs(2)
        self.pre_write_valid([1])
        valid, missing, planned, interrupted = self.run_batch_quiet(
            runs, dry_run=True)
        self.assertEqual(valid, [1])
        self.assertEqual(missing, [2])
        self.assertEqual(len(planned), 1)  # only the pending run is planned
        cmd = " ".join(planned[0])
        for token in ("docker compose", "-f", "--project-name", "run --rm",
                      "--no-TTY", "--name", "sim", "bash",
                      "tools/evaluate_submission.py", "--skip-build",
                      "--package acorn_racer_swarm",
                      "single_configs/run_02.json", "/results/run_02"):
            self.assertIn(token, cmd, f"missing {token!r} in dry-run cmd")
        name = re.search(r"--name (\S+)", cmd).group(1)
        self.assertRegex(name, r"^acorn-eval-acorn_racer_swarm-r02-a1-\d{8}T\d{6}$")
        self.assertFalse((self.report_dir / "single_configs").exists())
        self.assertFalse((self.report_dir / "eval_attempts.jsonl").exists())

    def test_container_names_unique_across_attempts(self):
        runs = self.make_runs(2)
        fake = FakeAttemptFn({"default": lambda a: (None, "error", 1)},
                             self.report_dir)
        self.run_batch_quiet(runs, attempt_fn=fake)
        names = [c["container"] for c in fake.calls]
        self.assertEqual(len(names), 6)  # 2 runs x 3 attempts
        self.assertEqual(len(set(names)), 6)
        self.assertTrue(all(re.match(NAME_RE, n) for n in names))

    def test_timeout_override_is_forwarded(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn({"default": lambda a: (None, "error", 1)},
                             self.report_dir)
        self.run_batch_quiet(runs, attempt_fn=fake, timeout=123.4)
        self.assertEqual({c["timeout"] for c in fake.calls}, {123.4})

    # -- final check ----------------------------------------------------------------
    def test_final_check_output_and_counts(self):
        runs = self.make_runs(2)
        fake = FakeAttemptFn({
            1: lambda a: (VALID_REPORT, "ok", 0),
            2: lambda a: (None, "error", 1),
        }, self.report_dir)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            valid, missing, _, _ = rer.run_batch(
                runs, self.report_dir, package="acorn_racer_swarm",
                workspace=self.ws, compose_file=self.compose,
                project_name="testproj", attempt_fn=fake)
        out = buffer.getvalue()
        self.assertIn("Final check: 1/2 run reports present and valid", out)
        self.assertIn("Missing/invalid run indices: [2]", out)
        self.assertEqual(valid, [1])
        self.assertEqual(missing, [2])

    # -- input validation ------------------------------------------------------------
    def test_load_runs_validation(self):
        config = self.ws / "config.json"
        with self.assertRaises(ValueError):
            config.write_text(json.dumps({"runs": []}))
            rer.load_runs(config)
        with self.assertRaises(ValueError):
            config.write_text(json.dumps({"runs": [42]}))
            rer.load_runs(config)
        with self.assertRaises(ValueError):
            config.write_text(json.dumps({"nope": True}))
            rer.load_runs(config)
        config.write_text(json.dumps([{"seed": 1}]))
        self.assertEqual(rer.load_runs(config), [{"seed": 1}])

    def test_default_attempt_timeout(self):
        self.assertEqual(rer.default_attempt_timeout({}), 1500.0)
        self.assertEqual(rer.default_attempt_timeout({"time_limit": 600.0}),
                         2220.0)
        self.assertEqual(rer.default_attempt_timeout({"wall_timeout": 500.0}),
                         1500.0)

    # -- live status (dashboard metadata) -------------------------------------
    def test_write_live_status_replaces_atomically(self):
        target = self.report_dir / "sub"
        rer.write_live_status(target, {"status": "idle", "x": 1})
        path = target / "live_status.json"
        self.assertTrue(path.is_file())
        self.assertFalse((target / "live_status.json.tmp").exists())
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                         {"status": "idle", "x": 1})

    def test_live_status_lifecycle_running_done_idle(self):
        runs = self.make_runs(2)
        fake = FakeAttemptFn({
            1: lambda a: (VALID_REPORT, "ok", 0),
            2: lambda a: (VALID_REPORT, "ok", 0) if a >= 2
                         else (None, "error", 1),
        }, self.report_dir)
        with LiveStatusSpy() as spy:
            valid, missing, _, _ = self.run_batch_quiet(
                runs, attempt_fn=fake, live_status=True)
        self.assertEqual(valid, [1, 2])
        self.assertEqual(missing, [])
        self.assertEqual([p["status"] for p in spy.payloads],
                         ["running", "done", "running", "running", "done",
                          "idle"])
        first = spy.payloads[0]
        self.assertEqual(first["run"], 1)
        self.assertEqual(first["attempt"], 1)
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["label"], "lab1")
        self.assertIn("seed", first)
        self.assertIn("track_length", first)
        self.assertIn("started_at", first)
        self.assertEqual(first["seed"], 1)
        self.assertNotIn("score", first)  # only "done" carries a score
        attempt_2a1 = spy.payloads[2]
        self.assertEqual(attempt_2a1["run"], 2)
        self.assertEqual(attempt_2a1["attempt"], 1)
        attempt_2a2 = spy.payloads[3]
        self.assertEqual(attempt_2a2["run"], 2)
        self.assertEqual(attempt_2a2["attempt"], 2)
        self.assertEqual(attempt_2a2["label"], "lab2")
        final = json.loads(
            (self.report_dir / "live_status.json").read_text(encoding="utf-8"))
        self.assertEqual(final["status"], "idle")
        self.assertEqual(final["total"], 2)

    def test_live_status_done_carries_score(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn(
            {"default": lambda a: (VALID_REPORT, "ok", 0)}, self.report_dir)
        with LiveStatusSpy() as spy:
            self.run_batch_quiet(runs, attempt_fn=fake, live_status=True)
        self.assertEqual([p["status"] for p in spy.payloads],
                         ["running", "done", "idle"])
        done = spy.payloads[1]
        self.assertEqual(done["score"], 123.0)
        self.assertEqual(done["run"], 1)
        self.assertEqual(done["attempt"], 1)

    def test_live_status_failed_when_run_exhausted(self):
        runs = self.make_runs(1)
        fake = FakeAttemptFn(
            {"default": lambda a: (None, "error", 7)}, self.report_dir)
        with LiveStatusSpy() as spy:
            valid, missing, _, _ = self.run_batch_quiet(
                runs, attempt_fn=fake, live_status=True)
        self.assertEqual(missing, [1])
        self.assertEqual([p["status"] for p in spy.payloads],
                         ["running", "running", "running", "failed", "idle"])
        failed = spy.payloads[3]
        self.assertEqual(failed["reason"], "run_exhausted")
        self.assertEqual(failed["attempt"], 3)
        final = json.loads(
            (self.report_dir / "live_status.json").read_text(encoding="utf-8"))
        self.assertEqual(final["status"], "idle")  # batch end overwrites

    def test_dry_run_writes_no_live_status(self):
        runs = self.make_runs(2)
        self.run_batch_quiet(runs, dry_run=True, live_status=True)
        self.assertFalse((self.report_dir / "live_status.json").exists())


if __name__ == "__main__":
    unittest.main()
