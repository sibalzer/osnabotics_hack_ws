#!/usr/bin/env python3
"""Offline tests for test/run_eval_resumable.py (no docker, no ROS).

Covers: report validity rules, skip/resume semantics (incl. legacy flat
``run_<N>.json`` series and mixed flat/nested final counts), retries and
attempt logging (timeout / no_report / exit_code reasons), per-run report dirs
and materialized single-run configs, dry-run docker command shape (fresh
``docker compose run --rm sim`` per attempt, unique ``--name``,
``--skip-build`` evaluator invocation), timeout override, and the final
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

    def __call__(self, cmd, timeout, container):
        index = find_index(cmd)
        attempt_no = sum(1 for c in self.calls if c["index"] == index) + 1
        self.calls.append({"cmd": cmd, "timeout": timeout,
                           "container": container, "index": index})
        behavior = self.behavior.get(
            index, self.behavior.get("default", lambda a: (None, "ok", 0)))
        report, status, exit_code = behavior(attempt_no)
        if report is not None:
            path = rer.run_report_path(self.report_dir, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report))
        return rer.AttemptResult(status, exit_code, 1.25, container,
                                  "fake container log tail")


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


if __name__ == "__main__":
    unittest.main()
