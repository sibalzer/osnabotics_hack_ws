#!/usr/bin/env python3
"""Validation for test/configs/dev_set.json and test/configs/control_set.json.

Checks (pure JSON, no ROS/Gazebo needed):
  1. JSON parse + non-empty 'runs' list of objects.
  2. dev_set: exactly 27 runs, unique labels, the 9 final_validation base
     configs (practice_180, narrow_30, narrow_60, wide_30, wide_60,
     hairpin_30, hairpin_60, sheep_early_60, full_hidden_180) each repeated
     exactly 3 times as <base>_r1/_r2/_r3 with byte-identical sim params.
  3. control_set: exactly 18 runs, unique labels, 6 distinct fixed configs
     (pairwise-distinct seeds) each repeated exactly 3 times.
  4. control_set: every run is a full 180 s run (time_limit == 180.0).
  5. control_set: every run inside the hidden/competition ranges
     (length 600-1000 m, width 0.8-1.8 m, curve density 0.5-8, hairpins up
     to 180 deg / 4.5 m min radius, terrain 0-5, border rows 1-2,
     sheep 1-3, moving spectators 1-3).
  6. control_set: seeds are new (no overlap with any seed used by the
     other pre-existing config files) and the 6 distinct configs cover
     the range corners (length min/max, width min/max, density min/max,
     terrain min/max, rows {1,2}, sheep {1,2,3}, spectators {1,2,3},
     at least one hairpin-corner config with angle_max 180 / r_min 4.5).

Run: python3 test/test_eval_configs.py  (or under pytest)
"""

import json
import unittest
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent / "configs"
DEV_SET = CONFIGS / "dev_set.json"
CONTROL_SET = CONFIGS / "control_set.json"
BASE_SET = CONFIGS / "final_validation.json"

DEV_BASES = (
    "practice_180",
    "narrow_30",
    "narrow_60",
    "wide_30",
    "wide_60",
    "hairpin_30",
    "hairpin_60",
    "sheep_early_60",
    "full_hidden_180",
)
REPEATS_PER_BASE = 3
CONTROL_REPEATS = 3
CONTROL_TIME_LIMIT = 180.0

RANGE_CHECKS = (
    ("track_length", 600.0, 1000.0),
    ("track_width", 0.8, 1.8),
    ("track_curve_density", 0.5, 8.0),
    ("track_curve_angle_max", 0.0, 180.0),
    ("track_curve_radius_min", 4.5, 20.0),
    ("terrain_amplitude", 0.0, 5.0),
)
DISCRETE_CHECKS = (
    ("border_rows", {1, 2}),
    ("num_sheep", {1, 2, 3}),
    ("num_dynamic_spectators", {1, 2, 3}),
)


def load(path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def sim_params(run):
    """Run dict without the label (and any evaluator-only keys)."""
    return {k: v for k, v in run.items() if k not in ("label",)}


class EvalConfigFilesTests(unittest.TestCase):
    # -- shared structure --------------------------------------------------
    def assert_valid_runs(self, path, expected_count):
        with self.subTest(file=path.name):
            data = load(path)
        self.assertIsInstance(data, dict)
        self.assertIsInstance(data.get("runs"), list)
        self.assertGreater(len(data["runs"]), 0)
        for i, run in enumerate(data["runs"], start=1):
            with self.subTest(file=path.name, run=i):
                self.assertIsInstance(run, dict)
                self.assertIn("label", run)
                self.assertIsInstance(run["label"], str)
                self.assertTrue(run["label"])
        self.assertEqual(len(data["runs"]), expected_count)
        return data["runs"]

    def assert_unique_labels(self, runs, name):
        labels = [run["label"] for run in runs]
        self.assertEqual(len(labels), len(set(labels)),
                         f"duplicate labels in {name}: "
                         f"{sorted(l for l in labels if labels.count(l) > 1)}")

    # -- dev_set ------------------------------------------------------------
    def test_dev_set_structure(self):
        runs = self.assert_valid_runs(DEV_SET, len(DEV_BASES) * REPEATS_PER_BASE)
        self.assert_unique_labels(runs, "dev_set")
        for base in DEV_BASES:
            for rep in (1, 2, 3):
                self.assertIn(f"{base}_r{rep}",
                               [r["label"] for r in runs],
                               f"missing dev_set run {base}_r{rep}")

    def test_dev_set_matches_final_validation_bases(self):
        runs = load(DEV_SET)["runs"]
        bases = {
            r["label"]: sim_params(r)
            for r in load(BASE_SET)["runs"]
            if r["label"] in DEV_BASES
        }
        self.assertEqual(len(bases), len(DEV_BASES))
        by_label = {r["label"]: r for r in runs}
        for base, params in bases.items():
            for rep in (1, 2, 3):
                with self.subTest(base=base, rep=rep):
                    self.assertEqual(by_label[f"{base}_r{rep}"], 
                                     dict(label=f"{base}_r{rep}", **params))

    def test_dev_set_seeds_subset_of_base_seeds(self):
        runs = load(DEV_SET)["runs"]
        base_seeds = {r["seed"] for r in load(BASE_SET)["runs"]}
        self.assertTrue({r["seed"] for r in runs} <= base_seeds)

    # -- control_set ---------------------------------------------------------
    def _control_groups(self, runs):
        groups = {}
        for run in runs:
            key = json.dumps(
                sim_params(run), sort_keys=True, separators=(",", ":"))
            groups.setdefault(key, []).append(run)
        return list(groups.values())

    def test_control_set_structure(self):
        runs = self.assert_valid_runs(CONTROL_SET, 6 * CONTROL_REPEATS)
        self.assert_unique_labels(runs, "control_set")
        groups = self._control_groups(runs)
        self.assertEqual(len(groups), 6, "expected 6 distinct control configs")
        for group in groups:
            self.assertEqual(len(group), CONTROL_REPEATS,
                              "each control config must be repeated "
                              f"{CONTROL_REPEATS} times, got {len(group)}")

    def test_control_set_full_180s(self):
        runs = load(CONTROL_SET)["runs"]
        for run in runs:
            with self.subTest(label=run["label"]):
                self.assertEqual(float(run["time_limit"]), CONTROL_TIME_LIMIT)

    def test_control_set_ranges(self):
        runs = load(CONTROL_SET)["runs"]
        for run in runs:
            with self.subTest(label=run["label"]):
                for key, lo, hi in RANGE_CHECKS:
                    self.assertIn(key, run)
                    self.assertGreaterEqual(float(run[key]), lo, f"{key} < {lo}")
                    self.assertLessEqual(float(run[key]), hi, f"{key} > {hi}")
                for key, allowed in DISCRETE_CHECKS:
                    self.assertIn(key, run)
                    self.assertIn(run[key], allowed, f"{key} not in {allowed}")
                amax = float(run["track_curve_angle_max"])
                amin = float(run["track_curve_angle_min"])
                rmin = float(run["track_curve_radius_min"])
                rmax = float(run["track_curve_radius_max"])
                self.assertLess(amin, amax, "angle_min must be < angle_max")
                self.assertLessEqual(rmin, rmax, "radius_min must be <= radius_max")

    def test_control_set_seeds_are_new_and_distinct(self):
        runs = load(CONTROL_SET)["runs"]
        used_elsewhere = set()
        for path in CONFIGS.glob("*.json"):
            if path.name in ("dev_set.json", "control_set.json"):
                continue
            for r in load(path)["runs"]:
                if "seed" in r:
                    used_elsewhere.add(r["seed"])
        seeds = {run["seed"] for run in runs}
        self.assertEqual(len(seeds), 6, "6 configs must use 6 distinct seeds")
        self.assertTrue(seeds.isdisjoint(used_elsewhere),
                        f"control seeds collide with existing configs: "
                        f"{seeds & used_elsewhere}")
        for group in self._control_groups(runs):
            self.assertEqual(len({r["seed"] for r in group}), 1)

    def test_control_set_range_corner_coverage(self):
        groups = self._control_groups(load(CONTROL_SET)["runs"])
        distinct = [g[0] for g in groups]
        self.assertEqual(len(distinct), 6)
        mins = {
            key: min(float(g[key]) for g in distinct)
            for key, _, _ in RANGE_CHECKS
        }
        maxs = {
            key: max(float(g[key]) for g in distinct)
            for key, _, _ in RANGE_CHECKS
        }
        self.assertEqual(mins["track_length"], 600.0)
        self.assertEqual(maxs["track_length"], 1000.0)
        self.assertEqual(mins["track_width"], 0.8)
        self.assertEqual(maxs["track_width"], 1.8)
        self.assertEqual(mins["track_curve_density"], 0.5)
        self.assertEqual(maxs["track_curve_density"], 8.0)
        self.assertEqual(mins["terrain_amplitude"], 0.0)
        self.assertEqual(maxs["terrain_amplitude"], 5.0)
        self.assertEqual({g["border_rows"] for g in distinct}, {1, 2})
        self.assertEqual({g["num_sheep"] for g in distinct}, {1, 2, 3})
        self.assertEqual(
            {g["num_dynamic_spectators"] for g in distinct}, {1, 2, 3})
        self.assertTrue(
            any(float(g["track_curve_angle_max"]) == 180.0
                and float(g["track_curve_radius_min"]) == 4.5
                for g in distinct),
            "no config covers the hairpin corner (180 deg / r 4.5 m)")


if __name__ == "__main__":
    unittest.main()
