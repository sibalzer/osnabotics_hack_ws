#!/usr/bin/env python3
"""Validation for test/configs/dev_terrain_set.json (offline, pure JSON).

Checks (no ROS/Gazebo needed):
  1. JSON parse + 12 runs of objects with unique non-empty labels.
  2. 4 distinct base configs, each repeated exactly 3 times with
     <base>_r1/_r2/_r3 labels and byte-identical sim params per base.
  3. Every run is a full 180 s run (time_limit == 180.0).
  4. Seeds are fresh: 4 pairwise-distinct seeds from 990001-990004,
     disjoint from every seed used by the other pre-existing config
     files in test/configs/.
  5. terrain_amplitude in [4, 5] for every run, with 4.0, 4.5 and 5.0
     all covered across the distinct bases.
  6. Narrow + wide coverage: at least one base with width <= 1.0 and
     at least one with width >= 1.6.
  7. Every run inside the README hidden/competition ranges (length
     700-1000 m, width 0.8-1.8 m, curve density 0.5-8, curve angles
     10-180 deg with hairpins allowed up to 180 deg / r_min 4.5 m,
     radius 4.5-60 m, terrain 0-5 m, border rows 1-2, sheep 1-3,
     moving spectators 1-3).
  8. No config vector is copied from control_set.json (anti-overfit:
     the 4 bases must be distinct from the 6 control bases).

Run: python3 test/test_dev_terrain_configs.py  (or under pytest)
"""

import json
import unittest
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent / "configs"
TERRAIN_SET = CONFIGS / "dev_terrain_set.json"
CONTROL_SET = CONFIGS / "control_set.json"

N_RUNS = 12
N_BASES = 4
REPEATS_PER_BASE = 3
TIME_LIMIT = 180.0
FRESH_SEEDS = {990001, 990002, 990003, 990004}
TERRAIN_VALUES_COVERED = {4.0, 4.5, 5.0}

RANGE_CHECKS = (
    ("track_length", 700.0, 1000.0),
    ("track_width", 0.8, 1.8),
    ("track_curve_density", 0.5, 8.0),
    ("track_curve_angle_min", 10.0, 180.0),
    ("track_curve_angle_max", 0.0, 180.0),
    ("track_curve_radius_min", 4.5, 60.0),
    ("track_curve_radius_max", 4.5, 60.0),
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
    """Run dict without the label."""
    return {k: v for k, v in run.items() if k != "label"}


def group_by_config(runs):
    groups = {}
    for run in runs:
        key = json.dumps(
            sim_params(run), sort_keys=True, separators=(",", ":"))
        groups.setdefault(key, []).append(run)
    return list(groups.values())


class DevTerrainConfigTests(unittest.TestCase):
    def setUp(self):
        self.data = load(TERRAIN_SET)
        self.runs = self.data["runs"]

    # -- structure ----------------------------------------------------------
    def test_structure_and_labels(self):
        self.assertIsInstance(self.data, dict)
        self.assertIsInstance(self.runs, list)
        self.assertEqual(len(self.runs), N_RUNS)
        labels = []
        for run in self.runs:
            self.assertIsInstance(run, dict)
            self.assertIn("label", run)
            self.assertIsInstance(run["label"], str)
            self.assertTrue(run["label"])
            labels.append(run["label"])
        self.assertEqual(len(labels), len(set(labels)),
                         "labels must be unique")

    def test_four_bases_three_repeats_identical(self):
        groups = group_by_config(self.runs)
        self.assertEqual(len(groups), N_BASES,
                         "expected 4 distinct base configs")
        for group in groups:
            self.assertEqual(len(group), REPEATS_PER_BASE,
                             "each base must be repeated exactly "
                             f"{REPEATS_PER_BASE} times, got {len(group)}")
            base = group[0]["label"].rsplit("_r", 1)[0]
            for rep in (1, 2, 3):
                self.assertIn(f"{base}_r{rep}",
                               {r["label"] for r in group},
                               f"base {base} missing _r{rep}")

    def test_full_180s(self):
        for run in self.runs:
            with self.subTest(label=run["label"]):
                self.assertEqual(float(run["time_limit"]), TIME_LIMIT)

    # -- seeds ---------------------------------------------------------------
    def test_seeds_fresh_and_distinct(self):
        seeds = {run["seed"] for run in self.runs}
        self.assertEqual(seeds, FRESH_SEEDS,
                         f"expected fresh seeds {sorted(FRESH_SEEDS)}, "
                         f"got {sorted(seeds)}")
        for group in group_by_config(self.runs):
            self.assertEqual(len({r["seed"] for r in group}), 1,
                             "repeats of one base must share the seed")
        used_elsewhere = set()
        for path in CONFIGS.glob("*.json"):
            if path.name == TERRAIN_SET.name:
                continue
            for r in load(path)["runs"]:
                if "seed" in r:
                    used_elsewhere.add(r["seed"])
        self.assertTrue(seeds.isdisjoint(used_elsewhere),
                        f"terrain set seeds collide with existing configs: "
                        f"{seeds & used_elsewhere}")

    # -- terrain focus ---------------------------------------------------------
    def test_terrain_amplitude_band_and_coverage(self):
        for run in self.runs:
            with self.subTest(label=run["label"]):
                amp = float(run["terrain_amplitude"])
                self.assertGreaterEqual(amp, 4.0)
                self.assertLessEqual(amp, 5.0)
        distinct = {g[0]["terrain_amplitude"]
                    for g in group_by_config(self.runs)}
        self.assertEqual(distinct, TERRAIN_VALUES_COVERED,
                         f"terrain bases must cover 4.0/4.5/5.0, "
                         f"got {distinct}")

    def test_narrow_and_wide_coverage(self):
        widths = {float(g[0]["track_width"])
                  for g in group_by_config(self.runs)}
        self.assertTrue(any(w <= 1.0 for w in widths),
                        "need a narrow base with width <= 1.0")
        self.assertTrue(any(w >= 1.6 for w in widths),
                        "need a wide base with width >= 1.6")

    # -- hidden ranges ----------------------------------------------------------
    def test_all_runs_inside_hidden_ranges(self):
        for run in self.runs:
            with self.subTest(label=run["label"]):
                for key, lo, hi in RANGE_CHECKS:
                    self.assertIn(key, run)
                    self.assertGreaterEqual(float(run[key]), lo,
                                             f"{key} < {lo}")
                    self.assertLessEqual(float(run[key]), hi,
                                         f"{key} > {hi}")
                for key, allowed in DISCRETE_CHECKS:
                    self.assertIn(key, run)
                    self.assertIn(run[key], allowed,
                                  f"{key} not in {allowed}")
                self.assertLess(float(run["track_curve_angle_min"]),
                                float(run["track_curve_angle_max"]),
                                "angle_min must be < angle_max")
                self.assertLessEqual(float(run["track_curve_radius_min"]),
                                     float(run["track_curve_radius_max"]),
                                     "radius_min must be <= radius_max")

    def test_hairpin_and_varied_length_density(self):
        distinct = [g[0] for g in group_by_config(self.runs)]
        self.assertTrue(
            any(float(g["track_curve_angle_max"]) == 180.0
                and float(g["track_curve_radius_min"]) == 4.5
                for g in distinct),
            "need at least one hairpin base (180 deg / r_min 4.5 m)")
        self.assertEqual(len({float(g["track_length"])
                              for g in distinct}), N_BASES,
                         "base lengths should be varied")
        self.assertEqual(len({float(g["track_curve_density"])
                              for g in distinct}), N_BASES,
                         "base curve densities should be varied")

    # -- anti-overfit ------------------------------------------------------------
    def test_no_config_copied_from_control_set(self):
        control_runs = load(CONTROL_SET)["runs"]
        control_vectors = {
            json.dumps(sim_params(r), sort_keys=True, separators=(",", ":"))
            for r in control_runs
        }
        for run in self.runs:
            vector = json.dumps(sim_params(run), sort_keys=True,
                                 separators=(",", ":"))
            self.assertNotIn(
                vector, control_vectors,
                f"{run['label']} copies a control_set config "
                "(would overfit the control)")


if __name__ == "__main__":
    unittest.main()
