# Paket B — U-turn / Streckenverlassen / crawl regression (base 7443d8a)

TDD regression package for the pathologies of the 7443d8a swarm controller on
the 950/980 m terrain runs: umkehr / return onto the already driven forward
path, real Streckenverlassen (leave-the-track), and the new dead-end crawl
stall (v ≈ 0.12 m/s, free 0.5–1.0 m, shw=0).

Offline only: no Gazebo, no ROS, no network. Single-threaded Python 3.13 on
Windows, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Direct run:

```
cd src/acorn_racer_swarm/test/uturn_regression
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 test_uturn_regression.py -v   # ~16 s (22 tests + 1 gated skip)
```

24 tests total: 22 run by default, 1 gated behind `UTURN_CLOUD=1`
(heavy 980 m cloud replay, ~1 min), 1 evidence-file presence check.

## Files

| file | role |
|---|---|
| `test_uturn_regression.py` | the 24 tests (unittest, direct runnable) |
| `logparse.py` | 1 Hz parser for the controller debug lines in real evaluation logs → 14-field rows |
| `pose_metrics.py` | class-level bounded-recovery + off-track trail metrics (limits derived from `core.py` recovery semantics, not from any single log) |
| `s_curve_scene.py` | deterministic S-curve / dead-end corridor scenes + exact inverse of `core.transform_lidar_points` (sensor clouds) |
| `replay.py` | `replay_scene` (closed loop, locked pose, imposed drive speed) and `replay_capture` (open loop over a real recorded npz capture) |
| `extract_fixtures.py` | regenerates `fixtures/` from the read-only source logs (kept for reproducibility) |
| `fixtures/` | 9 real logs + 2 S-curve scenes + 2 dead-end scenes + manifest (13 fixtures) |
| `results/red_base_7443d8a.txt` | RED evidence, base 7443d8a: 16 fail / 8 green |
| `results/green_candidate.txt` | GREEN evidence, candidate e636787: 12 frozen-red / 10 green + `test_core.py` 46/46 |

Source logs (read-only, never modified): `round1_terrain_dev/logs` (main
worktree) runs 01–03 (950 m, seed 990001), runs 10–12 (980 m, seed 990004);
`posetrail_eval/logs` (swarm-posetrail-eval worktree) runs 01–02 (950 m,
990001) and run_04 (980 m, 990004); `results/diag_terrain/clouds_run11.npz`
(main worktree) for the gated cloud replay.

**`posetrail_run_04_980` is the stand-in for the `pair_r3_980` case** — no
separate pair_r3 log exists on the host. It is the real
Streckenverlassen run: off the corridor near the start, then ~470 m across
open field (both side sectors open, L=R=12 m, 158 s sustained off-track).

## RED on base 7443d8a (`results/red_base_7443d8a.txt`)

Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UTURN_CLOUD=1 python3
test_uturn_regression.py -v` → **24 tests, 16 fail / 8 green**, ~26 s.

Per-fixture recorded pathology (all invariants class-level; key messages):

| fixture | red via |
|---|---|
| `run_01_950` | bwd 26.2 m > cap 8.3 m (fwd 83.0), **rn 24 > 4**, rhold 55.6 s |
| `run_02_950` | bwd 25.6 m, rn 15, **return-visited 49.9 m** (U-turn onto the driven route) |
| `run_03_950` | bwd 19.5 m, rn 13, 5 reverse episodes, rhold 71.7 s |
| `run_10_980` | bwd 13.7 m, rn 6, stall 43.4 s, rhold 66.9 s |
| `run_11_980` | bwd 16.0 m, rn 8, rhold 65.3 s |
| `run_12_980` | rn 4 (within cap) — red via **bwd 14.6 m > cap + rhold 36.3 s + stall 11.6 s** |
| `posetrail_run_01_950` | bwd 11.0 m, rn 18, stall 24.3 s, rhold 78.2 s |
| `posetrail_run_02_950` | bwd 24.8 m, **rn 30 > 4**, return-visited 8.2 m |
| `posetrail_run_04_980` | **158 s sustained off-track (Streckenverlassen)** after corridor entry, cap 0 s |
| `s_curve` planner pinning | default grid max \|k\| **0.350 < 0.360** needed at corridor κ 0.3799 |
| `s_curve` 60 s closed loop | **rn 7 > 4** (recovery cycling, bwd 2.9 m, no forward progress) |
| `dead_end_free10` / `free05` 60 s | pendulum: free10 rn 8 / bwd 10.5 m / rhold 13 s; free05 rn 8 / bwd 10.9 m / 4 episodes |
| cloud replay (gated) | 5 reverse episodes, rn 8, rhold 45.8 s, stall 11.3 s on the frozen recorded odom |

Green on base (8): high-speed cap guard, cloud capture row count, both
dead-end `crawl_signature` scene guards (t=0 free 0.75/1.25 m ∈ [0.5, 1.3] m,
rec=0, v 0.0/0.4 < 0.5), fixture presence/headers, scene-fixture rebuild,
kappa band, results dir.

Scene-validity note: at the dead-end start pose the straight arc's free is
exactly the fixture target (1.00/0.50 m); the best-SCORE arc (k=−0.025) slips
one 0.25 m arc-step past the barrier surface → 1.25/0.75 m. `FREE_BAND`
carries that one-step margin; it is still far below open-corridor free ≥ 5 m.

## Candidate (own branch, test-only, NOT adopted) — commit e636787

`scripts/core.py` only (45 insertions, 3 deletions): adaptive curvature cap
at low speed.

- `ControllerParams.plan_slow_speed: float = 1.5`
- `plan_corridor_arcs(obstacles, params, k_cap=None)`: symmetric 0.025
  curvature lattice up to `min(k_cap, plan_slow_speed/max_turn_rate)`.
  Default grid unchanged (29 values, max |k| 0.350; endpoints within 1 ulp of
  the old expression); raised cap → 35 values, max |k| 0.425.
- `ControllerCore._adaptive_k_cap(now)`: odometry chord speed over the
  orbit-window (3 s) position history; < 2 samples or < 0.2 s span → default
  cap; speed ≤ `plan_slow_speed` → cap `plan_slow_speed/max_turn_rate`
  (0.4286), else default cap.
- Obstacle branch: planner called with the adaptive cap, kappa clipped to
  ±k_lim instead of ±`plan_k_max`, and `last_debug["kcap"] = round(k_lim, 4)`
  — the key is **absent on base 7443d8a**, which makes it the red/green
  detector for the capability tests (clean assertion messages, no
  AttributeError).

## GREEN on the candidate (`results/green_candidate.txt`)

Command: same as above **without** `UTURN_CLOUD` → **22 tests, 12 fail /
10 green / 1 skipped**, ~16 s. Then `python3 ../test_core.py -v`:
**46/46 OK**.

Red→green on the candidate (4):

1. `test_low_speed_planner_capability` — `plan_slow_speed` + `k_cap` exist;
   the raised grid offers arcs at |k| ≥ 0.360 with free ≥ stop distance at
   the κ peak.
2. `test_low_speed_closed_loop_cap_active` — locked zero-speed pose at the
   κ peak: `kcap` 0.4286 > κ peak 0.3799 (planner no longer pinned:
   free 4.0 m vs 0.75 m on base).
3. `test_s_curve_replay_no_uturn_progress` — the headline: 60 s closed loop
   on the double-S corridor, base cycles recovery (rn 7 > 4), candidate
   drives through with no bounded-recovery violation.
4. `test_high_speed_cap_unchanged` — guard, green on both codes: at 2.5 m/s
   the default cap stays in force (`kcap` ≤ `plan_k_max`).

## Frozen-red rationale (stay red on ANY code by design)

- **9 log fixtures + off-track**: the recorded 7443d8a trajectories are
  immutable; the invariants document the pathology (umkehr, U-turn,
  Streckenverlassen). A future fix is judged by the *replay/scene* tests.
- **Planner pinning**: asserts the *default* grid (the production setting)
  still cannot follow κ 0.3799 — the candidate deliberately does not widen
  the default grid.
- **Dead-end no_dauerstall ×2**: the barrier is sealed and unpassable; the
  60 s pendulum (hold → reverse → re-approach) is the only behaviour the
  bounded-recovery machinery can produce there. On the candidate the raised
  cap adds curved arcs, but they all hit the sealed barrier's side walls
  with free ≈ 0.75 m < stop 0.9 m, so the best arc and the crawl command
  are unchanged → same violations.
- **Cloud replay (gated)**: open loop over a *recorded* capture — the pose
  follows the old run's frozen odometry, so the stall metric is identical
  under any code. It proves the old code's decisions on the real 980 m
  observations, not a closed-loop recovery. **Limitation: the cloud replay
  is skipped in the green run** (gated, ~1 min); on the candidate it would
  stay red for that reason (frozen odom), which is why it is not claimed as
  red→green.

## Two test-window fixes (committed with the green evidence, 854e187)

The candidate initially raced harness artifacts in the two windowed
capability tests; both are property tests of the cap, not of the recovery
machinery, so the windows were made deterministic:

- Locked-pose test 15 s → 1 s: a longer lock trips the *old code's own*
  orbit-stuck channel (zero displacement + command > 0.3 after
  `recovery_orbit_window − 0.15` s), which clears the position history on a
  ~3.8 s reverse cycle and is orthogonal to the cap. 1 s < first trigger.
- High-speed guard 15 s → 10 s: at 2.5 m/s the driven pose clamps at the
  scene end (s_peak 23.33 m + 37.5 m > 56.25 m), which reads speed 0 and
  would spuriously activate the low-speed cap. 10 s = 25 m stays inside.

On base 7443d8a both windows keep the same classification (no `kcap` key:
low-speed test red on the clean message, guard green via `None`).

## Harness bug history (one-liner)

The first sensor-cloud transform applied `Ry(+pitch)` after rotating (40°
double rotation; ground plane fit came back tilted at [−0.839, 0, −0.096]),
and the corrected-sign version subtracted the mount offset after the
rotation (constant world translation (−0.166, 0, +0.043) m); the final form
is the exact inverse `S = Ry(−pitch) @ (B − m)` of
`core.transform_lidar_points` — round-trip-verified (z levels exactly
{0, 1.2}, wall xy error 0.0, the controller's own ground fit returns
[0, 0, 0] on the synthetic flat ground).
