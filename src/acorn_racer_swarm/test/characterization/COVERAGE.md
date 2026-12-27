# Coverage: what the pinned 3e6dae6 behaviour references pin

Part-A characterization for the behavior refactor (Part B,
`scripts/behavior.py`). This document states, per behaviour fact, where it is
pinned: the four real captures or the ten synthetic scenarios — and what is
still not pinned by either reference.

References and tools (this directory):

| file | role |
|---|---|
| `replay_reference.py` / `replay_reference.json` | v1: issued `(v, w)` commands, 4 captures (schema 1) |
| `replay_reference_v2.py` / `replay_reference_v2.json` | v2: per frame — issued `(v, w)` bits, full `last_debug` (keys, order, exact float bits), empty/rebound/no-cloud flags, regime pair `(entry, issuing)` (schema 2) |
| `synthetic_scenarios.py` / `synthetic_reference.json` | 10 deterministic scenarios for the cases the captures never reach (schema 2) |
| `make_harness.py` → `temp/harness/` | materializes the pinned code via `git show` (read-only) |
| `test_characterization.py` | runner: pins + integrity + the three bit-exact checks (fast/full) |

## 1. Pinned code

Harness commit `3e6dae6cc31f883318dfabd3695549422c1a65ee` (the final sheep
contract: trigger band 1.2 m + tier-1 2-consecutive-frame confirm +
trend-keyed release tail — fast 0.3 s only when the last two blocking
sightings show strictly growing |cy| and the last is ≥ 1.0 m, else the
conservative 2.5 s tail. The single-frame tier-2 latch that 486059d added
was REMOVED in the 8-recording decision replay: it produced the three
measured false latches on static bale/wall look-alikes, and the
odometry-compensated motion-evidence variant separated nothing a missing
single-frame path does not — see the plan, section 9a) on top of the
sheep-contact fix (A1 trigger band 0.85 m, B1 clear 2.5 s + free gate 3.5 m)
and the Part-B behaviour refactor (the d3aeda6 behaviour as a bit-exact
extraction into `scripts/behavior.py`), materialized via `git show` into
`temp/harness/` (never re-generated silently; `manifest.txt` + blob SHAs
below are checked by `test_characterization.py`):

| file | blob SHA-1 |
|---|---|
| `scripts/core.py` | `217bcf358ddc1309d1f33ac764e1415750a4eff8` |
| `scripts/behavior.py` | `4c166c8a208861907d9884dde26edfedaae040e2` |
| `scripts/racer.py` | `edc2df01b395d210f7a7e803bea5109ba258e0ce` |
| `test/debug/replay_capture.py` | `5e34b6415d01dab953ed3891ad8a9baf12e4b2e2` |

The pinned core is post-refactor (`from . import behavior`), so the harness
pins `behavior.py` as well and `replay_reference.py` loads the harness
through a synthetic package binding (the same trick the v2 tool uses for
the live core).

In this (v0.5 process-seam) tree that pin is NOT the live code: the live
core is the post-seam Frame / perception / planner / behaviour
decomposition. The `--live` checks below replay the worktree core and must
stay bit-exact against this pre-seam pin — that equivalence is the
`wip/sheep-v05` port proof (the pin is the old-architecture final state of
the sheep contract, `wip/sheep-fix` @ 3e6dae6).

Checks are pure CPython + numpy (no ROS, no Gazebo). Determinism contract:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (plus MKL/VECLIB/NUMEXPR forced to
1 by the tools).

## 2. Real captures (v2 reference — 2564 frames)

Read-only from `…/test/results/diag_terrain/`; one fresh controller replays
all four captures in order 900 → 1000 → run07 → run11 (state carries across
captures — that is why run11's `shsw` episode counter starts at run07's
latch count and reads 2 on the run11 wait).

| capture | frames | t range | path end |
|---|---|---|---|
| `clouds_900.npz` | 251 | 35.152–179.088 s | 4.53 m |
| `clouds_1000.npz` | 362 | 33.168–213.712 s | 7.31 m |
| `clouds_run07.npz` | 962 | 33.640–214.080 s | 320.07 m |
| `clouds_run11.npz` | 989 | 35.032–215.264 s | 550.08 m |

Regime pairs per capture (`(entry, issuing)`):

| pair | 900 | 1000 | run07 | run11 | total |
|---|---|---|---|---|---|
| `DRIVE / planner_drive` | 216 | 231 | 738 | 543 | 1728 |
| `DRIVE / planner_stop` | — | 56 | 17 | 237 | 310 |
| `HOLD / hold` | — | 8 | 106 | 154 | 268 |
| `REVERSE / reverse_run` | 26 | 50 | 18 | 25 | 119 |
| `SHEEP_WAIT / sheep_wait` | — | — | 79 | 23 | 102 |
| `REVERSE / reverse_start_stuck` | — | 13 | — | — | 13 |
| `REVERSE / reverse_start_orbit` | 9 | — | — | — | 9 |
| `HOLD / hold_start` | — | 2 | 2 | 4 | 8 |
| `REVERSE / reverse_start_holdend` | — | 2 | 2 | 3 | 7 |
| **NO_CLOUD** | — | — | — | — | **0** |

(900/1000 are bit-identical to the 486059d-era reference — neither track
has a sheep; 1000's per-frame record additionally carries `shc=1` from frame
242 on: the isolated n=35 single frame is in-band under the 1.2 m trigger
band, the confirm streak never reaches 2, no latch. run07: the wait latches
at frame 227 via the tier-1 2-frame confirm (486059d's tier-2 latch one
frame earlier, at 226, is gone) and holds frames 227–305; the 486059d second
episode 395–465 (the f395 single-frame tier-2 latch, n=48) is GONE under
the final contract — a single frame never latches. run11: the wait holds
frames 873–895 (486059d's tier-2 latch 8 frames earlier, at 865, is gone)
and releases via the trend-keyed fast 0.3 s tail — last two blocking
sightings 1.03 → 1.20 m, strictly growing, last ≥ 1.0 m; run07 releases via
the conservative 2.5 s tail (last block |cy| 0.84 < 1.0 m). Neither wait
fires the 15 s timeout.)

Entry transitions (the only inter-entry transitions the captures contain):
`REVERSE→DRIVE 29`, `DRIVE→REVERSE 22`, `DRIVE→HOLD 8`, `HOLD→REVERSE 7`,
`DRIVE→SHEEP_WAIT 2`, `SHEEP_WAIT→DRIVE 2`. (Run counts check out: 30
reverse runs = 22 after DRIVE + 7 after HOLD + 1 that ends its capture
(1000); 8 hold runs, all after DRIVE; the two sheep waits are run07
frames 227–305 (79 frames) and run11 frames 873–895 (23).)

Run lengths: HOLD 8 runs, 4–58 frames (sum 276); REVERSE 30 runs, 1–11
(sum 148); SHEEP_WAIT 2 runs (79, 23).

`last_debug` key presence over the 2564 frames (21 distinct keys):

| key | frames | key | frames |
|---|---|---|---|
| `L R bk free g gs k kc lgs n rec shb shc shsw shw v w` (17 keys) | 2564 each | `rhold` | 276 |
| `rn` | 148 | `shd` | 13 |
| `rc` | 2 | **`rb roy esc escx`** | **0 (never)** |

Consequences: the captures contain **no** fallback/NO_CLOUD frame, **no**
`planner_open` frame, **no** abort frame (`rb`), **no** yaw-orbit trigger
(`roy`), **no** spin frame (`esc`/`escx`). All 9 captured orbit starts are
therefore chord starts. No `HOLD→DRIVE` transition ⇒ no `hold_cancel`; no
`rb` ⇒ no reverse ever starts behind a rear post.

## 3. Gap matrix: what the captures never visit

| behaviour fact | gap | pinned by |
|---|---|---|
| `NO_CLOUD` / `_fallback` (empty and all-NaN clouds; `id(last_debug)` rebind ⇒ fallback) | 0 fallback frames | **S9** — 13 fallback frames (empty 1–5, 10–15; NaN 20–21) |
| `planner_open` (zero-obstacle frame, max-speed drive) | 0 frames | **S9** (10), **S10** (14) |
| SHEEP_WAIT latch **release via clear** | captures: run07 79 frames (227–305, 2.5 s tail), run11 23 (873–895, fast 0.3 s tail) | **S1** — latch (frame 1, `shw`/`shsw` 1) and wait persistence (frames 1–39; the release would land at frame 46, t=4.6 s, outside the 40-frame capture) |
| SHEEP_WAIT **timeout + cooldown + re-latch** | — | **S2** — timeout at frame 151 (`shc=1`), 8 s trigger cooldown, re-latch at frame 232 (`shsw=2`) |
| `hold_cancel` (gap opens during hold; planner command handed back, no return) | no HOLD→DRIVE transition | **S10** — frame 25, wall vanishes at t=2.5, cmd `(3.0, 0.0)` |
| 9 s long hold vs 1.5 s early hold (pd ≥ 100 vs < 100), full stuck/reverse cycle | real (non-convex) geometry in captures | **S3** (long: starts at frames 102/121/141, rn 1/2/3), **S4** (early: frames 27/46, rn 1/2) |
| 0.35 s post-hold stuck limit vs 0.5 s cooldown interleave | — | **S3** frames 116–121, **S4** frames 41–46 |
| `rb` streak bookkeeping (rear-abort streak 1 → 2 → spin) | `rb` never in captures | **S5** frames 27 (streak 1 → cooldown) and 56 (streak 2 → spin), **S6** frame 27 |
| AB2 hold-end abort (`rb=1`, `rhold=0`) | no abort frames | **S5** (×2: cooldown outcome + spin outcome), **S6** (×1) |
| `rc` rear-clearance bookkeeping | 2 frames | **S5/S6** — `rc=0.5` while the rear post is in the cloud |
| SPIN entry `abort_ab2_spin` + `spin_hold` + expiry (`esc=0`) | `esc` never in captures | **S5** — entry frame 56 (`+1.6 rad/s`, cmd bits pinned), 7 hold frames, expiry frame 64 |
| `spin_cancel` (`escx=1`, planner handback) | — | **S6** — frame 58, wall vanishes at t=5.8 |
| orbit reverse via multi-scale **YAW** test (`roy=1`) | all 9 capture starts are chord | **S8** — 2 yaw starts (frames 59/132, rn 1/2, `roy=1`); 3-s chord out of band (2.5 m) |
| orbit reverse via 3-s **CHORD** test with `roy` explicitly absent | — | **S7** — 3 chord starts (frames 29/73/116, rn 1/2/3); `roy` must never appear |

## 4. Synthetic scenarios (1063 frames)

Double-replay self-check: two replays of the pinned core are record-identical
(19.2 s / 18.1 s). The key-frame expectations in
`synthetic_scenarios.py` are design predictions that were reconciled against
the pinned code on first generation — the tables in that file document *why*
each boundary frame lands where it does (float arithmetic on `t = i*0.1`
doubles, e.g. S3's second reverse starts at frame 121 because the 0.5 s
cooldown set at the 11.6 s expiry gates until 12.1 s; S5's second
`hold_start` is frame 41 because `4.0 − 2.8000000000000002665 < 1.2`).

| scenario | frames | pins (regimes / key facts) |
|---|---|---|
| `S1_sheep_latch_release` | 40 | SHEEP_WAIT latch (frame 1, `shw`/`shsw` 1) and wait persistence (frames 1–39; release at frame 46 / t=4.6 s is outside the capture); no REVERSE/HOLD/SPIN |
| `S2_sheep_timeout_cooldown` | 300 | 218 wait frames; timeout `shc=1` (151); cooldown; re-latch (232, `shsw=2`) |
| `S3_hold_end_long` | 150 | 9 s hold; `reverse_start_holdend` (102, `rn=1`); post-hold gate (116–121); stuck starts (121, 141, `rn=2/3`) |
| `S4_hold_end_early_start_fence` | 60 | 1.5 s early hold; holdend (27, `rn=1`); stuck start (46, `rn=2`) |
| `S5_rear_abort_streak_spin` | 110 | AB2 ×2 (27: cooldown; 56: spin, cmd `(0.0, 1.6)`); `rc=0.5`; `spin_hold` ×7; expiry (64, `esc=0`); third AB2 (92); no REVERSE |
| `S6_spin_cancel_via_gap` | 80 | as S5 to the spin (56); wall gone at t=5.8 ⇒ `spin_cancel` (58, `escx=1`); handback `(3.0, 0.0)`; chord test cooldown-gated (no orbit) |
| `S7_orbit_stuck_chord` | 120 | 3× `reverse_start_orbit` via chord (29/73/116, `rn=1/2/3`); `roy` never |
| `S8_orbit_yaw_multiscale` | 140 | 2× `reverse_start_orbit` via yaw (59/132, `rn=1/2`, `roy=1`) |
| `S9_empty_cloud_fallback` | 23 | 13 NO_CLOUD/fallback frames (empty + all-NaN; rebind ⇒ fallback); `planner_open` ×10 |
| `S10_hold_cancel_via_gap` | 40 | `hold_cancel` (25, cmd `(3.0, 0.0)`); `planner_open` ×14 |

## 5. Residual gaps (pinned by neither reference)

- **AB1** (reverse continuation, budget ≤ 0, old core.py:983), **AB3**
  (orbit-stuck, budget ≤ 0, :1105), **AB4** (stuck & hold_done, budget ≤ 0,
  :1138). No capture ever reverses with a rear obstacle, and the scenarios
  keep the reverse paths obstacle-free (S7/S8) or abort before any reverse
  (S5/S6). Mitigation: all four abort sites share a byte-identical common
  core (`rec=0, rb=1`, then spin `(0, ±spin)` + `esc=1` **or** cooldown +
  `(0, 0)`; divergence table in `WIP_BEHAVIOR_REFACTOR_STATUS.md`), and that
  core is bit-pinned by S5 for both outcomes (frame 27: cooldown path; frames
  56–63: spin path). The site-specific state writes are one-liners that Part
  B preserves verbatim (AB1: `until=None`, `zero_since=None`, history
  clears; AB3: none; AB4: `hold_done=False`). The legacy unit suite
  (`test_core.py`) additionally exercises the reverse/orbit paths. If a direct
  pin is ever wanted, an 11th scenario (rear post appearing mid-reverse) is a
  small addition to `synthetic_scenarios.py`.
- Nothing else: every other regime pair, transition, debug key and command
  bit is pinned by the 2564 + 1063 frame references.

## 6. Part-B preservation list (what the refactor must keep bit-exact)

1. **State stays on `ControllerCore`** as plain attributes (`_recovery_until`,
   `_escape_until`, `_escape_omega`, `_escape_count`, `_rb_streak`,
   `_zero_since`, `_recovery_hold_until`, `_recovery_hold_done`,
   `_recovery_cooldown_until`, `_recovery_count`, `_pos_hist`, `_yaw_hist`,
   `_sheep_*`, `prev_kappa`, `filtered_omega`, `last_command`, `last_debug`,
   `last_update_time`, `good_ground_streak`, `ground_coeff`,
   `local_ground_cells`) — `test_core.py` / `test_debug_viz.py` /
   `debug_viz.py` read and write them directly; tests must not change.
2. **Thin delegators remain** on `ControllerCore`: `_find_sheep_clusters`,
   `_update_sheep_wait`, `_rear_clearance`, `_reverse_budget`,
   `_multi_scale_orbit`, `_maybe_start_escape`, `_fallback`.
3. `rotational_clearances` (core.py:488) **moves to behavior.py and is
   re-exported from core.py** (public API unchanged, no circular import).
4. **Import pattern**: `try: from . import behavior` / `except ImportError:
   import behavior` (same as `racer.py`); top-level import from `scripts/` and
   package mode must both work.
5. **State vocabulary**: `NO_CLOUD`, `DRIVE`, `SHEEP_WAIT`, `SPIN`, `REVERSE`,
   `HOLD`; COOLDOWN is a gate (`now >= _recovery_cooldown_until`), not a
   state.
6. **Trace hook**: `ControllerCore.last_behavior_path` = `(entry, issuing)`
   regime pair, `None` on NO_CLOUD frames — must match the v2 mirror
   semantics exactly (this is the Part-B proof: v2 check `--live` +
   synthetic `--live`).
7. **`last_debug` contract**: planner rebuild → `"lgs"` first → sheep block
   (`shw shb shc shd shsw`) → recovery block
   (`rec rn rhold rb esc escx roy rc`); per-frame key set *and order* are
   pinned by the references (the v2 tool compares the key/value list, not
   dict equality).
8. **The four start/abort sites**: `start_reverse` consolidation of old lines
   1044/1115/1149 (identical copies; the reverse-continuation block at 998 is
   **not** a start and stays separate) and the `abort_recovery` divergence
   table (WIP doc, “Die 4 Abbrüche”).
9. **`process()` signature and return unchanged**:
   `(sensor_points, now, pose, path_distance) -> tuple[float, float]`.
10. **Pure extraction**: no threshold, parameter or geometry change; the
    legacy suite (`test_core`, `test_racer_node`, `test_debug_viz`,
    `test_dev_terrain_configs`, `test_eval_configs`,
    `test_run_eval_resumable`, `test_audit_startup_hangs`) passes unchanged.
11. **Packaging**: `CMakeLists.txt` adds `scripts/behavior.py` to
    `install(PROGRAMS …)`; mode 755, LF; single-core runtime not worse than
    the pinned core (perf_counter median per call, same captures,
    `OMP_NUM_THREADS=1`).
