# Plan: fix unrecognised sheep crossings + shorten sheep waits (wip/sheep-fix)

> **v0.5 port note (wip/sheep-v05):** this document is ported verbatim
> from `wip/sheep-fix` (final `3e6dae6`, old-architecture base `67ebfe9`)
> to the v0.5 process-seam architecture (base `1998537`).  Logic,
> parameter values, test pins and replay numbers are identical; the seam
> mapping (core params/state, behaviour-layer `_update_sheep_wait`,
> `racer.py` declarations) and the verified v0.5 deltas are recorded in
> the external implementation report.

Base: `4617cfc` (v0.4 sheep logic = A1 band 0.85 m + B1 release gate, on the
refactored behaviour layer). All 17 contact-window diagnostics in the external
report `sheep_unrecognized/analysis.md` (outside the package) are reproduced by
fixtures in `test/test_sheep_unrecognized_logs.py` (baseline: 9 red / 2 green of
11).

**Status (living doc, updated as work lands):**
- 07:20 UTC blocker (a)/(b) incorporated below (§5a, §5b, §7-E, §9); the
  motion-trend condition is implemented in `behavior.py` (last TWO blocking
  sightings; fast tail only when |cy| strictly grows across them AND
  |cy| ≥ sheep_clear_edge), new red/green test E in
  `test/test_sheep_contact_fix.py`.
- FINAL (8-recording decision replay, §9a): the single-frame tier-2 latch is
  REMOVED (nodrop winner; the S3 absence-confirmed and motion-evidence variants
  are preserved for the record). All test suites re-pinned and green;
  characterisation re-pinned at the final commit.

## 1. Goals (co-equal)

1. **Recognise** every measured crossing family (F1 band miss, F2 isolated
   visibility) without hardcoding tracks/seeds, without ground truth, and
   without worsening false alarms (hay/wall) or the A1/B1 contact fixes.
2. **Wait shorter at the same (few) contacts**: release as soon as the
   *measured* cluster trajectory shows the lane free — no fixed sheep
   crossing time or speed as a departure condition, no artificial delay.
   v0.4 waits 7.4 s/sheep on 24 random tracks vs 4.3 s baseline and loses
   5–25 pts on problem-free runs (user priority note 06:45 UTC).

## 2. Diagnosis (evidence → mechanism)

| Family | n | Measured evidence (1 Hz samples) | Mechanism missed |
|---|---|---|---|
| F1 band miss | 8 | `|cy|` 0.87, 0.87, 0.96, 1.10, 1.08, 1.13, 0.96, 1.15 (C8) | trigger band `|cy| ≤ 0.85` silent; robot runs the generic deceleration law into the contact zone (min free 0.75 m in every fixture) |
| F2 isolated visibility | 5 | decisive single frames: F2b 86 (28), F2c 56, F2d 43, C3 56, C4 94, C6 42/161, C9 43, S8 28/86, Queue6 run_22 124/34 — all in-band (`|cy| ≤ 0.84`) but 1–2 1 Hz samples ≥ 1.065 s apart | `sheep_confirm_frames = 2` needs 2 *consecutive* 10 Hz in-band frames; an isolated burst cannot reach streak 2 → no latch |
| F3 no candidate | 1 | S2: no cluster in any sample | cluster gates — not derivable into a fixture (report-only, out of scope) |
| F4 release re-creep | 3 | S6/S7/C7: recognised, released, re-creep | fixed by B1 (2.5 s tail + `free ≥ 3.5` gate) — **kept**; the residual cost of B1 is the 2.5 s exit tail on *every* release (goal 2) |
| Queue6 run_23 | 1 | sub-1 s burst, B1-legal release at free 3.75 into a still-crossing body | blind re-creep (documented residual, §8) |

False-alarm evidence (must stay below the new single-frame latch): hay/wall
specks in `clouds_1000.npz` at n = 35 (frame 242) and 36 (frame 209) — both
`|cy|` 1.19/1.35, i.e. also outside the old trigger band. No measured sheep
frame below 43 points.

## 3. What is wrong

1. The trigger band (0.85 m) is narrower than the measured graze offsets
   (0.87–1.15 m): 8 of 14 unrecognised contacts are pure band misses.
2. The latch requires a 2-consecutive-10 Hz-frame burst; real lidar returns
   of a crossing body are frequently a single 10 Hz frame (isolated 1 Hz
   samples 1.065 s apart are the *minimum* 1 Hz-consistent reading).
3. The release tail is a fixed 2.5 s after the *last cluster sighting*,
   regardless of where the body was last seen. A body that has walked to the
   band edge (leaving the lane) pays the same tail as a body that vanished
   mid-lane (where it might still be standing, just flickering). On 24 random
   tracks that is the dominant share of the 7.4 s/sheep.

## 4. Target behaviour

- Any cluster that passes the existing shape gates and sits at `|cy| ≤ 1.2`
  (a potential blocker, strictly inside the 1.35 m blocking band) may start
  the wait by **2 consecutive in-band frames** (tier 1, legacy confirm,
  unchanged). **Final state (decision replay, §9a): the single-frame tier-2
  latch that 486059d added is REMOVED again** — it is what produced the
  three measured false latches on static bale/wall look-alikes. No single-
  frame path remains: one dense frame, wide or narrow, never latches by
  itself. No fixed sheep times or speeds are introduced to recover single-
  frame visibility (documented residual, §8.1).
- The wait releases (non-timeout) only when the corridor is measured free
  (`last_free ≥ 3.5 m`, B1, unchanged) **and** the absence tail has elapsed:
  the tail is **0.3 s** when the body is measurably leaving the lane (the
  last two blocking sightings show |cy| strictly growing AND the last is
  `|cy| ≥ 1.0`) and **2.5 s** otherwise (single sighting, mid-lane, or a
  decreasing trend — flicker protection, B1 invariant).
- 15 s timeout release + 8 s cooldown unchanged (static false-positive price
  unchanged). No cooldown after a non-timeout release (re-latch is immediate
  on the next in-band frame — tier 1).

## 5. Algorithm and parameters (each value from the evidence)

```
p.sheep_trigger_y          0.85 -> 1.2   (A2)
p.sheep_clear_edge               NEW 1.0 (release coupling)
p.sheep_clear_time_fast          NEW 0.3 (release coupling)
unchanged: sheep_close_y 1.35, sheep_confirm_frames 2, sheep_min_x 1.2,
sheep_clear_time 2.5, sheep_min_hold 0.0, sheep_wait_timeout 15.0,
sheep_trigger_cooldown 8.0, sheep_release_free 3.5, sheep_min_path 85.0
```

**A2 — band 1.2 m.** Covers all 8 measured F1 offsets: max tested
(F1e, 1.13) + 0.06 m grid tolerance = 1.19 < 1.2; C8's 1.15 also inside.
Strictly inside the blocking band 1.35 → **invariant: every trigger body is
a potential blocker** (trigger ⊂ blocking), so the wait can only ever latch
on something that can block the corridor. The old065 test's explicit
0.65 m override still reproduces the old miss → the band is a parameter,
not hardcoded behaviour.

**No tier 2 (final state).** 486059d added a single-frame tier-2 latch
(n ≥ 42 points; S3 then absence-confirmed it and width-guarded it with
xspan < 0.55 m) to close the F2 isolated-visibility gap. The 8-recording
decision replay (§9a) measured three NEW false latches under 486059d on
static bale/wall look-alikes — dense single frames (n 46–119) in the same
density range as the decisive true sheep frames (42–184), so no point-count
or width gate separates them on the measured data. The latch was therefore
removed entirely: only the tier-1 2-consecutive-frame confirm remains. The
F2 isolated-visibility cases (F2b/c/d) are re-pinned to the documented no-
single-frame-latch contract (residual §8.1); the positive side is preserved
(run07 and run11 each keep their one latch — §9a).

**Release coupling — motion-trend key, fast tail 0.3 s, conservative
tail 2.5 s** (blocker (a), 07:20 UTC — supersedes the pure edge test).
The last *blocking* sighting (|cy| ≤ 1.35) and the one before it determine
the absence tail after the cluster leaves the trigger band:
- **Fast (0.3 s) only if the body is measurably leaving the lane: the last
  two blocking sightings show |cy| strictly growing (magnitude — the lane
  is symmetric, so the sign of cy is irrelevant and the growing-magnitude
  definition is what is implemented and tested) AND the last is ≥
  `sheep_clear_edge` = 1.0 m.** "Growing" across ≥ 2 sightings =
  *tends toward the edge / out of the lane*; a single sighting or a
  decreasing trend (body running inward past the edge, jitter) → 2.5 s.
  This is the literal fix for the inward-run case the blocker names:
  under the old edge-only rule, a body at |cy| = 1.15 that was at 1.30 one
  sighting earlier (running in) would have gotten the 0.3 s tail.
- `|cy| < 1.0` or single sighting (mid-lane): 2.5 s. The body may be
  standing there with a flickering return (measured absence gaps
  0.31–0.6 s); scenario B's 0.7 s gaps must be held — B1 invariant,
  unchanged.
- Why 0.3 s is safe in the growing case: 0.3 s = 3 × dt = one frame more
  than the tier-1 confirm latency, and the measured outward speed at the
  edge (run11: 0.17 m/frame) covers 0.3 m in 2 frames — a body that left
  the 1.35 m band while moving outward cannot be back inside it within
  0.3 s. If it were (pathology), the trigger re-arms immediately (no
  cooldown after non-timeout release) and re-latches on the next in-band
  frame — the stopped robot sits at free ≥ 3.5 m (B1 gate still required
  on the release frame), so a re-entry is met by a fresh wait, not by a
  re-creep.
- The prev-sighting magnitude is stored in `ControllerCore`
  (`_sheep_prev_block_cy`) and reset on latch, on release, and in
  `reset_state`; only *blocking-band* sightings (|cy| ≤ 1.35) update it,
  mirroring the "last blocking sighting" key of the current release.
- No release condition references a sheep speed or a wall-clock crossing
  duration: both τ values are visibility-tail constants keyed to the
  *measured last-sighting geometry*; the lane-free decision is the
  planner's measured corridor clearance (`last_free ≥ 3.5 m`), not a timer.

**Expected replay deltas (v2 reference, bit-exact per frame) — final state
(nodrop; verified against the regenerated reference after the char re-pin):**

| Capture | old wait window (4617cfc ref) | nodrop | why |
|---|---|---|---|
| clouds_900 | none | none | no clusters |
| clouds_1000 | none | none | f209 `|cy|` 1.35 > 1.2 (no trigger); f242 n=35 is an isolated single frame — no tier-1 confirm; `shc` 0→1 at f242 (in-band under 1.2) but the streak never reaches 2 |
| clouds_run07 | 227..305 | **227..305** (latch unchanged) | f226 in-band (streak 1), f227 confirm (streak 2) — the same 2-frame confirm as the old code; last block f230 (`|cy|` 0.84 < 1.0) → 2.5 s tail, release unchanged. The 486059d second episode 395..465 (f395 tier-2 single-frame latch, n=48) is GONE under nodrop (single frame, no tier-1 confirm) — verified delta vs the 486059d reference |
| clouds_run11 | 873..908 | **873..895** | latch f873 unchanged (2-frame confirm on the episode's second in-band appearance; the f865 single frame no longer latches — the 486059d tier-2 latch 8 frames earlier is gone); release via the trend-keyed fast tail: last two blocking sightings 1.03 → 1.20 (strictly growing, last ≥ 1.0) → 0.3 s, band exit f893 → **release 896** (old 909): **−1.3 s** |
| S1 (synthetic) | latch 1, wait to 39 | latch **1**, wait to 39 | no tier 2 → tier-1 confirm at frame 1 as in the old code (486059d latched at frame 0 via tier 2, n=630); slow 2.5 s tail (|cy|=0 < 1.0) → release frame 46, outside the 40-frame capture (unchanged) |
| S2 (synthetic) | latch 1, rel 151, re-latch 232 | latch **1**, rel **151**, re-latch **232** | no tier 2 → identical to the old code (486059d: latch 0, rel 150, re-latch 230) |
| S3–S10 | unchanged | unchanged | no sheep clusters in those scenes |

## 6. Fail-closed guarantees

1. Latch only on a measured in-band cluster (`|cy| ≤ 1.2 ≤ 1.35`): no GT,
   no track files, no hardcoded geometry.
2. Non-timeout release still requires `last_free ≥ 3.5 m` (planner's
   measured corridor clearance) — the lane-free decision is a measurement,
   not a timer.
3. Mid-lane disappearances keep the full 2.5 s tail (flicker protection;
   scenario B holds through 0.7 s gaps).
4. Static look-alike price unchanged: exactly one 15 s timeout wait +
   8 s cooldown.
5. No single-frame latch path exists (final state): a single dense frame,
   wide or narrow, cannot latch — the earliest latch is the tier-1 2-
   consecutive-frame confirm. The measured single-frame false clusters
   (n 46–119, §9a) are excluded structurally: no parameter choice can
   reintroduce a single-frame wait without this item going red.
6. After a non-timeout release the trigger re-arms immediately (no
   cooldown) → a re-entering body is re-latched on the next in-band frame.
7. `sheep_min_path ≥ 85 m` and all cluster shape gates unchanged.
8. No new parameters with unsafe defaults: all 2 new parameters
   (`sheep_clear_time_fast` = 0.3, `sheep_clear_edge` = 1.0) default to the
   analysed values and are declared in `racer.py` (live config, read by the
   char harness AST extractor).
9. **Fast release is trend-keyed, not position-keyed** (blocker (a)): the
   0.3 s tail requires the *measured* last two blocking sightings to show
   strictly growing |cy| with the last ≥ 1.0 m; a single sighting or a
   decreasing trend (body running inward at |cy| ≥ 1.0) always gets the
   conservative 2.5 s tail — pinned by test E (red/green).

## 7. Test strategy and re-pins (every pin change intentional, none silent)

**11-test file (`test_sheep_unrecognized_logs.py`) — 9 red → 11 green:**
- F1a–F1f: GREEN by band 1.2 + tier-1 latch at frame 1 (persistent body,
  2-consecutive-frame confirm); `mf ≥ 2.0` holds because the robot stops
  within 2 frames.
- F2a: GREEN, pin unchanged vs the 0.85 m baseline: the latch is frame 1
  (tier-1 2-frame confirm). 486059d moved it to frame 0 via the single-
  frame tier-2 latch; the removal reverts to frame 1 — no re-pin needed.
- F2b/c/d: re-pinned to the documented no-single-frame-latch contract: the
  wait never latches (no single-frame path; the tier-1 confirm never reaches
  2 on non-consecutive samples) — the deliberate trade-off of removing the
  latch that produced the measured false latches (§9a, §8.1). The premise
  is re-pinned accordingly: with no latch the robot stays on the reference
  trajectory, so the measured (cx, cy) mapping holds in EVERY sampled frame
  (not only the first).
- old065: unchanged (explicit 0.65 m band override → no trigger → same
  old-band miss; the release params are irrelevant without a latch).

**Contact fix (`test_sheep_contact_fix.py`) — 4/4 re-pinned + 1 new test:**
- A/B/C/D: `wf[0] == 1` (tier-1 2-frame confirm on the continuous fixture
  bodies, n ≈ 585) — the 486059d frame-0 pin reverted.
- D (clean release): release window `[46, 52] → [26, 34]` — last two
  blocking sightings 1.2 → 1.34 (strictly growing, last ≥ 1.0) → fast 0.3 s
  tail (release ≈ frame 27, old ≈ frame 49). B and C release windows
  `[148, 154]` unchanged (timeout release 151 → 150, inside the window).
- **Test E (new, red/green, blocker (a))**: "a body running *inward* at
  |cy| ≥ 1.0 must not fast-start" — redesigned for the final state. In-band
  and blocking on frames 0–1 (|cy| = 1.15, tier-1 latch at frame 1), one
  INWARD step on f2 (|cy| = 1.05, still at/above the 1.0 m clear edge),
  absent from f3 on. The blocking |cy| trend across the last two sightings
  is DECREASING (1.15 → 1.05) with the last ≥ 1.0 → conservative 2.5 s
  tail (release ≈ frame 28); the pre-(a) edge-only logic (last 1.05 ≥ 1.0)
  would have given the 0.3 s fast tail (release ≈ frame 6). Asserts release
  ∈ [26, 34] → RED before (a), GREEN after.

**T7 off-probe (`test_stillstand_hold1.py`):** fixture regenerated with
`test/debug/make_stillstand_off_probe.py`. The scene has no cluster → the
(v, w) trajectory stays bit-identical; only the meta `params` block grows
89 → 91 keys (`sheep_clear_edge` + `sheep_clear_time_fast`; the 486059d-era
third new key `sheep_single_frame_min_points` was dropped with the tier-2
latch). The drift guard then pins the new defaults.

**Characterization (`test/characterization/`):**
- `make_harness.py`: `HARNESS_COMMIT` → new code commit; `PINNED_FILES`
  blob SHAs for core.py/behavior.py/racer.py updated (replay_capture.py
  unchanged); `test_characterization.py::EXPECTED_HARNESS` to match.
- Regenerate all 3 references (`replay_reference.py`,
  `replay_reference_v2.py`, `synthetic_scenarios.py --write-reference`) —
  the tools' double-replay bit-identity self-check runs during
  regeneration; per-frame deltas vs the old reference recorded in the
  report (§4 table is the prediction to verify).
- S1/S2 `expectations` updated exactly as in §4; S3–S10 expectations
  unchanged (verified: their scenes contain no sheep cluster).
- `controller` asdict block in the v2 reference carries the new live params
  (that is the point of the re-pin).

**Not touched:** G1/G2 recovery tests, start-escape suite, debug-viz,
eval/dev-terrain config tests, audit tests (no sheep coupling).

## 8. Risks / documented residuals

1. **Single-frame crossings are not latched (final state)**: a crossing
   visible in a single 10 Hz frame — or in two non-consecutive frames —
   never latches: the tier-1 confirm needs 2 consecutive in-band frames.
   This is the direct trade-off of removing the single-frame latch that
   produced the measured false latches (§9a); F2b/c/d in the 11-test file
   and safeguard test 5 (run11 f865) pin it. No fixed sheep times or speeds
   were introduced to recover it; a crossing present for ≥ 2 consecutive
   frames latches exactly as before.
2. **run_23-class blind re-creep**: a sub-1 s burst invisible at the
   latch sample still releases B1-legal into a still-crossing body. Not
   fixable from lidar alone (no GT by rule); the immediate-re-latch
   property at least re-waits the moment the body is visible again.
3. **C8 (cy = 1.15) becomes trigger-eligible** under band 1.2 (it was
   report-only band miss). A static look-alike parked there costs the
   standard 15 s timeout wait — the same static-false-positive price as
   any in-band look-alike (design invariant, §6.4). The measured C8 body
   was a real sheep (contact occurred), so the wait is correct there.
4. **Open-loop replay caveat**: the 29-window and 4-capture numbers are
   open-loop (recorded odometry follows the old strategy) — same caveat as
   the crawl/still gates.
5. T7 fixture regeneration must keep the frame trajectory bit-identical
   (the generator is deterministic; T7's pin verifies it).
6. **t3r2-class continuous residual**: a continuous in-band static cluster
   (wall/terrain) still latches via tier 1 — measured t3r2: one 9.5 s wait
   per recording, identical under every variant, old and new. Present since
   the v0.4 base (4617cfc), not a regression of this fix; the static look-
   alike price (one 15 s timeout wait + 8 s cooldown) is the accepted design
   cost (§6.4).

## 9. 6 recordings / 29 windows — offline frequency check

Dataset: the 6 real stall-target recordings (t2r1..t2r4, t3r1, t3r2, 9599
frames, v2 schema, outside the package) and the 29 stall windows from
per-run window files (5+2+4+6+9+3, outside the package).
Method (offline, no Gazebo/ROS, single-threaded): replay every window
slice `[t0 − 0.5 s, t1 + 12 s]` (same PRE/TAIL as
`test/debug/still_crawl_replay.py`) through **both** controllers — old
(4617cfc) and new (this branch) — feeding the recorded sensor clouds and
odometry into `ControllerCore.process`, and collect the `shw/shc/shb/shd`
+ `free` trajectories.

Metrics (per recording and total):
- **trigger frequency**: windows with ≥ 1 in-band trigger cluster (new
  band) in the replayed frames; latch count old vs new; new-latch windows
  where old latched nothing (classified true by the base log's `shd`
  evidence / in-band cluster at the latch frame — construction: a latch
  always has an in-band trigger frame, so a "false wait" cannot start
  without a measured cluster).
- **false waits**: timeout releases (15 s) old vs new — the only wait
  class that can be "unnecessary"; must not increase.
- **wait-time reduction**: total shw seconds old vs new per recording;
  per non-timeout episode, the exit tail (last blocking sighting →
  release) old (2.5 s) vs new (0.3 s at the edge / 2.5 s mid-lane).
- **contacts proxy**: frames with `shw=1` and `free < 1.0 m` (re-creep
  zone) old vs new.

**9a. False-latch count (blocker (b)) — final, measured.**

Decision replay: 8 recordings × 4 controller variants, full-run open-loop
mode (authoritative; the window-slice cross-check is unreliable where the
window t0 cross-check mismatches — t2r4, t3r2). Variants: `new` = 486059d
(band 1.2 m + immediate single-frame tier-2 latch, n ≥ 42); `s3` = the
preserved S3 snapshot (absence-confirmed tier-2 + xspan < 0.55 m);
`motion` = the odometry-compensated motion-evidence tier-2 (min_speed
0.25 m/s × min_age 0.2 s — TENTATIVE at measurement time); `nodrop` =
486059d minus the single-frame tier-2 latch (final state). The `old`
(4617cfc) column comes from the baseline replay of the 6 stall runs.
Method and per-frame data sources are the §9 ones, plus:

| run | old | new (486059d) | s3 | motion | **nodrop (final)** |
|---|---|---|---|---|---|
| t2r1 | 0 | 0 | 0 | 0 | **0** |
| t2r2 | 0 | 1 (5.6 s) | 0 | 0 | **0** |
| t2r3 | 0 | 1 (2.6 s) | 0 | 0 | **0** |
| t2r4 | 0 | 0 | 0 | 0 | **0** |
| t3r1 | 0 | 1 (12.6 s) | 0 | 0 | **0** |
| t3r2 (continuous residual) | 1 (9.5 s) | 1 (9.6 s) | 1 (9.5 s) | 1 (9.5 s) | **1 (9.5 s)** |
| run07 (no GT) | — | 2 (26.1 s) | 2 (25.7 s) | 1 (14.0 s) | **1 (14.0 s)** |
| run11 (no GT) | — | 1 (6.9 s) | 1 (6.8 s) | 1 (5.4 s) | **1 (5.3 s)** |

(— = not re-measured for `old`: the baseline replay covered the 6 stall
runs; the 4617cfc-era behaviour of run07/run11 is the characterisation
reference, run07 227..305 and run11 873..908.)

Classification split (full-run mode, all variants):
- **Bales**: t2r2 only (latch-frame cluster n=119, xspan 0.62 m, |cy|
  0.80 m, 93.1–98.7 s). 486059d: 1 false latch; s3/motion/nodrop: 0.
- **Wall/terrain**: t2r3 (n=46, xspan 0.59 m, |cy| 1.05 m, 92.5–95.1 s)
  and t3r1 (n=54, xspan 0.58 m, |cy| 0.97 m, 139.8–152.4 s). 486059d:
  2; s3/motion/nodrop: 0.
- **Persons**: 0 false latches in full-run mode for every variant.
- **Continuous residual (not a new false latch)**: t3r2 — one 9.5 s wait
  per recording, latched via tier 1 under every variant, old and new
  alike; present since the v0.4 base (documented, §8.6).

Tripwire context: 0 timeout (15 s) releases in every variant and every
mode; the longest nodrop wait is 14.0 s (run07 77.5–91.6 s, sheep-side) —
the static look-alike price (one 15 s timeout + 8 s cooldown) is the worst
case and it never fires on the measured data.

Positive side (sheep-side, no GT): run07 keeps one latch under nodrop
(77.53–91.57 s = the 226..305 episode, tier-1 confirm) — episode-
identical to motion; the 486059d second episode (109.25–121.00 s, the
f395 tier-2 single-frame latch, n=48) is NOT latched by nodrop or motion —
the documented single-frame residual (§8.1; no per-frame GT to confirm
whether it was a true sheep). run11 keeps one latch under every variant
(release at 198.31 s for all); the nodrop latch starts at 193.01 s
(tier-1 confirm on the episode's second in-band appearance — 486059d's
tier-2 latch at 191.45 s is gone), same episode as motion (192.90 s).

**Decision (10:33 UTC order; no further experiments):** ship motion only
if it separates something on the 6 real recordings that nodrop does not.
It does not: motion and nodrop agree on every latch of every recording —
same episodes, same releases; the only difference is the in-episode
latch-start frame (≤ 0.11 s on run11). On the three measured false latches
both are 0, and nodrop's 0 is a structural guarantee (no single-frame path
can exist) while motion's 0 rests on a displacement floor (0.25 m/s ×
0.2 s ≈ 5.5 cm of odometry-compensated centroid motion) that static-
cluster odometry noise has not been shown to stay below, with the speed
parameter still TENTATIVE. **Winner: nodrop — the single-frame tier-2
latch is removed entirely.** Band 1.2 m + tier-1 confirm + trend-keyed
release tail remain; no fixed sheep times or speeds are introduced. Goal
met: **0 new false latches per run** vs 4617cfc on all 6 stall recordings
(t2r2/t2r3/t3r1 gone; t3r2 is the pre-existing residual, not new).

**9b. 48-run scored-run acceptance (Gazebo, not runnable offline):**
sheep wait ≤ 4.5 s per run (v0.4: 6.7 s), contacts ≤ 4 % per crossing,
paired difference > 0. Offline substitutes recorded in the report: the
exit-tail reduction (2.5 s → 0.3 s on growing band-edge exits; verified
run11-class crossing under the final state: latch frame unchanged + fast
tail, release 909 → 896, −1.3 s) and the §9/9a frequency numbers. Gazebo verification
stays in the runbook for the scored session.

Logs and the result JSON live outside the package (session scratch).
Numbers land in the implementation report (external).

## 10. Out of scope

Gazebo/scored runs, cameras, recovery/hold/crawl features, main's dirty
`core.py`, other worktrees/references. No push, no issues.
