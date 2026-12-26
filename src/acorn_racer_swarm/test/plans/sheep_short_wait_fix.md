# Plan: sheep wait shorten (shortwait, base 0303b66)

## Rule (final)

Switch `sheep_short_release_enable` (constructor kwarg + ROS param,
default **OFF**, NOT a `ControllerParams` field). When ON, a latched
sheep wait additionally releases **early** (non-timeout, no cooldown)
when the persistent interval

```
no trigger-band cluster (shc == 0)  AND  free >= sheep_release_free
```

has held >= `SHEEP_SHORT_CLEAR_S` = **1.0 s** (module constant in
`behavior.py`; a visibility commitment above every measured absence
gap 0.31-0.6 s flicker / 0.7 s scenario B / 0.94 s widest cloud gap
(run07/run11) -- not a sheep time). The release is only evaluated in
the existing else branch, i.e. once the body is no longer a blocking
sighting (`shb == 0`) and the hold is done -- the short release never
fires while a body blocks the lane. The 15 s timeout + 8 s cooldown
and the base 2.5 s absence tail are unchanged.

**v0.6 note (port of the f7b18af semantics):** this base has NO
inward/leaving trend tails and no `sheep_clear_time_fast` fast tail
(those belong to the sheep-correction line, 4b4b3dc) -- the trigger
band is `sheep_trigger_y` = 0.85 m, the blocking band
`sheep_close_y` = 1.35 m.  No new regime, parameter or threshold is
invented: a body that leaves the blocking band with the corridor
measured free qualifies for the short release like any other latch,
and a flickering/re-entering body is still excluded by the interval
semantics (any `shc > 0` or `free < 3.5 m` frame breaks the 1.0 s
commitment).

Why 1.0 s, not `sheep_clear_time` (2.5 s): a 2.5 s interval
reproduces the baseline tail exactly on a pure absence (no measured
gain; the offline paired delta must be > 0).  1.0 s shortens
tail-dominant waits (t3r2: 9.57 s -> ~8.0 s in the 10 Hz replay)
while the flicker protection stays in force via the interval
semantics.

## Changes (own package only)

- `scripts/core.py`: ctor kwarg `sheep_short_release_enable=False`;
  state `_sheep_free_since` in `__init__`/`reset()`; flag reset-immune.
- `scripts/behavior.py`: `SHEEP_SHORT_CLEAR_S`; interval tracker in
  `_update_sheep_wait` (only while waiting); `short_ok` in the release
  branch (existing else branch only); `_sheep_free_since` reset on
  latch + release; `sfr` debug key written only when ON and waiting.
- `scripts/racer.py`: param declared outside `ControllerParams(...)`,
  passed as kwarg; `sfr=` 1 Hz token guarded like the start-escape
  extras (the existing 1 Hz key order stays untouched when OFF).
- OFF path: no state read on the base release path, no new debug key
  -> bit-identical (T7 off-probe + char `--live` as proof).

## Tests (TDD, red first)

`test/test_sheep_short_release.py` (10 Hz closed loop, contact-fix
harness): P dwell-in-band-then-exit -> ON ~frame 30 / OFF ~frame 55
(paired delta >= 20 frames, ON release at `shb == 0` with
`free >= 3.5`); N1 flicker 0.7 s gaps -> frame-identical 15 s
timeout; N3 static in-lane -> 15 s timeout unchanged, no re-latch in
the cooldown; N4 closed free gate (barrier) -> no short release
(15 s timeout like OFF); N5 single-frame trigger-band bursts -> no
latch on either core (no new latch/trigger path) and no `sfr` key
while never waiting; OFF bit-identity (explicit OFF vs default
construction: (v, w) + debug KEY LISTS + regime paths, no `sfr`
key).  RED verified on 0303b66 (6/6 `TypeError`: unexpected
constructor keyword `sheep_short_release_enable`).

The f7b18af N2 "inward runner" scenario is deliberately NOT ported:
its body shape (|cy| 1.05-1.15 m outside the 0.85 m trigger band)
never latches on v0.6, and v0.6 has no inward-trend regime to exclude.

## Verification (offline)

1. Legacy suites all green (core, racer, behavior, seams, contact,
   hold/T7, start-escape, eval configs, executable modes, debug_viz,
   dev-terrain, resumable, audit, startfix-lost) + the new
   short-release suite.
2. Characterization pins + `--live` bit-exact replays green;
   `ControllerParams` asdict key count unchanged.
3. Tradeoff replay 18 recordings (+2 target captures): base
   (worktree at 0303b66) vs candidate OFF (0 (v, w) / telemetry
   diffs, no `sfr` key) vs candidate ON (release frames / tail
   deltas, latches/timeouts/zone/touch proxies not worse, no new
   false waits or contacts; trigger census ECHT/FALSCH/UNKLAR from
   the external GT streams only).

## v0.7 port (run_85 fix, corrected interval rule)

The measured 96-run series exposed a premature release (run 85):
while a candidate sat in the BLOCKING band only (|cy| = 1.29 m:
inside 1.35 m, outside the 1.2 m trigger band, corridor free), the
old trigger-band-only interval rule kept maturing; the first
band-empty flicker frame then released the stopped robot at full
speed (second stop / second early release / sheep contact,
penalty 25).  Corrected rule: the persistent interval is keyed to
BOTH bands -- it accumulates only on frames with

```
no trigger-band cluster (shc == 0)  AND  no blocking-band candidate
(shb == 0)  AND  free >= sheep_release_free
```

and a blocking-band candidate (`shb > 0`) resets it to None on that
frame.  The release stays in the existing else branch (non-blocking,
hold done) plus the matured interval; 15 s timeout, 8 s cooldown,
tier-1, the trend-keyed fast tail (base rule, unchanged) and the
2.5 s tail are untouched; no new threshold or parameter (still only
`SHEEP_SHORT_CLEAR_S` = 1.0 s); the switch stays a default-OFF
constructor keyword outside `ControllerParams`; the OFF path is
bit-identical (no state read, no debug key, no code path on the base
release).  State cleanup on release is unchanged (base cleanup).

Tests: scenario P re-pins its ON release window to the corrected
semantics (band exit t = 3.0 s + 1.0 s interval -> ~frame 40, paired
delta now the 1.5 s difference between the 1.0 s interval and the
2.5 s tail, not the old mature-during-dwell window); new scenario R85
(run_85 frame semantics: blocking-band-only dwell |cy| = 1.29 m,
0.3 s band-empty flicker at t = 2.0 s, final band exit t = 4.0 s) is
RED on the pre-fix candidate (release at the flicker, t = 2.0 s,
full-speed resume asserted) and GREEN on the fix (hold through the
flicker, release at t = 5.0 s, shb == 0 at release, free >= 3.5 m).
The combo suite (test_sheep_short_prereg_combo.py) re-pins C1
(interval starts on the first both-bands-empty frame after the
blocking dwell, not on the first trigger-band-free frame) and C3
(the interval does NOT mature while a body dwells in the blocking
band; ON release after the band exit + 1.0 s; OFF pays the full
tail) to the same corrected semantics.

## Limits

No Gazebo measurement here; replay is open-loop on recorded
odom/clouds (release timing can differ from the node on episodes
with NO_CLOUD runs or late-free episodes -- anchored to 1 Hz node
logs); the offline wait-seconds delta is a ceiling, the paired
scored-run delta stays with the 96-run Gazebo measurement.
