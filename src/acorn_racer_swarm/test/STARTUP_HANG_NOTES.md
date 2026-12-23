# Swarm startup-hang: root cause, fix, audit, repro plan

Status: worktree `swarm-startup-hang`, diff UNCOMMITTED (integrate as one
independent commit, separate from the terrain fix). All work offline; no
Gazebo/Docker was run.

Integration note: the repo `.gitignore` has `/src/*`, so the five NEW files
(`test/audit_startup_hangs.py`, `test/test_audit_startup_hangs.py`,
`test/test_racer_node.py`, `test/repro_no_clock_harness.py`,
`test/STARTUP_HANG_NOTES.md`) need `git add -f src/acorn_racer_swarm/test/...`
to enter the commit (the modified `scripts/racer.py` is tracked and shows
in a plain `git diff`).

## 1. Root cause (per main/user correction — accepted)

The node runs with `use_sim_time: true` (launch/racer.launch.py). In the
container's rclpy (ROS 2 Lyrical), `Node.create_timer(...)` without an
explicit clock uses the node's (sim) clock, which only advances on
`/clock` messages. In the incident run
(`round1_terrain_dev/logs/run_06_attempt_1_...log`) Gazebo published
`/ouster/points` at 9.4 Hz and `/odom` at 50 Hz, but the `/clock` bridge
(advertised, 1 publisher) delivered no messages. Consequences, all
consistent with the log:

* the 0.05 s publish timer never fired after the first tick -> no
  `/cmd_vel` after the first telemetry line (`cmd=(3.00, 0.00) ...
  dist=0.0`), run spun until the 660 s harness timeout;
* `_maybe_log()` throttled on `get_clock().now()` -> frozen sim clock ->
  at most one cmd line total (exactly the observed signature);
* the stale-brake (`time.monotonic` based) could not help because it is
  executed *from* the dead timer.

Subscription recreation / respawn was ruled out (and removed from the
candidate set): `_cloud_callback` demonstrably ran (n=3393 points
processed in the first cmd line), and the template controller (no
`use_sim_time`, steady default timer, zero cmd telemetry by design)
shows 0 startup hangs in the same logs.

## 2. Log audit (offline, per-run segmentation)

Tool: `test/audit_startup_hangs.py` (pure Python; reuses
`run_eval_resumable.is_physics_crash_line`; splits `eval_run.log` files on
`=== Run N/M ===`; per-run, not whole-file). Verified against the live
main tree at scan time (2026-12-23, tree kept growing by main between
scans):

| controller | runs | startup_hang | physics_crash | finished | open |
|------------|------|--------------|---------------|----------|------|
| swarm      | 124  | **3**        | 0             | 120      | 1    |
| template   | 56   | 0            | 7             | 48       | 1    |
| none (record/capture logs) | 5 | - | - | - | - |

Hang = controller ready + **≤2 `cmd=` lines** + no physics crash + no
evaluator finish. All three swarm hangs have the identical signature
(single cmd line at `dist=0.0`, then silence):

1. `round1_terrain_dev/logs/run_06_attempt_1_...log` (the incident, end: 660 s timeout)
2. `swarm_control/logs/run_16_attempt_1_...log` (end: 660 s timeout)
3. `logs/A_practice180_v6.log` (legacy 2026-12-22 01:16 run, log truncated at the cmd line)

Notes on the "2 cases in 58 logs" figure: my full-tree scan counts 124
swarm run *segments* (87 swarm files + `eval_run.log` segments), i.e. the
2 named timeout hangs plus #3 above. `final_validation_after/` is
**absent** from the tree (only `before`/`after2`/`speed2`); all three
existing `run 12/12` segments are healthy (148-155 cmd lines,
finished), so the remembered "old run12 with one controller line" is best
matched by `A_practice180_v6.log` (#3). Template is classified on
`Freespace racer started` + evaluator `first /cmd_vel received` (it emits
no cmd telemetry by design — 0 cmd lines there is normal, not a hang).
Physics crashes (ODE/gz-1 exit -6) all belong to template runs; the
`depth_image_converter` death (exit 127, `python3\r` shebang) is known
environment noise and is explicitly not counted as a crash. The one
"open" swarm run (`swarm_terrain_dev/run_02_attempt_1`, 66 cmd lines,
evaluator started, log truncated mid-run; an attempt_2 exists) is NOT a
hang.

## 3. racer.py changes (diffstat)

```
src/acorn_racer_swarm/scripts/racer.py | ~75 lines changed
```

* **Steady-time publish loop** (the fix): timer created via
  `_create_steady_timer(0.05, _publish_command)` ->
  ROS 2 Lyrical's actual API
  `self.create_timer(period, callback, clock=Clock(clock_type=ClockType.STEADY_TIME))`.
  The signature was verified inside the container
  (`Node.create_timer(timer_period_sec, callback, callback_group=None, clock=None, autostart=True)`;
  `Clock(*, clock_type=...)`). No subscription recreation, no respawn, no
  launch change.
* **`time.monotonic` everywhere it matters**: log throttle
  (`_throttled(key, interval)`, wall clock), startup watchdog, publish-stall
  check. Remaining `get_clock()` uses: only the fallback for a
  zero/missing lidar stamp (stays sim-time, documented) — the controller's
  rule time still comes from `msg.header.stamp`, unchanged.
* **Startup watchdog** (diagnostic only): after node ready, if no valid
  cloud within `cloud_start_timeout_s` (default 10 s wall), throttled
  warning (`status_log_interval_s`, default 5 s) with counters — no restart,
  no publish before warmup (gate unchanged).
* **Counters + visible failures** in `_cloud_callback`:
  `received / converted / parse_errors / dropped`; silent
  `except: return` replaced by throttled warning
  (`error_log_interval_s`, default 0.5 s) with exception type/message.
* **Publish-stall safety net**: if clouds keep arriving but the publish
  timer stopped (e.g. steady-timer API silently fell back to sim clock), a
  throttled warning fires from the cloud callback.
* New params (all defaulted, launch file untouched):
  `cloud_start_timeout_s=10.0`, `status_log_interval_s=5.0`,
  `error_log_interval_s=0.5`.

Behaviour in the healthy case is unchanged: same warmup gate, same 20 Hz
cadence (now wall-bound, so it survives sim slowdown and missing /clock),
same controller commands, same stale-brake values.

## 4. Tests (offline, `PYTHONDONTWRITEBYTECODE=1`, plain CPython+numpy)

New:
* `test/test_racer_node.py` — 16 tests, fake ROS via sys.modules (no
  rclpy installed). Pins: explicit steady-clock timer creation,
  publish-without-/clock, no-publish-before-warmup, warmup gate, ~20 Hz
  wall rate, stale-brake with frozen sim clock, parse-error counting +
  throttling, empty/malformed drops, counter consistency, startup watchdog
  warning, publish-stall warning, cmd-log wall throttling.
* `test/test_audit_startup_hangs.py` — 10 tests: segmentation (preamble /
  whole-file / N-M labels), swarm vs template markers, hang classification
  (incl. 0-cmd open-end), crash ≠ hang, exit-127 noise ≠ crash,
  foreign-node `cmd=` lines ignored, `--max-cmd` threshold, old
  wall-centreline variant, CLI exit codes + JSON report.

Preserved (all still pass, unchanged): `test_core.py` (31),
`test_run_eval_resumable.py` (32), `test_eval_configs.py` (8),
`test_dev_terrain_configs.py` (9). Combined single-process run: 106 OK.

Container-only (not runnable offline, no ROS here):
`test/repro_no_clock_harness.py` — see §6.

## 5. Hypotheses

* H1 (adopted): sim-clock timer never fires without /clock. Fits every
  line of the log; template immune; fix is the steady timer.
* H2 (retired): DDS/QoS discovery race on `/ouster/points` — contradicted:
  callback ran (points processed in first cmd line).
* H3 (retired): exception swallow in `_cloud_callback` — the swallow is
  real but only affects malformed clouds; with 0 clouds it cannot produce
  "one cmd line". Still fixed (counters + throttled logs) as diagnostics.
* H4 (resolved): container introspection showed Lyrical's
  `Node.create_timer` takes `clock=Clock(clock_type=...)`; the earlier
  `clock_type=`/`Timer` fallback draft crashed at import/startup and was
  replaced before adoption. Harness runs below prove behaviour.

## 6. Main-pause repro result (completed, no long evals)

- Build in container: `colcon build --packages-select acorn_racer_swarm` rc=0.
- Synthetic harness, **no /clock publisher**:
  `repro_no_clock_harness.py --duration 15` -> **PASS**,
  260 `/cmd_vel` in 15 s (17.3 Hz wall), max `linear.x`=3.00 m/s,
  `/clock` observed=0.
- Control run with `/clock`: `--with-clock --duration 15` -> **PASS**,
  208 `/cmd_vel` (13.9 Hz measured in this synthetic harness; the node's
  0.05 s steady timer targets 20 Hz wall), max `linear.x`=3.00 m/s,
  `/clock` observed=742.
- Harness fixes applied during pause verification: correct
  `point_cloud2.create_cloud_xyz32`, `rclpy.spin_once(node, timeout_sec=...)`,
  and both publisher/racer on ROS_DOMAIN_ID=42.
- Evaluator-without-/clock: **not reproduced honestly** in Gazebo because
  forcing the simulator bridge clock to fail would require modifying the
  simulator/launch, which is forbidden here. The evaluator plugin's log
  states timing starts on the first `/cmd_vel`; with this fix `/cmd_vel`
  flows even with an absent `/clock`, so evaluation is expected to start;
  actual Gazebo fault injection remains unverified.

## 7. Risks / uncertainties

* Stale-brake is wall-time based (pre-existing): under extreme sim
  slowdown (>~1.25 s wall per sim s) the brake could trip while the sim is
  alive. Pre-existing behaviour, unchanged by this diff; the 0.8 s limit is
  a param (`stale_timeout`), raise it if a slowdown-heavy run shows
  spurious brakes.
* If lidar stamps ever freeze while the wall flows (sim frozen, bridge
  alive), the controller's stamp-time base diverges from wall; the brake
  stops the robot and the new warnings make it visible — no silent hang
  remains in any combination.
