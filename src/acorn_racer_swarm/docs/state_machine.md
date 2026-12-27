# ACORN swarm controller — state machine (v0.7)

**Version.** Target tag `swarm-v0.7-sheep-package` (publication tag set by Claude; no local commit hash). This page is derived from the v0.7 controller code in `scripts/behavior.py`, `core.py`, `perception.py`, `planner.py` and `racer.py`; the changed sheep arrows are traced in the v0.7 source map and unchanged legacy arrows keep the archived v0.6 traces. Numbers are effective v0.7 defaults, listed in the collapsed tables at the end.

A frame walks the first-owner chain: the first claiming branch sets `last_command` and `last_behavior_path = (entry, issuing)` and returns immediately. Expired windows, a hold cancel and a guard handback fall through to lower ranks in the same frame. `NO_CLOUD` frames have `last_behavior_path = None`.

## Overview
```mermaid
stateDiagram-v2
    direction LR
    Drive --> SheepWait : sheep blocks lane
    SheepWait --> Drive : lane clear
    SheepWait --> Drive : timeout
    Drive --> Hold : blocked ahead
    Drive --> Reverse : circling detected
    Hold --> Drive : path reopened
    Hold --> Reverse : rear is free
    Reverse --> Drive : reverse ends
    Reverse --> Spin : rear blocked
    Spin --> Drive : path opens
    Drive --> Lost : track lost
    Lost --> Drive : heal or timeout
    Drive --> NoData : sensor dropout
    NoData --> Drive : data returns
    state "Drive" as Drive
    state "Sheep wait" as SheepWait
    state "Hold" as Hold
    state "Reverse" as Reverse
    state "Spin escape" as Spin
    state "Lost track<br/>(start guard)" as Lost
    state "No sensor data" as NoData
```

Sheep wait v0.7 overview: a trigger confirms on 2 frames (3 when either frame touched the band edge `|cy|>sheep_clear_edge=1.0 m`); a timeout release sets the next wait to `7.5 s` instead of `15.0 s` (full `15.0 s` back on a normal release or `≥20 m` own path distance) and anchors the last blocking spot in the world for `90 s` within `1.0 m`, suppressing only the identical stationary rest object while a moving sheep still holds; the normal absence tail is `2.5 s`, shortened to `0.3 s` only for a strictly leaving body; a single dense frame arms a 20-frame pre-alert that holds at the release line but never latches.

## Rank order in `behavior_step`
```mermaid
%%{init: {"flowchart": {"nodeSpacing": 22, "rankSpacing": 28, "padding": 6}}}%%
flowchart TB
    SG["1 start guard<br/>owns frame?"]
    SW["2 sheep wait<br/>owns frame?"]
    SP["3 spin window<br/>owns frame?"]
    RV["4 reverse window<br/>owns frame?"]
    HD["5 hold window<br/>owns frame?"]
    OR["6 orbit check<br/>owns frame?"]
    ST["7 stuck check<br/>owns frame?"]
    SG -->|"no"| SW
    SG -->|"yes"| LR["Lost"]
    SW -->|"no"| SP
    SW -->|"yes"| SWR["Sheep stop"]
    SP -->|"no"| RV
    SP -->|"yes"| SPR["Spin or cancel"]
    RV -->|"no"| HD
    RV -->|"yes"| RVR["Reverse or abort"]
    HD -->|"no"| OR
    HD -->|"yes"| HDR["Hold / reverse / abort"]
    OR -->|"no"| ST
    OR -->|"yes"| ORR["Reverse or abort"]
    ST -->|"no"| DR
    ST -->|"yes"| STR["Hold / reverse / abort"]
    DR["8 drive tail<br/>owns frame?"] -->|"pre-alert ON, armed<br/>and last_free < 3.5 m"| PRS["Sheep pre-alert stop"]
    DR -->|"otherwise"| DRR["Planner command"]
```
The eight checks are the exact evaluation order; a `yes` claims the frame and returns, a `no` continues down. The `stuck` box groups the two code checks: hold start while `hold_done` is false, then restart reverse/AB4 once it is true; the drive tail always owns its frame and first returns a `SHEEP_PREREG` pre-alert stop when that switch is ON, the pre-alert is armed and planner `last_free<3.5 m`, otherwise the planner command. A hold window that is not active, or is cancelled by a forward gap above 0.08, takes the `no` path into the orbit check and falls through to lower ranks.

## Case 1 — normal driving
```mermaid
flowchart TB
    Q{"Obstacle points?"} -->|"none"| Open["Open drive"]
    Q -->|"present"| Arcs["Score corridor arcs"]
    Arcs -->|"free corridor"| Move["Steer and scale speed"]
    Arcs -->|"stop band hit"| Stop["Planner stop"]
```
With no obstacle points the planner issues `(3.0, 0)` and free travel 10.0 m; otherwise it scores constant-curvature arcs `k∈[−0.35, 0.35]` from 0.5 m to 10.0 m, blends curvature at `steering_filter=0.55`, and steers `omega=kappa·v` clamped to ±2.5 rad/s with outer-wheel cap `v+0.186·|omega|≤3.0`. The plan drives only when free travel exceeds `stop_distance=0.90 m` and scales linearly to 3.0 m/s at `slow_distance=3.5 m`; `v_clear≤0.05` yields `(0,0)` and `DRIVE/planner_stop`, while the early start gate restricts arcs to `|k|≤0.1` when active. A frame with no earlier claim reaches the rank-8 tail and returns the planner command as `DRIVE/planner_open`, `DRIVE/planner_drive` or `DRIVE/planner_stop`; a cancelled hold yields `DRIVE/hold_cancel` there when nothing later claims.

![rows](screenshots/swarm-v0.6-startguard_gazebo_1.jpg) ![debug view](screenshots/swarm-v0.6-startguard_rviz_1.jpg)
![curve](screenshots/swarm-v0.6-startguard_gazebo_2.jpg) ![curve sequence](screenshots/swarm-v0.6-startguard_curve.gif)

## Case 2 — stopping before an obstacle
```mermaid
flowchart TB
    Stop["Planner stop"] -->|"still blocked"| Hold["Hold"]
    Hold -->|"gap opens"| Drive["Drive again"]
    Hold -->|"ends, rear free"| Reverse["Reverse"]
    Hold -->|"ends, rear blocked"| Abort["Zero or spin abort"]
```
When the chosen arc's free travel is at most 0.90 m the planner stops; after `command[0]≤0.08` lasts 1.2 s, a cooldown-open stuck frame with `hold_done=False` enters `HOLD/hold_start`. With the shipped short-hold switch the hold lasts 9.0 s only with debug sheep evidence (`shw` or `shc+shb`), otherwise 1.5 s; a forward gap above 0.08 cancels it and falls through (`DRIVE/hold_cancel` at the tail if nothing later claims), while expiry sets `hold_done=True` and calls `reverse_start_holdend` when `_reverse_budget>0` or AB2 else. The shared rear corridor check caps reverse at 1.4 s and aborts at zero budget when less than 0.15 m of allowed motion remains (0.29 + 0.15 m envelope).

## Case 3 — reverse window and its abort
```mermaid
flowchart TB
    Start["Reverse start"] -->|"window opened"| Rev["Keep reversing"]
    Rev -->|"deadline passes"| Later["Later checks"]
    Rev -->|"rear blocked, spin armed"| Spin["Spin escape"]
    Rev -->|"rear blocked, no spin"| Zero["Zero command, cooldown"]
```
`_start_reverse` opens the window for `_reverse_budget` (at most 1.4 s), sets cooldown to window end plus 0.5 s, increments `recovery_count`, clears `_zero_since` and odometry histories, and issues `(−1.2, 0)`. Each active frame is `reverse_run`, clamping the deadline to `now+budget` without clearing histories or the counter; when budget reaches zero (the rear clearance stop envelope fails), AB1 clears the deadline, zero timestamp and histories. AB1 then arms `_maybe_start_escape` after the required abort streak (`SPIN/abort_ab1_spin`) or zeroes on 0.5 s cooldown (`DRIVE/abort_ab1`); at deadline expiry `_window_expiry` clears histories and steering and the chain continues at rank 5 (hold) and lower ranks.

## Case 4 — start guard and start protection
```mermaid
flowchart TB
    Guard["Guard armed"] -->|"off-track streak"| Lost["Lost response"]
    Guard -->|"before rows tracked"| Protect["Start protection"]
    Protect -->|"gated planner"| Normal["Normal planner"]
    Guard -->|"rows tracked"| Off["Guard disarmed"]
    Lost -->|"rows tracked"| Off
    Off -->|"every later frame"| Normal
```

The shipped node enables the start guard; before `_seg_start_done` it latches a confirmed pose on rowok frames, and cumulative rowok frame time reaching `reacquire_window_s=3.0 s` sets `start_done`, clears any response, and permanently disarms guard handling. Before that latch, the planner start gate is active only with no confirmed pose, `path_distance<6.0 m`, no rowok and straight-free ≥6.0 m, re-argmaxing only `|k|≤0.1`; the far-field ground gate fires when the 6.75–10.0 m band misfits above 0.08 m, has at least 2 phantom cells or is unevaluable, setting `gg=1` and authorising the local envelope where supported. After the latch the far gate is skipped and the start gate is inactive, while rowok computation continues for telemetry.

![start guard debug view](screenshots/swarm-v0.6-startguard_rviz_2.jpg)

## Case 5 — lost track and start-escape response
```mermaid
flowchart TB
    Guard["Guard armed"] -->|"3-frame drift"| Lost["Lost response: return or reverse"]
    Guard -->|"guard passes"| Normal["Normal chain"]
    Lost -->|"reverse ends"| Reacq["Reacquire hold"]
    Lost -->|"rows return inside"| Normal
    Reacq -->|"window expires"| Halt["Halt"]
    Reacq -->|"rows return inside"| Normal
    Halt -->|"heal or timeout"| Normal
```

With a confirmed pose, `lost_streak_frames=3` moving frames (`|command[0]|>0.05`) with lateral deviation `|lat|>lost_lat_m=1.0 m` and both side-sector distances above 4.5 m trigger `_seg_lost` and latch `prev_kappa`; the response starts at −0.5 m/s with return steering when the rear is clear, `rowok=0` and off-axis, otherwise −1.2 m/s straight reverse, or zero-motion `LOST/hold` when the rear gap is below 0.59 m. Active lost frames recheck the rear every frame; when the reverse ends, the return crosses `|lat|<1.0`, or the rear closes, they enter a 3.0 s reacquire hold steering at `clip(kappa·0.5, ±escape_spin_rate)` followed by a 3.0 s halt. Heal (`rowok` inside `|lat|<1.0`) or halt timeout clears the episode, restores `prev_kappa` from the latched curvature and returns unowned so the chain resumes at rank 2 (sheep) and lower ranks; cumulative rowok time of 3.0 s preempts and disarms.

## Case 6 — sheep pre-alert, hold, release, timeout and anchor
```mermaid
%%{init: {"flowchart": {"nodeSpacing": 18, "rankSpacing": 22, "padding": 5}}}%%
flowchart TB
    Trig["Trigger frame<br/>cx≥1.2 m, |cy|≤1.2 m<br/>path≥85 m, no cooldown"] -->|"dense ≥42 pts"| Pre["Arm pre-alert<br/>20 frames (2.0 s);<br/>quiet expire at 20 frames"]
    Pre -->|"free < 3.5 m"| PStop["SHEEP_PREREG stop<br/>(0,0)"]
    Trig --> Conf["Tier-1 confirm<br/>2 frames centre;<br/>3 at band edge"]
    Conf --> Check{"Fresh anchor r≤1 m, ≤90 s<br/>and identical stationary<br/>world point set?"}
    Check -->|"yes"| Supp["Suppress: streak reset,<br/>no wait (shsx)"]
    Check -->|"no: none, drift/new"| Latch
    Latch["SHEEP_WAIT (0,0)<br/>limit 15 s;<br/>7.5 s if stagger armed"] --> Wait["Stay stopped while blocking<br/>|cy|≤1.35 m; refresh last block"]
    Wait -->|"gone / hold done"| Timer["Absence timer<br/>|cy| trend of last two blocks"]
    Timer -->|"blocking back"| Wait
    Timer -->|"clear"| Tail["Tail 0.3 s if leaving<br/>(|cy|≥1.0 & growing)<br/>else 2.5 s"]
    Tail -->|"last_free ≥ 3.5 m"| Rel["Normal release:<br/>disarm stagger (15 s),<br/>no anchor"]
    Latch -->|"waited ≥ limit"| TO["Timeout release:<br/>8 s cooldown; anchor<br/>world spot; arm stagger<br/>(next 7.5 s); 15 s back:<br/>normal release or ≥20 m<br/>own path (not waiting)"]
    Rel --> Drive["Same-frame fallthrough:<br/>rank 3 spin → lower ranks → tail"]
    TO --> Drive
```

A lane-centred low cluster (`cx≥1.2 m`, `|cy|≤sheep_trigger_y=1.2 m`, height 0.55–0.90 m, density thresholds in the collapsed tables) counts only after `sheep_min_path=85.0 m` and outside the trigger cooldown; with `sheep_min_hold=0.0`, two consecutive trigger frames latch `SHEEP_WAIT` `(0,0)`, or three consecutive frames when either confirm frame touched the band edge (`|cy|>sheep_clear_edge=1.0 m`). A single dense frame (`≥42` trigger points) arms the `20`-frame (`≈2.0 s` at 10 Hz) pre-alert, which holds `(0,0)` at the drive tail as `SHEEP_PREREG/prereg_stop` while planner `last_free<3.5 m`, expires quietly after 20 frames and never latches by itself; a latch clears it. While waiting, blocking clusters (`|cy|≤sheep_close_y=1.35 m`) keep the absence timer unset and refresh the last block sighting; a normal release needs `last_free≥sheep_release_free=3.5 m` and the tail `sheep_clear_time=2.5 s` (`0.3 s` fast tail only when the last two blocking sightings have last `|cy|≥1.0 m` and strictly growing `|cy|`, i.e. leaving the lane), whereas a timeout at the effective limit (`15.0 s`, or `7.5 s` after a timeout until a normal release or `≥20 m` own `path_distance` while not waiting) releases even while blocked, sets an `8.0 s` cooldown, arms the halved next limit and anchors the last blocking sighting in the world (`radius 1.0 m`, `window 90 s`); inside that anchor a later trigger latches only when it is not the identical stationary world point set (point identity `≤1e-6`, no drift or new anchor-near cluster), so a moving real sheep still holds (0 contacts in the moving-anchor test).

![blocking body ahead](screenshots/swarm-v0.6-startguard_gazebo_3.jpg) ![sheep hold sequence](screenshots/swarm-v0.6-startguard_sheep.gif)

## Case 7 — sensor-data failure and `_fallback`
```mermaid
flowchart TB
    Cloud["Valid cloud arrives"] -->|"first clouds"| Warm["Warmup"]
    Warm -->|"three clouds"| Pub["Publish last command"]
    Pub -->|"stream stalls"| Brake["No cloud: zero Twist"]
    Brake -->|"data returns"| Pub
    Cloud -->|"dropped before process"| Drop["Dropped frame"]
    Cloud -->|"empty after transform"| Fall["_fallback zero command"]
```

At the node, parse failures, empty clouds and malformed shapes are dropped before `controller.process`; only after `warmup_clouds=3` valid clouds does `have_cloud` open and the 0.05 s wall publish loop emit `controller.last_command`, while cloud-age above `max(0.8, stale_timeout)` publishes a zero `Twist`. The cloud subscriber also falls back from reliable to best effort immediately for a non-reliable publisher or after `cloud_qos_fallback_s=2.0 s` of post-start silence. Inside `process`, an empty input or a cloud that transforms to no finite robot points makes perception return `None`; `_fallback` issues `(0,0)` with `last_behavior_path=None`, clears `_hold_spot` only with short-hold enabled, and writes fresh debug only when the guard is present (both stale branches already emit zero).

## Case 8 — orbit / trapped-in-place detection
```mermaid
flowchart TB
    Moving["Moving forward"] -->|"3 s chord test"| Chord["Chord orbit test"]
    Moving -->|"6 s yaw test"| Yaw["Yaw orbit test"]
    Chord -->|"orbit found"| Orbit["Orbit detected"]
    Yaw -->|"orbit found"| Orbit
    Orbit -->|"rear free"| Rev["Reverse start"]
    Orbit -->|"rear blocked"| Abort["Zero or spin abort"]
```

Odometry position history over `recovery_orbit_window=3.0 s` triggers `orbit_stuck` when the span is at least 2.85 s, the endpoint lies within 1.3 m of the oldest sample and the forward command exceeds 0.3 m/s; the 6.0 s yaw history triggers on a ≥2.4 rad sweep without direction flip, implied radius 1.2–4.0 m, arc ≥0.5·span and chord within 0.15·arc. With cooldown open, an orbit opens `reverse_start_orbit` if `_reverse_budget>0`, otherwise AB3; the orbit detectors require forward command >0.3 m/s, whereas any forward command above `recovery_zero_speed=0.08` clears `_zero_since`, `hold_done` and (outside orbit) the abort streak/escape counter, and a cooldown-closed orbit falls through without claiming. The orbit reverse uses the shared `_reverse_budget` and `_start_reverse` helpers with the orbit issuing label.

## Case 9 — hold duration and re-arm invariant
```mermaid
flowchart TB
    Start["Hold starts"] -->|"blocked"| Stay["Hold stays"]
    Stay -->|"path opens"| Cancel["Hold cancelled"]
    Stay -->|"deadline reached"| End["Hold ends: reverse or abort"]
    Cancel -->|"progress 0.20 m"| Progress["Anchor cleared"]
    Cancel -->|"no progress"| Force["Immediate reverse attempt"]
```

With the shipped `hold_short_enable=True`, `hold_start` lasts 9.0 s only when debug sheep suspicion (`shw` or `shc+shb`) exists and 1.5 s otherwise; the legacy path-distance 1.5/9.0 s at 100 m is inactive. A forward gap above 0.08 cancels the hold and falls through (`DRIVE/hold_cancel` tail when nothing later claims) while retaining `_hold_spot`; odometry progress of at least `HOLD_REARM_MIN_PROGRESS_M=0.20 m` clears the anchor, while re-stuck below 0.20 m sets `hold_done=True` (debug `hra=1`) and falls to rank 7 for immediate reverse or AB4. An expired hold sets `hold_done=True` and chooses `reverse_start_holdend` or AB2 through `_reverse_budget`.

## Case 10 — bounded spin escape
```mermaid
flowchart TB
    Abort["Recovery abort"] -->|"rear blocked again"| Spin["Spin in place"]
    Abort -->|"no spin yet"| Zero["Zero command"]
    Spin -->|"path opens"| Drive["Drive again"]
    Spin -->|"window ends"| Later["Later checks"]
```

Every `_abort_recovery` call increments `_rb_streak`; with `escape_enable=True` and streak at least `escape_after_rb=2`, `_maybe_start_escape` chooses the freer full 15–180° side (rear corridor excluded), alternates ties, and after `escape_max_repeats=3` alternates every cycle, setting a 0.8 s window and omega clipped to ±1.6 and ±max_turn_rate while clearing hold, histories and steering. While active, forward command at most 0.08 holds `SPIN/spin_hold` with `(0, escape_omega)`; forward above 0.08 cancels immediately to `DRIVE/spin_cancel` returning the planner command and keeping histories, while expiry runs `_window_expiry` and falls through after rank 3 to rank 4. AB1–AB4 share `_abort_recovery` but keep their deliberate explicit clear sets (AB1 window/zero/history, AB2 zero/hold and debug clear, AB3 no extra operation, AB4 `hold_done`); they always write `rec=0` and `rb=1`, optionally `rhold` (AB2 writes `0`), and `esc=1` only when the spin arms, in pinned order.

<details>
<summary>Code defaults, thresholds and branch details (v0.7)</summary>

All line numbers refer to the v0.7 source tree in this package (target tag `swarm-v0.7-sheep-package`). Values in `racer.py` are declared node defaults and override matching `ControllerParams` values; fixed `ControllerParams`/`StartEscapeGuard` defaults come from `core.py`.

| Group | Effective defaults and source |
|---|---|
| Node / publish | timer 0.05 s wall and steady clock (`racer.py:220,235-248`); `warmup_clouds=3` (`188`); `stale_timeout=0.6` (`core.py:79`) and `_stale_limit=max(0.8, stale_timeout)=0.8` (`racer.py:185`); `cloud_qos_fallback_s=2.0` (`racer.py:164-165`); startup watchdog 10.0 s (`racer.py:205-206`); lidar stamp time, zero-stamp node clock (`racer.py:401-407`) |
| Planner / speed | `max_speed=3.0`, `max_turn_rate=2.5` (racer override; core default 3.5), `steering_filter=0.55`, `path_half_width=0.32`, `slow_distance=3.5`, `stop_distance=0.90` (`racer.py:40-53`, `core.py:57-88`); `plan_k_max=0.35`, `plan_k_step=0.025`, `plan_range_m=10.0`, `plan_step_m=0.25`, `plan_first_m=0.5`, `plan_cell_m=0.10`, `plan_margin_m=0.02`, `plan_curvature_penalty=0.15`, `plan_balance_weight=0.5` (`core.py:80-88`); `k_outer_wheel=0.35/(2·0.94)≈0.18617` (`core.py:60`); heading grid 90° ±2.5° legacy only (`core.py:67-68`); open space command `(max_speed,0)`, `last_free=10.0` (`planner.py:297-317`) |
| Sheep wait | `sheep_wait_enable=True`, `sheep_min_path=85.0`, `sheep_confirm_frames=2`, `sheep_clear_time=2.5`, `sheep_clear_time_fast=0.3`, `sheep_clear_edge=1.0`, `sheep_release_free=3.5`, `sheep_min_hold=0.0`, `sheep_min_x=1.2`, `sheep_min_height=0.55`, `sheep_max_height=0.90`, `sheep_trigger_y=1.2`, `sheep_close_y=1.35`, `sheep_trigger_cooldown=8.0`, `sheep_wait_timeout=15.0`, `sheep_cell=0.30`, min cell points 3, min cells 5, min points 28, x span ≤0.72, y span 0.55–1.35, aspect ≥1.55·max(x,0.12) (`racer.py:54-65`, `core.py:90-145`); cluster region x 1.2–10.5 m, `|y|≤3.2 m` (`behavior.py:450-545`) |
| Sheep package v0.7 | node switches default ON and wired: `sheep_prereg_enable`, `sheep_static_rehold_enable` (+ `window=90.0`, `radius=1.0`), `sheep_edge_confirm_enable`, `sheep_timeout_decay_enable` (+ `reset_path=20.0`) (`racer.py:80-133`); `ControllerCore` kwargs default OFF (legacy bit path) (`core.py:276-284`); pre-alert arm points 42, frames 20 (`behavior.py:583,588`), reset path 20.0 (`597`); identity eps `1e-6` (`644`) |
| Sheep v0.7 transitions | pre-alert arm/expiry (`behavior.py:_update_sheep_wait 817-823,1031-1042`), tail stop (`behavior_step 1771-1776`); trigger list `810-813`; edge gate `_sheep_edge_confirm_ok 600-629`, confirm `853-857`; timeout stagger latch `867-871`, `timed_out 896-899`, arm/reset `979-985,1051-1056`; anchor transform `886-893,994-1023`; moving observation `_sheep_static_rehold_observe 669-735`, identity match `_sheep_static_cluster_identical 655-666`, suppress `_sheep_static_rehold_suppress 737-793`; release tail `943-952`, timeout cooldown `989` |
| Recovery / hold | enabled (`racer.py:40-70`, core default `True`); `recovery_zero_speed=0.08`, `recovery_stuck_time=1.2` (racer override; core 1.0), `recovery_reverse_speed=1.2`, `recovery_reverse_time=1.4`, `recovery_cooldown=0.5`, `recovery_hold_time=9.0`, `recovery_hold_time_early=1.5`, `recovery_early_path=100.0`, stuck-after-hold limit 0.35 (`behavior.py:1686`, `core.py:147-155`); `hold_short_enable=True` (`racer.py:122-126`), `HOLD_REARM_MIN_PROGRESS_M=0.20` (`behavior.py:1127`); `recovery_count`, histories, zero timestamp cleared by `_start_reverse` (`305-341`) |
| Rear corridor / orbit | rear check `True`, extent 0.29, margin 0.15, half width 0.25, min move 0.15 (`core.py:158-163`); band limit `1.2·1.4+0.29+0.15=2.12 m` (`behavior.py:166-194`); chord window 3.0 s, radius 1.3 m (`racer.py:66-67`); yaw orbit enabled, window 6.0 s, min sweep 2.4 rad, radius 1.2–4.0 m, min speed 0.5 m/s, chord tolerance 0.15·arc (`core.py:164-171`, `behavior.py:197-238`) |
| Spin escape | `escape_enable=True`, `escape_after_rb=2`, `escape_spin_time=0.8`, `escape_spin_rate=1.6`, `escape_max_repeats=3` (`core.py:177-187`); swept side sectors 15–180° excluding direct rear corridor `x≤−0.08, |y|≤0.25` with `max_range=12.0` fallback (`behavior.py:133-159`); omega clipped to `±max_turn_rate`, `escape_until=now+0.8`, cooldown until window end+0.5 (`241-296`) |
| Start guard | `start_escape_guard_enable=True` default, guard absent when off (`racer.py:77-79`); `start_gate_max_dist_m=6.0`, `start_gate_max_curv=0.1`, `start_gate_free_straight_min_m=6.0`, `far_gate_lo_factor=0.75` × `ground_range=9.0` = 6.75 m, `far_gate_hi_m=10.0`, `far_gate_phantom_min_cells=2`, rowok min points 4, x span 2.5 m, distance 1.0–4.5 m, lateral 2.0 m, sectors 15°–100°, `lost_lat_m=1.0`, `lost_streak_frames=3`, `reverse_speed_mps=1.2`, `reverse_max_s=2.0`, `reacquire_window_s=3.0`, `return_speed_mps=0.5`, `return_kp=2.0` (`core.py:215-265`) |
| Start guard wire thresholds | cumulative rowok time uses `max(now−last_t,0)` on rowok frames and disarms at 3.0 s (`behavior.py:1256-1261`); confirmed pose latched on rowok frames (`perception.py:531-552`); far gate residual threshold 0.08 = `local_ground_planar_tol` (`core.py:212`), phantom height `min_height=0.30` (`perception.py:287-326,477-519`) |
| AB1–AB4 explicit operations | `_abort_recovery` core `behavior.py:344-420`: AB1 call `1607-1613` clears reverse deadline, `_zero_since`, histories; AB2 call `1644-1650` clears `_zero_since`, `hold_done`, writes `rhold=0`; AB3 call `1703-1706` no extra operation; AB4 call `1757-1761` clears `hold_done`; all emit `rec=0`, optional `rhold`, `rb=1`, optional `esc=1` and spin if `_maybe_start_escape` returns true |
| Window expiries / cancel | `_window_expiry` resets cooldown `now+0.5`, zero_since, pos/yaw histories, heading/kappa/filtered omega/init (`behavior.py:422-443`); spin cancel returns planner command and keeps histories/steering (`1566-1584`); spin expiry clears spin/hold/anchor and falls through (`1590-1600`); reverse expiry clears its window and falls through (`1622-1623`) |

</details>

<details>
<summary>v0.7 source map — changed sheep arrows (tag swarm-v0.7-sheep-package)</summary>

Line numbers refer to the v0.7 source tree in this package. Targets are in the text of the arrow column; unchanged legacy arrows keep the archived v0.6 map below.

| ID | Diagram arrow | Code evidence (function: lines) |
|---|---|---|
| OV-01 | Overview `Drive → Sheep wait: sheep blocks lane` | `behavior.py:_update_sheep_wait 810-813` trigger list, `824-831` streak/edge memory, `853-885` latch; `behavior_step 1537-1555` claims `("SHEEP_WAIT","sheep_wait")` |
| OV-02 | Overview `Sheep wait → Drive: lane clear` | `_update_sheep_wait 943-952` tail threshold, release `953-985`; `behavior_step 1537-1556` continues |
| OV-03 | Overview `Sheep wait → Drive: timeout` | `_update_sheep_wait 896-899` effective limit, `950-952` timeout release, `979-1023` stagger arm + anchor; `behavior_step 1537-1556` continues |
| RK-03 | Rank `sheep wait → yes: Sheep stop` | `behavior_step 1537-1555` claims `SHEEP_WAIT/sheep_wait`; `_update_sheep_wait 853-885` latches |
| RK-04 | Rank `sheep wait → no: spin window` | `_update_sheep_wait 1085` returns waiting bool; `behavior_step 1556+` continues |
| RK-15 | Rank `drive tail → otherwise: Planner command` | `behavior_step 1777-1782`; `_planner_issuing 1129-1145` |
| RK-16 | Rank `drive tail → pre-alert ON, armed and last_free < 3.5 m: Sheep pre-alert stop` | `behavior_step 1771-1776`; arm `_update_sheep_wait 1031-1042`, expiry `817-823` |
| C6-01 | C6 `Trigger frame → dense ≥42 pts: Arm pre-alert (quiet expire at 20 frames)` | `_update_sheep_wait 1031-1042` dense list; constants `583,588`; expiry `817-823`; `shpr` `1081-1084` |
| C6-02 | C6 `Arm pre-alert → free < 3.5 m: SHEEP_PREREG stop (0,0)` | `behavior_step 1771-1776`; `sheep_release_free=3.5` `core.py:145` |
| C6-03 | C6 `Trigger frame → Tier-1 confirm (2 frames centre / 3 at band edge)` | `_update_sheep_wait 810-813` trigger, `824-831` streak and edge pair; `_sheep_edge_confirm_ok 600-629`; condition `853-857`; `_find_sheep_clusters 450-545` |
| C6-04 | C6 `Tier-1 confirm → Fresh anchor r≤1 m, ≤90 s and identical stationary world point set?` | `_sheep_static_rehold_suppress 771-792`; `_sheep_static_rehold_observe 693-734`; defaults `racer.py:96-101`, `core.py:280-281` |
| C6-05 | C6 `Fresh anchor …? → yes: Suppress (streak reset, no wait, shsx)` | `_sheep_static_rehold_suppress 781-791`; identity `_sheep_static_rehold_observe 722-734`, `_sheep_static_cluster_identical 655-666`, `_SHEEP_STATIC_IDENTITY_EPS` `644` |
| C6-06 | C6 `Fresh anchor …? → no: none, drift/new: SHEEP_WAIT (0,0)` | `_sheep_static_rehold_suppress 771-792` False; `_sheep_static_rehold_observe 721-733` moving; latch `_update_sheep_wait 853-885`, limit `867-871` |
| C6-07 | C6 `SHEEP_WAIT (0,0) → Stay stopped while blocking |cy|≤1.35 m; refresh last block` | `_update_sheep_wait 810-816` blocking list, `885-911`; last-block refresh `886-893`; claim `behavior_step 1537-1555` |
| C6-08 | C6 `Stay stopped → gone / hold done: Absence timer` | `_update_sheep_wait 900-918`: `hold_done` threshold, `901` blocking guard, init `_sheep_clear_start` `916-918` |
| C6-09 | C6 `Absence timer → blocking back: Stay stopped` | `_update_sheep_wait 901-911` clears clear_start/refresh pair; `912-915` hold_done false resets clear_start |
| C6-10 | C6 `Absence timer → clear: Tail 0.3 s leaving else 2.5 s` | `_update_sheep_wait 916-949`; `leaving` `943-945`; tail `946-949`; `core.py:117-135`, `racer.py:64-65` |
| C6-11 | C6 `Tail → last_free ≥ 3.5 m: Normal release (disarm stagger 15 s, no anchor)` | `_update_sheep_wait 950-952`; release `953-985` (disarm `983-985`); anchor only in timeout branch `986-1023` |
| C6-12 | C6 `SHEEP_WAIT (0,0) → waited ≥ limit: Timeout release (8 s cooldown; anchor world spot; arm stagger; 15 s back on normal release or ≥20 m own path)` | `_update_sheep_wait 896-899` timeout, `979-985` arm, `986-1030` cooldown `989` + anchor `1012-1023`; reset `1051-1056` (not waiting `1043-1050`); constant `597`, defaults `core.py:284`, `racer.py:119-121` |
| C6-13 | C6 `Normal release → Same-frame fallthrough` | `_update_sheep_wait 953-985` clears waiting, returns `1085`; `behavior_step 1537-1556` continues |
| C6-14 | C6 `Timeout release → Same-frame fallthrough` | `_update_sheep_wait 953-1030` clears waiting, returns `1085`; `behavior_step 1537-1556` continues |

</details>

<details>
<summary>Legacy source map — unchanged diagram arrows (v0.6 tag swarm-v0.6-startguard)</summary>

Line numbers in this archived table are the published v0.6 traces for the legacy diagrams that v0.7 did not change. Every legacy arrow has a row below, except the changed overview, rank-order and Case 6 arrows moved to the v0.7 map above; targets are in the text of the arrow column.

| ID | Diagram arrow | Code evidence (function: lines) |
|---|---|---|
| OV-04 | `Drive → Hold: blocked ahead` | `planner.py:command_from_obstacles 340-341,363-370` stop; `behavior_step 1188-1197` stuck; `1226-1262` hold_start |
| OV-05 | `Drive → Reverse: circling detected` | `behavior_step 1165-1187` orbit detectors; `1209-1217` orbit claim -> `_start_reverse` |
| OV-06 | `Hold → Drive: path reopened` | `behavior_step 1136-1141` forward >0.08 cancel; tail `1273-1278`, label `DRIVE/hold_cancel` at `1274-1275` when `hold_cancelled` |
| OV-07 | `Hold → Reverse: rear is free` | `behavior_step 1148-1161` hold expiry; `_reverse_budget 167-178 >0`; `_start_reverse 289-325` |
| OV-08 | `Reverse → Drive: reverse ends` | `behavior_step 1131-1132` expiry via `_window_expiry`, or `1113-1122` + `_abort_recovery 400-403` no-spin zero |
| OV-09 | `Reverse → Spin: rear blocked` | `behavior_step 1113-1122` budget≤0; `_abort_recovery 395-399`; `_maybe_start_escape 225-280` returns true |
| OV-10 | `Spin → Drive: path opens` | `behavior_step 1074-1093` forward >0.08 spin cancel returns planner command as `DRIVE/spin_cancel` |
| OV-11 | `Drive → Lost: track lost` | `behavior.py:_start_escape_guard_step 912-963` streak trigger; `behavior_step 1036-1044` owns |
| OV-12 | `Lost → Drive: heal or timeout` | `_start_escape_guard_step 795-855` heal, `813-835` halt timeout fail-open; returns unowned, same-frame chain continues at rank 2 (sheep)+ |
| OV-13 | `Drive → No sensor data: sensor dropout` | `core.py:process 437-441`/`perception.py:update 434-439` fallback; `behavior.py:_fallback 602-632`; node drop/stale `racer.py:_cloud_callback 321-354`, `_publish_command 405-423` |
| OV-14 | `No sensor data → Drive: data returns` | `racer.py:_cloud_callback 321-381` next valid cloud calls `controller.process`; latches resume in chain |
| RK-01 | Rank `start guard → yes: Lost response` | `behavior_step 1036-1044`; `_start_escape_guard_step 789-911,927-963` owns |
| RK-02 | Rank `start guard → no: sheep wait` | `_start_escape_guard_step 742-744,785-788,964-966` passes; `behavior_step 1047` |
| RK-05 | Rank `spin window → yes: Spin or cancel` | `behavior_step 1072-1098` active spin window; hold `1094-1098` or cancel `1074-1093` both claim |
| RK-06 | Rank `spin window → no: reverse window` | `behavior_step 1099-1109` no active window or expiry cleanup; continues `1110` |
| RK-07 | Rank `reverse window → yes: Reverse or abort` | `behavior_step 1110-1130` reverse_run or abort `1113-1122`; both claim |
| RK-08 | Rank `reverse window → no: hold window` | `behavior_step 1131-1132` no window or expiry cleanup; continues `1136` |
| RK-09 | Rank `hold window → yes: Hold / reverse start / abort` | `behavior_step 1142-1147` hold claim or `1148-1161` expiry reverse/AB2; both claim |
| RK-10 | Rank `hold window → no: orbit check` | `behavior_step 1136` no active hold skips branch; `1137-1141` forward gap cancel sets `hold_cancelled`; tail `DRIVE/hold_cancel` at `1274-1275` if no later claim, otherwise falls through to orbit `1162+` |
| RK-11 | Rank `orbit check → yes: Reverse start or abort` | `behavior_step 1209-1217` budget >0 `reverse_start_orbit`, else AB3 abort |
| RK-12 | Rank `orbit check → no: stuck check` | `behavior_step 1209` false or no orbit claim; continues to `1226` |
| RK-13 | Rank `stuck check → yes: Hold / reverse / abort` | `behavior_step 1188-1197,1226-1262` hold start/HRA; `1263-1272` reverse_start_stuck or AB4 |
| RK-14 | Rank `stuck check → no: drive tail` | `behavior_step 1263` false / no stuck claim -> tail `1273-1278` |
| C1-01 | C1 `Obstacle points? → none: Open drive` | `planner.py:command_from_obstacles 297-317` open branch `(max_speed,0)`, `last_free=10.0` |
| C1-02 | C1 `Obstacle points? → present: Score corridor arcs` | `planner.py:plan_corridor_arcs 140-255`; `command_from_obstacles 319-332` |
| C1-03 | C1 `Score corridor arcs → free corridor: Steer and scale speed` | `command_from_obstacles 334-385`: blend 0.55, `v_clear` 340-347, steering/outer-wheel clamp 372-385 |
| C1-04 | C1 `Score corridor arcs → stop band hit: Planner stop` | `command_from_obstacles 340-341` `best_free≤stop_distance`; `363-370` `(0,0)`; path name `planner_stop` at `behavior.py:_planner_issuing 656-657` |
| C2-01 | C2 `Planner stop → still blocked: Hold` | `command_from_obstacles 363-370`; `behavior_step 1188-1197` stuck timer; `1226-1262` hold_start |
| C2-02 | C2 `Hold → gap opens: Drive again` | `behavior_step 1136-1141` cancel; `1274-1275` tail `DRIVE/hold_cancel` if no later claim, else `1273-1278` later drive |
| C2-03 | C2 `Hold → ends, rear free: Reverse` | `behavior_step 1148-1161`; `_reverse_budget 167-178 >0`; `_start_reverse 289-325` |
| C2-04 | C2 `Hold → ends, rear blocked: Zero or spin abort` | `behavior_step 1151-1159` budget≤0; `_abort_recovery 382-403` with escape or zero |
| C3-01 | C3 `Reverse start → window opened: Keep reversing` | `behavior.py:_start_reverse 289-325`; call sites `1160-1161,1216-1217,1271-1272` |
| C3-02 | C3 `Keep reversing → deadline passes: Later checks` | `behavior_step 1131-1132`; `_window_expiry 406-427`; continues at rank 5 (hold)+ |
| C3-03 | C3 `Keep reversing → rear blocked, spin armed: Spin escape` | `behavior_step 1113-1122` budget≤0; `_abort_recovery 395-399`; `_maybe_start_escape 243-280` true |
| C3-04 | C3 `Keep reversing → rear blocked, no spin: Zero command, cooldown` | `behavior_step 1113-1122`; `_abort_recovery 400-403` zero, cooldown `now+0.5`, path `DRIVE/abort_ab1` |
| C4-01 | C4 `Guard armed → off-track streak: Lost response` | `_start_escape_guard_step 912-963`; `behavior_step 1038-1044` |
| C4-02 | C4 `Guard armed → before rows tracked: Start protection` | `planner.py:_start_gate_active 258-276`; `perception.py:update 477-506` far gate; guard switch `racer.py:75-82` |
| C4-03 | C4 `Start protection → gated planner: Normal planner` | `planner.py:command_from_obstacles 308-313,324-330`; `perception.py:update 500-519` far-gate local selection; guard passes `964-966` |
| C4-04 | C4 `Guard armed → rows tracked: Guard disarmed` | `_start_escape_guard_step 770-784`: `_seg_rowok_time >= reacquire_window_s (3.0)` sets `_seg_start_done=True`, clears response |
| C4-05 | C4 `Lost response → rows tracked: Guard disarmed` | same `775-784` runs at top before response handling and preempts; `perception.py:update 531-549` rowok/confirmed |
| C4-06 | C4 `Guard disarmed → every later frame: Normal planner` | `_start_escape_guard_step 785-788` returns command unowned; `perception.py:update 489` skips far gate; `planner.py:_start_gate_active 272-276` inactive |
| C5-01 | C5 `Guard armed → 3-frame drift: Lost response` | `_start_escape_guard_step 746-752,912-963`: `lost_lat_m=1.0`, streak 3, side sectors `>4.5`, trigger latches kappa, rear selection `927-963` |
| C5-02 | C5 `Guard armed → guard passes: Normal chain` | `_start_escape_guard_step 742-744,785-788,964-966`; `behavior_step 1047+` |
| C5-03 | C5 `Lost response → reverse ends: Reacquire hold` | `_start_escape_guard_step 856-901` rear recheck or axis crossing ends reverse; 3.0 s hold `(0,clip(kappa·0.5,±1.6))` |
| C5-04 | C5 `Lost response → rows return inside: Normal chain` | `_start_escape_guard_step 840-855` heal `rowok` and `|lat|<lost_lat_m`: clears lost, restores `prev_kappa`, returns unowned |
| C5-05 | C5 `Reacquire hold → window expires: Halt` | `_start_escape_guard_step 902-911` sets `_seg_halt`, `halt_since=now`, `(0,0)`, path `LOST/halt` |
| C5-06 | C5 `Reacquire hold → rows return inside: Normal chain` | same `840-855` heal branch precedes hold and returns unowned |
| C5-07 | C5 `Halt → heal or timeout: Normal chain` | `_start_escape_guard_step 795-810` heal or `813-835` `now-halt_since>=3.0` fail-open; restores `prev_kappa`, returns unowned |
| C7-01 | C7 `Valid cloud arrives → first clouds: Warmup` | `racer.py:_cloud_callback 321-379`; `warmup_clouds=3` at `137`; `_publish_command 407-410` no `/cmd_vel` before warmup |
| C7-02 | C7 `Warmup → three clouds: Publish last command` | `racer.py:_cloud_callback 376-379`; `_publish_command 411-423`; steady timer `169` |
| C7-03 | C7 `Publish last command → stream stalls: No cloud: zero Twist` | `racer.py:_publish_command 412-418`; `_stale_limit=max(0.8,0.6)=0.8` at `134` |
| C7-04 | C7 `No cloud: zero Twist → data returns: Publish last command` | `racer.py:_cloud_callback 350` refreshes `_last_cloud_wall`; `_publish_command 412-422` resumes |
| C7-05 | C7 `Valid cloud arrives → dropped before process: Dropped frame` | `racer.py:_cloud_callback 323-354`: parse failures `323-338`, empty `339-341`, malformed shape `352-354` |
| C7-06 | C7 `Valid cloud arrives → empty after transform: _fallback zero command` | `core.py:process 437-441`; `perception.py:transform_lidar_points 53-66`, `update 434-439`; `behavior.py:_fallback 602-632`; node QoS fallback `racer.py:237-292` |
| C8-01 | C8 `Moving forward → 3 s chord test: Chord orbit test` | `behavior.py:behavior_step 1165-1180`: pos history span≥2.85 s, endpoint≤1.3 m, forward command >0.3 |
| C8-02 | C8 `Moving forward → 6 s yaw test: Yaw orbit test` | `behavior_step 1181-1187`; `_multi_scale_orbit 181-222`: window 6.0, ≥3 samples, span≥5.85, |dyaw|≥2.4, radius 1.2–4.0, arc≥0.5·span, chord tolerance 0.15·arc |
| C8-03 | C8 `Chord orbit test → orbit found: Orbit detected` | `behavior_step 1180` sets `orbit_stuck=True`; `1209` checks cooldown |
| C8-04 | C8 `Yaw orbit test → orbit found: Orbit detected` | `behavior_step 1186-1187` sets `orbit_stuck=True`, debug `roy=1`; `1209` checks cooldown |
| C8-05 | C8 `Orbit detected → rear free: Reverse start` | `behavior_step 1209-1217` cooldown open and `_reverse_budget>0`; `_start_reverse(...,"reverse_start_orbit")` at `1216-1217` (`289-325`) |
| C8-06 | C8 `Orbit detected → rear blocked: Zero or spin abort` | `behavior_step 1211-1215` budget≤0; `_abort_recovery 382-403`; spin through `_maybe_start_escape 225-280` or zero `400-403` |
| C9-01 | C9 `Hold starts → blocked: Hold stays` | `behavior_step 1255-1262` opens hold (9.0 s with `shw` or `shc+shb`, else 1.5 s; `1242-1255`); `1142-1147` holds `(0,0)` `HOLD/hold` |
| C9-02 | C9 `Hold stays → path opens: Hold cancelled` | `behavior_step 1136-1141` forward command >0.08 clears hold deadline/done, sets `hold_cancelled=True`; `1274-1275` tail `DRIVE/hold_cancel` if no later claim, otherwise falls through |
| C9-03 | C9 `Hold stays → deadline reached: Hold ends: reverse or abort` | `behavior_step 1148-1161` sets hold deadline None, `hold_done=True`, budget >0 reverse_start_holdend or ≤0 AB2 |
| C9-04 | C9 `Hold cancelled → progress 0.20 m: Anchor cleared` | `behavior_step 1220-1225` short-hold enabled and odom distance from `_hold_spot` ≥`HOLD_REARM_MIN_PROGRESS_M (0.20)` clears `_hold_spot` |
| C9-05 | C9 `Hold cancelled → no progress: Immediate reverse attempt` | `behavior_step 1227-1240` distance <0.20 sets `hold_done=True`, debug `hra=1`; falls to rank 7 `1263-1272` reverse_start_stuck or AB4 |
| C10-01 | C10 `Recovery abort → rear blocked again: Spin in place` | `behavior_step 1113-1122,1151-1159,1211-1215,1264-1270`; `_abort_recovery 395-399`; `_maybe_start_escape 243-280` streak≥2 rear budget≤0 -> spin window |
| C10-02 | C10 `Recovery abort → no spin yet: Zero command` | `_maybe_start_escape 243-245` false below streak 2 or escape disabled; `_abort_recovery 400-403` cooldown `now+0.5`, command `(0,0)`, path `DRIVE/abort_abX` |
| C10-03 | C10 `Spin in place → path opens: Drive again` | `behavior_step 1074-1093` forward command >0.08 cancels spin, returns planner command as `DRIVE/spin_cancel`, leaves histories/steering untouched |
| C10-04 | C10 `Spin in place → window ends: Later checks` | `behavior_step 1099-1109` expiry clears spin/hold/anchor; `_window_expiry 406-427`; debug `esc=0`, falls through after rank 3 to rank 4 |

</details>




