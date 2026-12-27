# Changelog — acorn_racer_swarm

Released milestones of the ACORN maize-racer controller. Dates are tag dates (UTC). The preview column in the package README is only extended when approved media exist; v0.7 images are pending 3-D approval, so no v0.7 image row or placeholder is added yet. State-machine details for v0.7 are in [state_machine.md](state_machine.md).

| Version | Tag | Date | Highlights |
|---|---|---|---|
| v0.1 | `swarm-v0.1-round1` | 24.12.2026 | Local 2.5D ground model and gated RViz debug topics with offline capture replay. Measured only on PC (`dev_terrain_set`, 12 runs): mean 317.3, penalties 82; template 65.9. Caveat: `racer.py` was mode 100644 and did not start under Linux (fixed in v0.2). |
| v0.3 | `swarm-v0.3-behavior` | 24.12.2026 | State machine in `scripts/behavior.py` (pure refactor); commands and `last_debug` bit-identical to v0.2 (2,564/2,564 capture frames, 1,063/1,063 scene frames). 48-run base mean 366.6 (950 m 317.7, 820 m 380.1, 780 m 421.2, 980 m 347.5). |
| v0.5 | `swarm-v0.5-process-seams` | 25.12.2026 | Process seams: frozen `Frame` plus perception/planner/behaviour seams, ADR 0003 and `last_free` ownership. Code review without blockers; 22/22 seam tests, legacy and characterization suites green; OFF/ON replay 18/18 with 29,510 frames bit-identical; runtime PASS 0.9958 ≤ 1.0090, guard 2,564/2,564. No own 48-run series. |
| v0.6 | `swarm-v0.6-startguard` | 25.12.2026 | Start guard and short recovery hold adopted as reference. 48/48 valid runs: mean 433.6 vs v0.4 426.5 (paired +7.1, SE 21.0), 0 start bursts, 0 field exits, 0 triggers in 48 unremarkable runs; penalty 2.31 vs 1.29 (4 sheep contacts vs 2, not attributed to the guard). 18-recording replay, 29,510 frames: commands bit-identical in 17 recordings, differences only `rec_errors_1-09` true breakthrough. Preview images: `docs/screenshots/swarm-v0.6-startguard_*`. |
| **v0.7** | `swarm-v0.7-sheep-package` (proposed; tag set by Claude) | 27.12.2026 | Sheep package v0.7: pre-alert, timeout stagger, band-edge 3-frame confirm, every-timeout static anchor with stationary-only suppression, trend-keyed release tail; 307/307 offline tests green. 192-track measurement vs v0.6: mean difference +10.2 (SE 3.3), sheep contacts 1 vs 4, hold-sum gate at most one run above 30 s, field exits 0, penalty per run 0.45 vs 0.67. |

## v0.7 — sheep package (27.12.2026)

**Tag proposal:** `swarm-v0.7-sheep-package` (publication tag set by Claude after review; no local commit hash in these docs).

**Changes**

- Four sheep switches are declared default **ON** in the racer node: `sheep_prereg_enable`, `sheep_static_rehold_enable` (`window=90.0`, `radius=1.0`), `sheep_edge_confirm_enable`, `sheep_timeout_decay_enable` (`reset_path=20.0`); `ControllerCore` constructor defaults stay OFF (bit-identical legacy path).
- Pre-alert (preregistration): one dense in-band trigger frame (`≥42` points) arms a `20`-frame sensor window (`≈2.0 s` at 10 Hz); while armed and planner `last_free<3.5 m` the drive tail holds `(0,0)` as `SHEEP_PREREG/prereg_stop`. It expires quietly, never latches alone, and a tier-1 latch clears it.
- Trigger band `sheep_trigger_y` raised from `0.85 m` to `1.2 m` (still inside blocking band `sheep_close_y=1.35 m`).
- Band-edge 3-frame confirmation: if either of the last two streak-counted trigger frames has `|cy|>sheep_clear_edge=1.0 m`, tier-1 needs 3 consecutive frames; centre pairs (both `|cy|≤1.0 m`) keep the 2-frame confirm.
- Timeout stagger: a timeout release arms the halved limit for the NEXT wait (`7.5 s` instead of `15.0 s`); further timeouts stay halved (never quartered); full `15.0 s` returns on a normal release or after `≥20 m` own odometry path distance since the timeout (checked only while not waiting).
- Static anchor on every timeout (full or halved): the timeout anchors the last blocking sighting at its world position; radius `1.0 m`, window `90 s`. A new trigger inside the anchor is suppressed only if it is the identical stationary rest object (every world point matches the previous streak frame within identity tolerance `1e-6`, no drift or newly appearing anchor-near cluster; debug `shsx=1`). A moving real sheep inside radius/window still latches and holds (0 contacts in the moving-anchor test).
- Release tail / trend: default absence tail `sheep_clear_time=2.5 s`; shortens to `sheep_clear_time_fast=0.3 s` only when the last two blocking sightings show strictly growing `|cy|` with the last `|cy|≥1.0 m` (leaving the lane). Normal release still requires planner `last_free≥sheep_release_free=3.5 m`; timeout release sets an `8.0 s` trigger cooldown.
- Measurement support: `ControllerParams` asdict 89 → 91 keys (stillstand drift guard); 307/307 offline tests green (25 suites plus characterization 10); adoption source is identical to the measured code except the removed measurement-only ready tokens (production ready line byte-identical to the pre-v0.7 baseline).

**Known limitation (not fixed in v0.7):** run_16 — a stationary cluster with cloud-point jitter can flip the `1e-6` point-identity test to “moving”, so the anchor does not suppress it and 8 re-latches / reverse pre-holds occur; a fix is in progress for v0.7.1 and is not part of v0.7.

**Measurement (192 tracks vs v0.6)**

| Metric | v0.7 result |
|---|---|
| Mean difference | **+10.2** (SE 3.3) |
| Sheep contacts | **1** vs **4** |
| Hold sum | gate met: at most **1** run above 30 s (≤1 run >30 s) |
| Field exits | **0** |
| Penalty per run | **0.45** vs **0.67** |

**Preview media:** pending 3-D approval; no v0.7 images are listed in the README yet (no placeholder).

**Other tags:** `swarm-v0.2-qos` (lidar QoS fix, executable scripts), `swarm-v0.4-stillhold-sheepfix` (still-hold + sheep fix) and `swarm-v0.7-sheep` (26.12.2026 provisional reference) exist separately; `swarm-v0.7-sheep` is not this package.
