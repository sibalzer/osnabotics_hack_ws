# SWE-Plan — Stillstand P1.3: Richtungsprüfung nach Rückwärts/Drehen/Kriechen (eigener Schalter)

- **Worktree:** `swarm-directionguard-arch` · **Branch:** `wip/directionguard-arch` · **Basis:** `67ebfe9` · **Implement-Status: UMGESETZT** (25.12.2026; Details `implementation.md`).
- **Port auf v0.5 (25.12.2026):** derselbe Commit als Cherry-Pick auf `wip/directionguard-v05` (Basis `1998537`, process-Seams `2c8a144`) — Konflikte nur in `CMakeLists.txt`/`README.md`/`core.py` (Feed in die neue `process()`-Fassade zwischen Planner- und Behaviour-Seam); alle 22 Guard-Tests + Legacy/Seams-Suiten + Char-Pins (2564/2564/2564 + 1063) grün, Off-Pfad bitgleich (Refactor verhaltenserhaltend).
- **Fakten:** Logs `run_*.log` (Stand 25.12.2026, 25 Reihen/661 Runs), Plan `stillstand_hold_and_crawl.md` (Hebel2), Code `behavior.py`/`core.py`/`racer.py` auf Basis `67ebfe9`.
- **Regeln:** Controller nur eigene Odometrie/IMU/Lidar/CMD; keine Seeds/Trackdaten/GT/Gazebo-State; nur `src/acorn_racer_swarm/`; Schalter Default OFF, Off-Pfad bytegleich.

## 0. Implement-Status + Korrektur der Fallliste (25.12.2026)

**Korrigierte Fallliste (ersetzt A2/§5.1, die auf `run_13` aus `series_dc90f` verwies):** Die vier geprüften Fixturen stammen aus

| # | Reihe/Run | Fixture | Geometrie |
|---|---|---|---|
| 1 | `series_477d2` run_06 | `test/fixtures/direction_guard_run06.json` (126 Frames, Zeilen 270–395) | Ansatz NE aus `(71,−31)`, Rechtskurve in Tasche `(97,−15.9)` (Yaw −0,78 bei Zeile 294, letzter `pv>0,08`); erstes Manöver Hold Zeile 296/Reverse 297; Taschen-Drift südwärts, Yaw −0,78 → −3,11 → +3,14 → 2,79; Reverses rn=7/9/15/20; 204° Abweichung |
| 2 | `series_745ed` run_12 (Plan schrieb run_13) | `test/fixtures/direction_guard_run12.json` (126 Frames, Zeilen 270–395) | Haarschenkel-Ansatz in Tasche `(125.6,11.5)`, 69 s Stillstand, 14 Reverses, Escape `(125.57,7.97,−0.43)`→`(102.22,−26.56)`; bestätigter Ansatz-Tangent ≈(−0,66,0,74), Escape-Yaw −0,43 → 155° Abweichung |
| 3 | `series_a8054` run_23 | `test/fixtures/direction_guard_run23.json` (125 Frames, Zeilen 290–416, 2 Zeilen übersprungen) | 45 s Rückwärtsfahrt, 230° Abweichung; Trigger vor Beginn der Rückfahrt |
| 4 | `series_a490d` run_09 (Seed 900009) | `test/fixtures/direction_guard_run09.json` (129 Frames, Zeilen 220–350) | Vorwärtsfahrt bis 64 m (Nose-Yaw ≈1,36), Hold+Reverse 24–26 s, 114° CCW-Drift Yaw 1,36 → −2,94 (≈−2.94), danach 87 s Stillstand/Irrfahrt-Loop inkl. Schaf-Wait-Fenster. Replay: 22 begrenzte Drehungen (Erst-Claim Zeile 265, Replay-t=4,3 s) statt dem ~180°-Heading-Walk-off |

**Design-Korrektur (CONFIRMED-STATE-SPLIT — naive Semantik scheitert an run_06):** „Confirmed Nose“ ≠ Fortschrittsrichtung.
- **Nose** = Yaw des letzten Vorwärtsframes (Planner `v > min_forward_v=0,08`) bei geschlossenem Fenster; dient **Test A** (Abweichung `cos(yaw − nose) ≤ 0`).
- **D** = eigene Fahrtrichtung über die letzten ~10 m der Odom-Spur bei geschlossenem Fenster; dient **nur** zum Schließen des Fensters (Net-Fortschritt `(pos − anchor)·D ≥ 0,20 m`).
- Begründung: (1) In run_06 würde Nose-als-D das Fenster schon vor der 90°-Abweichung schließen (Taschen-Drift entlang der Ansatzlinie); (2) Flicker-Frames (`pv=0,12/0,4/0,69 > 0,08`) würden die Nose nachziehen und Test A entschärfen. Mit Bewegungs-D≈(1,0,017) projiziert der Drift ≈0 (Net ≈−2 m über die Episode, `Δpos·D ≈ 0,004 m/s`) → Fenster bleibt armed.

**Weitere Umsetzungsentscheidungen (Abweichungen gegen §3):**
- Zwei Treffer-Tests: **A** (Richtungsflip, workhorse — trifft in allen 3 Cases) und **B** (Bogen-auf-alte-Spur: geplanter 6-m-Bogen `κ=clip(w/v, ±0,35)`, nur `v>0,08`, innerhalb 0,34 m eines strikt älteren Spursegments (Epoch `< base`) **und** Bogentangente·Spurtangente ≤ −0,5). B allein würde alle 3 Cases verfehlen.
- Drehrichtung: A-Treffer → kürzester Weg zur bestätigten Nose (`ω = +1,6·sign(wrap(nose − yaw))`); nur-B → freiere Rotationsseite (via `rotational_clearances`). Re-Check alle 0,8 s (`escape_spin_time`); Freigabe nur wenn A **und** B falsch **und** `free > stop_distance` (0,90).
- Budget `max_turn_rad = π` (`until = t_trigger + π/1,6 ≈ +1,96 s`); danach Latch (`dga=1`), inert bis ≥0,20 m Fortschritt in Richtung des Latch-Noses oder nächstes Manöver (nie unbegrenztes Drehen).
- Fixture-Replay-Semantik (T1): 1-Hz-Log ist dezimierte 10-Hz-Strömung → Frames mit `dt=0,1 s` füttern; beanspruchte Drehung rotiert den **simulierten Yaw** des Folgeframes (`yaw = log_yaw + ω·0,1`, x/y unverändert); `free/pv/pw` kommen aus dem Guard-OFF-Log (akzeptierte Einschränkung — Latch/Unlatch-Timing in den Fixturen ist Phantom-Trajektorie-Artefakt; Early-Release wird durch synthetische T5-Szene abgedeckt).
- Debug-Keys (nur bei AN): `dg` (Trefferframe), `dgd` (Drehphase), `dga` (Latch/Abbruch), `dgm` (Bogenminabstand, −1 ungerüstet).

## 1. Ziel und Abnahmekriterien

**Ziel:** Nach Reverse, Spin/Drehen oder Crawl die gewählte Vorwärtsrichtung gegen die **eigene gefahrene Odom-Spur** prüfen; weicht der befohlene Bewegungszustand um >90° von der bestätigten Vorwärtsrichtung ab oder zeigt der Bogen zurück auf bereits gefahrenen Weg (Gegenrichtung), nicht losfahren, sondern begrenzt umdrehen und danach neu planen.

| Nr | Abnahmekriterium |
|---|---|
| A1 | **Richtungsprüfung** nur nach Reverse-/Spin-/Crawl-Manöver, auf eigenen Odom-Posen + geplantem Vorwärtsbogen; kein Treffer bei kurzem Retour nach Reverse (gleiche Richtung), Kreuzung quer (`dot` unsicher) oder gleicher Fahrtrichtung; fail-safe kein Eingriff bei Zweifel. |
| A2 | **Fall-Reproduktion:** Die vier Fixturen (§0) zeigen vor Fix den falschen Bogen/Flip; mit `direction_guard_enable=true` wird der Flip unterdrückt und nur eine begrenzte Drehung `(0, ±1,6)` ausgegeben; OFF bitgleich. |
| A3 | **Getrennter Schalter:** `direction_guard_enable` bool Default `False` nur Konstruktor/ROS, außerhalb `ControllerParams` (89-Feld-`asdict` unverändert); Debug nur additiv (`dg*`), OFF-`(v,w)` und `last_debug`-Keyliste bytegleich; keine neuen Deps (nur numpy/stdlib). |
| A4 | **Getestet:** T1 Fixture-Replay (Trigger vorhanden, Claims nur auf Hook-erreichbaren Frames, alle Claims `(0,±1,6)`, Sign Richtung Nose, kein Claim vor erstem Manöver, OFF = unangetastet); T2 synthetisch (gleiche Richtung/180°-Flip/Spin-Rückkehr/Quer-Kreuzung); T3 Sperren (Schaf, kein freier Sektor, Latch-Grenze, Staleness); T4 Off-Probe bytegleich + 89-Feld-`asdict`; T5 Controller-Integration (Flickerwand-Szene, Guard ON dreht statt des falschen Bogens). |
| A5 | **Sperren/Regressionen:** nie drehen bei `shw/shc/shb` (Schaf), bei fehlendem freiem Drehsektor; neuer Schafverdacht/NO_CLOUD bricht sofort ab; Legacy-Suiten unverändert grün; Char-Pins (2564/2564/2564, 1063) grün mit Default OFF. |
| A6 | **Gate vor Gazebo:** erst Offline-Sim-Replay der 3 Fixturen + Legacy/Char-Suiten, dann Gazebo-Messreihen (nicht in diesem Task). |

## 2. Betroffene Dateien / Funktionen

| Datei / Funktion | Eingriff |
|---|---|
| `scripts/direction_guard.py` (neu, rein numpy/stdlib) | `DirectionGuardConfig` (frozen, außerhalb `ControllerParams`) + `DirectionGuard`: Odom-Spurenspeicher (dezimiert), Manöver-Epoche, Test A/B, Dreh-/Abbruchzustand, Latch. Kein ROS/GT/Dateizugriff. |
| `scripts/behavior.py::behavior_step` | Hook **nach** Sheep-Wait und aktiven Reverse/Spin/Hold-Zweigen (nach dem `c._recovery_hold_until`-Block, ~Zeile 1035), **vor** Orbit/Stuck/normalem Forward. Bei Guard-Treffer Drehbefehl zurück und `_zero_since=None`, `last_behavior_path=("DRIVE","dg_turn")`. `rotational_clearances` nur lesen. |
| `scripts/core.py::ControllerCore.__init__/reset/process` | Konstruktor-Kwargs `direction_guard=None` (Config-Objekt oder None); Fütterung **nach** `_command_from_obstacles`/`lgs`-Debug-Write, **vor** `behavior_step`; Reset bei Sheep-Wait-Claim (`_sheep_waiting`), Spin-Cancel (`escx==1`), `reset()`; Staleness (Feed-Lücke > 0,6 s) = Voll-Reset inkl. Trail. |
| `scripts/racer.py` | ROS-Param `direction_guard_enable` Default `False` außerhalb `ControllerParams` (Spiegel Zeilen 75–81); `direction_guard=(DirectionGuardConfig.from_params(self.params) if enable else None)` an `ControllerCore`; 1-Hz-Log nur bei AN um ` dg=%s dgd=%s dga=%s dgm=%s` ergänzen (additives `extra`-Segment im `_maybe_log`-Muster); OFF-Zeile bytegleich. |
| `CMakeLists.txt` | `scripts/direction_guard.py` in `install(PROGRAMS)` (git-Modus 100755, LF, getrackt — `test_executable_modes.py` verlangt das). |
| `test/test_direction_guard.py` (neu), `test/fixtures/direction_guard_run{06,09,12,23}.json` (neu) | Rote/güne Offline-Suite (22 Tests: T1 Fixture-Replay ×4 + Vor-Manöver-Pin, T2/T3 synthetisch ×9, T4 Config/Reset ×4, T5 Off-Probe ×2, T6 Controller-Integration ×2); keine ROS-/GT-/Seed-Imports; rechenintensiv nur `nice -n 19 taskset -c 4-11`. |

## 3. Schnittstellen / Parameter / Algorithmus (quellennah, keine Testseed-Meter)

- **Config-Defaults aus bestehenden Größen (`DirectionGuardConfig.from_params(p)`, duck-typed):** `trail_window_m = p.recovery_early_path` (100 m); `trail_decimate_m = p.plan_step_m` (0,25 m); `arc_probe_m = p.lookahead_m` (6,0 m); `match_tol_m = p.path_half_width + p.plan_margin_m` (0,34 m); `oppose_cos = 0,5`; `direction_oppose_cos = 0,0` (Test A: `cos(yaw−nose) ≤ 0` ⇒ Abweichung >90°); `min_forward_v = p.recovery_zero_speed` (0,08); `kmax = p.plan_k_max` (0,35); `spin_rate = p.escape_spin_rate` (1,6 rad/s); `spin_step_s = p.escape_spin_time` (0,8 s); `clear_min_m = p.recovery_rear_extent_m + p.recovery_rear_margin_m` (0,44 m); `progress_rearm_m = 0,20` (`HOLD_REARM_MIN_PROGRESS_M`); `stale_timeout_s = 0,6`; `max_turn_rad = π`. Alle in der Config überschreibbar/validiert, keine Meter aus Teststrecke/Seed.
- **Odom-Spur:** Bei jedem Frame nur eigene Odometrie `(t,x,y,yaw,epoch)` in Ringpuffer bis `trail_window_m`, auf `trail_decimate_m` ausgedünnt (O(N)); Reset bei `reset()`/Staleness. **Armed-Fenster:** öffnet bei erstem Manöverframe (Reverse-Fenster `rec` aktiv, Spin-Fenster `esc` aktiv, Hold `rhold` aktiv, In-Place-Drehung `|pv|≤0,3 & |pw|≥0,5`, oder `cw==1` aus Hebel2 — no-op auf Basis 67ebfe9); **schließt nur** bei Net-Fortschritt ≥0,20 m in Richtung D; Epoche inkrementiert nur beim Schließen; Trail-Samples tragen `epoch_id`. Vergleich nur gegen `epoch_id < base_epoch`.
- **Test A:** armed + Nose gesetzt + `cos(yaw − nose) ≤ direction_oppose_cos`.
- **Test B:** nur bei `v > min_forward_v`; Bogen `κ=clip(w/v, ±kmax)` über `arc_probe_m` in 0,125-m-Schritten (0,5·`plan_step_m`); Treffer wenn `min_dist ≤ match_tol_m` **und** `heading_arc · trail_tangent ≤ −oppose_cos` an einem strikt älteren Segment.
- **Aktion „umdrehen“:** Kein Vorwärtsbefehl; stattdessen begrenzte Drehung `(0, ±spin_rate)`, Sign wie oben (§0). Nach jedem `spin_step_s`-Schritt Prädikat neu: A und B falsch **und** `free > stop_distance` (0,90) → Freigabe (normaler Vorwärtsbefehl); sonst weiter bis `max_turn_rad=π`, dann Latch (inert bis ≥`progress_rearm_m` Fortschritt in Latch-Richtung oder nächstes Manöver). Fail-safe: Schaf/fehlender freier Sektor → kein Eingriff, bestehende Recovery/Stop.
- **Debug:** nur bei aktivem Schalter, additiv (`dg`/`dgd`/`dga`/`dgm`); keine Alt-Keys verändert.

## 4. Häufigkeitsstatistik (unverändert aus dem Plan; nur Log-Analyse, kein Controller-Input)

**Kriterien (transparent, 1-Hz-Debuglogs):** Manöver = `rec=1`/`v≤−0,2` oder `esc=1`/`|v|≤0,3&|w|≥0,5`; `cw`-Crawl existiert in Altlogs nicht. Geprüft: erste 6 s Vorwärtsfahrt mit `v≥0,5 m/s` nach Manöver; Bogen `κ=w/v` über `L_arc=6 m`; eigene 1-Hz-Posenpolyline, alte Spur nur >10 m hinter aktueller Odom-Strecke; Treffer wenn min. Abstand ≤1,5 m (1-Hz-Raster!) und Heading·Trail-Tangente ≤−0,5; Episode mit ≥1 Trefferframe, Run mit ≥1 Episode. **Grenzen:** 1 Hz, κ aus geloggtem `w/v`, keine Crawl-Frames, gemischte Code-/Fix-Stände, keine GT-Bestätigung; 1,5 m ist reiner Log-Analyse-Puffer, **kein** Controller-Parameter.

| Reihe (Runs) | Post-Manöver-Vorwärts-Episoden | Treffer-Episoden | Runs betroffen |
|---|---:|---:|---|
| `series_dc90f` (16) | 94 | 12 | 6 (06,09,10,13,15,16; run_13=2) |
| `series_a8f30` (16) | 81 | 4 | 3 (14,15,16) |
| `series_fdf64` (16) | 80 | 3 | 2 (06,13) |
| `series_761c0` (9) | 14 | 0 | 0 |
| `series_2fd75` (16) | 65 | 3 | 3 (04,13,15) |
| `series_b74b8` (8) | 9 | 0 | 0 |
| `series_da848` (48) | 115 | 2 | 2 (03,41) |
| `series_6278a` (48) | 120 | 8 | 7 (04,05,10,23,24,26,44) |
| **Summe 10 Basis-/Stillstand-/Startfix-Reihen** (233) | 686 | 34 (5,0 %) | 25 (10,7 %) |
| **Summe übrige 15 `srv_`-Reihen** (428) | 1223 | 75 (6,1 %) | 59 (13,8 %) |
| **Alle 25 `srv_`-Reihen** (661) | 1909 | 109 (5,7 %) | 84 (12,7 %) |

**Sensitivität (alle 661 Runs):** `d_tol` 0,5/1,0/2,0 m = 67/76/95 (10,1/11,5/14,4 %); `dot≤−0,7/−0,3` = 70/92 (10,6/13,9 %); `L_excl=15 m` = 72 (10,9 %); `L_arc=4/8 m` = 64/108 (9,7/16,3 %).

## 5. Schrittfolge (erfolgt; Ergebnis in implementation.md)

1. **RED-Commit nur Tests/Fixturen:** `test/test_direction_guard.py` + 4 Fixturen; T1–T6 wie A4.
2. **Umsetzung:** `direction_guard.py` + Config; Core-Kwargs/Trail-Fütterung/Resets; Behavior-Hook (Priorität Sheep > Reverse/Spin/Hold > Guard > Stuck/Planner); additive Debug-Keys; `racer.py`-ROS-Flag; `CMakeLists.txt`/Executable-Mode (100755/LF/getrackt).
3. **Gates:** Legacy-Suiten (core 46, racer_node 21, debug_viz 43+1 skip, behavior_transitions 13, sheep_contact_fix 4, start_escape_ground_gate 11, stillstand_hold1 5, executable_modes 2), Char-Pins (Live-Referenzen 2564/2564/2564 + synthetisch 1063, Default OFF), Off-Probe bytegleich (89-Feld-`asdict` + 401-Frame-Fixture).
4. **Messreihen (nicht in diesem Task):** Guard AUS/AN auf `repro_stillstand_4x4` (16 Läufe) und 48er `dev_terrain_12x`; Auswertung getrennt: Rückwärts-Episode/Trigger-Marker, Fortschritt/Punkte/Strafen, Kontakte, RTF. RTF-Regel: keine Parallelflut, rechenintensiv `nice -n 19 taskset -c 4-11`.

## 6. Risiken und Gegenmaßnahmen / was nicht geändert wird

- **Fehldrehen in engen Kurven/Spur-Selbstkreuzung:** Bogen muss nahe (`≤match_tol_m`) **und** gegen die alte Fahrtrichtung zeigen; bei unsicherer Kreuzung `|dot|` klein → kein Eingriff; Nose-vs-D-Split + Latch/Fortschritt verhindern Oszillation; bei Fehltreffern Schwelle über Config zurücknehmen, nicht Seed-Tuning.
- **Schaf/Person/Ballen/Pflanze:** Guard dreht nie bei `shw/shc/shb`/fehgender Rotationfreiheit; Abbruch an bestehende Recovery/Stop; strikte Priorität; neuer Kontakt = Regressionssignal.
- **Odom-Drift/Schlupf:** eigene Spur nur, Toleranz aus bestehender Korridorbreite, Manöver-Epoche verhindert Retour-Fehltreffer, Reset bei Staleness; unklare Pose → fail-safe kein Guard.
- **RTF/CPU:** Trail dezimiert, Auswertung nur bei aktivem Schalter und Post-Manöver-Frame, O(N) ohne Threads/Nodes; Default OFF.
- **Char-Pins/API:** keine `ControllerParams`-Felder, Flag nur Konstruktor/ROS, Debug additiv, Alt-Keyreihenfolge unverändert; Char-Pins nicht regenerieren.
- **Nicht geändert:** Leaf-Release-Klassifikation/Hook, Schaf-Wait-/Trigger-Schwellen, Startausbruch-Guard, Crawl-Semantik (nur lesender `cw`-Status — no-op auf Basis 67ebfe9), Planner-Mathematik, Template/Simulator/Track/Seeds/`sim.yaml`/`dependencies.repos`/Submissions, `test/configs/*.json`.
