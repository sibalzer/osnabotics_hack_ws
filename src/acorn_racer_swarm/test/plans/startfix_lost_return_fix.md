# SWE-Plan — Startfix-V3: lost-track Guard-Befehl wird nicht gesendet; Rückkehr nur entlang der letzten bestätigten Odom-Pose (≤ 0.5 m/s bei rowok=0)

**Basis:** `1998537` (Worktree `swarm-startfix-lost`, Branch `wip/startfix-lost`; B-Seams, Guard/Hold default OFF).
**Auslöser:** `srv_filler_v04_rand48_996` run_06 (Seed 996006, Filler `srv_filler_v04_rand48_996`, Score 4.901 m): Log `run_06_a1.log` (Zeilen 220–274), Report `run_06/run_1.json`.
**rec_fail996:** `rec_fail996` existiert, aber alle 4 Versuche `rc=recorder-dead-20s` (≈664 KB, keine brauchbaren Wolken) → nicht verwendbar; Diagnose/Tests stützen sich auf die run_06-Logwerte (deterministisch rekonstruierbar, ohne GT/Track/Seed).

## 1. Ziel und Abnahmekriterien

1. Der lost-track-Guard-Befehl muss bei `lost=1` **wirklich wirken** (wird aktuell nicht gesendet, s. §2).
2. Bei `rowok=0` überschreitet die Lost-Response **0.5 m/s nicht** und der Rückweg läuft **nur entlang der zuletzt bestätigten Odom-Pose** (keine Open-Field-Bahn, kein GT).
3. Fail-Safe, Rear-Block (Review F1, per-frame Stop-Envelope), Schaf/Mensch/Ballen-Schutz bleiben erhalten; Default-Aus bleibt **bitidentisch**; keine neuen `ControllerParams`-Felder, keine neuen Abhängigkeiten; Debug-Key-Menge und -Reihenfolge **unverändert** (keine neuen Kandidaten-Keys).
4. Bestehende Suiten grün: V3 11/11, Off-Probe bitidentisch, core 46, racer 21, debug 43+1skip, behavior 13, sheepfix 4, hold (stillstand_hold1) 5, Prozess-Seams 22, Charakterisierung 10/10.

## 2. Ursache (aus Code + run_06-Log, beides belegt)

**Frage 1 — warum wirkt der `lost=1`-Befehl nicht:**
`behavior.py::_start_escape_guard_step` berechnet den Guard-Befehl (Rückfahrt/Halt/Hold) und gibt ihn als `(command, owns_frame)` zurück; `behavior_step` gibt ihn weiter — aber **nirgendwo wird `c.last_command` auf diesen Wert geschrieben**. Alle anderen Regime (SHEEP_WAIT, SPIN, REVERSE, HOLD, AB1–AB4, `_start_reverse`, `_abort_recovery`, `_fallback`) setzen vor dem Return `c.last_command`. Der ROS-Node (`racer.py::_publish_command`, 20 Hz Steady-Timer) publiziert **`controller.last_command`**; der Return-Wert von `process()` wird in `racer.py::_cloud_callback` verworfen (Zeile 355–357). Der Planner schreibt jede Frame den Vorwärtsbefehl nach `c.last_command` (`planner.py::command_from_obstacles`, Zeile 301/366/383) → der Vorwärts-Wert überlebt und wird gesendet.

Beleg im run_06-Log: 1-Hz-Log `cmd=` kommt aus `last_command`, `v=/w=` aus dem Planner-Debug-Dict — ab Zeile 231 stehen auf Guard-eigenen Frames (`shw=-`, d.h. die Sheep-/Recovery-Keys werden nicht geschrieben, weil der Guard die Frame besitzt) `lost=1 ret=0` neben `cmd=(2.96,-0.21)` … `cmd=(3.00,0.00)` = Planner-Vorwärts. Zeile 229 (`cmd=(-1.20,0.00)`, `rec=1`) ist dagegen der Stuck-Recovery-Rückwärtsgang, der `last_command` setzt → wirksam (Pose 5.64→5.23 m). Exakt der Unterschied.

**Frage 2 — warum Vollgas ins offene Feld nach „Aufgeben":**
Der Guard „gibt auf" nur kosmetisch: Rückfahrt (2.0 s) → Reacquire-Hold (3.0 s) → Halt (3.0 s, `ret=2`) → Fail-open-Return (Frame zurück an die Regime-Kette, `ret=1`/`halt_timeout`). Da aber keine einzige dieser Frames `last_command` schreibt, sieht der Node ausschließlich den Planner: offenes Feld (`rowok=0`, `free=10–12`, Zeilen 233–274) → `cmd=(3.00, 0.00)` jede Frame → ~190 m Außenfeld (Pose 6.23/−1.62 → >60/−110 m im Log), Score 4.901. Rear-Block war es **nicht**: Rear war frei (Log: kein `rb`, Rückfahrt-Zeile 229 lief), `ret=2`-Frames bei `free=10.0`.

## 3. Fix (Code, nur Kandidatenschalter an)

| Datei/Stelle | Änderung |
|---|---|
| `behavior.py::behavior_step` (Guard-Ownership, ~Zeile 920) | Bei `owns_frame=True` wird **`c.last_command = command`** geschrieben, bevor die Frame zurückgegeben wird (alle Guard-Branches: return/reacquire-hold/halt). Damit gilt die Invariante *gesendet (`last_command`) == zurückgegeben* auf jeder Frame, wie in allen anderen Regimen. Off-Pfad (Guard aus oder Frame nicht guard-eigen) bleibt unberührt. |
| `behavior.py::_start_escape_guard_step` (Trigger + per-frame Reverse-Branch) | **Rückkehr-Modus:** ist die Lost-Response aktiv, der Roboter seitlich abseits der bestätigten Achse (`|lat| > 1e-6` µm-tolerant; 1 µm = numerisches Deadband, kein physischer Schwellwert) und `rowok=0` (keine Reihen-Evidenz → konservatives Budget), wird die Rückfahrt zur **Rückkehr entlang der zuletzt bestätigten Odom-Pose**: `v = −return_speed_mps` (0.5 m/s) statt In-Place-1.2, `ω` = P-Regel, die das Heading auf den **bestätigten Yaw** zurückschwenkt, sodass die Rückfahrt gerade **entlang der bestätigten Achse** läuft (Odometrie nur, kein GT/Track/Seed): `ω = clamp(return_kp · wrap(confirmed_yaw − yaw), ±escape_spin_rate)` (`escape_spin_rate` = bestehendes Spin-Budget, 1.6 rad/s). Sobald `|lat| < lost_lat_m` (Roboter wieder im Laterald-Band) wird das Reverse-Fenster aufgebraucht und der Reacquire-Hold (3.0 s, bestehend) beendet das Ereignis — Heilung bleibt `rowok + |lat| < lost_lat_m` (unverändert). Per-frame Rear-Check (Review F1, Stop-Envelope) bleibt unverändert vor der Befehlsausgabe → Rear-Block/Abbruch auf Reacquire-Hold erhalten. `rowok=1` oder `|lat|≈0` (F1-Unit-Pin): bestehender In-Place-Rückfahrt-Pfad (1.2 m/s, ω=0) **angetastet** = unverändert. |
| `core.py::StartEscapeGuard` | Zwei neue Dataclass-Felder mit Default (keine `ControllerParams`-Felder; `StartEscapeGuard()`-Konstruktionen in racer.py/Tests bleiben valid): `return_speed_mps: float = 0.5` (Auftragswert rowok=0+Rückkehr), `return_kp: float = 2.0` (1/s, ~0.5 s Heading-Zeitkonstante; ableitend, kein GT/Seed/Track-Wert). |
| `core.py::ControllerCore.__init__` + `reset()` | Neuer State `self._seg_return = False` (Rückkehr-Flag des laufenden Ereignisses; init+reset konsistent). |

**Herkunft aller Schwellen (ohne GT/Track/Seed):** `0.5 m/s` = Auftragswert; `return_kp = 2.0 1/s` = Heading-Tracking-Zeitkonstante 0.5 s, innerhalb des 2.0-s-Reverse-Budgets (`reverse_max_s`) richtet die P-Regel das Heading auf den bestätigten Yaw aus, für jeden Initial-Heading-Fehler (Schlimmstfall π rad: geklemmte Phase ≤ 2 s, danach geometrische Konvergenz mit Faktor 0.8/Frame → ≈ 0.04 rad Restfehler; Response bleibt befristet + fail-open); `±escape_spin_rate` (1.6) = bereits existierendes, bewiesenes In-Place-Drehbudget (`ControllerParams.escape_spin_rate`); `lost_lat_m` (1.0), `reverse_max_s` (2.0), `reacquire_window_s` (3.0), Rear-Envelope (`recovery_rear_*`) = unverändert bestehend.

**Schutz erhalten:**
- *Fail-Safe:* Response bleibt befristet (2.0+3.0 s), danach Reacquire-Hold → Halt → Fail-open (bestehend, unangetastet); `_seg_return`-Zweige schreiben nichts an Planner-/Recovery-Zustände.
- *Rear-Block:* per-frame Stop-Envelope-Check bleibt an erster Stelle des Reverse-Branch (und am Trigger); die Bewegung des Guards läuft immer über den eigenen `−x`-Körperachse (Differentialantrieb, `v<0`), der body-frame-Rear-Band-Check deckt exakt den durchfahrsenen Sektor — auch bei lateraler Weltbewegung, weil das Band im Body-Frame lebt und mitdreht.
- *Schaf/Mensch/Ballen:* Sheep-Wait besitzt weiterhin alle Nicht-Guard-Frames (Chain-Reihenfolge unangetastet); auf Guard-Frames gilt wie bisher: befristete, langsame (0.5 statt 1.2 m/s) Bewegung mit per-frame Rear-Check; Startbereichs-Beschränkung (`_seg_start_done`) unangetastet.

## 4. Zuerst rote Tests (TDD, offline, ohne Gazebo)

Neue Datei `test/test_startfix_lost_return.py` (deterministisch, aus run_06-Logwerten rekonstruierbar, keine GT; Fixture 990014 + Offset-Injection wie V3-Test 3):

1. `test_guard_owned_frame_writes_last_command` (rot auf Basis): State-Machine-Preset (Rückfahrt-Fenster offen, Rear frei, rowok=0, seitlich offset), Planner-Wert `c.last_command=(2.96,-0.21)` wie im Log; `behavior_step` → assert **`ret == c.last_command`** und `v<0` auf der guard-eigenen Frame. (Basis: `last_command` bleibt der Planner-Wert → rot.)
2. `test_process_sent_equals_returned_replay` (rot auf Basis): 990014-Replay (70 Frames, Offset wie V3-Test 3), auf **jeder** Frame `ctrl.process(...)`: `ctrl.last_command == (v,w)` des Return-Werts. (Basis: bricht auf Guard-Frame → rot.)
3. `test_lost_response_capped_at_0p5_when_rowok0` (rot auf Basis): selbe Replay; auf Lost-Reverse-Frames (`lost=1, ret=0, rowok=0`): `v<0` und `|v| ≤ 0.5+1e-6`. (Basis: `v=−1.2` → rot.)
4. `test_lost_response_returns_along_confirmed_pose` (rot auf Basis): selbe Replay; auf Return-Episoden (Trigger-Frame `rowok=0`): (a) `v<0`, `|v| ≤ 0.5+1e-6`, `|ω| ≤ escape_spin_rate+1e-6`; (b) Heading-Fehler zum **bestätigten Yaw** schrumpft auf jedem konsekutiven Frame-Paar (monoton, P + Rate-Clamp ohne Overshoot); aktiv steuert, wo der Fehler > 1e-3 rad ist; (c) Episoden-Verlagerung läuft **rückwärts entlang der bestätigten Achse** (Verschiebung antiparallel zum bestätigten Heading, < −0.5 m) — der Rückweg verlässt die Pose-Linie nicht quer (in der realen Welt: Roboter bleibt auf der bestätigten Geraden; im Offset-Replay: Roboter bleibt auf der realen Reihe, der Fake-Offset fällt weg und die Reihe re-konfirmiert → V3-Heilung bleibt grün).
5. `test_rear_block_aborts_return` (grün auf Basis, Regressionsschutz): Return-Modus mit blockiertem Rear am Trigger → `cmd=(0,0)`, `_seg_reverse_ok=False`; per-frame Rear-Block während Return → Fenster aufgebraucht, Reacquire-Hold, `ret=0/lost=0`.

**Pin-Abgleich V3 (keine Test-Änderungen nötig):** V3-Test 3 (reverse `v<0, ≤1.2` **und Heilung im Reacquire-Fenster, `ret=1`**) bleibt grün: der Rückweg läuft gerade zurück entlang der bestätigten Achse (Heading ≈ bestätigter Yaw, ω≈0), der Roboter verlässt die reale Reihen-Linie nicht → wenn der Fake-Offset wegfällt, liegt er wieder auf der Reihe → `rowok` → Heilung (genau wie Basis, nur 0.5 statt 1.2 m/s); V3-Test 6 (F1, lat=0 → In-Place `−1.2`) bleibt grün (Deadband-Gate); V3-Test 8 (Trigger `v<0` bei lat=1.2, rowok=0, Rear frei) bleibt grün (`−0.5<0`); Key-Vertrag Test 10/11 (`cand`-Menge) bleibt grün (keine neuen Debug-Keys); `last_behavior_path`-Werte sind Trace-Hook (unverändert: `("LOST", "return")` nur auf Return-Frames, analog bestehender `("LOST","reverse")`).

## 5. Schrittfolge

1. Diese Plandatei (force-add, `/src/*` gitignored).
2. Rote Tests 1–5 (5/5 rot auf Basis, außer Test 5).
3. Fix (behavior.py, core.py) → 5/5 grün.
4. Volle Verifikation: V3 11/11, Off-Probe bitidentisch, core 46, racer 21, debug 43+1skip, behavior 13, sheepfix 4, hold 5, process-seams 22, Charakterisierung 10/10 — alle mit `nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 … PYTHONDONTWRITEBYTECODE=1`.
5. Report `implementation.md`; Commits auf `wip/startfix-lost`; kein Push, kein Gazebo, keine main/HANDOVER-Berührung.

## 6. Risiken / Grenzen

- *Offene Feldfahrt nach Fail-open:* bleibt prinzipiell möglich (Fail-open an den Planner ist Design), aber nur noch nach ~7 s befristeter Response (2.0 s Return + 3.0 s Hold + Halt) UND aus einer Pose auf/nah an der bestätigten Achsen-Linie (Rückweg läuft gerade zurück entlang der bestätigten Pose) statt 190 m Feld bei 3.0 m/s — der Planner sieht in der Korridorlage wieder Reihen (Arc-Scoring), nicht open field.
- *Laterale Abweichung bleibt bestehen:* der Rückweg entlang der bestätigten Geraden reduziert die Laterald-Abweichung nicht (der Roboter fährt auf der Linie zurück, nicht quer zur Achse); nach Ablauf der befristeten Response übernimmt der Planner die Re-Verfolgung (Fail-open, bestehendes Design). Im Offset-Replay (V3-Test 3) bleibt der Roboter auf der realen Reihe → Reihe re-konfirmiert → Heilung im Reacquire-Hold (bitgenau wie Basis-Verhalten, nur 0.5 statt 1.2 m/s).
- *Heading-Transient:* bei großem Initial-Heading-Fehler zum bestätigten Yaw (bis π rad) dreht die geklemmte P-Regel ≤ 2 s (1.6 rad/s · 2.0 s), danach Konvergenz mit Faktor 0.8/Frame; Response bleibt befristet + Rear-gecheckt; im Zweifelsfall endet die Response im Reacquire-Hold (fail-open, bestehend).
- `return_kp` ist der einzige neue Zahlenwert ohne direkten Log-Bezug; Begründung oben (Zeitkonstante 0.5 s < Reverse-Budget), Test 4(b) pinnt die Monotonie statt eines fixen Trajektori-Punkts.
