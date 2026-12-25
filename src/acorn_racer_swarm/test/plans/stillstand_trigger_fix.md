# SWE-Plan — Hebel-2-Trigger: Zwei-Rückwärts-Fehlerzähler → 8-s-Netto-Odometrie-Fenster

**Basis:** `81552c6` (Hebel2-Port + F2-Fix, Architecture `67ebfe9`, Hebel2 default OFF).
**Auftrag:** den Hebel-2-Trigger (Durchkriechen) in `scripts/stillstand_crawl.py` neu bauen:
„zwei fehlgeschlagene Rückwärtsversuche am selben Ort“ → **netto Odometrie-Verplaatsung
< 2 m über ein 8-s-Fenster** (kein Schafwarten, keine Schaf-Verdachtslogik im Trigger).
**Dieser Plan-Commit:** nur diese Plandatei (force-add wegen `/src/*` in `.gitignore`).
Keine Controller-/Gazebo-/Docker-Änderung, kein Push, kein main/HANDOVER.

## 1. Ziel und Abnahmekriterien

- **Ziel:** Der Stillstand-Trigger armiert, wenn der Roboter über **8 s** (Wall-Clock,
  gesampelt nur auf Gate-Offen-Frames, siehe §3) **netto < 2 m** Odometrie-Verschiebung
  zurücklegt **und** der Planer gestoppt ist (`command[0] <= recovery_zero_speed`) **und**
  keine Schaf-Verdachtscluster (`shc+shb >= 1`) **und** kein Latch. Kurze Fahrten/
  Drehungen auf der Stelle (Shuffle ≤ 0,3 m, In-Place-Rotation) **dürfen den
  Trigger/Zähler nicht löschen**; eine kontinuierliche Fortbewegung (> 2 m in 8 s)
  darf er nicht armieren.
- **Abnahme (rot→grün):**
  1. Neuer Log-Test `test/test_stillstand_trigger_logs.py` (Supervisor-Replay der
     1-Hz-Logs **run_06** `series_477d2` und **run_37**
     `series_7e41f`, dist-Segmente 205–240 bzw. 40–54 m): auf `81552c6`
     ROT (alter Trigger armiert nie: `cwr`-Maximum im Log = 1.0, kein `cw=1`), danach
     GRÜN (Trigger feuert im Stallssegment, Episode-Fahrt ≥ 1,8 m und ≤ 2,2 m, kein
     Verdacht auf dem Trigger-Frame).
  2. 29-Fenster-Replay (`test/debug/still_crawl_replay.py`, crawl-Pass): Auslösequote
     (Fenster mit ≥ 1 Trigger, Episoden, Ends) wird gemeldet und die H2-2..H2-5
     Kontrakte + hold1-Pass (29/29) bleiben grün; H2-1 wird auf post-hoc 8-s-Chord
     (< 2 m + Slack) umgestellt.
  3. Legacy-Suiten grün: core46 / racer21 / debug43+1skip / behavior13 / sheepfix4 /
     start_escape11 / hold1 5 / crawl 15 (angepasst) / characterization 10 (Off-Pfad
     bitidentisch).
- **Report:** `implementation.md` (Algorithmus/Quelle,
  Testzahlen, Auslösequote 29 Fenster + run_37 + run_06, Replay-/Ausschlusszahlen).

## 2. Diagnose run_06 (warum der alte Trigger nie armiert)

Log `run_06_a1.log` (1 Hz, 174 Zeilen,
Stall-Segment dist 207→232,4 m, t 71,1→180,7 s, 106 Zeilen):

- Alter Trigger: `count >= crawl_after_failed_reverses (2)` aus `note_reverse`, mit
  `spot`-Killer: `note_progress`/`note_reverse` setzen `count = 0` (und `spot` bleibt),
  sobald die Pose **≥ 0,20 m** (`min_progress_m`) von `spot` driftet — **ohne
  Re-Armen** an der neuen Stelle.
- Der Roboter kriecht/dreht in Place (yaw −0,18→3,14, Netto 6,04 m über ~109 s,
  8-s-Chords ≤ ~1,5 m, minimale 8-s-Chord 0,022 m; `path_distance` +25,4 m): **jede**
  Stelle wird innerhalb von Sekunden um ≥ 0,20 m verlassen → der Zähler stirbt,
  bevor er 2 erreicht.
- **Evidenz im Log:** `cwr`-Maximum = **1.0** (t=84,66), `cw` = 0 auf allen 76
  `cw`-Zeilen, `rb=1` bei 92,99/156,69/173,40, `rec=1` nur paarweise (~5–8 s Abstand),
  Gate-Offen-Läufe 3–13 s (längster: 133,77→146,26, 13 Zeilen), Gate-Offen-8-s-Chords
  0,063–0,122 m, **null Verdachts-Zeilen** (shc=shb=shw=0 im Segment), v=0 auf 73/106
  Zeilen (free=0,75-Regime; free=1,0 → v=0,12 ist *kein* Planer-Stopp bei
  `recovery_zero_speed=0,08`).
- Folgerung: „zwei Fehlversuche am selben Ort“ ist bei in-Place-Rotation/Creep
  unerreichbar — der Trigger ist strukturell tot, genau dort, wo er helfen soll
  (Dichtewahl/Clearance-Sweep sind dagegen validiert).

run_37 (`series_7e41f/logs/run_37_a1.log`, dist 40–54, 118 Zeilen,
crawl **OFF** in dieser Serie → keine `cw*`-Felder): 8-s-Gate-Offen-Chords bis 0,014 m
(längste Gate-Offen-Läufe 10 Zeilen ≈ 8,2–9,4 s), v=0 auf 72/118 (free 0,75:72/1,0:46),
keine Verdachts-Zeilen → dort hätte der alte Trigger ebenfalls nie armieren können
(count-Maschinerie nie gefüttert), der neue Trigger feuert.

## 3. Neuer Algorithmus (Supervisor, `StillstandSupervisor`)

Zustand: Odometrie-Fenster `_win = [(t, x, y), ...]` (eigene Odo-Pose, keine GT),
plus Bestehendes (`count`/`spot`/`armed_t`/`failed_arcs`/`latched` …).

1. **Sampling:** `update()` wird nur auf **Gate-Offen-Frames** aufgerufen
   (behavior: `_recovery_until`/`_recovery_hold_until`/`_escape_until` alle None und
   kein SHEEP_WAIT). Im Idle-Zweig (kein aktives Episode) wird je Frame ein
   `(now, pose)`-Sample angehängt und Samples mit `t < now − 8 s` (strikt)
   verworfen. Hold/Reverse/Spin/Rückwärtsfenster **pausieren** das Sampling nur
   (kein Reset).
2. **Volle-Fenster-Test (wichtig):** „8 s Beweise“ heißt: vor dem Verwurf ist das
   älteste Sample ≥ 8 s alt (`now − t_oldest ≥ TRIGGER_WINDOW_S`). Nach dem Verwurf
   bleibt das älteste Sample *im* 8-s-Horizont — der Chord wird von ihm gemessen.
   (Strikter Verwurf allein würde das Fenster bei 1-Hz-Sampling strukturell unter
   8 s spannen lassen; der Test steht deshalb vor dem Verwurf.)
3. **Trigger** (Idle, ein-Frame-Entscheidungsverzögerung wie bisher — Arming-Frame
   latched, Arc-Entscheidung ab nächstem Frame, damit Suspicion-Cluster und
   Odo-Chord den Trigger nicht im selben Frame raceen):
   `Fenster voll` ∧ `Chord(ältestes Sample → now) < cfg.max_crawl_m` (= 2,0 m)
   ∧ `planner_stopped` ∧ `not suspicion` ∧ `not latched`.
4. **Ausschlüsse/Resets:**
   - **Schafwarten:** der SHEEP_WAIT-Pfad ruft `park()` (der einzige `park`-Caller)
     → `park()` leert das Fenster (unabhängig von `active`) — „ohne Schafwarten“.
   - **Episode-Ende** (`_end_episode`: time/distance/noprog/suspicion/reopen/abort):
     Fenster leer (frischer Re-Arm; nach fehlgeschlagenem Arc bekommt die
     Recovery-Maschinerie ein volles Stall-Fenster, bevor der nächste Arc läuft).
   - **Latch-Release:** Fenster leer (zusätzlich zu `count`/`spot`/`armed_t`-Reset).
   - **`reset()`** (u.a. NO_CLOUD in `core.process`): Fenster leer.
   - Kurze Fahrten/Drehungen auf der Stelle: bleiben im Fenster (Chord bleibt
     klein) — löschen den Trigger **nicht**; kontinuierliche Fahrt > 2 m/8 s erfüllt
     die Chord-Bedingung nicht.
5. **Debug-Keys** (additiv, flag-gated, `cw*`): `cwr` (Fehlversuchszähler, bleibt
   informativ + Latch-Buchhaltung), neu **`cwf`** (1 = Fenster voll) und **`cwc`**
   (Chord in m, 3 Dezimalen) im Idle-Debug; auf `active`-Frames bleiben
   `cw/cwd/cwt/cwp/cwb` unverändert. 1-Hz-Log-Zeile in `racer.py` um ` cwf/cwc`
   erweitert (nach `dist=` — bestehende Parser/Regex bleiben kompatibel).

## 4. Schwellenquelle (kein Seed, kein Track, keine GT)

| Schwelle | Wert | Quelle |
|---|---|---|
| Nettoprozess-Limit | **2,0 m** | bestehend `StillstandConfig.max_crawl_m` (2,0) — dieselbe Grenze wie das Episode-Abbruch-Limit; keine neue Konstante. |
| Fenster-Länge | **8,0 s** | neue **modulweite Konstante** `TRIGGER_WINDOW_S = 8.0` in `stillstand_crawl.py` (dokumentiert: ≈ zwei komplette Block-Hold+Rückwärts+Cooldown-Zyklen à ~3,4 s; run_06/run_37 zeigen 7–13 s Gate-Offen-Stall-Läufe, d.h. ein einzelner Lauf genügt; bewusst **nicht** in `StillstandConfig` (frozen asdict ist gepinnt) und **nicht** in `ControllerParams` (keine neuen Felder/Dependencies). |
| Planer-Stopp | `command[0] <= p.recovery_zero_speed` (0,08) | unverändert (bestehend). |
| Suspicion | `(shc + shb) >= 1` | unverändert (bestehend); `shw` (Schafwarten) schließt den Gate ohnehin und leert per `park()` das Fenster. |

Keine neuen `ControllerParams`-Felder, keine neuen Supervisor-Constructor-Argumente
(der Supervisor liest `cfg.max_crawl_m`; `TRIGGER_WINDOW_S` ist Konstante).
`StillstandConfig` bleibt frozen/asdict-stabil (`crawl_after_failed_reverses`/
`min_progress_m` bleiben: Zähler-Buchhaltung, Latch-Release, Episode-Fortschritt).

## 5. Tests (TDD)

1. **Neu `test/test_stillstand_trigger_logs.py`** (RED auf `81552c6`, deterministisch
   aus den 1-Hz-Log-Zeilen, Skip wenn Log fehlt — kein Ergebnisverzeichnis in
   CI/Docker): Supervisor-Replay pro Gate-Offen-Zeile (rec=rhold=rb=esc=shw=0) mit
   `update(...)` (planner_stopped aus `v <= 0.08`, suspicion aus shc/shb), permissive
   `plan`-Stubb (k=0, free=2,0 → Modus o30) + synthetische Bandpunkte (0,4 m).
   Pose = Log-Odo vor dem ersten `active`-Frame, danach geschlossene Integration
   des ausgesandten (v,w) (nur auf `active`-Frames; danach Freeze — Dokument im
   Docstring). Assertions: (a) Trigger feuert im Stallssegment (dist 205–240 bzw.
   40–54), (b) arming-Frame `cwf==1` ∧ `cwc < max_crawl_m`, Verdacht auf
   arming-Frame = 0 (Log-Evidenz), (c) je Episode integr. Distanz
   `>= max_crawl_s * max_crawl_speed_mps * 0.9` (1,8 m) und `<= max_crawl_m + 0.2`
   (2,2 m), (d) `v <= max_crawl_speed_mps` auf active-Frames, (e) run_06: altes
   Log-`cwr` ≤ 1 (alter Trigger nie armiert) — Dokument der Rot-Bedingung;
   run_37: Regime-Evidenz (free-Modus 0,75, v=0-Anteil, keine `cw*`-Felder).
   Stoll-Grenzen (205–240/40–54) sind Test-seitige Segmentierung der bewiesenen
   Logs, keine Controller-Schwellen.
2. **`test/test_stillstand_crawl.py` anpassen** (Semantik-Änderung des Triggers;
   Locks/Abbruch/Latch/Kontrakte bleiben):
   - **T3** → Triple: (a) Lockup feuert erst mit vollem Fenster
     (arming-Frame `cwf==1`, `cwc < 2`), (b) **0,3-m-Shuffle löscht den Trigger
     nicht** (Crawl feuert trotzdem), (c) **kontinuierliche 1 m/s-Fahrt feuert
     nie** (8-s-Chord > 2 m). `t_end` an die neue Fill-Zeit (≈ 8 s Gate-Offen-
     Evidenz, ~30–40 s Wall-Clock bei 1,5-s-Hold-Zyklen) angepasst — Zeitkonstanten
     sind Test-seite.
   - **T4:** Schaf-Suspicion-Evidenz `max(cwr) >= 2` → `cwf == 1` (Fenster wurde
     voll, Trigger am Suspicion gesperrt, nie `cw==1`); Person/Bale/Tall-Szenen:
     `cw==3` (forbidden) nach vollem Fenster; Zeitlimit analog erhöht.
   - **T5:** zwei Episoden vor Latch brauchen je volles Fenster + 4-s-Episode →
     `T_END` erhöht; Abbruch-/Geschwindigkeits-/Reverse-Kontrakte unverändert.
   - **T6:** Dichtewahl-Kontrakt unverändert, nur `t_end` an Fill-Zeit.
   - **T_r37:** `cwr >= 2`-Assertions → Fenster-Evidenz (`cwf`/`cwc`);
     `expectedFailure`-Dekoratoren **entfernen, wenn grün** (8-s-Fenster liefert
     das ≥ 50-Frame-Prä-Trigger-Regime, das das 1-Hz-Log verlangte).
3. **`test/debug/still_crawl_replay.py` H2-1:** „zwei Rückwärts am selben Ort“ →
   post-hoc 8-s-Odo-Chord: für jede Episode (erstes `cw==1`-Frame i0) Chord vom
   Frame bei `T[i0] − 8 s` (rekordiertes Odo, GT nur post-hoc) nach i0
   `< max_crawl_m + dt + 0.2` (Slack: Sample-Quantisierung + 1-Frame-Verzögerung).
   H2-2..H2-5, C1..C5, C_HRA, forbidden-Zähler unverändert.
4. **CMake unverändert** (test/ wird nicht installiert).

## 6. Risiken / Grenzen

- **Fill-Zeit bei schnellen Zyklen (Synthese-Szenen):** 8 s Gate-Offen-Evidenz bei
  ~0,3–0,5 s Gate-Offen pro 3,5–4 s Zyklus ≈ 30–40 s Wall-Clock → T3–T6-/T_r37-
  Zeitkonstanten steigen (Test-seite, Kontrakte bleiben). In echten Stalls
  (run_06/run_37, 29 Fenster: 7–13 s Gate-Offen-Läufe) füllt ein einzelner Lauf.
- **1-Hz-Granularität:** bei 1-Hz-Sampling erreicht das Fenster die 8-s-Vollheit
  nur mit ≥ 9 aufeinanderfolgenden Gate-Offen-Zeilen (Verwurf strikt, Span ≤ 8 s
  sonst) — run_06 (13-Zeilen-Lauf) und run_37 (10-Zeilen-Läufe) liefern genau das;
  kürzere Stalls bleiben unarmiert (bewusst konservativ).
- **Post-Episode-Freeze im 1-Hz-Replay:** nach Episode-Ende wird das Odo-Pose
  eingefroren (kein Reverse-Modell im 1-Hz-Replay) → zweite Episode (falls
  vorhanden) misst von der Freeze-Pose; Episoden-Distanz-Affekt frei,
  dokumentiert im Test-Docstring.
- **H2-1-Post-hoc-Slack:** Chord vom exakten Frame 8 s vor i0 vs. ältestes
  gesampeltes Sample (± 1 Frame Gate-Zustand, ± 1 Frame Trigger-Verzögerung) →
  Slack `dt + 0.2 m`; Stall-Chords ≤ ~1,5 m, Komfort vorhanden.
- **Latch-Interaktion unverändert:** zwei fehlgeschlagene Arcs → Latch
  (Cooldown 0,5 s + Release durch Odo-Fortschritt ≥ 0,20 m oder freie
  Basis-Korridor) — bleibt bestehen; Latch-Release leert jetzt zusätzlich das
  Fenster.

## 7. Was nicht geändert wird

- `StillstandConfig` asdict frozen (keine Felder), `ControllerParams` (keine neuen
  Felder/Dependencies), Supervisor-Constructor (keine neuen Argumente).
- **Default OFF bitidentisch:** `crawl_enable=False` → kein Supervisor, keine `cw*`-
  Keys, Characterization 0 Diff (bestehender Off-Probe).
- Schaf-/Person-/Bale-Locks, fail-closed (kein messbares Band-Density → kein
  Crawl), Forbidden-Arcs (Tall-Returns), Abbruch-Kaskade (Suspicion > Time >
  Distance > NoProg > Reopen), ein-Frame-Entscheidungsverzögerung, Latch.
- `note_progress`/`note_reverse`/`spot`/`count`-Maschinerie bleibt (cwr-
  Log-Stabilität, Latch-Buchhaltung, Episode-Fortschritt `cwp/cwd`); nur die
  Trigger-Zeile in `update()` wechselt von `count >= ...` auf die Fenster-
  Bedingung.
- Keine GT-/Track-/Seed-Informationen im Controller; nur eigene Odo/Pose; keine
  Dateien außerhalb `acorn_racer_swarm/`; kein Push.
