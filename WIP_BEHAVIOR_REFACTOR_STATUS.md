# WIP: Behavior-Refactor — Handover-Status (Server-Umzug)

Branch: `wip/behavior-refactor-7443d8a`
Basis: `d3aeda63a0ba312173aa959e8fb1d52c71e66927` (exakt = 7443d8a + QoS-Fix)
Stand: **WIP — Analyse & Plan fertig, KEINE Code-Änderung begonnen.**
`src/acorn_racer_swarm/` ist unverändert (Worktree war zu Sichertungszeitpunkt clean).
Es wurden **keine** Tests, Charakterisierungen oder Laufzeitmessungen ausgeführt
(Gazebo-Klausel: solange ein Evaluator-Container läuft, nur leichte
Syntax-/Importprüfungen erlaubt; zu diesem Zeitpunkt lief
`acorn-eval-acorn_racer_swarm-r08-a1-*`).

## Geplantes Design (entschieden, noch nicht implementiert)

- Neues ROS-freies Modul `scripts/behavior.py` (nur stdlib + numpy).
- **Alle Zustandsfelder bleiben plain-Attribute auf `ControllerCore`**
  (`_recovery_until`, `_escape_until`, `_rb_streak`, `_zero_since`,
  `_pos_hist`, `_yaw_hist`, …), weil `test_core.py`, `test_debug_viz.py`
  und `debug_viz.py` sie direkt lesen/schreiben — Tests dürfen sich
  nicht ändern. Die Logik wandert in modulfreie Funktionen mit dem
  Controller als erstem Argument (Duck-Typing).
- `core.py` bekommt `try: from . import behavior / except ImportError:
  import behavior` (selbes Pattern wie `racer.py`; `test_core.py` importiert
  `core` als Top-Level-Modul aus `scripts/`, d. h. relative Importe
  allein würden brechen).
- `rotational_clearances` (core.py:488, nur von `_maybe_start_escape`
  benutzt) wandert nach `behavior.py` und wird in `core.py` re-exportiert
  (vermeidet zirkulären Import; Public API unverändert).
- Benannte Zustände: `NO_CLOUD`, `DRIVE`, `SHEEP_WAIT`, `SPIN`, `REVERSE`,
  `HOLD`. **COOLDOWN ist KEIN Kommando-Zustand** im heutigen Verhalten —
  nur Gate `now >= _recovery_cooldown_until` (Dokumentation, kein State).
- `process()` wird: Wahrnehmung (Transform/Ground/Obstacles) → Planung
  (`_command_from_obstacles`) → `behavior.behavior_step(...)`; Rückgabe
  bleibt `tuple[float, float]`.
- Trace-Hook (inert, nur für Charakterisierung):
  `ControllerCore.last_behavior_path` = `(entry, issuing)`-Regime-Paar,
  `None` auf NO_CLOUD-Frames.
- `CMakeLists.txt`: `scripts/behavior.py` in die `install(PROGRAMS …)`
  Liste.
- Thin-Delegator-Methoden bleiben auf `ControllerCore` für die
  externe API: `_find_sheep_clusters`, `_update_sheep_wait`,
  `_rear_clearance`, `_reverse_budget`, `_multi_scale_orbit`,
  `_maybe_start_escape`, `_fallback`.

### Die 3 Rückwärtsstarts → `start_reverse(c, budget, now, p)`
Alt core.py Zeilen **1044** (Hold-Ende), **1115** (Orbit-Stuck), **1149**
(Stuck & hold_done): **identische Kopien** (until=now+budget,
rb_streak=0, escape_count=0, cooldown=until+cd, count+=1, zero_since=None,
Hist-Clears, (-rev,0), rec=1, rn=count). Der vierte, verwandte Block
(Reverse-Weiterlauf, Zeile 998) ist KEIN Start (min(until, now+budget),
kein count-Inc, keine Cooldown-Aktualisierung, keine Hist-Clears) und
bleibt getrennt in `reverse_step`.

### Die 4 Abbrüche → `abort_recovery(c, obstacles, now, p, *, clear_reversal=…, clear_zero_since=…, reset_hold_done=…, clear_histories=…, debug_rhold_zero=…)`
Gemeinsamer Kern (in allen 4 Kopien identisch): rec=0, rb=1,
`maybe_start_escape` → (0, escape_omega) + esc=1 **oder**
cooldown=now+cd + (0,0). Divergenz-Tabelle (Alt-zeilen = Eintritte):

| Kopie | Ausgangs-Zustand | until=None | zero_since=None | hold_done=False | pos/yaw-Hist-Clear | debug rhold=0 |
|---|---|---|---|---|---|---|
| AB1, Zeile 983 (im Reverse, budget<=0) | REVERSE | ja | ja | – | ja | – |
| AB2, Zeile 1031 (Hold-Ende, budget<=0) | HOLD | – | ja | ja | – | ja |
| AB3, Zeile 1105 (orbit-stuck, budget<=0) | DRIVE | – | – | – | – | – |
| AB4, Zeile 1138 (stuck & hold_done, budget<=0) | DRIVE | – | – | ja | – | – |

## Erkannte Vor-Probleme (dokumentieren, NICHT fixen)

- Toter if/else in `_fallback` (beide Zweige (0,0); `stale_timeout`
  wirkungslos) — alt core.py:1322–1330.
- Stale Plane: `elif self.good_ground_streak >= 2: pass` ist ein No-Op;
  die Ebene läuft nie aus — alt core.py:869–871.
- Creep-Lücke: Planner darf v ∈ (0.05, 0.08] m/s (Stop-Check nur
  `v_clear <= 0.05`), Stuck-Logik behandelt v ≤ 0.08 als Stand
  (`recovery_zero_speed`) — alt core.py:1378 vs 1083.
- Frame-Zähler (ratenabhängig, bewusst nicht umgestellt):
  `sheep_confirm_frames`, `good_ground_streak`-Cap 10.
- Tote Parameter (nur deklariert, nie benutzt): `steering_gain`,
  `side_weight`, `continuity_weight`, `side_bias_deg`.

## Nachweis-Plan (NICHT ausgeführt)

1. `test/characterization/` im eigenen Worktree:
   - Paket-D-Test read-only übernommen (Worktree
     `swarm-pkg-d-characterization`, `ce6e204`): `replay_reference.py`
     (v1, 2564-Kommando-Baseline, `replay_reference.json` byte-identisch
     übernehmen) + Erweiterung auf **v2** (bit-exakt je Frame: v/w hex
     UND `last_debug`-Vollrepräsentation mit Typen/Float-Bits,
     normalisiert; plus Regime-Paar `(entry, issuing)` je Frame via
     `regime()`, das nur Attribute liest → läuft auf ALT neu Code
     unverändert; NO_CLOUD-Erkennung über `id(last_debug)`-Rebind-Check).
   - `synthetic_scenarios.py`: 10 deterministische Szenen für fehlende
     Fälle (Schaf-Latch/Release, Schaf-Timeout+Cooldown, Hold-Ende→Reverse,
     Rear-Abort→Streak→Spin, Spin-Abbruch via Gap/escx, Orbit-Stuck
     3-s-Chord, Orbit-Yaw-Multiscale/roy, leere Wolke/Fallback,
     Start-Fence Early-Hold, Hold-Cancel via Gap).
   - `make_harness.py`: materialisiert den ALTEN Code exakt über
     `git show d3aeda6:<pfad>` nach `temp/harness`
     (`scripts/core.py`, `scripts/racer.py`, `test/debug/replay_capture.py`
     + die Charakterisierungsdateien) — **kein stilles Neu-Erzeugen** der
     Referenzen.
2. VOR dem Umbau (am alten Code, d3aeda6-Harness) erzeugen:
   `replay_reference_v2.json` (4 echte Aufnahmen, ein Controller,
   Reihenfolge 900→1000→run07→run11) + `synthetic_reference.json`;
   deterministische Doppel-Replay-Self-Check wie bei v1.
3. NACH dem Umbau: v1-Check (Kommandos) + v2-Check (Kommandos +
   `last_debug` bit-exakt, keine Toleranzen) auf den 4 Aufnahmen (read-only,
   NICHT kopieren):
   `D:/osnabotics/christmas_2026/osnabotics_hack_ws/src/acorn_racer_swarm/test/results/diag_terrain/`
   (`clouds_900.npz`, `clouds_1000.npz`, `clouds_run07.npz`,
   `clouds_run11.npz`) + synthetische Referenz + komplette Unit-Suite
   (`test_core`, `test_racer_node`, `test_debug_viz`,
   `test_dev_terrain_configs`, `test_eval_configs`, `test_run_eval_resumable`,
   `test_audit_startup_hangs`) — alles `OMP_NUM_THREADS=1`, keine
   Testanpassung.
4. `process()`-Laufzeit alt vs. neu (perf_counter-Median pro Call,
   gleiche Aufnahmen, OMP=1).
5. Container-Import-Check im installierten Zustand (später; Quell-Import
   jetzt in beiden Modi: Top-Level aus `scripts/` + Paket-Modus
   `from . import behavior`).

Commits-Plan: (1) Charakterisierungs-/Baseline-Dateien inkl. generierter
Referenzen, (2) `scripts/behavior.py`, (3) `core.py`-Umstellung +
`CMakeLists.txt`. Wegen der Gazebo-Messpause können (2)+(3) zeitlich vor
(1) landen; die Referenzen stammen immer von d3aeda6 via git show.

## Was für den Server-Handover nötig ist

- **Messpause**: `docker ps` darf keinen `acorn-eval-*`/Gazebo-Container
  mehr zeigen (QoS-Messung läuft dort; keine CPU-Kontenionz).
- Read-only Zugriff auf die Aufnahmen im Haupt-Workspace (Pfad oben).
- Python 3 + numpy auf der Zielseite (Check-Modus ist reines CPython+numpy,
  kein ROS/Gazebo nötig). Windows-Host-Check lieferte Python 3.13.14 +
  numpy 2.5.3 — leichte Import-/Syntaxprüfungen wären dort möglich;
  alle Lauf-Verifizierungen bewusst auf die Pause verschoben.
- Danach: Nachweis-Plan 2→5 ausführen, dann Commits 1–3 setzen
  (`git add -f` wegen `/src/*`-Ignore im Root `.gitignore`).

Nichts wurde gelöscht, gepusht oder verschoben; keine Aufnahmen committet
(dieses Verzeichnis enthält nur diese eine kurze Notiz).
