# Behavior-Refactor — Final-Status

Branch: `wip/behavior-refactor-7443d8a` (lokal, **nie gepusht**)
Basis: `d3aeda63a0ba312173aa959e8fb1d52c71e66927` (exakt = 7443d8a + QoS-Fix)
Stand: **FERTIG — Part A (Charakterisierung) + Part B (Refactor) implementiert,
alle Nachweise grün** (24.12.2026, Python 3.14.4 / numpy 2.3.5,
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`).

Commits (Teil A+B; die QoS-/Test-Port-Commits 337a2c0/b489690 davor gehören
nicht zum Refactor):

| Commit | Inhalt | Dateien (Zeilen) |
|---|---|---|
| `83174a7` (A1) | v2-Referenz-Tool + generierte Referenz (2564 Frames) | `replay_reference_v2.py` (1111), `replay_reference_v2.json` (357584) |
| `986230d` (A2) | 10 Lücken-Szenarien + Coverage + Runner | `synthetic_scenarios.py` (823), `synthetic_reference.json` (149938), `COVERAGE.md` (190), `test_characterization.py` (220) |
| `cd26d96` (B1) | `scripts/behavior.py` (reine Extraktion, Core noch unangetastet) | 1 Datei, 681 Zeilen, mode 100755 |
| `bd5cb2d` (B2) | `core.py`-Umstellung + `CMakeLists.txt` | `core.py` 1398→895 Zeilen (+36/−538), `CMakeLists.txt` +1 |
| `…` (B3) | `runtime_compare.py` (Laufzeit-Nachweis) + dieses Dokument | 158 + Doc |
| `…` (R1) | Runner prüft zusätzlich v1/v2/synthetic mit `--live` gegen den aktuellen Arbeitsstand (Guard gegen kaputten Umbau); v1-Tool bekommt `--live` | `test_characterization.py`, `replay_reference.py`, dieses Dokument |
| `…` (R2) | `make_harness.py`: `temp/` vor der Lock-Datei anlegen (Fresh-Clone-Fix) | `make_harness.py` |

## Design (entschieden, implementiert — wie geplant, eine Abweichung)

- Neues ROS-freies Modul `scripts/behavior.py` (nur stdlib + numpy).
- **Alle Zustandsfelder bleiben plain-Attribute auf `ControllerCore`**
  (`_recovery_until`, `_escape_until`, `_rb_streak`, `_zero_since`,
  `_pos_hist`, `_yaw_hist`, …) — `test_core.py`, `test_debug_viz.py` und
  `debug_viz.py` lesen/schreiben sie direkt; Tests haben sich **nicht**
  geändert. Die Logik ist in modulfreien Funktionen mit dem Controller als
  erstem Argument (Duck-Typing, `typing.Any`).
- `core.py` hat `try: from . import behavior / except ImportError: import
  behavior` (selbes Pattern wie `racer.py`). Beide Import-Modi verifiziert:
  Top-Level aus `scripts/` und Paket-Modus (synthetisches Paket mit
  `__path__` = `scripts/` — exakt der Pfad der `--live`-Checks, also
  identisch zum Install-Layout).
- `rotational_clearances` wandert nach `behavior.py` und wird in `core.py`
  re-exportiert (`rotational_clearances = behavior.rotational_clearances`) —
  Public API unverändert, kein zirkulärer Import.
- Benannte Zustände: `NO_CLOUD`, `DRIVE`, `SHEEP_WAIT`, `SPIN`, `REVERSE`,
  `HOLD`. COOLDOWN ist KEIN Kommando-Zustand — nur Gate
  `now >= _recovery_cooldown_until`.
- `process()` = Wahrnehmung (Transform/Ground/Obstacles) → Planung
  (`_command_from_obstacles`, inkl. `lgs`-Debug-Pin) → `behavior.behavior_step(...)`;
  Signatur und Rückgabe `tuple[float, float]` unverändert.
- Trace-Hook (inert, wird von nichts gepublished/gelesen):
  `ControllerCore.last_behavior_path` = `(entry, issuing)`-Regime-Paar,
  `None` auf NO_CLOUD-Frames (gesetzt in `behavior._fallback`); init und
  `reset()` setzen `None`. Label-Regeln = v2-Spiegel-Semantik
  (SHEEP_WAIT `shw==1`; SPIN `(0,±1.6)`; REVERSE `(-1.2,0)`; HOLD `rhold==1`;
  DRIVE sonst inkl. Abbrüche; NO_CLOUD→`None` via `id(last_debug)`-Rebind ⇔
  Fallback, nur `_command_from_obstacles` rebindet).
- `CMakeLists.txt`: `scripts/behavior.py` in `install(PROGRAMS …)`; wird von
  `test_executable_modes.py` über die CMake-Install-Liste mitgeprüft
  (git-Mode 100755 + LF) — kein Test geändert.
- Thin-Delegator-Methoden mit identischen Signaturen bleiben auf
  `ControllerCore`: `_find_sheep_clusters`, `_update_sheep_wait`,
  `_rear_clearance`, `_reverse_budget`, `_multi_scale_orbit`,
  `_maybe_start_escape`, `_fallback`.
- **Keine** Schwellen-, Parameter- oder Geometrie-Änderung; die
  bit-exakten Referenzen sind die Spezifikation.

### Abweichung vom Ursprungs-Design (bewusst)

Geplant war die Konsolidierung der 3 Rückwärtsstarts in
`start_reverse(…)` und der 4 Abbrüche in `abort_recovery(…)`. Implementiert
ist stattdessen die **wörtliche inline-Extraktion**: die vier
Reverse-Start-Blöcke (Alt-Zeilen 1044/1115/1149 + der nicht-identische
Reverse-Weiterlauf 998) und die vier Abort-Stellen (983/1031/1105/1138)
stehen in `behavior_step` unverändert nebeneinander, jede mit ihrem
`last_behavior_path`-Label. Begründung: weniger neue Indirektion, die
Divergenz bleibt dokumentiert statt in Keyword-Parametern codiert, und die
bit-exakte Referenz prüft den Code an Ort und Stelle. Die Divergenz-Tabelle
bleibt als Dokumentation:

| Kopie | Ausgangs-Zustand | until=None | zero_since=None | hold_done=False | pos/yaw-Hist-Clear | debug rhold=0 |
|---|---|---|---|---|---|---|
| AB1, Alt-Zeile 983 (im Reverse, budget<=0) | REVERSE | ja | ja | – | ja | – |
| AB2, Alt-Zeile 1031 (Hold-Ende, budget<=0) | HOLD | – | ja | ja | – | ja |
| AB3, Alt-Zeile 1105 (orbit-stuck, budget<=0) | DRIVE | – | – | – | – | – |
| AB4, Alt-Zeile 1138 (stuck & hold_done, budget<=0) | DRIVE | – | – | ja | – | – |

Gemeinsamer Kern in allen 4 Kopien identisch: `rec=0, rb=1`, dann
`_maybe_start_escape` → `(0, escape_omega)` + `esc=1` **oder**
`cooldown=now+cd` + `(0,0)`. Die 3 Start-Kopien (1044/1115/1149) sind
identische Kopien; der Reverse-Weiterlauf (998) ist KEIN Start
(`min(until, now+budget)`, kein count-Inc, keine Cooldown-Aktualisierung,
keine Hist-Clears) und steht getrennt.

## Erkannte Vor-Probleme (dokumentiert, NICHT fixiert — unverändert)

- Toter if/else in `_fallback` (beide Zweige `(0,0)`; `stale_timeout`
  wirkungslos) — jetzt `behavior._fallback` (wörtlich übernommen).
- Stale Plane: `elif self.good_ground_streak >= 2: pass` ist ein No-Op;
  die Ebene läuft nie aus — `core.py` `process()` (Wahrnehmung, nicht
  migriert).
- Creep-Lücke: Planner darf `v ∈ (0.05, 0.08]` m/s (Stop-Check nur
  `v_clear <= 0.05`), Stuck-Logik behandelt `v <= 0.08` als Stand
  (`recovery_zero_speed`).
- Frame-Zähler (ratenabhängig, bewusst nicht umgestellt):
  `sheep_confirm_frames`, `good_ground_streak`-Cap 10.
- Tote Parameter (nur deklariert, nie benutzt): `steering_gain`,
  `side_weight`, `continuity_weight`, `side_bias_deg`.

## Nachweis — Ergebnisse (alle grün)

Alle Checks laufen read-only gegen die Aufnahmen im Haupt-Workspace
(`src/acorn_racer_swarm/test/results/diag_terrain/`, nie kopiert) und gegen
den via `git show` materialisierten d3aeda6-Harness (`temp/harness/`,
Pins Commit + Blob-SHAs + Manifest-Rehash in `test_characterization.py`).

1. **v1** (Kommandos `(v,w)` hex): **2564/2564 bit-exakt** (42.9 s) gegen
   den d3aeda6-Harness; das Live-Äquivalent ist der
   `runtime_compare.py`-Command-Guard (s. 5).
2. **v2 pinned** (je Frame: Kommandobits + `last_debug`-Vollrepräsentation
   (Taste, Reihenfolge, Float-Bits) + Flags + Regime-Paar):
   **2564/2564 bit-exakt**; Doppel-Replay-Self-Check bei der Erzeugung
   records-identisch (82.6 s / 82.3 s).
3. **v2 `--live`** (LIVE-Worktree-Core vs. Referenz, inkl.
   `last_behavior_path`-Hook == Spiegel-Paar): **2564/2564 bit-exakt**
   (81.2 s) — **das** Refactor-Proof auf den echten Aufnahmen.
4. **Synthetisch pinned + `--live`** (10 Szenarien, 1063 Frames, decken alle
   Fälle, die die Aufnahmen nie treffen): **1063/1063** jeweils
   (Erzeugung 17.0 s / 17.0 s records-identisch; Live 17.3 s).
   Szenarientabelle + Schlüssel-Frame-Erwartungen:
   `synthetic_scenarios.py` (Design-Prognosen, bei erster Erzeugung
   gegen den gepinnten Code abgestimmt — Float-Arithmetik auf
   `t = i*0.1`-Doubles entscheidet Grenzframes, z. B. S3 zweiter Reverse
   Frame 121 via 0.5-s-Cooldown-Gate).
5. **Runner** `test_characterization.py`: **10/10 OK** (full ~240 s:
   3 Pinned-Replays + 3 `--live`-Replays gegen den aktuellen Arbeitsstand;
   `ACORN_CHAR_FAST=1` überspringt alle sechs, ~0.1 s). Die Live-Checks
   sind der Guard gegen einen kaputten Umbau: Pinned-Mode allein bliebe
   auch bei Regression in `behavior.py`/`core.py` grün (er replayert nur
   den gepinnten Harness-Code). Nachgewiesen mit einer absichtlichen
   Einzeilen-Mutation (`escape_spin_time * 1.01`): Pinned-Checks grün,
   synthetic `--live` CHECK rot (S5-Spin-Expiry), nach exakter
   Rücksetzung wieder 10/10 grün — Rot-/Grün-Logs:
   `behavior_gapfix`.
6. **Legacy-Suite grün, ohne eine Teständerung**:
   `test_core` 46/46 · `test_racer_node` OK · `test_debug_viz` OK
   (1 Skip: `clouds_900.npz` nicht im Test-Verzeichnis — umgebungsbedingt)
   · `test_dev_terrain_configs` OK · `test_eval_configs` OK ·
   `test_run_eval_resumable` OK · `test_audit_startup_hangs` 10/10 ·
   `test_executable_modes` OK.
7. **Laufzeit** (`runtime_compare.py`, `perf_counter`-Median pro
   `process()`-Call, gleiche Aufnahmen, gleicher Feed-Regel, Live-Core im
   Paket-Modus geladen):

   | capture | old median µs | new median µs | new/old |
   |---|---|---|---|
   | clouds_900.npz (251) | 17921.91 | 17854.22 | 0.996 |
   | clouds_1000.npz (362) | 18459.87 | 18298.77 | 0.991 |
   | clouds_run07.npz (962) | 11321.06 | 12424.11 | 1.097 * |
   | clouds_run11.npz (989) | 10841.93 | 10881.09 | 1.004 |
   | **overall (2564)** | **17959.02** | **17889.02** | **0.996** |

   Wall: 42.2 s (old) vs. 41.9 s (new); Command-Guard 2564/2564
   bit-identisch. *\* run07-Verhältnis (sequenzielle Messung) durch
   verschränkte A/B-Pässe (old,new,old,new) aufgelöst: Pass-Verhältnisse
   0.9785 / 0.9541 — das ist Maschindrift zwischen den beiden langen
   sequenziellen Läufen, **kein** systematischer Overhead; das
   Gesamt-Median ist das Kriterium und es ist erfüllt (0.996).

Reproduzierbar mit (aus `src/acorn_racer_swarm/test/characterization/`):
`python3 test_characterization.py` (full) bzw. die drei Tools direkt
(jeweils mit und ohne `--live`),
`python3 runtime_compare.py` für die Laufzeit.

## Bekannte Lücken / Risiken

- **Residual-Gaps (COVERAGE.md §5)**: AB1/AB3/AB4 (die drei
  budget-Abort-Stellen außerhalb des Holds) sind von noch keinem Frame
  direkt gepinnt — die Aufnahmen umkehren nie mit Heck-Obstacle, die
  Szenarien halten die Reverse-Pfade obstacle-frei (S7/S8) oder brechen vor
  dem Reverse ab (S5/S6). Mitigation: alle vier Abbrüche teilen den
  byte-identischen Kern, den S5 für **beide** Ausgänge pinn
  (Frame 27: Cooldown-Pfad; Frames 56–63: Spin-Pfad), und die
  stellen-spezifischen Zeilen sind wörtlich übernommen (Divergenz-Tabelle
  oben). Direkter Pin bei Bedarf: 11. Szenario (Heckpost taucht
  während des Reverses auf), kleine Ergänzung zu
  `synthetic_scenarios.py`.
- **Nichts anderes offenes**: alle anderen Regime-Paare, Übergänge,
  Debug-Keys und Kommandobits sind über die 2564 + 1063 gepinnten Frames
  abgedeckt.
- Container-/colcon-Import-Check im installierten Zustand ist hier nicht
  erneut gelaufen (kein ROS auf diesem Host); beide Quell-Import-Modi
  sind verifiziert und die CMake-Änderung ist eine Zeile
  (`install(PROGRAMS)`-Liste, von `test_executable_modes.py` mitgeprüft).

## Handover

- Worktree clean (nur gitignored `__pycache__`); nichts gepusht, nichts
  gelöscht, keine Aufnahmen committet.
- `src/acorn_racer_swarm/` ist die einzige geänderte Quelle (+ dieses Doc);
  Simulator/Evaluator/Template unangetastet; keine Gazebo-/Docker-Läufe
  nötig — alle Checks reines CPython + numpy.
- Merge-Strategie offen: Branch enthält vor dem Refactor auch die
  QoS-/Test-Port-Commits (racer.py, test_racer_node.py,
  test_executable_modes.py) — das ist der Stand, auf dem der Refactor
  aufbaut; die Teil-A/B-Deltas sind die Commits in der Tabelle oben.
