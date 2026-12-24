# SWE-Plan — Korrektur 4: Port des adaptiven Kurvenkrümmungs-Caps (e636787) auf 0190a6a

**Status:** retrospektiv erstellt; die Umsetzung liegt bereits vor.
**Basis:** `0190a6a` (Behavior-Extraktion `scripts/behavior.py` + Thin-Delegatoren in `scripts/core.py`).
**Quelle:** Branch `wip/pkg-b-7443d8a` / Worktree `swarm-pkg-b-uturn-regress` (Paket B, Basis `7443d8a`; Commits `bf21833` Tests, `db828c1` RED, `e636787` Kandidat, `854e187` GREEN + Testfenster-Fixes, `e98ded2`/`5b5e20b` Serverpfad-Fixes, `fbc4d37` REPORT).
**Umsetzung:** Branch `wip/corr4-e636787-0190a6a` / Worktree `swarm-corr4-e636787`: `e674e8c` test(uturn), `851b4d9` candidate(uturn), `76fdc0a` GREEN evidence.
**Dieser Plan-Commit:** nur diese Datei unter `src/acorn_racer_swarm/test/plans/`.

## Ziel und Abnahmekriterium

Ziel ist der **semantische 1:1-Port** des test-only-Kandidaten `e636787` auf die
`0190a6a`-Struktur: Bei niedriger, aus der Odometrie gemessener Geschwindigkeit
darf der Korridor-Bogenplaner symmetrisch Krümmungen bis
`plan_slow_speed / max_turn_rate` explorieren und die gelenkte Krümmung bis
dorthin clampen; bei hoher Geschwindigkeit oder fehlendem Geschwindigkeitssample
bleibt der Default-Cap `plan_k_max` in Kraft. Keine neuen Schwellen, keine
Geometrie-, Verhaltens- oder Parametereinstellungen außerhalb der Quelle.

Abnahme (im engeren Sinne bereits belegt durch `76fdc0a`):

1. `scripts/core.py`-Diff gegen `0190a6a`: **45 Insertions / 3 Deletions**, exakt
   dieselbe Diffstat wie `e636787`; die 45 hinzugefügten Zeilen sind Zeile für
   Zeile identisch mit der Quelle (`e636787` gegen `851b4d9`: 45/45 gleich).
2. `scripts/behavior.py` und alle übrigen Produktionsdateien unverändert; Dateimodus
   `100755`, LF.
3. Default-Lauf `test_uturn_regression.py` (ohne `UTURN_CLOUD`): **22 Tests
   ausgeführt, 10 grün, 12 frozen-red, 1 Klassen-Skip**; die drei echten
   Rot→Grün-Detektoren und der Hochgeschwindigkeits-Guard sind grün, kein
   unerwarteter Fehler (`Ran 22 tests in 17.796s`,
   `FAILED (failures=12, skipped=1)`, Log
   `test/uturn_regression/results/green_corr4_0190a6a.txt`).
4. `test_core.py`: **46/46 OK** (`Ran 46 tests in 4.386s`).
5. Frozen-red bleibt absichtlich rot (siehe Testtabelle); der Cloud-Replay ist im
   Default-Lauf gated/skipped. Zusätzlich existiert ein externer `UTURN_CLOUD=1`-Lauf
   mit 24 Tests, 13 fail / 11 grün (`corr4.`), nicht
   committet.
6. **Nicht** Teil der Abnahme: Gazebo-/Docker-/Track-Evaluation und die
   Charakterisierungs-Live-Läufe (siehe Risiken und „Bitgleichheit“).

## Betroffene Dateien und Funktionen

Produktionscode ausschließlich:

- `src/acorn_racer_swarm/scripts/core.py`
  - `ControllerParams` (neues Feld `plan_slow_speed`, direkt nach `plan_k_max`)
  - `plan_corridor_arcs(...)` (neues optionales Keyword `k_cap`)
  - `ControllerCore._adaptive_k_cap(self, now)` (neu, direkt nach `_fallback`,
    vor `_command_from_obstacles`)
  - `ControllerCore._command_from_obstacles(...)` (Planer-Aufruf, Kappa-Clamp,
    `last_debug["kcap"]`)

Test- und Evidenzpfad des Ports (Commit `e674e8c`, 23 Dateien / 2942 Insertions):

- `src/acorn_racer_swarm/test/uturn_regression/REPORT.md`
- `extract_fixtures.py`, `logparse.py`, `pose_metrics.py`, `replay.py`,
  `s_curve_scene.py`, `test_uturn_regression.py`
- `fixtures/` (13 Daten-Fixtures + `manifest.json`)
- `results/red_base_7443d8a.txt`, `results/green_candidate.txt`
- GREEN-Evidenz des Ports zusätzlich in `76fdc0a`:
  `results/green_corr4_0190a6a.txt`

## Schnittstellen und Parameter (alle Werte aus der Quelle)

| Schnittstelle | Wert / Typ | Herkunft |
|---|---|---|
| `ControllerParams.plan_slow_speed` | `float = 1.5` (m/s), neues Feld nach `plan_k_max` | `e636787` |
| `ControllerParams.plan_k_max` | `float = 0.35` (unverändert) | Basis |
| `ControllerParams.plan_k_step` | `float = 0.025` (unverändert) | Basis |
| `ControllerParams.max_turn_rate` | `float = 3.5` in der Dataclass; `racer.py` überschreibt per ROS-Parameter mit Default `2.5` (unverändert) | Basis/Quelle |
| `ControllerParams.recovery_orbit_window` | `float = 3.0` (bestehendes Fenster für `_pos_hist`, von `_adaptive_k_cap` mitbenutzt) | Basis |
| `plan_corridor_arcs(obstacles, params, k_cap: float \| None = None)` | Rückgabe unverändert `(curvatures, free_lengths, scores)`; Aufruf ohne `k_cap` unverändert | `e636787` |
| Cap-Berechnung | `k_cap is None` → `cap = plan_k_max`; sonst `cap = min(float(k_cap), plan_slow_speed / max_turn_rate)`; `n_k = floor(cap / plan_k_step + 1e-9)`; Gitter `[-n_k*step … +n_k*step]` | `e636787` |
| `_adaptive_k_cap(self, now: float) -> float \| None` | `_pos_hist` mit `(t, x, y)`; `< 2` Samples → `None`; `span = t1-t0 < 0.2` s → `None`; Chord-Speed `hypot(dx,dy)/span`; `speed <= plan_slow_speed` → `plan_slow_speed / max_turn_rate`; sonst `None` | `e636787` |
| Kappa-Clamp | `k_lim = k_cap if k_cap is not None else plan_k_max`; `clip(kappa, -k_lim, +k_lim)` | `e636787` |
| Debug | `last_debug["kcap"] = round(k_lim, 4)`, angehängt nach `"free"` im Hindernis-Zweig; im Leerraum-Zweig unverändert/absent | `e636787` |

Gitter-Arithmetik (unveränderte Quelle, nur zur Belegkontrolle):

- Default (`k_cap=None`): `n_k = floor(0.35/0.025 + 1e-9) = 14` → **29 Werte**,
  `|k| ∈ [0, 0.350]` in 0.025-Schritten.
- Angehobener Cap mit Dataclass-Default `max_turn_rate=3.5`:
  `1.5/3.5 = 0.428571…` → `n_k = floor(17.14…) = 17` → **35 Werte**,
  `|k| ≤ 0.425`; `last_debug["kcap"] = 0.4286`.
- Produktions-ROS-Default aus unverändertem `racer.py` ist jedoch
  `max_turn_rate=2.5`: derselbe Quellcode ergibt `1.5/2.5 = 0.6` →
  `n_k = floor(24) = 24` → **49 Werte**, `|k| ≤ 0.6`, `kcap=0.6`
  (Risiko, siehe unten; kein neuer Schwellenwert, nur die bestehende Formel).

## Schritt-für-Schritt-Änderungen

Reihenfolge des TDD-Commits: **Tests zuerst** (`e674e8c`), dann Kandidat
(`851b4d9`), dann grüne Evidenz (`76fdc0a`). Die Testfenster-Fixes aus
`854e187` sind im Port bereits enthalten (`1.0 s` statt `15.0 s`, `10.0 s`
statt `15.0 s`, Begründung in den Docstrings).

1. **Regressionstests portieren und laden.**
   - Testbaum `test/uturn_regression/` verbatim aus der Quelle übernehmen
     (13 Fixture-Daten + Manifest, Helfer, REPORT, beide Basis-Evidenzen).
   - Einzige Anpassung in `test_uturn_regression.py::core_mod()`: vor dem
     `exec_module` von `scripts/core.py` den Ordner `scripts/` auf `sys.path`
     setzen, damit der `import behavior`-Fallback der behavior-refactored
     Struktur auflöst (Spiegel von `test_core.py`; die 7443d8a-Monolith-Fassung
     brauchte das nicht). Keine Test-Semantik geändert.
   - Serverpfade bleiben: `ACORN_MAIN_REPO` (Default
     `osnabotics_hack_ws`) für den
     gated Capture, `ACORN_WORKTREE_ROOT` in `extract_fixtures.py`.
2. **ROT auf Basis `0190a6a` beobachten** (vor Schritt 3): mit `UTURN_CLOUD=1`
   **24 Tests, 16 fail / 8 grün**, identische Klassifikation zu
   `results/red_base_7443d8a.txt`; die drei Cap-Detektoren scheitern sauber an
   fehlendem `plan_slow_speed`/`k_cap` bzw. fehlendem `last_debug["kcap"]`.
3. **`core.py` — Parameter, Planer-Gitter, Cap-Methode, Drive-Zweig.**
   - In `ControllerParams` nach `plan_k_max` einfügen:
     `plan_slow_speed: float = 1.5` samt Quellkommentar.
   - `plan_corridor_arcs` um `k_cap: float | None = None` erweitern,
     Docstring-Absatz zur symmetrischen Gittererweiterung übernehmen, und die
     bisherige `np.arange(-p.plan_k_max, p.plan_k_max + 1e-9, p.plan_k_step)`-
     Zeile durch die `cap`/`n_k`-Berechnung und das `[-n_k*step, +n_k*step]`-
     Gitter ersetzen.
   - Neu `ControllerCore._adaptive_k_cap(self, now)` mit exakt dem Quelltext
     (Chordspeed aus `_pos_hist`; `now` bleibt formal unbenutzt).
   - In `_command_from_obstacles` (Hindernis-Zweig):
     `k_cap = self._adaptive_k_cap(now)`;
     `plan_corridor_arcs(obstacles, p, k_cap=k_cap)`;
     `k_lim`-Clamp statt `±p.plan_k_max`;
     `"kcap": round(k_lim, 4)` in `last_debug`.
   - Leerraum-Zweig (`obstacles.size == 0`) und alle anderen Zweige unberührt.
   - `behavior.py` bleibt vollständig unberührt; die Extraktions- und
     `_pos_hist`-Pflege (Append/Pop/Clear im Orbit-/Recovery-Block) bleibt
     bitgleich.
4. **Gegenprobe.** Default-Suite ohne `UTURN_CLOUD` und `test_core.py` laufen
   lassen; erwartete Klassifikation aus Schritt „Tests zuerst“.
5. **Evidenz committen.** `green_corr4_0190a6a.txt` (Log
   `76fdc0a`); keine Code-Änderung in diesem Commit.

## Tests zuerst — Testnamen und erwartetes Rot/Grün

Basislauf `0190a6a` ohne Fix, `UTURN_CLOUD=1`: **24 Tests, 16 FAIL / 8 ok**
(Commit `e674e8c`; Rohlog extern, nicht committet). Kandidatenlauf Default
(`UTURN_CLOUD` nicht gesetzt): **22 ausgeführt, 10 ok / 12 FAIL / 1 Skip**.

### Rot→Grün-Detektoren des Kandidaten (auf Basis `0190a6a` ROT, auf `851b4d9` GRÜN)

| Testname | Basis `0190a6a` | Kandidat | Beleg / erwartete Aussage |
|---|---|---|---|
| `CandidateAdaptiveCapTests.test_low_speed_planner_capability` | **ROT** | **GRÜN** | Basis: `ControllerParams` hat kein `plan_slow_speed`, Signatur kein `k_cap`; mit Cap muss Gitter `|k| ≥ 0.40` anbieten und am κ-Peak (`≈0.3799`) einen Arc mit `|k| ≥ κ_peak - 0.02` und `free ≥ stop_distance` haben. |
| `CandidateAdaptiveCapTests.test_low_speed_closed_loop_cap_active` | **ROT** | **GRÜN** | 1 s gelockte Pose am κ-Peak, Speed 0: Basis ohne `kcap`; Kandidat `kcap=0.4286 > 0.3799`, Planer nicht mehr gepinnt (Quelle: `free 4.0 m` statt `0.75 m` auf Basis). |
| `SCurveRegressionTests.test_s_curve_replay_no_uturn_progress` | **ROT** | **GRÜN** | Headline: 60 s geschlossener Double-S-Korridor; Basis `rn=7 > 4` (Recovery-Zyklus, `bwd 2.9 m`, kein Fortschritt), Kandidat keine Verletzung der bounded-recovery-Invarianten. |
| `CandidateAdaptiveCapTests.test_high_speed_cap_unchanged` | **GRÜN** | **GRÜN** | Guard, kein Rot→Grün: 10 s bei 2.5 m/s (25 m, bleibt im Szeneeende); `kcap is None` oder `≤ plan_k_max + 1e-6`. |

### Frozen-red — auf JEDEM Code absichtlich ROT (12 im Default-Lauf)

| Testname | Erwartet | Gemessene Pathologie (identisch Basis/Kandidat) |
|---|---|---|
| `LogRegression950Tests.test_run_01_950` | ROT | `bwd 26.2 m > cap 8.3 m (fwd 83.0)`, `rn 24 > 4`, `rhold 55.6 s > 20` |
| `LogRegression950Tests.test_run_02_950` | ROT | `bwd 25.6 m`, `rn 15`, `return-visited 49.9 m > 5.0` |
| `LogRegression950Tests.test_run_03_950` | ROT | `bwd 19.5 m`, `5` Reverse-Episoden `> 4`, `rn 13`, `rhold 71.7 s` |
| `LogRegression980Tests.test_run_10_980` | ROT | `rn 6`, `stall 43.4 s > 30`, `rhold 66.9 s` |
| `LogRegression980Tests.test_run_11_980` | ROT | `rn 8`, `rhold 65.3 s` |
| `LogRegression980Tests.test_run_12_980` | ROT | `rhold 36.3 s` (rot trotz `rn 4` im Cap, via `bwd 14.6 m`/`rhold`) |
| `LogRegression950Tests.test_posetrail_run_01_950` | ROT | `bwd 11.0 m > cap 9.3`, `rn 18`, `rhold 78.2 s` |
| `LogRegression950Tests.test_posetrail_run_02_950` | ROT | `bwd 24.8 m`, `rn 30 > 4`, `return-visited 8.2 m`, `rhold 79.1 s` |
| `LogRegressionOffTrackTests.test_posetrail_run_04_980` | ROT | Streckenverlassen: `158 s` beide Seiten offen nach Korridoreintritt, Cap `0 s` |
| `SCurveRegressionTests.test_planner_pinned_to_curvature_cap` | ROT | Default-Gitter max `|k| 0.350 < 0.360` nötig bei κ `0.3799`; Pin dokumentiert den Produktions-Default und bleibt absichtlich rot |
| `DeadEndStallRegressionTests.test_dead_end_free10_no_dauerstall` | ROT | versiegelte Barriere: `rn 8`, `bwd 10.5 m`, 3 Episoden, `stall 3.0 s`, `rhold 13.0 s` |
| `DeadEndStallRegressionTests.test_dead_end_free05_no_dauerstall` | ROT | versiegelte Barriere: `bwd 10.9 m`, `rn 8`, 3 Wiederholungen ohne 1.5 m Fortschritt, 4 Episoden, `stall 3.0 s`, `rhold 12.0 s` |

Begründung: Die 9 realen Log-Fixtures (8 bounded + `posetrail_run_04_980`) sind
unveränderliche Aufnahmen der alten 7443d8a-Pathologie; der Default-Gitter-Pin
fordert absichtlich, dass die Produktionsdefault-Grenze nicht aufgeweitet wird;
der versiegelte Dead-End ist für keinen Kandidaten durchfahrbar (angehobene
Bögen treffen die Seitenwände mit `free ≈ 0.75 m < stop 0.9 m`).

### Grün auf Basis und Kandidat (ergänzend; 7 + 3 Fixture-Checks)

- `SCurveRegressionTests.test_scene_kappa_band` — Szenen-κ im Band `[0.37, 0.40]`
  (Messung `0.3799`, analytisch `0.3838`), Szene gültig.
- `DeadEndStallRegressionTests.test_dead_end_free10_crawl_signature`,
  `..._free05_crawl_signature` — Crawl-Regime am Start: `free 0.75/1.25 m`
  in `[0.5, 1.30] m` (0.25-m-Bogen-Schritt), `rec=0`, `v 0.0/0.4 < 0.5`.
- `FixtureConsistencyTests.test_log_fixtures_present_and_headers_match`,
  `..._scene_fixtures_match_fresh_rebuild`, `..._results_dir` — Fixture-/
  Evidenzdatei-Integrität.

### Gated Cloud-Replay (`UTURN_CLOUD=1`, Default `skipped`)

- `CloudReplayRegression980Tests.test_capture_replays_with_enough_rows` — grün
  (nur Capture-Zeilenzahl, frozen odom).
- `CloudReplayRegression980Tests.test_recorded_stall_no_recovery_pathology` —
  **ROT** auf jedem Code (offener Replay über eingefrorene 980-m-Odometrie:
  5 Reverse-Episoden, `rn 8`, `rhold 45.8 s`, `stall 11.3 s`; nicht als
  Rot→Grün beansprucht).
- Default-Lauf: `setUpClass` überspringt die Klasse (`UTURN_CLOUD` nicht gesetzt,
  ~1 min single-threaded). Mit `UTURN_CLOUD=1` auf dem Kandidaten: 24 Tests,
  **13 fail / 11 grün** (12 frozen + Cloud-Stall rot; externes Log).

### Fenster-Fixes aus `854e187` (bereits im Port)

- `test_low_speed_closed_loop_cap_active`: `max_t=15.0 → 1.0` s. Ein längerer
  Lock trip die alte Orbit-Stuck-Logik (Clear der `_pos_hist` nach
  `recovery_orbit_window - 0.15` s), die orthogonal zum Cap ist; `1 s` liegt
  vor dem ersten Trigger.
- `test_high_speed_cap_unchanged`: `max_t=15.0 → 10.0` s. Bei 2.5 m/s wären 15 s
  = 37.5 m über das Szeneeende (`s_peak 23.33 m + 37.5 m > 56.25 m`) gelaufen;
  die geklemmte Pose liest dann Speed 0 und würde den Low-Speed-Cap fälschlich
  aktivieren. `10 s = 25 m` bleibt innerhalb.
- Auf Basis `0190a6a` bleibt die Klassifikation mit beiden Fenstern gleich
  (Low-Speed-Test rot an sauberer Meldung, Guard grün via `None`).

## Risiken und offene Punkte

1. **ROS-Parameter-Kopplung `max_turn_rate` (nicht im Quelltest sichtbar).**
   Die Offline-Suite lädt `ControllerParams()` direkt (`max_turn_rate=3.5`) und
   belegt 35 Gitterwerte/`kcap=0.4286`. Der unveränderte ROS-Node `racer.py`
   setzt `max_turn_rate` per `declare_parameter`-Default auf `2.5`; damit wird
   derselbe Low-Speed-Cap `1.5/2.5 = 0.6`, das Gitter 49 Werte bis `|k|=0.6`.
   `plan_slow_speed` ist nicht als ROS-Parameter deklariert (nicht in `racer.py`
   geändert), also fix 1.5. Dieser Produktionspfad ist **nicht** in den
   Evidenzläufen getestet; vor Adoption in Gazebo/Track prüfen.
2. **Charakterisierungs-Live-Pins nicht gelaufen.** `behavior.py` bleibt
   bitgleich, aber der Hindernis-Zweig schreibt nun `last_debug["kcap"]`
   (z. B. `0.35` bei hoher Geschwindigkeit) — das v2-Referenzformat pinnt
   Tastenmenge und -reihenfolge exakt (21 Keys ohne `kcap`). Pinned-Replays des
   d3aeda6-Harness bleiben unberührt; `--live`-v2/synthetisch wäre auf
   Hindernis-Frames mit Schlüsselabweichung (und bei Low-Speed ggf.
   Kommandoabweichung) zu erwarten. `test_core.py` 46/46 ersetzt diesen Nachweis
   nicht. Vor Übernahme entweder Live-Lauf bewerten/Referenz re-baselinen oder
   Key-Guard dokumentieren.
3. **Kein Gazebo-/Track-Nachweis.** Der Port ist rein offline belegt; die
   versteckten 600–1000-m-Tracks mit Sheep/beweglichen Hindernissen sowie die
   tatsächliche `950/980`-Stall-Auflösung sind nicht simuliert. Quelle selbst
   nennt den Kandidaten „own branch, not adopted“.
4. **Frozen-red bleibt rot.** Geschlossene Dead-Ends und alle alten Logs bleiben
   rot; der Nutzen beschränkt sich auf niedrige Geschwindigkeit/Kurvenköpfe.
   Keine Aussage, dass U-Turn/Streckenverlassen generell gelöst sind.
5. **Randfall `k_cap` ≠ `None` unterhalb `plan_k_max`.** Der Docstring sagt „At
   `k_cap=None` (or <= `plan_k_max`) the grid is exactly the default one“, die
   Implementierung bildet bei z. B. `k_cap=0.30` aber ein schmaleres Gitter
   (`n_k=12`) statt des Defaults. Intern liefert `_adaptive_k_cap` nur `None`
   oder den vollen Cap, daher im Controller nicht getriggert; externe Aufrufer
   sollten das wissen. Wortlaut unverändert aus der Quelle übernommen.
6. **Sichtbarkeit der Cap-Aktivierung über Debug-Key.** Tests detektieren den
   Kandidaten über `last_debug["kcap"]`; bei Änderungen an Debug-Schema oder
   Logparser konsistent halten. Im Leerraum-Zweig fehlt der Key absichtlich.

## Bitgleichheit bei Standard aus (Charakterisierung/Pins)

- **Kein „Feature-Flag aus“:** Der integrierte Controller hat mit
  `plan_slow_speed=1.5` keine Abschaltoption; „Standard aus“ ist hier der Pfad
  **`k_cap=None`** (Default des Planers, z. B. zu wenige Samples/`span<0.2 s`
  oder hohe Geschwindigkeit > 1.5 m/s). Bei `k_cap=None` ist `cap=plan_k_max`,
  `n_k=14`, das Gitter hat 29 Werte `[-0.350, …, +0.350]`; die Endpunkte liegen
  laut Quelle innerhalb **1 ulp** der alten `np.arange`-Expression. Die
  Default-Grid-Pins (`29 Werte`, max `|k| 0.350`, Pinning-Test) bleiben gültig;
  `plan_corridor_arcs(obstacles, params)` ohne `k_cap` entspricht numerisch dem
  Basisgitter. Bei hoher Geschwindigkeit/ungenügendem Sample bleiben Cap und
  gesteuerte Kommandos auf dem Default-Pfad (Guard-Test `kcap <= plan_k_max`).
- **Was dennoch nicht bitidentisch ist:** `last_debug` erhält im Hinderniszweig
  zusätzlich den Key `"kcap"` (Defaultwert `0.35` bzw. `0.4286` low-speed).
  Damit sind die Charakterisierungs-Pins für `last_debug` (exakte Key-Liste,
  v2, 2564 Frames + synthetisch 1063 Frames) auf dem Live-Core nicht mehr
  unverändert; `behavior.py` selbst und der Extraktions-Pin bleiben unberührt.
  Es wurde **kein** `test_characterization.py`-Live-Lauf in `76fdc0a` belegt;
  die Aussage „bitgleich“ gilt nur für das Default-Gitter/Kommandopfad ohne
  Cap-Aktivierung, nicht für das vollständige Debug-Dict.
- Pins der Behavior-Refactor-Basis (`d3aeda6`, Blob-SHAs, `behavior.py`
  unverändert, `test_core.py` 46/46) bleiben strukturell gültig; `test_core.py`
  ist grün, die vollständigen Live-Referenzen sind offen (Risiko 2).

## Laufzeitgrenzen

- Rein offline: CPython + numpy, keine ROS-, Gazebo-, Docker- oder Netzwerk-
  Aufrufe; keine Schreiber auf Track-/Ground-Truth-Dateien.
- CPU-Regel: single-threaded env `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`,
  `PYTHONDONTWRITEBYTECODE=1`; auf dem Server zusätzlich
  `nice -n 19 taskset -c 4-11` (Gazebo-Serie hat Vorrang).
- Gemessene Wandzeiten: Default-U-turn-Suite **~16–18 s** (Quelle Windows
  Python 3.13: 15.974 s; Port Linux Python 3.14: 17.796 s), `test_core.py`
  **~4.3–4.4 s** (46 Tests); `UTURN_CLOUD=1` ca. **~1 min** single-threaded
  (gated, im Default-Lauf geskippt). Charakterisierungs-Vollcheck ca. **~240 s**
  (nicht Teil dieses Nachweises; Fast-Pins ~0.1 s, `ACORN_CHAR_FAST=1`).
- Laufzeitbudget des Controller-Prozesses: keine neue Gazebo-Evaluierung; die
  Gittererweiterung ist klein (35 vs. 29 offline; produktionsseitig bis 49 bei
  `max_turn_rate=2.5`, ungemessen). Keine 180-s-Sim-Läufe in diesem Task.

## Was ausdrücklich nicht geändert wird

- `scripts/behavior.py` (komplette Verhaltensschicht inkl. `_pos_hist`-Pflege,
  Sheep/Recovery/Orbit/Spin) — bitgleich unangetastet.
- `scripts/racer.py`, `launch/racer.launch.py`, `package.xml`, `CMakeLists.txt`,
  `config/*`, `scripts/debug_viz*.py` und alle Install-/QoS-/Parameterpfade.
- Charakterisierungsreferenzen und -werkzeuge (`test/characterization/*`),
  bestehende Tests (`test_core.py` etc.) und `test/utils` außerhalb des Ports.
- Simulator, Template, `dependencies.repos`, `sim.yaml`; keine Gazebo-/Docker-
  Läufe, kein Push, kein `main`/`HANDOVER`, keine Änderung außerhalb des eigenen
  Package-Pfads.
- Keine Track-Geometrie, keine Seeds, keine Waypoints, keine Ground-Truth-
  Zugriffe; Fixtures sind reine Offline-Diagnosedaten. Keine Schwellen außerhalb
  von `e636787`: `plan_slow_speed=1.5`, Sample-Fenster `<0.2 s`/`<2` Samples,
  `plan_k_step=0.025`, `1e-9`, `k_cap`-Formel sind 1:1 übernommen.
- In diesem Plan-Task: nur die Plandatei; keine Controller-/Teständerung.

## Abweichungen (retrospektiv erstellt; Umsetzung vorhanden)

- **Retrospektivstatus:** Dieser Plan wurde nach der Anweisung von Claude
  (dringende Umsetzung zuerst, Plan im Nachgang; nicht vom Nutzer) retrospektiv nach
  `e674e8c`/`851b4d9`/`76fdc0a` geschrieben; er ändert keinen Code und keine
  Historie. Die Reihenfolge „Tests zuerst" ist aus den Commits rekonstruiert
  (`e674e8c` → `851b4d9` → `76fdc0a`).
- **Quellstatistik vs. Port-Evidenz:** Zahlen und Klassifikation entsprechen
  exakt der Quelle: Default 22 Tests, 12 fail / 10 grün / 1 Skip; `test_core`
  46/46; Basis-`0190a6a`-Rotlauf 24 Tests, 16 fail / 8 grün identisch zu
  `red_base_7443d8a.txt`; `UTURN_CLOUD=1`-Kandidat 24 Tests, 13 fail / 11 grün.
  Alle 12 Failure-Metriken sind wortgleich (z. B. `bwd 26.2 m`, `rn 24`,
  `return-visited 49.9 m`, `158 s` off-track); Unterschied nur Host/Python
  (Quelle Windows/Python 3.13 15.974 s, Port Linux/Python 3.14 17.796 s,
  `test_core` 4.324 s vs. 4.386 s).
- **Doku-Kopien statt Port-Anpassung:** `REPORT.md` und
  `results/green_candidate.txt` wurden verbatim mitportiert und nennen weiter
  Basis `7443d8a`, Windows/Python 3.13 und die alte Suite; die aktuelle
  Port-Evidenz steht ausschließlich in `results/green_corr4_0190a6a.txt`
  (Linux/Python 3.14). `REPORT`/Commit-Texte zählen teils „9 recorded-log
  fixtures + off-track“ doppelt; tatsächlich sind es 9 logbasierte Tests
  (8 bounded + 1 off-track) + Planner-Pin + 2 Dead-End = 12 frozen-red.
  Commit `e674e8c` nennt „22 files incl. 13 fixtures“; `git show --name-only`
  zeigt 23 Dateien, weil `fixtures/manifest.json` zusätzlich getrackt ist
  (13 Daten-Fixtures + Manifest).
- **Einzige Testcode-Abweichung zur Quelle:** Loader-Shim in `core_mod()`
  (`sys.path.insert` für `scripts/`), nötig durch die Behavior-Extraktion
  (`import behavior`-Fallback). Alle übrigen Testdateien und Fixtures sind
  bytegleich; Serverpfad-Fixes (`ACORN_MAIN_REPO`, `ACORN_WORKTREE_ROOT`) aus
  `e98ded2`/`5b5e20b` sind enthalten. Die Fenster-Fixes aus `854e187` sind im
  Port bereits in `test_uturn_regression.py` enthalten.
- **Code-Abweichung zur Quelle:** keine semantische; `core.py`-Diffstat 45/3
  und alle 45 hinzugefügten Zeilen identisch. Einzige Anpassung ist die
  Einbettung in die `0190a6a`-Struktur (hinter dem `_fallback`-Delegator vor
  `_command_from_obstacles`, `behavior.py` unberührt) sowie unveränderte
  Dateimodi `100755`/LF.
- **Produktionsabweichung, die in der Quellstatistik nicht sichtbar ist
  (Hinweis des Planers):** Die Offline-Tests nutzen `ControllerParams()` mit
  `max_turn_rate=3.5` (35 Gitterwerte, `kcap=0.4286`), während der unveränderte
  ROS-Node `racer.py` per Default `max_turn_rate=2.5` setzt → `kcap=0.6`,
  49 Gitterwerte. `plan_slow_speed` ist nicht als ROS-Parameter exponiert
  (fix `1.5`, nicht in `racer.py` deklariert). Das ist eine Konsequenz der
  1:1-Übernahme (keine Schwellenänderung), aber vor Übernahme zu klären.
- **Cloud-Nachweis nicht committet:** Der `UTURN_CLOUD=1`-Lauf des Ports liegt
  nur extern (`corr4`), im Repo stehen Default-
  Evidenz und die gated Skip-Meldung. Kein Gazebo-/Live-Track-Lauf vorhanden.
- **Charakterisierung:** der `--live`-Lauf (v2 + synthetisch) wurde noch nicht
  ausgeführt; der zusätzliche Debug-Key `kcap` macht die bestehenden
  Live-v2/synthetisch-Pins voraussichtlich nicht mehr bitidentisch (das v2-
  Referenzformat pinnt das vollständige `last_debug`-Dict pro Frame), obwohl
  der Default-Gitterpfad (`k_cap=None`) und `behavior.py` bitgleich bleiben.
  `test_core.py` 46/46 ist grün, ersetzt aber die Live-Referenzprüfung nicht.
