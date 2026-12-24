# SWE-Plan — Kombinationskandidat `swarm-cand-combo`: Korrektur 1 + 2 + 3 + 4 + Schafkontakt-Fix auf `0190a6a`

**Status:** neu erstellt, Plan vor Umsetzung. Die Ziel-Arbeitskopie
`swarm-combo-0190a6a` (Branch `wip/combo-0190a6a`) ist bei Basis-HEAD `0190a6a`
unberührt; dieser Plan-Commit schreibt nur diese Plandatei (in der
Plan-Arbeitskopie `swarm-plan-combo`, Branch `wip/plan-combo-0190a6a`,
force-add wegen `/src/*` in `.gitignore`).

**Basis:** `0190a6a` (`0190a6a46f009361a04b0ba4ffea9f356614f6b6`):
Behavior-Extraktion `scripts/behavior.py` + Thin-Delegatoren in
`scripts/core.py`; die Charakterisierungs-Pins stehen noch auf dem
Part-B-Refactor (`d3aeda6`), die Schaf-Fix-Re-Pins liegen nur auf dem
Schaf-Branch.

**Quellen (alle read-only gelesen, keine Änderung an ihnen):**

| Teil | Branch / Worktree | Commit-Kette (chronologisch) | Gegenstand |
|---|---|---|---|
| Korrektur 1 | `wip/corr1-174cc50-0190a6a` / `swarm-corr1-174cc50` | `c427717` Tests, `be803ce` Fix | Objekt-Unterkanten-Guard des lokalen 2.5D-Bodenmodells (`174cc50`) |
| Korrektur 2 | `wip/corr2-2590067-0190a6a` / `swarm-corr2-2590067` | `0bb22d6` Tests, `5a31756` Fix, `4045aac` Testpfad | Lost-Track-Monitor (Rückweg entlang eigener Odometrie + Gap-Gate, `2590067`) |
| Korrektur 3 | `wip/corr3-a09b22c-0190a6a` / `swarm-corr3-a09b22c` | `ad04cc2` Tests, `fdc110c` Creep-Orbit+Spin-Cap (`3cf23eb`), `519f576` Wedged-Crawl (`a09b22c`) | Band `0.08 < v <= 0.3`: Creep-Orbit, Wedged-Crawl, Escape-Spin-Budget |
| Korrektur 4 | `wip/corr4-e636787-0190a6a` / `swarm-corr4-e636787` | `e674e8c` Tests, `851b4d9` Kandidat (`e636787`), `76fdc0a` GREEN-Evidenz, `06140ec`/`9edc2af` Plan-Doku | Adaptiver Kurvenkrümmungs-Cap bei niedriger Odometrie-Geschwindigkeit |
| Schafkontakt-Fix | `wip/sheep-contact-fix-0190a6a` / `swarm-sheep-contact-fix` | `0a208c4` Tests, `6ac3f0a` A1+B1, `e4fa2ad` Charakterisierungs-Re-Pin | A1 Trigger-Band `0.85 m`, B1 `clear 2.5 s` + Free-Gate `3.5 m` |
| Siblings | `wip/review-sheepfix-0190a6a` / `swarm-review-sheepfix`, `wip/sheep-crossing-0190a6a` / `swarm-sheep-crossing` | beide clean auf `0190a6a`, keine committeten Review-Artefakte | Review-/Analysehinweise nur aus Schaf-Branch-REPORT/Commit-Texten entnommen; siehe Abweichungen |

**Modul-/Schnittstellenhinweis (Update semantische Erkennung):** Dieser
Kombinationskandidat hält die fünf Ausgangsteile vollständig und testbar und
isoliert die Schafdetektion/6ac3f0a so, dass sie später durch die gemeinsame
semantische Lidar-Klassifikation ersetzt werden kann. Vorgaben des Nutzers:
Schaf/Balle/Mensch/Mais/Blätter-Stängel/Boden werden in **EINE gemeinsame
Punktklassifikation (Punktklasse + Sicherheit)** gebündelt; Plan
`swarm-plan-semantic`, Research `swarm-research-sem`; keine getrennten
Erkenner. Separate Kandidaten `stillstand_leaf_release` (Stillstand) und
`start_escape_ground_gate` (Start-Ausbruch/Bodenfilter) werden erst nach
eigenen Messungen ggf. in einen Folge-Kombinationskandidaten aufgenommen und
sind **nicht** Teil dieses Fünf-Teile-Ports. Abschnitt 6.2 dokumentiert die
offenen Schnittstellen dafür; in diesem Kandidaten bleiben die bestehenden
Erkenner/Parameter unverändert aus den fünf Quellen.

**Harte Regeln des Ports:** nur `src/acorn_racer_swarm/` im Ziel-Worktree
berühren; keine Änderung an Simulator/Template/`dependencies.repos`/`sim.yaml`;
keine Gazebo-/Docker-/Track-Läufe in diesem Task; kein Push; kein `main`/
`HANDOVER`; Controller ohne Ground-Truth-/Track-/Seed-Zugriffe; neue
Controller-Abhängigkeiten ausschließlich stdlib + vorhandenes numpy; alle
Schwellen ausschließlich aus den fünf Quellen (keine neu erfundenen Zahlen).

---

## 1. Ziel und vorab festgelegte Abnahmekriterien

Ziel ist der semantische **kombinierte 1:1-Port** von Korrektur 1, 2, 3, 4 und
dem Schafkontakt-Fix (A1+B1) auf `0190a6a`, so dass alle fünf Verhaltensweisen
gleichzeitig aktiv und regressionstestbar sind:

1. **K1 (Objekt-Unterkante):** Das lokale 2.5D-Bodenmodell markiert
   Objekt-Unterkanten-Zellen (`ground_ok=False`) und gibt deren Returns in
   wahrer lokaler Höhe zurück, ohne normalen Boden/Terrain zu flaggen.
2. **K2 (Lost-Track):** Ein Fahrzeug, das in offenem Feld mit leeren
   Seiten-Sektoren und dünner Wolke (`n < lost_n_max`) anhaltend geradeaus
   fährt, wird entdeckt, kehrt entlang eigener Odometrie zum letzten bilateralen
   Reihen-Pose zurück, richtet sich an der erinnerten Korridorrichtung aus,
   wartet auf die Reihen und gibt den Planer nur über ein zeitlich begrenztes
   Gap-Gate frei (fail-open).
3. **K3 (Creep/Wedge/Spin-Cap):** Im Band `0.08 < v <= 0.3` werden Creep-Orbit
   und Wedged-Crawl aus Odometrie erkannt und in den bestehenden begrenzten
   Rückwärtspfad gespeist; in einem hoffnungslosen statischen Dead-End ist die
   gesamte Escape-Spin-Zeit je Episode auf `escape_max_spin_time` begrenzt.
4. **K4 (Kurven-Cap):** Bei niedriger gemessener Geschwindigkeit darf der
   Korridor-Bogenplaner Krümmungen bis `plan_slow_speed / max_turn_rate`
   symmetrisch explorieren und die gelenkte Krümmung entsprechend clampen;
   oberhalb der Schwelle oder ohne belastbares Speed-Sample bleibt der
   Default-Cap `plan_k_max`. Debug-Key `kcap` im Hindernis-Zweig.
5. **K5 (Schafkontakt A1+B1):** Trigger-Band `sheep_trigger_y = 0.85 m`,
   Nicht-Timeout-Release verlangt `sheep_clear_time = 2.5 s` **und** die
   Planer-Freidistanz `last_free >= sheep_release_free = 3.5 m`; der 15-s-Timeout-
   Pfad und der 8-s-Cooldown bleiben unverändert.
6. **Kombination:** Alle Fünf-Teile-Suiten sind gleichzeitig in ihrer
   erwarteten Klassifikation grün; alle Interaktionen sind widerspruchsfrei
   (Prioritätsreihenfolge siehe Abschnitt 5). Die Schaf-Erkennung bleibt für
   eine spätere gemeinsame semantische Klassifikation austauschbar.

### 1.1 Abnahmekriterien der späteren 12-Lauf-Messreihe (je Strecke 12 Läufe)

Die Serie wird **nach** dem bestandenen Offline-Gate gefahren: 12 Läufe je
Strecke für die vier Messstrecken `950.0`, `820.0`, `780.0`, `980.0` = 48
Kandidatenläufe, mit denselben Seeds/Konfigurationen je Strecke wie die
Basismatrix. Verglichen wird gegen die **aktualisierte Basis** (`0190a6a`),
inklusive der zusätzlichen Basisläufe nach `acorn-series_6b929`
(`base_add2` hat aktuell 24 Läufe = 6 je Strecke; `base_add3` läuft und wird
in die aktualisierte Basis aufgenommen). Wegen ungleicher Laufzahlen wird
**nie rohe Gesamtsumme** gegen Gesamtsumme verglichen, sondern normiert je
Lauf/Strecke. Die Kriterien sind vor der Serie festgelegt und werden nach
Sicht der Läufe nicht nachjustiert oder durch Ausschließen von Läufen
angepasst:

| # | Kriterium | Operative Definition | Bestehen |
|---|---|---|---|
| M1 | **Gleichgewichtetes Streckenmittel über Basis, t >= 1.5** | Für jede Strecke `T ∈ {950, 820, 780, 980}` Streckenmittel des Scores (Score = `progress_m - penalty`, Report-/Summary-Feld) über alle 12 Kandidatenläufe; Basis-Streckenmittel über alle verfügbaren aktualisierten Basisläufe **derselben** Strecke. Gleichgewichtung: jede Strecke trägt genau `1/4` bei, unabhängig von `n_base,T` (`μ_eq = (1/4) Σ_T μ_T`). Zusätzlich wird die einseitige Welch-t-Statistik der gewichteten Differenz `Δ = μ_eq,cand - μ_eq,base` mit den Ranvarianzen je Strecke (Gewicht `1/(4 n_T)` je Lauf) berechnet und im Report mit Mittelwerten, Standardfehler, `df`, `t` ausgewiesen; bei gleicher Seed-Matrix zusätzlich paarweise Sensitivität. | `Δ > 0` **und** `t >= 1.5` zugunsten des Kandidaten, ohne Strecken-/Seed-Ausreißerauswahl. |
| M2 | **Strafensumme je Lauf nicht höher als Basis** | Pro Lauf `P_r = progress_m - score` (plus explizite Komponenten aus dem Report: `maize_touched`, `maize_damaged`, `other_objects_touched`, `sheep_touched`, `sheep_penalty`, `penalty`). Verglichen wird die **je Lauf und je Strecke normierte** Strafensumme: `mittel(P)_cand,T <= mittel(P)_base,T` für jede Strecke und gleichgewichtet über Strecken; zusätzlich für gleiche Seeds/Konfigurationen jeder gepaarte Kandidatenlauf gegen den zugehörigen Basislauf `P_cand <= P_base`. Keine Gesamt-Rohsumme 48 gegen 24/36; mehr Basisläufe erhöhen die Bezugsgröße nicht künstlich. | Keine Strecke und kein gepaarter Lauf darf die Basisstrafe erhöhen; jede Erhöhung ist ein Blocker und wird mit Lauf-ID/Run-Konfiguration dokumentiert. |
| M3 | **Schafkontakt-/Erkennungsrate als zusätzliche Metrik** | Kontaktrate = `#Läufe mit sheep_touched=1 / #Läufe` je Strecke und gesamt (plus absoluter `sheep_touched`-Zähler und `sheep_penalty`-Anteil). Erkennungsrate aus den Lauf-Logs/`last_debug`: Anteil der Läufe mit mindestens einem `SHEEP_WAIT`-Regime bzw. `shw=1` (und Latch-/`shc`/`shb`-Zählern je Approach) an den Läufen mit `num_sheep > 0` bzw. an allen Läufen; beide Nenner werden berichtet. Die Rate ist zusätzliche Evidenz, kein Ersatz für M1/M2/M4. | Kontaktrate je Strecke und gesamt **nicht höher** als Basis; jede Erhöhung ist Blocker. Erkennungsrate und Fehl-Latches (auf Tracks/Strecken ohne Schaf) werden vollständig ausgewiesen; Verbesserung wird erwartet/erklärt, keine erfundene Zahlenschwelle. |
| M4 | **RTF-Regel** | RTF jedes Kandidatenlaufs aus dem Evaluator-/Serienlog (nicht gemittelt kaschieren): `RTF_r >= 0.85` für **alle** 48 Läufe, auf allen vier Strecken uniform (keine Strecke/kein Lauf unter Schwelle). Medianabstand: `|median(RTF_cand) - median(RTF_base)| <= 0.05` über alle verfügbaren Läufe (zusätzlich Mediane, Minima, Maxima je Strecke und Anzahl RTF<0.85 ausweisen). | `min(RTF_cand) >= 0.85` über alle Läufe uniform **und** Medianabstand `<= 0.05`; Verstoß blockiert unabhängig von M1–M3. |

Gesamturteil: Kandidat wird nur angenommen, wenn **alle** M1–M4 gleichzeitig
erfüllt sind **und** alle Offline-/Test-/Charakterisierungsgates aus 1.2
bestanden sind; kein Kriterium darf durch ein anderes kompensiert werden.
Die Serie ist keine Gazebo-Änderung am Controller und kein Teil dieses
Plan-Tasks; sie wird später vom Main-Session-Betreiber gefahren.

### 1.2 Offline-, Test- und Charakterisierungs-Abnahmekriterien

| Gate | Erwartung nach dem Port |
|---|---|
| **G1 gleichzeitige Regressionstests aller fünf Teile** | Alle Testdateien der fünf Quellen plus kombiniertem Integrationstest gleichzeitig in ihrem dokumentierten Soll-Ergebnis grün: `test_core.py` **48/48 OK** (46 Basis + 2 K1), `test_lost_track.py` **17/17 OK**, `test_creep_orbit_and_escape_cap.py` **4/4 OK**, `test_sheep_contact_fix.py` **4/4 OK**, kombiniertes `test_combo_integration.py` **5/5 OK**; `uturn_regression/test_uturn_regression.py` Default **22 Tests: 10 ok, 12 frozen-red, 1 Klassen-Skip** (Rot→Grün-Detektoren grün, kein unerwarteter Fehler). Die 12 Frozen-red sind die absichtlich roten Aufnahmen/Dead-Ends/Pinning-Records der Korrektur 4 (siehe Test-Tabelle); wörtliche „alle Tests grün“ ist damit unvereinbar, ohne Frozen-Fixtures oder Pins zu verändern — das ist verboten. Akzeptanz ist daher „**kein unerwartetes Rot**; exakte Klassifikation 12 fail / 10 ok / 1 skip“; jede Abweichung von dieser Klassifikation ist ein Blocker und zu diagnostizieren. Optional `UTURN_CLOUD=1`: **24 Tests, 13 fail, 11 ok**. |
| **G2 bestehende Paket-Suiten** | `test_debug_viz.py` **43 ok** (mit `$ACORN_MAIN_REPO`-Capture; ohne Capture 43 Tests + 1 Umgebungsskip, siehe Risiken), `test_racer_node.py` **21/21**, `test_audit_startup_hangs.py` **10/10**, `test_dev_terrain_configs.py` **9/9**, `test_eval_configs.py` **8/8**, `test_executable_modes.py` **2/2**, `test_run_eval_resumable.py` **32/32**. Keine dieser Suiten darf durch den Port unerwartet rot werden. |
| **G3 Speicher/Observable** | `scripts/core.py` trägt alle Hünke der fünf Quellen semantisch 1:1 (arithmetischer Zeilencheck `895 + 137-34 + 47-19 + 28 + 45-3 + 24-2 = 1118` Zeilen; `scripts/behavior.py` `681 + 52-2 + 65 + 9-1 = 804` Zeilen; `scripts/lost_track.py` 297 Zeilen; `racer.py` Basis +1 Zeile; `CMakeLists.txt` Basis +1 Zeile; Testzahlen wie oben). Zeichenexakte Diffs vs. Basis + Quellhunk-Vergleich im Evidence-Report; keine erfundene Schwelle. |
| **G4 Packaging/Modus** | `scripts/lost_track.py` neu, Git-Modus `100755`, LF; `scripts/core.py`, `behavior.py`, `racer.py` Git-Modus `100755`, LF; `CMakeLists.txt` installiert `scripts/lost_track.py`; neue Tests `100644`, LF; keine CRLF; `package.xml` unverändert (kein neuer Dependency-Eintrag); `lost_track.py` liegt im Submission-Quellordner. |
| **G5 Charakterisierung** | Pinned-/Integritäts-/Pinned-Replays auf der **6ac3f0a-Pin** bleiben grün (Pins/Referenz-JSONs nicht neu schreiben, kein `--write-reference`). Die drei **Live**-Checks des Kombi-Worktrees gegen die 6ac3f0a-Referenzen sind wegen der neuen Dataclass-Felder/Debug-Keys **erwartbar rot** am Struktur-Gate (`ControllerParams/LidarMount differ ...`); Ergebnis wird als Abweichung dokumentiert, nicht durch Pin-/Referenz-Regeneration „gelöst“. Erwartete Klassifikation: 10 Tests, 3 Fail (live v1/v2/synthetisch), ggf. 1 Skip Harness-Manifest; vollständiges Log extern. |
| **G6 Schwarz-Whit / Offline** | Controller liest nur Lidar/Odometrie/`/cmd_vel`-Pfad, keine Gazebo-/GT-/Track-Dateien, keine Seeding-/Track-Layout-/Evaluator-Reports; neue Test-Fixtures sind reine synthetische/aufgezeichnete Offline-Diagnosedaten, dem Controller nicht als Track-Geometrie zugeführt. Reine CPython + numpy; kein pytest/scipy/Netzwerk; Offline-Testläufe mit Determinismus-Env und CPU-Regel. |
| **G7 12-Lauf-Serie** | M1–M4 aus 1.1 sind vor der Serie festgelegt; die Serie selbst ist nicht Teil dieses Offline-Abnahmelaufs und darf nicht durch Offline-Ersatz „bestanden“ werden. |

### 1.3 Modulare Schnittstelle für spätere Erweiterungen (nicht in diesem Port)

Der Kombi-Kandidat implementiert **keine** semantische Klassifikation und
keine Stillstands-/Start-Ausbruch-Kandidaten; er bereitet aber die Nähte vor:

- **Schafdetektion austauschbar:** Die bestehende Funktion
  `scripts/behavior.py::_find_sheep_clusters(c, robot_pts, plane,
  ground_heights)` bleibt als **Legacy-Erkennungsadapter** und einzige
  Schaf-/Boden-Clusterquelle der Wait-Logik erhalten; `_update_sheep_wait`
  konsumiert weiterhin nur deren `clusters`-Dicts mit den Schlüsseln
  `n, cells, cx, cy, xspan, yspan` (und `plane`/`ground_heights`) sowie
  `ControllerParams`-Schwellen. Ein späterer semantischer Ersatz liefert
  genau **ein** gemeinsames Klassifikationsergebnis (Punktklasse + Sicherheit
  für Schaf/Balle/Mensch/Mais/Blätter-Stängel/Boden) und konvertiert es in
  dieselbe Cluster-/Obstacle-Schnittstelle oder einen äquivalenten Adapter;
  kein paralleler zweiter Schaf-Erkenner, keine getrennten Mais-/Ballen-/
  Menschen-Erkenner. Die A1/B1-Wait-Logik (Trigger-Band `0.85`, Clear `2.5 s`,
  Free-Gate `3.5 m`, Timeout `15 s`, Cooldown `8 s`) bleibt parameter- und
  debugseitig (`shw/shsw/shc/shb/shd`, Regime `SHEEP_WAIT`) identisch und wird
  vom Adapter nur mit den semantischen Klassen+Sicherheiten gespeist. Die
  Funktion `_find_sheep_clusters` und die Wait-Hooks sind dafür die
  dokumentierte Naht; Tests prüfen Verhalten ausschließlich über
  `ControllerCore.process(...)` und `last_debug`, nicht über interne Erkenner-
  Struktur. Quellen der späteren Arbeiten: `swarm-plan-semantic`
  (`wip/plan-semantic-0190a6a`) und `swarm-research-sem`; deren Schwellen
  werden hier **nicht** vorweggenommen.
- **Reservierte spätere Kandidaten (nicht jetzt):** `stillstand_leaf_release`
  (Stillstand/Blatt-Stängel-Freigabe) und `start_escape_ground_gate`
  (Start-Ausbruch/Bodenfilter) sind eigenständige Kandidaten mit eigener
  Messreihe und eigenem SWE-Plan. In diesem Port werden dafür **keine**
  Parameter, Hooks, Bodenfilter oder Debug-Keys erfunden; die bestehenden
  Nähte (Bodenmodell/Obstacle-Filter in `core.py`, Normalpfad-Hooks in
  `behavior_step` vor `rec=0`, `last_free`-Plumbing, gemeinsame
  Klassenschnittstelle) bleiben so geschnitten, dass diese später als
  additive Module andocken können, ohne die Fünf-Teile-Akzeptanz zu ändern.
  Ein späterer Kombi-Port muss dafür erneut die G1–G7-Kriterien und neue
  eigene Tests erfüllen.

---

## 2. Betroffene Dateien, Funktionen und Diffherkunft (exakt aus den fünf Quellen)

Alle Pfade relativ zu `src/acorn_racer_swarm/`; Zeilennummern beziehen sich auf
die Basis `0190a6a` (`core.py` 895 Zeilen, `behavior.py` 681 Zeilen) oder die
genannten Quellbranches. Konventionen wie in den Quellplänen:
`self`→`c` in der extrahierten Behavior-Schicht ist bereits in den Quellports
enthalten; hier wird nur der kombinierte Zielzustand beschrieben.

### 2.1 Quellen-/Commit-Mapping

| Quelle | Commit | Dateien / Diffstat (Quelle gegen `0190a6a`) | Kernstellen |
|---|---|---|---|
| K1 `c427717` | Tests | `test/test_core.py` **+130/0** (neue Klasse `LocalGroundObjectBottomTests`, 2 Tests, `SEED=20261224`) | Test-Sollzahlen 48 gesamt |
| K1 `be803ce` | Fix | `scripts/core.py` **+137/−34** | `ControllerParams.local_ground_object_bottom_tol = 0.20`; `estimate_local_ground(..., object_bottom_tol=0.20)`, provisorische `_surface`, `ground_ok=~flagged`; `local_ground_heights` nutzt `gnd["ground_ok"]`; `process` übergibt `object_bottom_tol=p.local_ground_object_bottom_tol` |
| K2 `0bb22d6` | Tests | `test/test_lost_track.py` **+625/0** (17 Tests, 5 Klassen) | `LostTrackDetectionTests`, `LostTrackFalseAlarmTests`, `LostTrackReactionTests`, `LostTrackPreventionTests`, `LostTrackMonitorDirectTests` |
| K2 `5a31756` | Fix | `scripts/core.py` **+47/−19**; `scripts/behavior.py` **+52/−2**; `scripts/lost_track.py` **neu 297/0**; `scripts/racer.py` **+2/−2**; `CMakeLists.txt` **+1/0** | Import/Fallback `LostTrackMonitor`; 14 `lost_*` Felder; `side_distances` nach `behavior.py` verschoben + Re-Export; `_lost_track` in `__init__`/`reset`; Tail-Hook in `behavior_step`; `lt=%s` im Racer-Log; `lost_track.py` in `install(PROGRAMS)` |
| K2 `4045aac` | Testpfad | `test/test_debug_viz.py` **+4/−1** | `import os`; `ACORN_MAIN_REPO`-Default `osnabotics_hack_ws` statt Windows `D:/...`; Capture wird nur gelesen |
| K3 `ad04cc2` | Tests | `test/test_creep_orbit_and_escape_cap.py` **+236/0** (4 Tests, 2 Klassen) | `CreepOrbitGapTests`, `EscapeSpinCapTests` |
| K3 `fdc110c` | Fix `3cf23eb` | `scripts/core.py` **+21/0** (6 Creep-Felder + `escape_max_spin_time`); `scripts/behavior.py` **+57/0** (darin `_creep_orbit`, Budget-Gate, `rcr`-Hook) | Feldblöcke in `ControllerParams`; `_maybe_start_escape`; `behavior_step` |
| K3 `519f576` | Fix `a09b22c` | `scripts/core.py` **+7/0** (`recovery_creep_wedge_chord = 1.0` + Kommentar); `scripts/behavior.py` Änderung in Summe **+15/−7**, kumuliert **+65/0** | `_creep_orbit`: Chord vor Yaw-Checks, früher `True`-Return bei `chord <= recovery_creep_wedge_chord`; späterer Return `<= recovery_creep_max_chord`; Docstring |
| K4 `e674e8c` | Tests/Doku | `test/uturn_regression/` (23 Dateien im Test-Commit; 6 Python-Helfer + `test_uturn_regression.py` + 13 Fixtures + `manifest.json` + `results/red_base_7443d8a.txt`, `results/green_candidate.txt`; `test_uturn_regression.py` **+526/0**; `REPORT.md` mitgeportet) | 22 Default-Tests (24 mit Cloud), 12 frozen-red, 10 grün, 1 Skip |
| K4 `851b4d9` | Kandidat `e636787` | `scripts/core.py` **+45/−3** | `plan_slow_speed = 1.5` nach `plan_k_max`; `plan_corridor_arcs(..., k_cap=None)`, Cap-/Gitter-Formel; neu `_adaptive_k_cap(self, now)` nach `_fallback` vor `_command_from_obstacles`; Aufruf `k_cap=k_cap`, `k_lim`-Clamp, `last_debug["kcap"] = round(k_lim, 4)` nach `"free"` nur im Hindernis-Zweig |
| K4 `76fdc0a`/`06140ec`/`9edc2af` | Evidenz/Doku | `test/uturn_regression/results/green_corr4_0190a6a.txt`; `test/plans/corr4_uturn_e636787.md` | Keine Codeänderung in Evidenz/Doku; Doku optional mitportieren |
| Schaf `0a208c4` | Tests | `test/test_sheep_contact_fix.py` **+452/0** (4 Tests, 1 Klasse) | `SheepContactFixTests` A/B/C/D |
| Schaf `6ac3f0a` | Fix A1+B1 | `scripts/core.py` **+24/−2**; `scripts/behavior.py` **+9/−1**; `scripts/racer.py` **+2/−1** | Parameter `sheep_trigger_y 0.65→0.85`, `sheep_clear_time 0.6→2.5`, neu `sheep_release_free = 3.5`; `last_free` init/reset `inf`, Open-Zweig `plan_range_m`, Drive/Stop-Zweig `best_free`; B1-Release-Bedingung in `_update_sheep_wait`; `racer.py` deklariert `sheep_clear_time 2.5` + `sheep_release_free 3.5` |
| Schaf `e4fa2ad` | Char.-Re-Pin | `test/characterization/` 10 Dateien: `.gitignore`, `COVERAGE.md`, `make_harness.py`, `replay_reference.py`, `replay_reference_v2.py`, `synthetic_scenarios.py`, `test_characterization.py`, `replay_reference.json`, `replay_reference_v2.json`, `synthetic_reference.json` | Pin `6ac3f0a` + `scripts/behavior.py` als vierte Datei; synthetische Package-Bindung `acorn_char_pinned_pkg`; Refs neu erzeugt; **nicht** im Kombi-Port neu schreiben — nur aus Quelle übernehmen |

### 2.2 Kombinierter Zielzustand der Produktionsdateien

| Datei / Funktion | Kombinierte Änderung (Summe der Quellen) | Diff gegen Basis erwartet |
|---|---|---|
| `scripts/core.py` → Header | `try: from . import lost_track / except ImportError: import lost_track / except ImportError: lost_track = None`; `LostTrackMonitor`-Alias; `side_distances = behavior.side_distances`; `rotational_clearances` bleibt | K2-Block am Kopf |
| `scripts/core.py` → `ControllerParams` | Regionen: (a) `plan_slow_speed = 1.5` nach `plan_k_max` (K4); (b) Schaf: `sheep_trigger_y`/`sheep_clear_time`-Kommentare + Werte `0.85`/`2.5`, neu `sheep_release_free = 3.5` nach `sheep_trigger_cooldown`; (c) K3: 7 `recovery_creep_*`-Felder nach `recovery_orbit_yaw_chord_tol` und `escape_max_spin_time = 20.0` nach `escape_max_repeats`; (d) K1: `local_ground_object_bottom_tol = 0.20` nach `local_ground_planar_tol`; (e) K2: 14 `lost_*`-Felder danach | Zeilencheck 1118 gesamt; K1/K2-Konflikt siehe 4 |
| `scripts/core.py` → `estimate_local_ground` | Signatur um `object_bottom_tol: float = 0.20` erweitert (Default aus K1); Docstring; `_surface(supp_mask)` nested; provisorische Oberfläche aus allen Support-Zellen; Anker-Residual `gmin - pred_anchor`; 3x3-Median-`rough`; `flagged = use & (resid > seed_floor + 2.0 * rough)` mit `seed_floor = max(0.05, 0.25 * object_bottom_tol)`, nur wenn `object_bottom_tol > 0`; `support_eff = support & ~flagged`; zweite `_surface`; `mx/my` aus `support_eff`; Rückgabe-Dict zusätzlich `ground_ok=~flagged`; `min_support_cells`-Fallback unverändert | K1-Block |
| `scripts/core.py` → `local_ground_heights` | `ok = gnd.get("ground_ok")`; wenn `None` (alte Modelle) `np.ones_like(supported)`; `surf = supported & ok[iy, ix] & finite & (z <= own_min + surface_band)`; sonst unverändert | K1-Block |
| `scripts/core.py` → `plan_corridor_arcs` | Signatur `k_cap: float | None = None`; Docstring-Absatz; `cap = p.plan_k_max` bei `None`, sonst `min(float(k_cap), p.plan_slow_speed / p.max_turn_rate)`; `n_k = int(math.floor(cap / p.plan_k_step + 1e-9))`; `curvatures = np.arange(-n_k * p.plan_k_step, n_k * p.plan_k_step + 1e-9, p.plan_k_step)`; übrige Logik bitgleich | K4-Block |
| `scripts/core.py` → `ControllerCore.__init__` | K2: `_lost_track = LostTrackMonitor() if LostTrackMonitor is not None else None` (Kommentar) nach `_escape_count`; Schaf: `last_free = float("inf")` (Kommentar) nach `last_command`; übrige Attribute unverändert | zwei getrennte Blöcke |
| `scripts/core.py` → `ControllerCore.reset` | K2: `if self._lost_track is not None: self._lost_track.reset()` nach `_escape_count`; Schaf: `self.last_free = float("inf")` nach `last_command`; übrige Resets unverändert | zwei getrennte Blöcke |
| `scripts/core.py` → `ControllerCore._adaptive_k_cap(self, now)` | Neu direkt nach `_fallback`, vor `_command_from_obstacles`: `h = self._pos_hist`; `<2` Samples → `None`; `t0,x0,y0=h[0]`, `t1,x1,y1=h[-1]`; `span=t1-t0`; `<0.2 s` → `None`; `speed = hypot(x1-x0, y1-y0)/span`; `speed <= plan_slow_speed` → `plan_slow_speed / max_turn_rate`; sonst `None`; `now` bleibt formal unbenutzt | K4-Block |
| `scripts/core.py` → `ControllerCore._command_from_obstacles` | Open-Zweig: `self.last_free = float(p.plan_range_m)` (Schaf) vor `last_debug`; Hindernis-Zweig: `k_cap = self._adaptive_k_cap(now)`; `curvatures, free, scores = plan_corridor_arcs(obstacles, p, k_cap=k_cap)`; nach `best_free`: `self.last_free = best_free`; `k_lim = k_cap if k_cap is not None else p.plan_k_max`; `kappa = clip(kappa, -k_lim, k_lim)`; `last_debug` um `"kcap": round(k_lim, 4)` nach `"free"` erweitert; Stop-/Drive-Zweig sonst unverändert | interaktiver Block K4+Schaf, siehe 4 |
| `scripts/core.py` → `process` | `estimate_local_ground(...)` Aufruf erhält `object_bottom_tol=p.local_ground_object_bottom_tol`; übrige Verdrahtung unverändert | K1-Block |
| `scripts/behavior.py` → Header/Kommentar | Lost-Track-Docstring-Absatz (K2); Abschnittskommentar „Side-sector helpers“ (K2) | K2-Block |
| `scripts/behavior.py` → `side_distances` | Neu verbatim nach `rotational_clearances`; Signatur `(obstacles: np.ndarray, params: Any) -> tuple[float,float]`; gleiche Implementierung wie die aus core entfernte Funktion | K2-Block |
| `scripts/behavior.py` → `_creep_orbit(c, now)` | Neu zwischen `_multi_scale_orbit` und `_maybe_start_escape`; 16-s-`_yaw_hist`-Pop, `<3`/`span < window-0.15` → `False`, Chord vor Yaw-Berechnung, Wedge-Early-Return `chord <= recovery_creep_wedge_chord`, sonst `arc`, `dyaw`, `abs(dyaw)<min_yaw`/Vorzeichenwechsel `d*dyaw < -0.02`, Return `chord <= recovery_creep_max_chord` | K3-Block |
| `scripts/behavior.py` → `_maybe_start_escape` | Nach `c._rb_streak += 1` und Arm-Check `if not (p.escape_enable and c._rb_streak >= p.escape_after_rb): return False`, **vor** `rotational_clearances`: `if c._escape_count * p.escape_spin_time >= p.escape_max_spin_time: return False`; Rückgabe-/Restlogik unverändert | K3-Block |
| `scripts/behavior.py` → `_update_sheep_wait` | B1: `if (timed_out or (now - c._sheep_clear_start >= p.sheep_clear_time and c.last_free >= p.sheep_release_free))`; A1/B1-Paramwerte liegen in core; Trigger/BLocking/Streak/Cooldown/Timeout unverändert; Debug-Keys unverändert | Schaf-Block |
| `scripts/behavior.py` → `behavior_step` | K3-Hook nach `_multi_scale_orbit`-Block, vor `stuck = False`: `if (not orbit_stuck and p.recovery_creep_enable and pose_xy is not None and p.recovery_zero_speed < command[0] <= p.recovery_creep_max_speed and _creep_orbit(c, now)): orbit_stuck = True; c.last_debug["rcr"] = 1`; K2-Tail-Hook vor `c.last_debug["rec"] = 0`: `if p.lost_track_enable and c._lost_track is not None: lt_left, lt_right = side_distances(obstacles,p); lt_pose = (pose_xy[0],pose_xy[1],pose_yaw) if pose_xy is not None and pose_yaw is not None else None; c._lost_track.update(now, n, lt_left, lt_right, lt_pose, command[0], p); lt_cmd = c._lost_track.cmd(now, lt_pose, command, p); if lt_cmd is not None: command = lt_cmd; c.last_debug["lt"] = c._lost_track.state` | beide Blöcke getrennt |
| `scripts/lost_track.py` | Neu `297` Zeilen, `100755`, LF: `_ALIGN_GAIN = 3.0`, `_wrap_angle`, `LostTrackMonitor` mit Zuständen `IDLE=0`, `RETURN=1`, `REALIGN=2`, `REACQUIRE=3`, `GATED=4`, `reset()`, `_pose3`, `_rows_present`, `_enter_*`/`_to_idle`, `update()`, `cmd()`; ausschließlich `math` (stdlib), keine ROS-/Datei-/GT-Zugriffe | neu |
| `scripts/racer.py` | Deklarationen: `sheep_clear_time` Default `2.5`, neu `sheep_release_free` Default `3.5`; `sheep_trigger_y` bleibt un-deklariert (Kern-Default `0.85`); 1-Hz-Logzeile erhält `lt=%s` vor `dist=%.1f` und `d.get("lt", "-")` als Argument; keine neuen Log-Felder für `kcap` oder `rcr` (nur Debug-Dict) | Schaf/K2 getrennte Hunk |
| `CMakeLists.txt` | In `install(PROGRAMS ...)` Zeile `scripts/lost_track.py` direkt nach `scripts/behavior.py`; sonst unverändert | K2 +1 |
| `package.xml` | unverändert; neue Module brauchen keine neue Abhängigkeit (stdlib/numpy vorhanden) | 0 |

---

## 3. Schnittstellen und Parameter (alle Werte ausschließlich aus den fünf Quellen)

### 3.1 Neue / geänderte `ControllerParams`-Felder (Reihenfolge im Ziel-Dataclass)

| Feld | Default / Änderung | Quelle | Semantik / Grenze |
|---|---|---|---|
| `plan_slow_speed` | `float = 1.5` (m/s), nach `plan_k_max` | K4 `e636787` | Low-Speed-Cap-Schwelle; `plan_k_max` bleibt `0.35`, `plan_k_step=0.025`, `max_turn_rate` Dataclass `3.5` / Racer-Parameter-Default `2.5` unverändert |
| `sheep_trigger_y` | `0.65 → 0.85` (m) | Schaf `6ac3f0a` A1 | Trigger-Band `|cy| <= 0.85`; `sheep_close_y=1.35` entscheidet weiterhin Blockierung; `sheep_min_x=1.2`, `sheep_confirm_frames=2` unverändert |
| `sheep_clear_time` | `0.6 → 2.5` (s) | Schaf `6ac3f0a` B1 | Nicht-Timeout-Clear-Verzögerung; größer als gemessene Flicker-Gaps `0.31–0.6 s`; im Racer explizit deklariert |
| `sheep_release_free` | neu `float = 3.5` (m), nach `sheep_trigger_cooldown` | Schaf `6ac3f0a` B1 | Nur Nicht-Timeout-Release verlangt `last_free >= 3.5` (= `slow_distance`); Timeout `15.0` unbeeinflusst; Racer deklariert neu Default `3.5` |
| `recovery_creep_enable` | `bool = True` | K3 `3cf23eb` | Gate des Band-Hooks `0.08 < command[0] <= 0.3` |
| `recovery_creep_max_speed` | `float = 0.3` (m/s) | K3 | obere Bandgrenze inklusiv; untere ist bestehendes `recovery_zero_speed = 0.08` |
| `recovery_creep_window` | `float = 16.0` (s) | K3 | Fenster/Pruning `_yaw_hist`; Akzeptanz `span >= window - 0.15` (`15.85 s`) |
| `recovery_creep_max_chord` | `float = 2.0` (m) | K3 | obere Netto-Chord-Grenze Orbit-Zweig |
| `recovery_creep_min_yaw` | `float = 0.6` (rad) | K3 | minimale Netto-Giersumme |
| `recovery_creep_min_arc` | `float = 0.6` (m) | K3 | minimale Pfadlänge gegen Odometrie-Rauschen |
| `recovery_creep_wedge_chord` | `float = 1.0` (m), nach `recovery_creep_min_arc` | K3 `a09b22c` | sofortiger Wedge-Return `chord <= 1.0` vor Yaw-/Arc-Checks; unter `16 s × 0.08 m/s = 1.28 m` |
| `escape_max_spin_time` | `float = 20.0` (s), nach `escape_max_repeats` | K3 `3cf23eb` | Budget-Gate `_escape_count * escape_spin_time >= escape_max_spin_time`; mit Default `escape_spin_time=0.8` nominal bis zu 25 Spins/20.0 s; Zähler-Reset unverändert an bestehenden Stellen |
| `local_ground_object_bottom_tol` | `float = 0.20` (m), nach `local_ground_planar_tol` | K1 `174cc50` | Seed-Floor `max(0.05, 0.25*0.20)=0.05 m`, Roughness-Term `2×` lokaler 3×3-Median `|residual|`; `<=0` schaltet Flagging ab (Test `0.0`); bestehende `local_ground_plane`-Werte unverändert |
| `lost_track_enable` | `bool = True` | K2 `2590067` | Monitor-Gate in `behavior_step`-Tail; in `racer.py` nicht deklariert |
| `lost_time_s` | `float = 2.0` (s) | K2 | anhaltende Open-Field-Signatur (`L=R=max_range AND n < 50 AND v_cmd >= 0.5`) |
| `lost_n_max` | `int = 50` | K2 | `n < 50` gilt als dünne Wolke; `n>=50` Terrain/Hay-Bale/Sheep |
| `lost_move_speed` | `float = 0.5` (m/s) | K2 | Planner will vorwärts (`command[0] >= 0.5`); getrennt vom Creep-Band `<=0.3` |
| `lost_init_yaw_dev_deg` | `float = 50.0` (deg) | K2 | ohne je gesehene bilaterale Reihen: Heading-Abweichung vom erinnerten Initial-Yaw |
| `lost_return_speed` | `float = 1.2` (m/s) | K2 | Rückwärtsfahrt RETURN entlang eigener Odometrie |
| `lost_return_tol_m` | `float = 0.30` (m) | K2 | Ziellandetoleranz nur wenn Return innerhalb `lost_return_bearing_deg` gestartet |
| `lost_return_max_s` | `float = 20.0` (s) | K2 | Zeitgrenze RETURN und REALIGN (zwei getrennte Zustände, jeweils 20 s) |
| `lost_return_bearing_deg` | `float = 30.0` (deg) | K2 | Start-Bearing-Gate für Stop-at-Tolerance; sonst pfadlängenbegrenzter Overshoot-Exit |
| `lost_align_tol_deg` | `float = 5.0` (deg) | K2 | REALIGN-zulässiger Yaw-Fehler |
| `lost_reacquire_timeout_s` | `float = 8.0` (s) | K2 | REACQUIRE-Haltegrenze auf Reihen |
| `lost_gate_hold_s` | `float = 3.0` (s) | K2 | Vorwärts-in-both-empty-Halt nach Reacquire; danach bounded fail-open |
| `lost_gate_window_s` | `float = 12.0` (s) | K2 | GATED-Freigabefenster, vorher Speed-Cap `lost_cap_speed` |
| `lost_cap_speed` | `float = 1.5` (m/s) | K2 | GATED-Speed-Cap; `lost_track`-Modul nutzt zusätzlich `_ALIGN_GAIN = 3.0` (rad/s/rad) und `_wrap_angle` (stdlib `math`) |

**Nicht geändert** (bestehende Defaults bleiben aus Basis): `recovery_zero_speed=0.08`, `recovery_stuck_time=1.0`, `recovery_reverse_speed=1.2`, `recovery_reverse_time=1.4`, `recovery_cooldown=0.5`, `recovery_hold_time=9.0`, `recovery_hold_time_early=1.5`, `recovery_early_path=100.0`, `recovery_orbit_window=3.0`, `recovery_orbit_radius=1.3`, `recovery_orbit_yaw_enable=True`, `recovery_orbit_yaw_window=6.0`, `recovery_orbit_yaw_min=2.4`, `recovery_orbit_yaw_min_radius=1.2`, `recovery_orbit_yaw_max_radius=4.0`, `recovery_orbit_yaw_min_speed=0.5`, `recovery_orbit_yaw_chord_tol=0.15`, `escape_enable=True`, `escape_after_rb=2`, `escape_spin_time=0.8`, `escape_spin_rate=1.6`, `escape_max_repeats=3`, `sheep_wait_enable=True`, `sheep_min_path=85.0`, `sheep_min_height=0.55`, `sheep_max_height=0.90`, `sheep_cell=0.30`, `sheep_min_cell_points=3`, `sheep_min_points=28`, `sheep_min_cells=5`, `sheep_max_x_span=0.72`, `sheep_min_y_span=0.55`, `sheep_max_y_span=1.35`, `sheep_min_aspect=1.55`, `sheep_close_y=1.35`, `sheep_confirm_frames=2`, `sheep_min_x=1.2`, `sheep_min_hold=0.0`, `sheep_wait_timeout=15.0`, `sheep_trigger_cooldown=8.0`, `stop_distance=0.90`, `slow_distance=3.5`, `plan_range_m=10.0`, `path_half_width=0.32`, `plan_margin_m=0.02`, `max_speed=3.0`, `max_turn_rate` Racer `2.5`, etc.

### 3.2 Formeln / Guards im Code (nur zur Belegkontrolle)

- **K4-Gitter:** `k_cap is None` → `cap = plan_k_max = 0.35`, `n_k = floor(0.35/0.025 + 1e-9)=14` → **29 Gitterwerte** `|k|<=0.350`; `k_cap` gesetzt → `cap = min(k_cap, 1.5/max_turn_rate)`, `n_k=floor(cap/0.025+1e-9)`; Offline `ControllerParams()` mit `max_turn_rate=3.5`: `1.5/3.5=0.428571…`, `n_k=17` → **35 Werte** bis `0.425`, `kcap=0.4286`; Racer-Default `max_turn_rate=2.5`: `1.5/2.5=0.6`, `n_k=24` → **49 Werte** bis `0.6`, `kcap=0.6` (Produktionspfad, Offline-Tests nicht abgedeckt). `_adaptive_k_cap`: `len(_pos_hist)<2` oder `span<0.2 s` → `None`; `speed <= 1.5` → `1.5/max_turn_rate`; sonst `None`. `k_lim` clamp nur Hinderniszweig; Leerraum-Zweig unverändert; `kcap` fehlt absichtlich im Open-Debug.
- **K2-Monitor:** `LostTrackMonitor.update(now, n, left, right, pose, v_cmd, p)`: `_open_sig = left>=max_range and right>=max_range and n < lost_n_max`; `moving = v_cmd >= lost_move_speed`; IDLE merkt sich `rows_pose` bei `left<max_range and right<max_range`, setzt `init_yaw` beim ersten Pose; Start RETURN wenn `_open_sig and moving` anhaltend `now - _empty_since >= lost_time_s` und entweder `rows_pose` vorhanden oder (nie Reihen) `init_yaw` Abweichung `>= lost_init_yaw_dev_deg`; RETURN beendet bei wieder sichtbaren Reihen -> GATED oder `now-state_t>=lost_return_max_s` -> GATED; REALIGN -> nach `lost_return_max_s` REACQUIRE; REACQUIRE -> bei Reihen GATED oder `lost_reacquire_timeout_s`; GATED: Reihen + Fenster `lost_gate_window_s` -> IDLE; open+moving und `now-gate_hold_since >= lost_gate_hold_s` -> RETURN (fail-open); sonst Fenster -> IDLE. `cmd()`: IDLE `None`; RETURN reverse `(-lost_return_speed,0)`, Stop bei Dist `<=lost_return_tol_m` mit `_return_path>0` und aligned, oder `_return_path >= _return_entry_dist`, dann REALIGN-Übergang `(0,0)`; REALIGN `w=clip(_ALIGN_GAIN*wrap(target_yaw-pyaw), ±max_turn_rate)`, bei `|err|<=lost_align_tol_deg` -> REACQUIRE; REACQUIRE `(0,0)`; GATED hält `(0,0)` bei `_open_sig and command[0]>0 and now-gate_hold_since < lost_gate_hold_s`, sonst `v=min(command[0], lost_cap_speed)`, `w=command[1]`; bei fehlendem Pose3 alle Nicht-IDLE-Zustände `(0,0)`.
- **K3 `_creep_orbit`:** `while h and now-h[0][0] > recovery_creep_window: pop(0)`; `len(h)<3` → `False`; `span < window - 0.15` → `False`; `chord = hypot(h[-1][2]-x0, h[-1][3]-y0)`; `chord <= recovery_creep_wedge_chord` → `True`; sonst Yaw-Deltas auf `(-pi,pi]` via `d - 2*pi*floor(d/(2*pi)+0.5)`, `arc` Summe der Segmentlängen; `arc < min_arc` → `False`; `dyaw=fsum(incs)`; `abs(dyaw)<min_yaw` → `False`; Vorzeichen-Guard `d*dyaw < -0.02` → `False`; `return chord <= recovery_creep_max_chord`. Nutzt gepflegte `_yaw_hist` aus bestehendem Orbit-Block; pop nur bei Band-Aufruf.
- **K3 Escape-Budget:** `_maybe_start_escape`: erst `c._rb_streak += 1`, Arm-Check `escape_enable and _rb_streak >= escape_after_rb`, dann Budget `if c._escape_count * p.escape_spin_time >= p.escape_max_spin_time: return False`, erst dann `rotational_clearances`/`escape_max_repeats`-Alternation/`_escape_count += 1`/Spin-Zeitfenster/Hist-Clear; Caller bei `False`: Cooldown setzen, `(0,0)`, bestehender statischer Hold/Retry-Zyklus. Zähler-Resets unverändert an `_rb_streak=0`/`_escape_count=0`-Stellen (Vorwärtsfahrt nicht orbit, erfolgreicher Reverse-Start, `spin_cancel`); Sheep-Wait setzt nur `_rb_streak`, nicht `_escape_count`.
- **K1 Guard:** `seed_floor = max(0.05, 0.25 * object_bottom_tol)`; `use = support & finite(gmin) & finite(pred_anchor)`; `resid[use] = gmin[use] - pred_anchor[use]`; `rough` = lokaler 3x3-Median von `|resid|`; `flagged = use & (resid > seed_floor + 2.0 * rough)` nur wenn `object_bottom_tol > 0.0`; `support_eff = support & ~flagged`; `ground_ok=~flagged`; `local_ground_heights` Fäche-Band nur auf `ok`-Zellen; `gnd.get("ground_ok") is None` → kompatibel alle Zellen vertrauenswürdig.
- **Schaf B1:** innerhalb `_update_sheep_wait` nur im `else`-Zweig (nicht `blocking` und `hold_done` oder `timed_out`), setzt `_sheep_clear_start` falls `None`, dann Release genau wenn `timed_out or (now - _sheep_clear_start >= sheep_clear_time and c.last_free >= sheep_release_free)`; Timeout-Zweig setzt weiterhin Cooldown `now+sheep_trigger_cooldown`, Clear-Release nicht; `last_free` (`inf` init/reset; Open `plan_range_m`; Hindernis `best_free`) nur gelesen, kein neues Debug-Feld.

---

## 4. Merge-Reihenfolge und Konfliktpunkte (exakt aus den Diffs)

### 4.1 Empfohlene Port-Reihenfolge

Die **Tests werden immer zuerst portiert** (Phase A, Abschnitt 6). Für die
Produktionsports danach ist diese Reihenfolge minimal konfliktbehaftet und
erhält Abhängigkeiten:

1. **K1 `be803ce`** (core.py Boden-Guard) — belegt zuerst den Dataclass-Anker
   `local_ground_planar_tol`; keine Behavior-/Racer-/Test-Hunk-Überschneidung.
2. **K2 `5a31756`** (core/behavior/lost_track/racer/CMake) — verschiebt
   `side_distances` nach behavior und setzt Alias in core; danach ist der
   Name für K4-Aufrufer stabil. **Konflikt mit K1** im `ControllerParams`-Block
   (siehe 4.2). Der Testpfad-Commit `4045aac` ist Teil von Phase A.
3. **K3 `fdc110c` + `519f576`** (core-Felder + behavior `_creep_orbit`/Budget/
   Hook) — additiv, keine Überschneidung mit K1/K2; `_creep_orbit` sitzt
   zwischen `_multi_scale_orbit` und `_maybe_start_escape`, der `rcr`-Hook vor
   `stuck`, der K2-Tail-Hook bleibt weiter unten vor `rec=0`. Die Quelle trennt
   Tests (`ad04cc2`), Fix1 (`fdc110c`) und Fix2 (`519f576`) → im Ziel entweder
   zwei Produktionscommits in derselben Reihenfolge (Zwischenstand 3/4 grün,
   Wedged absichtlich rot) oder ein kombinierter Commit mit gleichem Endstand;
   Empfehlung: zur Bisectbarkeit zwei Commits.
4. **K4 `851b4d9`** (core Planner/Cap) — setzt `plan_slow_speed` in unberührte
   Param-Region nach `plan_k_max`, erweitert `plan_corridor_arcs` (direkt unter
   der von K2 entfernten `side_distances`; nach K2 ist die Signatur-Hunk-Situation
   sauber), `_adaptive_k_cap` nach `_fallback` und `_command_from_obstacles`
   (vor Schaf).
5. **Schaf `6ac3f0a`** (core Parameter/A1+B1/last_free; behavior B1; racer
   Params) — Param-Region früh im Dataclass (Zeilen 83–98) überschneidet sich
   nicht mit K3 (116–153), K1/K2 (155–196), K4 (61–65); `_command_from_obstacles`
   ist mit K4 benachbart, aber die Changelinien sind getrennt
   (`plan_corridor_arcs`-Aufruf/Kappa-Clamp vs `last_free=best_free` dazwischen);
   `__init__`/`reset` getrennte Attribute (`last_free` nach `last_command`,
   `_lost_track` nach `_escape_count`). `racer.py`-Hunk früh (Deklarationen)
   vs K2-Logzeile spät; keine Überschneidung.
6. **Charakterisierung `e4fa2ad`** (10 Dateien) — nur von Schaf-Quelle
   berührt; nach Schaf-Fix übernehmen, **vor** oder **nach** den übrigen
   Test-/Doku-Ports; keine Konflikte mit K1–K4, da diese `test/characterization`
   nicht anfassen. Pin-/Ref-Inhalt nicht neu erzeugen (siehe 8/11).
7. **Evidenz/Doku K4 `76fdc0a` + `06140ec`/`9edc2af`** — `green_corr4_0190a6a.txt`
   und optional `test/plans/corr4_uturn_e636787.md`; keine Produktions-/Test-
   Semantik; `test_results_dir` prüft bereits `results/red_base_7443d8a.txt`
   aus `e674e8c`. Keine Anpassung nötig.

Alternative Reihenfolge (K2 nach K4) ist möglich, erzeugt aber einen
Hunk-Kontext-Konflikt zwischen K2-Löschung der `side_distances`-Funktion und
K4-Signaturhunk direkt darunter; die oben gewählte Reihenfolge vermeidet das.
Alle Quellbranch-Parents sind identisch `0190a6a`; die Commit-Hashes im
Zielbranch werden durch Cherry-Pick/Patch neu erzeugt (kein Push, keine
Historie außerhalb des Zielbranches). Neue Dateien unter `src/*` sind wegen
`.gitignore` ggf. mit `git add -f` zu stagen.

### 4.2 Konfliktpunkte und verbindliche Auflösung

| # | Datei / Basisstelle | Konflikt | Verbindliche Auflösung |
|---|---|---|---|
| C1 | `scripts/core.py` Dataclass nach `local_ground_planar_tol: float = 0.08` (Basiszeile 157) | K1 fügt `local_ground_object_bottom_tol = 0.20` + Kommentar ein; K2 fügt den `# --- lost-track ...`-Kommentarblock + 14 `lost_*` Felder ein | Beide Blöcke vollständig erhalten: **zuerst** K1 `local_ground_object_bottom_tol: float = 0.20` (mit K1-Kommentar), **danach** K2 `# --- lost-track ...`-Block mit allen 14 Feldern in Quellreihenfolge; keine Auslassung/Änderung eines Werts; Dataclass-Feldreihenfolge im Report dokumentieren (relevant für `asdict`/Char.-Struktur-Gate, das ohnehin abweicht) |
| C2 | `scripts/behavior.py` Abschnitt `_multi_scale_orbit` / `_maybe_start_escape` / `_update_sheep_wait` / `behavior_step` | K2 fügt `side_distances` oben und Tail-Hook bei `rec=0` ein; K3 fügt `_creep_orbit` zwischen `_multi_scale_orbit`/`_maybe_start_escape` und `rcr`-Hook nach Orbit-Block ein; Schaf ändert `_update_sheep_wait` | Alle Hunke getrennt und in dieser Reihenfolge im Ziel: `side_distances` nach `rotational_clearances`; `_creep_orbit` vor `_maybe_start_escape`; Budget-Gate in `_maybe_start_escape`; B1 in `_update_sheep_wait`; `rcr`-Hook nach Multi-Scale-Orbit vor `stuck = False`; K2-Tail-Hook vor `c.last_debug["rec"] = 0` (nach allen Recovery-/Sheep-Frühreturns). Keine Umstellung der Bestandsblöcke; `self`→`c` beibehalten wie Quelle |
| C3 | `scripts/core.py` `_command_from_obstacles` (Basis 830–895) | K4 ändert Planner-Aufruf (oben), `k_lim`-Clamp/Kappa (unten), Debug `kcap`; Schaf fügt `self.last_free = best_free` direkt nach `best_free` ein | Gemeinsamer Zielblock exakt: Open-Zweig `self.last_free = float(p.plan_range_m)`; Hindernis-Zweig `k_cap = self._adaptive_k_cap(now)`; Aufruf `plan_corridor_arcs(obstacles, p, k_cap=k_cap)`; `best_free = float(free[best_idx])`; **direkt danach** `self.last_free = best_free`; Blend; `k_lim = k_cap if k_cap is not None else p.plan_k_max`; `clip(kappa, -k_lim, k_lim)`; Debugdict mit `"kcap": round(k_lim, 4)` nach `"free"`; keine Änderung von `v_clear`-Gesetz/`omega_target`/`v_cap` |
| C4 | `scripts/core.py` `side_distances`-Entfernung (Basis 478–495) + `plan_corridor_arcs` direkt darunter | K2 löscht die Funktion; K4 ändert Signatur/Docstring/Gitter der folgenden Funktion | Funktion aus core entfernen; Header `side_distances = behavior.side_distances` am Kopf behalten; `plan_corridor_arcs(..., k_cap: float | None = None)` vollständig; keine doppelte Definition; `heading_clearances` bleibt unberührt |
| C5 | `scripts/core.py` `ControllerCore.__init__`/`reset` | K2 `_lost_track` nach `_escape_count`; Schaf `last_free` nach `last_command`; beide an verschiedenen Stellen | Beide Attribute an genau den Quellstellen einfügen/initialisieren; Reset: `last_free = float("inf")` und `if self._lost_track is not None: self._lost_track.reset()`; Init: `self._lost_track = LostTrackMonitor() if LostTrackMonitor is not None else None`; Reihenfolge innerhalb `__init__` so, dass keine Referenz vor Definition entsteht; `last_free` in `reset` explizit `inf`, nicht `0.0` |
| C6 | `scripts/racer.py` | K2 Logzeile `lt=%s`; Schaf Param-Deklaration in `ControllerParams(...)`-Aufruf | Beide Hunke; `sheep_clear_time` Default `2.5`, neues `sheep_release_free` Default `3.5`; `sheep_trigger_y` **nicht** im Racer deklarieren; Logzeile exakt `... shd=%s lt=%s dist=%.1f` und `d.get("lt", "-")`; keine weiteren Log-Keys (`kcap`,`rcr` nicht in Racer-Log) |
| C7 | `scripts/core.py` Dataclass Schaf/A1 vs K3/K4 | Keine Textüberschneidung, aber semantische Nachbarschaft (gleiche Dataclass) | Werte exakt: `sheep_trigger_y=0.85`, `sheep_clear_time=2.5`, `sheep_release_free=3.5`; `plan_slow_speed=1.5`; `escape_max_spin_time=20.0`; `recovery_creep_*` unverändert aus K3; keine Parameterdublette |
| C8 | `test/characterization/*` | Nur Schaf `e4fa2ad`; Pin verweist auf Commit `6ac3f0a8...` und Blobs `ad627f...`/`38c649...`/`629836...` | Dateien aus `e4fa2ad` übernehmen (keine Neuerzeugung); vor Ausführung prüfen `git cat-file -t 6ac3f0a8dcd3361846b12229c0903a2acd0b3b64` = `commit`; in Kombi-Branch ist `6ac3f0a` nicht Ancestor, aber Objekt vorhanden → `git show` funktioniert im geteilten Repo. Schema-/Pin-Neuerzeugung verboten; Live-Checks erwartbar rot siehe 8/11 |
| C9 | Neue Dateien unter `src/*` | `.gitignore` ignoriert `/src/*`; neue Dateien `lost_track.py`, Tests, `uturn_regression`-Baum, `plans/...` | `git add -f` für alle neuen Quellen; Git-Modus erhalten (`lost_track.py` 100755, Tests 100644); keine CRLF-Konvertierung; `test_combo_integration.py` neu 100644 |
| C10 | `CMakeLists.txt` | Nur K2; `package.xml` unberührt | Install-Zeile exakt `scripts/lost_track.py` nach `behavior.py`; keine weitere CMake-/Package-Änderung |

**Konfliktprüfung nach jedem Schritt:** `git diff --check` (Whitespace),
`git diff --summary` (Modi), `file scripts/*.py`/`grep -Il $'\r'` (LF),
`git status --short` (nur erwartete Dateien), `git ls-files -s` auf 100755 für
die drei Skripte plus neues `lost_track.py`. Wenn ein Cherry-Pick/Patch-Apply
nicht mit `-U` Kontext sauber ist, wird der Hunk manuell nach der Tabelle
eingesetzt; niemals Quellkommentare oder Schwellen „vereinfachen“.

---

## 5. Interaktionsanalyse der Zustände, Prioritäten, Guards und Debug-Keys

### 5.1 Pro-Frame-Reihenfolge in `process()`/`behavior_step` (kombiniert)

`process()` ruft zuerst `_command_from_obstacles` (setzt `command`, `last_free`,
Debugdict inkl. `kcap` nur im Hindernis-Zweig), dann `behavior_step`. Die
kombinierte Prioritätsreihenfolge ist deterministisch:

| Prio | Zustand / Block | Ort in `behavior.py` | Was passiert / Abbruchbedingung | Timeout / Guard | Debug-Keys |
|---|---|---|---|---|---|
| 0 | NO_CLOUD / leerer Cloud | `core._fallback` vor `behavior_step` | `last_command=(0,0)`, `last_behavior_path=None`; `last_free` **nicht** aktualisiert (bleibt letzter Wert; `inf` falls noch kein Planner-Lauf) | `stale_timeout=0.6` nur im bestehenden Fallback; Lost-Track/Sheep werden nicht aufgerufen | Basis-Debugdict (evtl. alt), `lt` fehlt |
| 1 | **SHEEP_WAIT** | `behavior_step` Kopf: `if p.sheep_wait_enable and _update_sheep_wait(...)` | Latch nach `confirm_frames=2` Triggerframes (`|cy|<=0.85` A1, `cx>=1.2`, `path_distance>=85.0`, `now>=cooldown`); solange `_sheep_waiting`: `last_command=(0,0)`, `_zero_since=None`, `_rb_streak=0`, `rec=0`, Regime `("SHEEP_WAIT","sheep_wait")`, **return**; alle Recovery-/Spin-/Creep-/LostTrack-Zweige werden übersprungen | Blocking `|cy|<=1.35` hält Clear-Start zurück; Nicht-Timeout-Release nur wenn `now-clear_start >= 2.5` **und** `c.last_free >= 3.5`; Timeout `waited>=15.0` immer; Timeout setzt Cooldown `now+8.0`; Non-timeout-Release nicht. `min_hold=0.0` | `shw=1`, `shsw`, `shc`, `shb`, ggf. `shd`; **kein `lt`/`rcr`/`kcap`-Set in diesem Returnpfad**, Regime-Paar gesetzt; `rec=0` |
| 2 | **SPIN-Fenster** `_escape_until` | direkt nach Sheep-Wait, in `if p.recovery_enable` | Wenn `now < _escape_until`: bei `command[0] > 0.08` sofort `spin_cancel`: `_escape_until=None`, `_escape_count=0`, `_rb_streak=0`, `_zero_since=None`, `_recovery_hold_until=None`, Cooldown `now+0.5`, Regime `("DRIVE","spin_cancel")`, return `command` (Planner!); sonst Ausgabe `(0.0, _escape_omega)` Regime `("SPIN","spin_hold")`, return; `esc=1`; `rec=0` | Spin-Ende `now >= _escape_until` löscht Spin, `_rb_streak=0`, `_zero_since=None`, Hold-Reset, Cooldown, `_pos_hist`/`_yaw_hist` clear, `esc=0`, `_escape_count` **nicht** resettet (erst Vorwärts-/Reverse-/Cancel) | `esc`, `escx=1` nur Cancel; `rec=0`; `lt`/`rcr` fehlen |
| 3 | **REVERSE-Fenster** `_recovery_until` | danach | `now < _recovery_until`: `budget=_reverse_budget` (rear Lidar); `budget<=0` → Abbruch, `_recovery_until=None`, `_zero_since=None`, Hist clear, `rb=1`; `_maybe_start_escape` (K3-Budget-Gate!) kann `SPIN abort_ab1_spin` liefern oder `(0,0)` `("DRIVE","abort_ab1")`; sonst `_recovery_until=min(_recovery_until, now+budget)`, `_rb_streak=0`, `_escape_count=0`, Ausgabe `(-1.2,0)`, `rec=1`, `rn`, `("REVERSE","reverse_run")`, return; Intervallende löscht reverse, setzt Cooldown, cleart Hist | Rear-Clearance-Limit `recovery_rear_check=True`, Reverse-Time `1.4 s`, Budget `<=0` Abbruch; Escape-Budget greift auch hier über `_maybe_start_escape` | `rec`, `rn`, `rb`, `rc`, `esc`, `escx`; `lt` fehlt |
| 4 | **HOLD-Fenster** `_recovery_hold_until` | danach | `command[0] > 0.08`: `hold_cancelled=True`, Hold-Reset, `_rb_streak=0`; läuft **weiter** (kein Return) bis Tail; sonst `now < hold_until` → `(0,0)`, `rec=0`, `rhold=1`, `("HOLD","hold")` return; Hold-Ende → `_recovery_hold_done=True`, Budget/Abort mit `_maybe_start_escape`, sonst Reverse-Start `now+budget`, `_rb_streak=0`, `_escape_count=0`, `rn++`, Reverse-Befehl, `("REVERSE","reverse_start_holdend")` | Hold-Dauer `9.0 s` nach `path_distance>=100` sonst `1.5 s`; Hold-Start/Abort setzen separate `_recovery_hold_until`; Lost-Track/Sheep laufen nicht während Hold-Return; Hold-Cancel kann bis Tail gelangen und dort Lost-Track-Hook auslösen | `rhold`, `rec`, `rb`, `esc`, `rc`; `rhold` bleibt evtl. stale? Tail setzt nur rec/lt; `last_behavior_path` Tail: `hold_cancel` |
| 5 | **Normalpfad: Odom-Posen + Orbit/Creep** | nach Hold, in `if p.recovery_enable` | Append `_pos_hist=(now,x,y)` falls `pose_xy`; Append `_yaw_hist=(now,yaw,x,y)` falls `pose_yaw`; prune `_pos_hist` `> recovery_orbit_window=3.0 s`; 3-s-Chord-Orbit (Basis: `now-t0>=2.85`, chord `<=1.3`, `command[0]>0.3`); danach Multi-Scale-Yaw-Orbit (`command[0]>0.3`, `not orbit_stuck`); danach **K3-Creep-Hook** `not orbit_stuck and recovery_creep_enable and pose_xy is not None and 0.08 < command[0] <= 0.3 and _creep_orbit`; setzt `orbit_stuck=True`, `rcr=1`; `_creep_orbit` popt `_yaw_hist` auf `16.0 s`, prüft `len>=3`, `span>=15.85`, Wedge `chord<=1.0` früh, sonst `arc>=0.6`, `|dyaw|>=0.6`, kein `d*dyaw < -0.02`, `chord<=2.0` | Bandgrenze `<=0.08` (Stuck) vs `0.08 < v <=0.3` (Creep) vs `>0.3` (Orbit) strikt disjunkt; `recovery_orbit_yaw_enable`; `orbit_stuck` nicht neu starten; keine Auswertung außerhalb des Bands | `roy` bei Multi-Scale, `rcr=1` nur Triggerframe nach `roy` vor `rec`/Orbitpfad; bei Orbit/Creep-Rückwärtsstart `rec=1`, `rn`; `rc`; `lt` fehlt im Return |
| 6 | **Stuck/Zero-Speed & Escape-Cap** | danach | `command[0] <= 0.08`: `_zero_since`; `limit=0.35` falls `_recovery_hold_done` sonst `recovery_stuck_time=1.0`; `stuck=True`; sonst `_zero_since=None`, `_recovery_hold_done=False`, und falls `not orbit_stuck`: `_rb_streak=0`, `_escape_count=0` (Vorwärtsfahren setzt Escape-Budget zurück); Orbit/Creep-Rückwärtsstart wenn `orbit_stuck and now>=cooldown`; `budget<=0` → `_maybe_start_escape` K3-Budget-Gate; erfolgreicher Reverse setzt `_rb_streak=0`, `_escape_count=0`, `rn++`, Hist clear | `escape_enable`, `escape_after_rb=2`, `escape_max_spin_time=20.0`: Zähler wird erst nach gestartetem Spin erhöht; Budget-Reset bestehende Stellen; `_escape_count` **nicht** durch Sheep-Wait/Hold-Start/Spin-Ablauf; statischer Dead-End endet im begrenzten Hold/Retry | `rec`, `rn`, `rb`, `rhold`, `rc`, `roy`, `rcr`, `esc`, `escx` |
| 7 | **Lost-Track-Tail (K2)** | Ende `behavior_step`, **vor** `c.last_debug["rec"]=0`, nur wenn kein vorheriger Return | `if p.lost_track_enable and c._lost_track is not None`: `lt_left,lt_right=side_distances(obstacles,p)`, `lt_pose=(x,y,yaw)` nur wenn `pose_xy is not None and pose_yaw is not None`; `update(now, n, lt_left, lt_right, lt_pose, command[0], p)` mit **Planner-`command`**, nicht Sheet/Overrides; `lt_cmd=cmd(now, lt_pose, command, p)`; wenn nicht `None` `command=lt_cmd`; `last_debug["lt"]=state`; danach `rec=0`, `last_behavior_path` `("DRIVE", _planner_issuing(...))` falls nicht `hold_cancelled`, sonst `("DRIVE","hold_cancel")`; return `command` | `lost_track_enable=True`; Monitor-Zustände und alle Zeiten (2 s, 20 s, 20 s, 8 s, 12 s/3 s) bounded fail-open; `LostTrackMonitor.update/cmd` nur bei Pose3; fehlender Pose3 → Nicht-IDLE `(0,0)`; kein Rear-Lidar-Gate im Monitor (Risiko); `lt` Debug nur Normalpfad | `lt` (0–4) immer auf Normalpfad gesetzt; auf Sheep-/Spin-/Reverse-/Hold-/Stuck-Early-Returns **fehlt `lt`**; `rec=0`; `last_behavior_path` normal |

Wichtig für alle Kombinationen: Der K2-Tail-Hook wird **nur** auf dem
Normalpfad erreicht, genau wie die Quell-Extraktion; alle vorherigen
Early-Returns (Sheep, Spin, Reverse, Hold, Orbit/Creep-Rückwärtsstart,
Stuck-Start, Escape-Abort) überspringen Update und Override des Monitors.
Der Monitor setzt **keine** Recovery-Attribute (`_recovery_until`,
`_escape_until`, `_recovery_count`, `_rb_streak`) und ändert keinen
`last_behavior_path`-Regime-Namen; er biegt nur `command` am Tail.

### 5.2 Zustands-/Feature-Interaktionen im Einzelnen

| Interaktion | Analyse / Priorität / Abbruch / Guards | Konsequenz / Testbezug |
|---|---|---|
| **Schaf-Warten (B1 Free-Gate) vs. Recovery/Hold/Halt** | Sheep-Wait hat Prio 1 vor Spin/Reverse/Hold; solange `_sheep_waiting`, werden Recovery-Zustände nicht fortgeschrieben/neu gestartet, aber ihre Zeitstempel laufen wall-clock weiter: `_recovery_hold_until`/`_recovery_until` können während des Waits ablaufen; nach Release greift der bestehende Expiry-/Hold-Cancel-/Reverse-Pfad. Sheep-Wait setzt `_zero_since=None`, `_rb_streak=0`, `rec=0`, aber **nicht** `_escape_count`, `_pos_hist`/`_yaw_hist`; ein vorheriger Escape-Zähler bleibt bis Vorwärts-/Reverse-Start/Cancel. `last_free` kommt aus dem Planner **dieses Frames** vor `behavior_step` (Open `10.0`, Hindernis `best_free`, Stop-Zweig ebenfalls `best_free`); Non-Timeout-Release verlangt `>=3.5`; Timeout `15.0 s` umgeht das Gate und setzt 8-s-Cooldown. Direct-`_update_sheep_wait`-Aufrufe ohne Planner sehen `last_free=inf` → wie Quelle grün. Fallback/NO_CLOUD aktualisiert `last_free` nicht (stale) — siehe Risiken. K4-Cap beeinflusst `best_free` und damit, ob das Free-Gate öffnet; kein zyklischer Guard | Test `test_sheep_contact_fix.py`: C Timeout Release Frame 151, min free 0.75 unverändert; B Flicker Release 151, min free 1.75; D Release 49, min free 3.50; A Latch Frame1, min free7.25. Integration 1 kombiniert K1-aktives Bodenmodell mit Flicker; Priority: Sheep-Wait schlägt Recovery und Lost-Track |
| **Schaf-Fix B1 free-Gate vs. Recovery-Halt/Creep** | Nach Timeout-Release bleibt `8.0 s` Trigger-Cooldown; `_rb_streak`/`_zero_since` wurden im Wait zurückgesetzt; naechster normaler Frame prüft `_zero_since` (planner command oft 0 bei free<0.9), Stuck `1.0 s` → Hold `9.0/1.5 s` → Reverse; K3-Creep greift nur wenn planner `0.08 < v <=0.3` und odom stuck/orbit; Wedge-Chord `<=1.0` kann statischen Lookalike nach Cooldown in begrenzten Reverse speisen, resettet Escape-Zähler nur beim Reverse-Start (nicht im Trigger selbst). Kein widersprüchlicher Trigger: Sheep-Wait und Recovery-Hold sind beide `(0,0)`, aber Sheep hat Vorrang und setzt `rec=0` mit Regime `SHEEP_WAIT`; Doppel-Hold kann nicht gleichzeitig ausgeben | `test_core.py` alt b 48/48, `test_creep` 4/4, `test_sheep` 4/4; Integration 1/3 |
| **Lost-Track vs. Sheep-Wait** | Bei aktivem Sheep-Wait wird `LostTrackMonitor.update/cmd` nicht aufgerufen; Zustand und interne Zeitanker bleiben stehen, während `now` weiterläuft. Nach Release kann ein alter `_empty_since` oder `_state_t` die 2-s-/20-s-/8-s-/12-s-/3-s-Grenzen sofort überschreiten (z. B. RETURN 20 s während eines 15-s-Timeouts + Rest → beim nächsten Update sofort GATED; oder GATED-Hold-Frist abgelaufen → sofort RETURN/IDLE), bleibt aber bounded fail-open. Umgekehrt unterdrückt Sheep-Wait den Lt-Override (Vorrang); während der Wait-Frames fehlt `lt` im Debugdict; Racer-Log zeigt `lt=-`. Priorität: Sheep-Wait (0,0) > Lt-Rückwärts/Gated-Command; kein Widerspruch, aber Pausen-Zeit kann Transition beschleunigen | Integration 1 prüft Sheep-Wait-Frames ohne `lt`-Abhängigkeit; Test_lost_track separate Normalpfad-Szenarien; Risiko in 8 |
| **Lost-Track vs. Recovery (Spin/Reverse/Hold/Orbit/Creep)** | Lt-Tail läuft nur, wenn kein Recovery-Early-Return; in Reverse/Hold/Spin/Sheep/Creep-Orbit-Rückwärtsframe wird Monitor weder geupdated noch override; `lt` fehlt. Spin-Cancel-`return command` und Orbitschema bleiben unberührt. Lt-RETURN-Override am Tail setzt **kein** `_recovery_until`/`_escape_count`; im selben Frame lief aber der Normalpfad (Prio 5/6): wenn Planner-`command[0] > 0.3` und `not orbit_stuck`, wird `_rb_streak=0`, `_escape_count=0` gesetzt, bevor Lt `v=-1.2` ausgibt → Lt-Override resettet indirekt das Escape-Spin-Budget jeden Normal-Frame mit Forward-Planerwunsch. Kein Spin startet parallel, da Lt-Override erst nach Prio 6 kommt; im nächsten Frame bleibt normaler Pfad (Lt setzt keine Recovery-Flags) | Test_lost_track 17/17 erwartet; Integration 2 prüft Koexistenz/Mutual Exclusion (Lt>=1/rec==0; Creep-Recovery ohne Lt-Override); Risiko 8 |
| **Lost-Track vs. Creep/Wedge-Band** | Schwellen entkoppelt: Lt erkennt `v_cmd >= lost_move_speed=0.5` (Plannercommand) und `n < 50` + beide Seiten leer; Creep-Band nur `0.08 < command[0] <= 0.3`. Lt-Override `lost_cap_speed=1.5` im GATED liegt über Band `0.3`, also kein Creep-Trigger durch Lt-Cap; Creep-Prüfung nutzt den Planner-`command` vor Tail-Override, nicht den finalen Lt-Command. In `0.08–0.3` ist `moving=False` → kein Lt-Trigger; wenn Creep-Orbit/Wedge `orbit_stuck` setzt und Rückwärtsstart erfolgt (Return), wird Lt-Tail übersprungen → Monitor pausiert; `rcr=1` und kein `lt` im selben Frame. Im offenen Feld (n~9–13, rowless) feuert Creep nicht (command 3.0 >0.3); im engen Gap-Szenario ist `n` hoch/Seiten nicht leer → Lt bleibt IDLE. Kein widersprüchlicher Trigger | Integration 2 sequenzielle Phasen mit `reset()` und Assertions; test_lost_track false-alarm Guards + test_creep 4/4 gleichzeitig |
| **Spin-Cap vs. Lost-Track** | K3-Budget-Gate sitzt in `_maybe_start_escape` (Prio 3/4/6-Abort), Lt-Tail Prio 7 kann `_maybe_start_escape` nie aufrufen; wenn Recovery-Early-Return aktiv, läuft Lt nicht. Lt-Override im Normalpfad kann `_escape_count=0` auslösen (siehe oben), was das Budget für die nächste Dead-End-Episode zurücksetzt; das ist bestehendes Basisverhalten (Vorwärtsreset). `escape_max_spin_time=20.0` unverändert; `spin_cancel` setzt `_escape_count=0`; Ablauf/Expiry resettet ihn nicht. Kein gleichzeitiger Spin + Lt-Befehl | Test_creep Escape-Cap 4.85-s-Grenze, test_lost 17/17; Integration 5 (Spin-Cap) + 2 (Lt/Creep) |
| **Creep/Wedge vs. Spin-Cap** | Creep-Orbit/Wedge setzt `orbit_stuck=True`; im Triggerframe Prio 5/6 `orbit_stuck` → Orbit-Reverse-Zweig: `budget=_reverse_budget`; `budget>0` startet begrenzten Reverse, resettet `_rb_streak`/`_escape_count`, `rn++`; `budget<=0` (hinten blockiert) ruft `_maybe_start_escape`, das K3-Budget prüfen kann. Nach Budget-Ende degradiert der statische Wedge/Dead-End in Hold/Retry ohne weitere Spins. Wedge-Chord-`return True` kommt vor Arc/Yaw-Checks, aber erst nach `len>=3`/`span>=15.85`; `command[0]` im Band; Stuck (`<=0.08`) und schnelle Orbitregeln (`>0.3`) greifen nicht gleichzeitig. Spin-Zähler startet erst nach bestandenem Budget; `_rb_streak` zählt schon vor Budget-Gate (Quelle), Caller setzt Cooldown/`(0,0)`. Sheep-Wait resettet `_rb_streak` aber nicht `_escape_count` | Test_creep 4/4; Integration 3 Wedge+Cap und 5 Spin-Cap |
| **Kurven-Cap vs. Creep-Geschwindigkeit** | `_adaptive_k_cap(now)` liest `_pos_hist` (3.0 s Fenster, Append nur Prio 5 Normalpfad; cleared bei Reverse-/Orbit-/Reverse-Start, Hold/Sheep/Reverse-Return überspringen Append); `len<2` oder `span<0.2 s` → `None` (Defaultcap `plan_k_max=0.35`), sonst Chord-Speed `<=1.5` → `plan_slow_speed/max_turn_rate` (`0.42857` offline bei 3.5, `0.6` Produktions-Racer bei 2.5), sonst `None`. Im Creepband `0.08<v<=0.3` ist die wahre Posegeschwindigkeit typisch `<=1.5`, also Cap nach mindestens 2 Samples/0.2 s aktiv; der Planer exploriert dann größere `|k|`, was `free`, `command`, `best_free` und `last_free` verändert und indirekt Sheep-Free-Gate beeinflusst; die Creep-Erkennung nutzt den resultierenden Planner-Command, der weiter im Band bleiben muss (Integration 3 prüft initiales Band und Recovery). Nach einem Reverse-/Orbitstart sind Hist geleert → nächste Frames `kcap` wieder Default, bis neue Samples; Pawse nach Sheep/Hold lässt alte `_pos_hist`-Einträge altern, beim nächsten Append werden Einträge außerhalb `3.0 s` gepoppt, ggf. `span<0.2`/`len<2` → Defaultcap. Kein widersprüchlicher Trigger | Integration 3 Wedge+Cap, K4-Tests default 22; K4-Cap-Grenze siehe Parameter/8 |
| **Kurven-Cap vs. Lost-Track** | Lt-RETURN läuft normaler Pfad → `_pos_hist` wird appended; Rückwärtsfahrt `-1.2` kann Speed-Chord `<=1.5` liefern, Cap bleibt möglich; Planner-Command vor Lt-Override wird mit Cap berechnet, Lt biegt danach `v=-1.2`; REALIGN/REACQUIRE/GATED-Halte ändern Pose langsam/0, Cap ggf. aktiv, aber Lt-Override begrenzt `v` (GATED `<=1.5`) und wählt w unverändert. Lt-Statuszeiten unabhängig von Cap. Kein State-Konflikt; `kcap` Debug fehlt im Open-Zweig/Debugdict normal pfadig? Im Hinderniszweig vorhanden; Lt-Tail hängt `lt` danach an. Tests: test_lost 17/17 + uturn 12 frozen/10 grün; Integration 2/4 | Cap beeinflusst `free`/`best_free`, das wiederum Sheep-Free-Gate und Lost-Track-Planer-Command; in Kombination beobachten |
| **K1 Objekt-Unterkante vs. Schaf/Wait, Lost-Track, Cap** | K1 ändert nur `estimate_local_ground`/`local_ground_heights`/`process`-Aufruf; `ground_ok`-Zellen fließen in `extract_obstacles` und `ground_heights` der Sheep-Cluster (`_find_sheep_clusters` nutzt `ground_heights` statt Plane, wenn `ground_heights is not None`). Korrigiert die Unterdrückung von Schaf/Ballen/Maiswand-Underbody-Returns → mehr echte Höhen `0.35–0.80`, Schaf-Cluster oberhalb `0.55` sichtbarer, Obstacle-`n` steigt auf object-occluded frames → `n < lost_n_max=50` wird weniger leicht erfüllt (weniger False-Lost-Tracks, gewünscht). Auf flachem Boden/Terrain mit gutem Plane-Fit bleibt lokales Modell inaktiv (Plane-Pfad bitgleich); `object_bottom_tol=0.0` schaltet Flagging ab (Tests). Guard-Schwelle `seed_floor=max(0.05,0.25*tol) + 2*rough` und 3x3-Median nur aus K1; `ground_ok` wird nicht Debug-Key; `lgs` kann sich ändern. `local_ground_object_bottom_tol` ist neues Dataclassfeld → Char.-Struktur-Gate | test_core 48/48 (46 alt +2 K1), test_sheep 4/4, test_lost false-alarm (Bale/Sheep) 17/17; Integration 1/4; Char.-live siehe 8 |
| **K2 `side_distances` Move vs. K4/K1/Schaf** | `side_distances` aus core nach behavior verschoben (verbatim), in core `side_distances = behavior.side_distances` re-exportiert; K4/`_command_from_obstacles` und K2-Hook nutzen weiter `side_distances`, öffentlicher Name bleibt; `rotational_clearances` bleibt ebenso; keine zirkuläre Imports (behavior importiert core nicht). `CMakeLists` installiert neues `lost_track.py`; core Import-Fallback `.lost_track`/`lost_track`/`None`; bei fehlendem Modul ist Monitor aus (fail-safe, nicht normaler Build) | Tests test_lost/t 17, test_core 48, test_debug_viz/racer; Packaging G4 |
| **Debug-Key-/Log-Interaktion** | Gemeinsame Debugdict-Schlüssel: `kcap` nur Hinderniszweig nach `free` (K4, im Open-Zweig absent); `rcr=1` nur Creep-Triggerframe zwischen Orbit und Recovery (K3); `lt` 0–4 nur Normalpfad am Tail (K2) vor `rec=0`; `shw/shsw/shc/shb/shd` wie Basis/Sheep; Racer-Log zeigt zusätzlich nur `lt=%s` (fehlt -> `-`); `kcap`/`rcr` erscheinen **nicht** in der Racer-1Hz-Zeile, nur im Debugdict/dbg-Tests. Key-Reihenfolge und -Menge ändert sich in Kombination (Char.-v2-Pin vergleicht exakt) → Live-Char. erwartbar rot; keine Keys künstlich umsortieren oder entfernen. `COVERAGE.md` der Schaf-Refs beschreibt weder `lt`/`rcr`/`kcap` noch die neuen Felder; nur Report | Tests prüfen über `last_debug`; Integration 2/3/5; Char. 8 |
| **Timeouts/Grenzen gesamt** | Sheep Wait `15.0 s` + Cooldown `8.0 s` + Clear `2.5 s`; LostTrack `2.0 s` Erkennung, `20.0 s` RETURN/REALIGN, `8.0 s` REACQUIRE, `12.0 s` GATED-Fenster, `3.0 s` Reentry-Hold; Recovery Hold `9.0/1.5 s`, Reverse `1.4 s` (Budget rear), Stuck `1.0 s` (`0.35` nach Hold-Done), Cooldown `0.5 s`; Spin `0.8 s ×` Budget `20.0 s` (nominal 25 Spins). Jeder Zustand zeitlich begrenzt/fail-open; keine Endlosschleife außer gecappter Spin und bestehendem Hold/Retry; keine neuen Timeouts erfunden | Alle Tests; Integration 5 prüft 4.85-s-Grenze / max 5 Spins bei Budget `3.0` |

---

## 6. Schritt-für-Schritt-Umsetzungsplan für Qwen in `swarm-combo-0190a6a`

Ziel-Worktree: `swarm-combo-0190a6a`,
Branch `wip/combo-0190a6a`, Basis `0190a6a`. Alle Kommandos aus dieser
Arbeitskopie; nichts außerhalb `src/acorn_racer_swarm/` ändern; keine
Gazebo-/Docker-/Sim-Läufe. Git-Identität global; lokale Commits, **kein Push**.
Logs extern unter z.B. `combo_0190a6a` ablegen,
nicht in das Paket committen.

### 6.0 Vorbereitung und Schutzchecks

```bash
WT=swarm-combo-0190a6a
git -C "$WT" status --short --branch
git -C "$WT" rev-parse HEAD
# Erwartung: Branch wip/combo-0190a6a, HEAD 0190a6a46f009361a04b0ba4ffea9f356614f6b6, clean.
# Falls dirty: stoppen, nicht fremde Änderungen überschreiben.
git -C "$WT" cat-file -t 6ac3f0a8dcd3361846b12229c0903a2acd0b3b64   # commit (für e4fa2ad Pins)
```

- Bestehende Quellen nur read-only lesen (`git show`, `git diff`), nicht
  Worktrees `swarm-corr*`/`swarm-sheep-contact-fix` verändern.
- Kein `ros2`, `colcon`, `rosdep`, `vcs`, kein Netz, kein Docker; reine
  Offline-Python-Aufrufe mit `python3`.
- CPU-/Determinismus-Env für alle Testläufe (laufende vierteilige Messreihe
  `acorn-series_6b929` hat Vorrang):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export ACORN_MAIN_REPO=osnabotics_hack_ws
# Rechenintensive Läufe ausschließlich:
#   nice -n 19 taskset -c 4-11 python3 ...
```

- Keine Pins/Referenz-JSONs vor Adoption neu schreiben (`--write-reference`
  verboten); keine Fixture-/Test-Semantik ändern, außer dem neuen
  Integrations-Test (Abschnitt 6.2).

### 6.1 Phase A — Tests zuerst portieren (RED auf Basis, noch kein Produktionscode)

Ziel: alle fünf Test-Suiten der Quellen + kombinierten Integrationstest vor
jeder Produktionsänderung in der Zielkopie; damit ist „Tests zuerst/Rot“
belegt. Vorgehen entweder per `git cherry-pick` der Testcommits (jeweils nur
Testdateien) oder per `git apply`/manueller 1:1-Übernahme aus den Quellen;
für die neuen Testdateien `git add -f` (Ignore `/src/*`). Empfohlene
Test-Commit-Reihenfolge (jeweils in der Zielkopie, Basis `0190a6a`):

```bash
# von Basis 0190a6a, nur Test-Assets; Konflikte nicht erwartet (jede Testdatei nur in einer Quelle):
git -C "$WT" cherry-pick c4277176afab0fee8a86d2b9121251d2594f12d0  # K1 test_core +130 (LocalGroundObjectBottomTests)
git -C "$WT" cherry-pick 0bb22d6edd4a81a75ef31a186abedf33c092135c  # K2 test_lost_track.py +625
git -C "$WT" cherry-pick 4045aac4e01df49bb3faf0efb7b287421d1b211f  # K2 test_debug_viz ACORN_MAIN_REPO (Testpfad)
git -C "$WT" cherry-pick ad04cc259eb047fa2023422b437015d97aa627f8  # K3 test_creep_orbit_and_escape_cap.py +236
git -C "$WT" cherry-pick e674e8ccf4661c9a1062ec5b7d328ad7668d1d1e  # K4 uturn_regression Baum (23 Dateien)
git -C "$WT" cherry-pick 0a208c4d1e15898c33c1c9ecb89ee379ef916500  # Schaf test_sheep_contact_fix.py +452
# dann Integrationstest (6.2) selbst schreiben und committen:
git -C "$WT" add -f src/acorn_racer_swarm/test/test_combo_integration.py
git -C "$WT" commit -m "test(combo): port five regression suites + combo integration (RED on 0190a6a)"
```

Hinweis: `4045aac` sitzt in der Quelle nach dem Fix-Commit, ist aber ein
reiner Testpfad-Diff; das Vorziehen vor den Produktionsport ist zulässig und
für „Tests zuerst“ nötig. Falls Cherry-Pick wegen Autor/Message nicht sauber
läuft, `git cherry-pick -n` + `git commit`; neue Dateien immer `git add -f`.
Die Testbäume sind bytegleich aus den Quellen zu übernehmen; einzige
Ausnahmen: (a) der K4-Loader-Shim in `core_mod()` ist bereits in der Quelle
enthalten (nicht erneut anpassen); (b) Testpfad `ACORN_MAIN_REPO`/
`ACORN_WORKTREE_ROOT` bereits in Quellen; (c) neuer Integrations-Test ist die
einzige neue Testdatei.

**ROT-Erwartung auf Basis `0190a6a` (vor jedem Produktionsport) — zu loggen:**

| Suite / Kommando (aus `src/acorn_racer_swarm`) | Tests | Erwartung RED/grün laut Quellen |
|---|---|---|
| `python3 test/test_core.py` | 48 | **46 ok, 1 FAIL, 1 ERROR**: `LocalGroundObjectBottomTests` 2/2 rot; bestehende 46 grün (Log-Muster `red_test_core_full.log` K1: `Ran 48 tests`, `FAILED (failures=1, errors=1)`) |
| `python3 test/test_lost_track.py` | 17 | **6 ok, 9 FAIL, 2 ERROR**: `FAILED (failures=9, errors=2)` (K2). Scheiterte an fehlendem `LostTrackMonitor`/`lt`/Rückwärtsreaktion; False-Alarm-Guards grün |
| `python3 test/test_creep_orbit_and_escape_cap.py` | 4 | **1 ok, 3 FAIL**: Creep-Orbit, Wedged-Crawl, Escape-Cap rot; Straight-Creep-Guard grün (`FAILED (failures=3)`, Quelle 6.704 s) |
| `python3 test/test_sheep_contact_fix.py` | 4 | **1 ok, 3 FAIL**: A/B/D rot, C Timeout-Persist grün (`FAILED (failures=3)`, Quelle 4.412 s) |
| `python3 test/uturn_regression/test_uturn_regression.py` | 22 (24 mit Cloud) | **Default: 7 ok, 15 FAIL, 1 Skip** (K4-Quelle `RED`-Default; Plan-Korrigendum in Abweichungen; UTURN_CLOUD=1: **8 ok, 16 FAIL**; nur unter CPU-Regel und optional) |
| `python3 test/test_combo_integration.py` (neu) | 5 | **5 rot (0 grün)**: kombinierte Szenen unter Basis scheitern an fehlenden Features/Attributen; gut unterscheidbare Assertion-/Import-Fehler (Details 6.2) |

Test-Kommandos (aus `src/acorn_racer_swarm`, alle `nice`/Env):
`python3 test/test_core.py`; `python3 test/test_lost_track.py`;
`python3 test/test_creep_orbit_and_escape_cap.py`;
`python3 test/test_sheep_contact_fix.py`; `python3 test/test_combo_integration.py`;
`python3 test/uturn_regression/test_uturn_regression.py -v` (Cloud nur
`UTURN_CLOUD=1 python3 ...` unter CPU-Regel). Logs speichern; RED-Zahlen vor
Produktionsport festhalten. `test_debug_viz.py` ist im Basis-0190a6a
(ohne `4045aac`) noch mit Skip behaftet; nach Test-Port mit `4045aac` ist der
Capture-Pfad korrekt, Erwartung nach Port 43 ok (siehe 7).

**Wichtig:** Die ROT-Zahlen können sich durch gleichzeitig vorhandene andere
Tests/Quellen nicht ändern, weil noch kein Produktionscode portiert ist. Wenn
eine Rot-Erwartung abweicht (z.B. Einfuhr-/Importfehler durch Pfad statt
Assertion), Log untersuchen und Ursache beheben, nicht Tests abschwächen.

### 6.2 Kombiniertes Integrationstest-Design (`test/test_combo_integration.py`, neu)

Neue Testdatei 100644/LF, nur stdlib+numpy; importiert `core` über
`REPO/scripts` (Muster wie `test_core.py`), Hilfsfunktionen nach Bedarf aus
den bestehenden Testmodulen/Szenen wiederverwenden (keine neuen Schwellen,
alle Zahlen aus den Quellen). Fünf kombinierte Szenen („Integrationstests/
Rot“):

1. **`ComboIntegrationTests.test_sheep_wait_flicker_with_ground_guard`**
   (K1+Schaf): `test_sheep_contact_fix.SCEN_B`-Flicker-Szene (155 Frames,
   `DT=0.1`, Sheep `(10-0.5t, 0)`, Absenz `i>=25 and i%25<7` = 0.7 s Gaps,
   Lane-Halbbreite 0.45) mit `ControllerParams(local_ground_planar_tol=0.0,
   recovery_enable=False, sheep_min_path=0.0)` fahren; Pose aus **issued**
   Kommando integrieren; Welt->Sensor mit `core.rotation_matrix`.
   Assertions ausschließlich aus `test_sheep_contact_fix`: Latch `wf[0]==1`,
   Release `148 <= rel <= 154` (erwartet 151/Timeout; 15-s-Pfad), `min_free
   >= 0.9` (Quelle grün min free 1.75), während Wait `v <= 0.05`; Log zeigt
   Wait-Frames ohne `lt`-Anforderung; optional `A` (cy −0.75, Latch Frame1,
   minfree `>=2.5`, Wait v<=0.05) als gleicher Testblock. Grund: aktives
   K1-Bodenmodell darf Sheep-Trigger/B1 nicht unterdrücken; Quelle K1-Test
   `LocalGroundObjectBottomTests` prüft `ground_ok`/Obstacleband separat.
2. **`ComboIntegrationTests.test_lost_track_and_creep_coexist`** (K2+K3):
   Phase I in einer `ControllerCore` mit Default-Params: 20 Frames Corridor
   (`corridor_cloud`, halbe Breite 1.5) + 30 Frames offenes Feld
   (`field_cloud`) mit Pose-Integration; Assertions aus
   `test_lost_track`: `lt` >= `STATE_RETURN` erscheint, Rückwärtsfahrt
   beginnt innerhalb 5.0 s nach Field-Beginn, `max_cruise_run*DT <= 2.5 s`;
   auf allen `lt>=RETURN`-Frames `rec==0` (keine Recovery-Konfliktausgabe).
   Danach `ctrl.reset()`; Phase II Gap-Szene (`_gap_scene`-Bau, 180 Frames,
   `dt=0.25`, Orbit `r=1.0`, `v_cmd=0.115`, `omega=v/r`, Pose-Formel aus
   `test_creep...`), Params `sheep_wait_enable=False`; Assertions aus K3:
   erste Command-Band `0.08 < v <=0.3`, Recovery (`rec==1 and v<0` oder
   `esc==1`) innerhalb 45 s, `rcr==1` am Triggerframe; im Creep-Rückwärtsframe
   fehlt `lt` (Early-Return überspringt Tail) und Lt bleibt nicht als aktiver
   Override im Creep-Band. Keine erfundenen Grenzen. Alternativ beide Phasen
   in einem Lauf ohne Reset, aber mit getrennten Assertionsfenstern; Reset-
   Phase ist deterministischer und prüft zugleich `LostTrackMonitor.reset()`.
3. **`ComboIntegrationTests.test_wedged_crawl_with_adaptive_cap`** (K3+K4):
   Gap-Szene `_gap_scene` (Blockade ~1.24–1.36 m vor Roboter), 160 Frames
   `dt=0.25`, Wedge-Odometrie `pose=[0.005*sin(2t), 0.005*cos(1.7t),
   0.004*sin(0.5t)]`, `path_distance=150.0`, Params
   `recovery_enable=True, sheep_wait_enable=False`; Assertions: am Frame 0
   Command-Band `0.08 < v <= 0.3` (K3-Quelle), vor Recovery mindestens ein
   Frame mit `last_debug["kcap"]` vorhanden und `kcap > plan_k_max` (K4
   low-speed cap aktiv; K4-Quelle prüft `kcap > kappa_peak`/`>=0.40`; hier
   Planwert aus `plan_slow_speed/max_turn_rate = 1.5/3.5 = 0.4286`, aus
   Formel; kein neuer Wert), Wedge-Recovery (`rec==1 and v<0` oder `esc==1`)
   innerhalb 40 s (K3-Quelle). Beachte: Frame 0 hat noch kein zweites
   Pose-Sample, `_adaptive_k_cap` liefert dort `None`/Defaultcap; Cap-Assertion
   ab Frame >=2 prüfen, nicht Frame 0. Kein Konflikt: Cap beschleunigt/
   verändert Planerband nicht weg; Recovery setzt Hist und resettet K3-Zähler
   beim Reverse-Start. `test_creep` Einzeltest bleibt unverändert grün.
4. **`ComboIntegrationTests.test_uturn_scurve_under_all_fixes`** (K4+K1/K2/K3/
   Schaf): `s_curve_scene.ss_curve()` 60 s geschlossener Double-S-Korridor,
   `replay.replay_scene(core, scene, LidarMount(), max_t=60.0)`;
   Assertions ausschließlich aus `test_uturn_regression`
   `SCurveRegressionTests.test_s_curve_replay_no_uturn_progress`:
   `len(rows) >= 50` und `pose_metrics.compute_trail_metrics(rows).violations()
   == []`. Damit wird der K4-Headline-Rot→Grün-Pfad unter gleichzeitig
   aktivem K1-Bodenmodell/K2-LostTrack/K3-Creep/Schaf-Parametern geprüft
   (Szene: Wände `z=1.2` > Sheep-Window, dichte Wolke → Lt nicht getriggert;
   Geschwindigkeit >0.3 → Creep aus; keine Unterkanten → K1 neutral).
5. **`ComboIntegrationTests.test_spin_cap_with_combined_controller`** (K3):
   Statischer Front+Rear-Deadend aus `EscapeSpinCapTests` (Ring
   `linspace(-pi/2, pi/2, 36)` × Radien `0.5,0.7,0.85`, Rear-Punkte
   `[-0.30,0,0.6]`, `[-0.32,0.12,0.6]`, Ground-Grid `0.9..8.0`/`-2..2`),
   `dt=0.25`, 240 Frames (60 s), Params `recovery_enable=True,
   sheep_wait_enable=False, recovery_hold_time=0.4,
   recovery_hold_time_early=0.4, recovery_stuck_time=0.4,
   recovery_cooldown=0.1, recovery_rear_check=True, escape_spin_time=0.8,
   escape_after_rb=2, escape_max_spin_time=3.0` (Test-Budget 3.0 aus K3-Test);
   Assertions exakt aus Quelle: `spins >= 1`; `total_spin < budget +
   2*escape_spin_time + dt = 3.0+1.6+0.25 = 4.85 s`; `spins <=
   int(3.0 // 0.8)+2 = 5`. Zusätzlich Frame-Log: nach Budget-Ende keine
   weiteren `esc`-Rotationsframes, Hold/Retry bleibt aktiv; kein `lt`-Override
   in Deadend. Ersetzt nicht den Einzeltest, sondern sichert K3-Cap mit den
   übrigen Feldern/Debug-Hooks gleichzeitig.

**Erwartung Integrationstest:** auf Basis `0190a6a` 5 Tests, 5 rot
(0 grün); nach vollem Port 5/5 ok. Laufzeit im Log messen; aus Quellen
~30–60 s zu erwarten, keine neue Abhängigkeit. Tests dürfen nur über
öffentliche `ControllerCore.process(...)`/`reset()` und `last_debug` sowie
Test-Helfer schreiben; keine Controller-Interna außer `ctrl._lost_track`
(das die Quelltest-Suite bereits nutzt). Keine Magic-Thresholds über die
fünf Quellen hinaus (z.B. keine „guten“ freien Distanzen erfinden; nutze
die zitierten Assertions).

### 6.3 Phase B — Produktionsport in der Merge-Reihenfolge (nach RED-Beleg)

Jeden Schritt als lokalen Commit mit Quellherkunft im Message-Text; vor jedem
Commit `git diff --check`/Modes prüfen. Reihenfolge und Zwischenprüfungen:

1. **K1 `be803ce` portieren (core.py).**
   - `ControllerParams.local_ground_object_bottom_tol = 0.20` + Quellkommentar
     nach `local_ground_planar_tol`; `estimate_local_ground` Signatur/Docstring/
     Body (`_surface`, `seed_floor`, `flagged`, `support_eff`, `ground_ok`),
     `local_ground_heights` (`ground_ok`-Kompatibilität), `process`-Wiring.
   - Danach `python3 test/test_core.py` → **48/48 ok** (K1-Test grün, 46 alt
     grün). Zwischencommit „fix(control): port object-underside guard (174cc50)
     onto behavior structure“.
2. **K2 `5a31756` portieren (core/behavior/lost_track/racer/CMake).**
   - `lost_track.py` neu (297 Zeilen, Modus 100755, LF); core Header-Import/
     Alias/Re-Export; 14 `lost_*` Felder (Konflikt C1: **nach** K1-Feld);
     `side_distances` in behavior + core entfernen; `_lost_track` Init/Reset;
     behavior Docstring/`side_distances`/Tail-Hook; `racer.py` `lt=%s`; CMake
     `scripts/lost_track.py`. Testpfad `4045aac` ist bereits Phase A.
   - Danach `python3 test/test_lost_track.py` → **17/17 ok**;
     `python3 test/test_core.py` → **48/48 ok**;
     `python3 test/test_debug_viz.py` → **43 ok** (Capture vorhanden) bzw.
     dokumentierter Umgebungsskip; `python3 test/test_racer_node.py` → 21/21;
     `python3 test/test_executable_modes.py` → 2/2. Zwischencommit
     „fix(control): port lost-track monitor (return along own odometry + gap
     gate)“.
3. **K3 `fdc110c` + `519f576` portieren (core/behavior).**
   - 7 `recovery_creep_*` Felder (inkl. `recovery_creep_wedge_chord=1.0`) +
     `escape_max_spin_time=20.0`; behavior `_creep_orbit` + Budget-Gate +
     `rcr`-Hook; optional Zwischencommit fdc (nur `3cf23eb`) mit Teststand
     **3/4 ok, Wedged absichtlich rot**, danach 519f576 (Wedge) mit **4/4 ok**;
     oder ein kombinierter Commit mit Endstand 4/4 (Reihenfolge im Test bleibt
     ad03-Test zuerst). Zwischenprüfung `python3
     test/test_creep_orbit_and_escape_cap.py` → **4/4 ok**;
     `test_core` 48/48.
4. **K4 `851b4d9` portieren (core.py).**
   - `plan_slow_speed=1.5` nach `plan_k_max`; `plan_corridor_arcs` Signatur/
     Docstring/Cap-Gitter; `_adaptive_k_cap` nach `_fallback` vor
     `_command_from_obstacles`; `_command_from_obstacles` mit `k_cap`,
     `k_lim`-Clamp, `"kcap"` im Debugdict. `behavior.py` bleibt bei K4
     unberührt.
   - Danach `python3 test/uturn_regression/test_uturn_regression.py -v`
     Default: **22 Tests, 10 ok, 12 FAIL (frozen), 1 Skip**; Rot→Grün-
     Detektoren (`test_low_speed_planner_capability`,
     `test_low_speed_closed_loop_cap_active`,
     `test_s_curve_replay_no_uturn_progress`) grün, Guard
     `test_high_speed_cap_unchanged` grün; `test_core` 48/48. Optional
     `UTURN_CLOUD=1 ...` → 24 Tests, 11 ok, 13 FAIL (12 frozen + Cloud-Stall)
     unter CPU-Regel; extern loggen, nicht als Grün-Erwartung. Zwischencommit
     „candidate(uturn): port adaptive curvature cap at low speed (e636787)“.
5. **Schaf `6ac3f0a` portieren (core/behavior/racer).**
   - core: `sheep_trigger_y 0.65→0.85`, Kommentar; `sheep_clear_time 0.6→2.5`,
     Kommentar; `sheep_release_free=3.5` + Kommentar nach
     `sheep_trigger_cooldown`; `last_free` Init/Reset `inf`, Open
     `plan_range_m`, Hindernis `best_free` (C3); behavior `_update_sheep_wait`
     B1-Bedingung; racer `sheep_clear_time` Default 2.5 + neues
     `sheep_release_free` 3.5; `sheep_trigger_y` **nicht** im Racer.
   - Danach `python3 test/test_sheep_contact_fix.py` → **4/4 ok** (A Latch1
     minfree7.25; B Wait 1–150/Release151 minfree1.75; C Release151 minfree0.75
     wie Basis; D Release49 minfree3.50); `test_core` 48/48;
     `test_racer_node` 21/21. Zwischencommit „swarm: sheep-contact fix A1
     (band 0.85 m) + B1 (clear 2.5 s + free gate)“.
6. **e4fa2ad Charakterisierungs-Re-Pin übernehmen (nur Quelle kopieren/
   cherry-pick).** 10 Dateien exakt aus Schaf-Quelle; **keine** neue
   Referenzerzeugung, kein `--write-reference`; `make_harness.py` zeigt
   `6ac3f0a8...` + Blobs `ad627f...`/`38c649...`/`629836...`; v1 lädt via
   `acorn_char_pinned_pkg`. Gehört nach Schaf-Fix; Before commit prüfen
   `git cat-file -t 6ac3f0a8...`; Rollen/Hashes intakt (siehe 7/8/11).
   Zwischencommit „test(characterization): re-pin the harness to the
   sheep-contact fix (6ac3f0a)“.
7. **Evidenz/Doku K4 `76fdc0a` + optional `06140ec`/`9edc2af` übernehmen.**
   - `test/uturn_regression/results/green_corr4_0190a6a.txt` (Log 22 Tests
     Default 12 fail/10 ok/1 skip) hinzufügen; `test_results_dir` bleibt grün.
     `test/plans/corr4_uturn_e636787.md` Doku optional, keine Test-/Code-
     Wirkung; nicht mit diesem Kombi-Plan verwechseln. Keine Evidenzzahlen
     nachträglich anpassen; nur Quelllog übernehmen. Zwischencommit
     „test(uturn): GREEN evidence for the e636787 port on 0190a6a“.

**Reihenfolge nicht vertauschen:** K2 vor K4 (wegen `side_distances`-Hunk und
Namensalias), K1 vor K2 (Dataclass-Konflikt C1), Schaf nach K3/K4 (A1/B1 und
`_command`-Nachbarschaft), Char.-Re-Pin nach Schaf-Fix. Tests bleiben vor
allen Produktionsports committet/first-red; danach Zwischen-Grünprüfungen wie
oben, abschließend Phase C.

### 6.4 Phase C — Gesamtprüfung „alle fünf Teile gleichzeitig“ + Charakterisierung

Alle Testdateien der fünf Teile einzeln **und** Integrations-Suite in einem
Durchlauf (jeweils `cd $WT/src/acorn_racer_swarm`, Env/CPU-Regel):

```bash
cd "$WT/src/acorn_racer_swarm"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       PYTHONDONTWRITEBYTECODE=1
export ACORN_MAIN_REPO=osnabotics_hack_ws
export ACORN_WORKTREE_ROOT="$WT"
mkdir -p combo_0190a6a

# 1) alle Fünf-Teile-Regressionssuiten nacheinander, jeweils single-threaded/nice:
nice -n 19 taskset -c 4-11 python3 test/test_core.py
nice -n 19 taskset -c 4-11 python3 test/test_lost_track.py
nice -n 19 taskset -c 4-11 python3 test/test_creep_orbit_and_escape_cap.py
nice -n 19 taskset -c 4-11 python3 test/test_sheep_contact_fix.py
nice -n 19 taskset -c 4-11 python3 test/test_combo_integration.py -v
nice -n 19 taskset -c 4-11 python3 test/uturn_regression/test_uturn_regression.py -v
# UTURN_CLOUD optional (nur bei freien CPUs, laufende Messreihe hat Vorrang):
UTURN_CLOUD=1 nice -n 19 taskset -c 4-11 python3 test/uturn_regression/test_uturn_regression.py -v

# 2) bestehende Paket-Suiten (unverändert, dürfen nicht neu rot werden):
nice -n 19 taskset -c 4-11 python3 test/test_debug_viz.py
nice -n 19 taskset -c 4-11 python3 test/test_racer_node.py
nice -n 19 taskset -c 4-11 python3 test/test_audit_startup_hangs.py
nice -n 19 taskset -c 4-11 python3 test/test_dev_terrain_configs.py
nice -n 19 taskset -c 4-11 python3 test/test_eval_configs.py
nice -n 19 taskset -c 4-11 python3 test/test_executable_modes.py
nice -n 19 taskset -c 4-11 python3 test/test_run_eval_resumable.py

# 3) Charakterisierung vollständig (Pins alt, live erwartbar rot; KEIN --write-reference):
nice -n 19 taskset -c 4-11 python3 test/characterization/test_characterization.py
```

`test_debug_viz.py`/`test_racer_node.py` sind bestehende, teils ROS-/Capture-
abhängige Suiten; Erwartung siehe 7. Char.: vollständiger Lauf braucht
~330 s in Schaf-Pin-Quelle (195–275 s in früheren Quellen); aktuell
laufende 4-parallele Gazebo-Messreihe hat Vorrang, Offline-Test nur
`nice -n 19 taskset -c 4-11` + Thread-Env. Kein Gazebo/Docker-Start.

**Abnahme-Gate für Qwen:** alle Tabellenwerte in Abschnitt 7 treffen zu
(rot nur die dokumentierten Frozen-Fälle bzw. erwartbare Char.-Live-
Struktur-Gate-Fails); keine unerwarteten Fehler; alle neuen Dateien/Modes
korrekt; `git status` zeigt nur die Paketänderungen. Erst dann als
Kombinationskandidat an die Messserie-Übergabe melden; 12-Lauf-Serie ist
Sache des Main-Session-Betreibers.






---

## 7. Risiken / offene Punkte

Die folgenden Risiken werden aus der Interaktionsanalyse (Abschnitt 5.2) und
den Abnahmekriterien (Abschnitt 1.2) in den Kombinationskandidaten mitgeführt.
Keines blockiert die Offline-Abnahme; alle sind entweder dokumentierte
Design-Entscheidungen, fail-open oder für die 12-Lauf-Serie zu beobachten:

1. **Veraltete Zeitanker des Lost-Track-Monitors während Sheep-Wait:** Bei
   aktivem `_sheep_waiting` werden `update()`/`cmd()` nicht aufgerufen
   (Priorität-1-Frühreturn), die internen Anker `_empty_since`/`_state_t`/
   `gate_hold_since` stehen aber still, während `now` weiterläuft. Nach dem
   Release können bereits überschrittene Grenzen (2 s / 20 s / 8 s / 12 s /
   3 s) zu sofortigen GATED-/RETURN-/IDLE-Übergängen führen; alle Übergänge
   bleiben zeitlich begrenzt und fail-open (5.2, „Lost-Track vs. Sheep-Wait“).
2. **`last_free` nicht aktualisiert in NO_CLOUD-/Fallback-Frames:** Das B1-
   Free-Gate (`last_free >= 3.5`) liest den Planner-Wert **dieses** Frames;
   bei leerer Wolke bleibt der letzte (evtl. veraltete) Wert stehen. Direkte
   Testaufrufe ohne Planner sehen `inf` (immer Release). Aus der Quelle
   dokumentiert, kein neuer Guard (5.2, „Schaf-Warten (B1 Free-Gate) vs.
   Recovery/Hold/Halt“).
3. **K4-Cap-Produktions-Gitter offline nicht abgedeckt:** Die Offline-Tests
   decken den Dataclass-Default `max_turn_rate = 3.5` ab
   (`1.5/3.5 = 0.4286`, 35 Gitterwerte bis 0.425, `kcap = 0.4286`). Der
   Racer-Produktions-Default `2.5` (`1.5/2.5 = 0.6`, 49 Gitterwerte bis 0.6,
   `kcap = 0.6`) ist durch die Offline-Tests **nicht** abgedeckt → in der
   12-Lauf-Serie beobachten (3.2, „K4-Gitter“).
4. **Kein Rear-Lidar-Gate im Lost-Track-RETURN:** Der Monitor fährt `-1.2 m/s`
   rückwärts, ohne die hintere Freifahrt zu bewerten; ein Rear-Obstakel
   begrenzt den Return nur indirekt über die Zeitgrenzen (20 s) und die
   Folge-Planner-frames (5.2, „Lost-Track vs. Recovery“).
5. **Absichtliches Rot bleibt rot:** Die 12 uturn-Frozen-Reds (Default
   10 ok / 12 fail / 1 Skip) und das rote Char-Live-Struktur-Gate sind
   dokumentierte erwartbare Abweichungen (G1/G5), keine Defekte; ein
   „Fix“ durch Pin-/Fixture-Änderung ist verboten (Abschnitt 10, Pkt. 3).
6. **Char-Dokumentation veraltet:** Die `COVERAGE.md` des 6ac3f0a-Pins
   beschreibt weder die neuen Debug-Keys `lt`/`rcr`/`kcap` noch die neuen
   Dataclass-Felder; der Pin wird nicht geändert (Report-only, 5.2,
   „Debug-Key-/Log-Interaktion“).
7. **Capture-Abhängigkeit:** `test_debug_viz.py` benötigt den echten Capture
   aus `$ACORN_MAIN_REPO`; ohne Capture: 43 Tests + 1 Umgebungsskip (G2).
8. **Zukunftsnähte nicht implementiert:** Die semantische Klassifikation
   (eine gemeinsame Punktklassifikation mit Sicherheit) und die Kandidaten
   `stillstand_leaf_release` / `start_escape_ground_gate` werden bewusst
   **nicht** portiert; die dokumentierten Nähte (1.3) bleiben so geschnitten,
   dass sie später andocken können, ohne die Fünf-Teile-Akzeptanz zu ändern.
9. **12-Lauf-Serie getrennt:** M1–M4 (1.1) sind vor der Serie festgelegt;
   die Serie fährt der Main-Session-Betreiber **nach** dem bestandenen
   Offline-Gate. Sie ist nicht Teil dieses Tasks und darf nicht durch
   Offline-Ersatz „bestanden“ werden (G7).
10. **Kombiniertes Verhalten beobachten:** Die Kette K4-Cap →
    `free`/`best_free` → B1-Free-Gate → Lost-Track-Planner-Command ist durch
    die Integrationstests 2/3/4 und die Einzelsuiten abgedeckt; das
    Systemverhalten auf realen Strecken (Kurven + Schaf + Moving-Obstacles)
    verifiziert die 12-Lauf-Serie (M3 Kontaktrate, M2 Strafensumme, M4 RTF).

## 8. Laufzeitgrenzen

Alle Läufe sind reine Offline-Python-Aufrufe unter der CPU-Regel von 6.0
(`nice -n 19 taskset -c 4-11`, Single-Thread-Env `OMP/OPENBLAS/MKL/VECLIB/
NUMEXPR=1`, `PYTHONDONTWRITEBYTECODE=1`). Die laufende Gazebo-Messreihe
(`acorn-series_6b929`) hat Vorrang; kein Gazebo-/Docker-Start in
diesem Task.

Erwartete bzw. gemessene Laufzeiten (Single-Thread; „gemessen“ aus den Logs
dieses Ports unter `combo_0190a6a`):

| Lauf | Erwartung (Quelle/Plan) | Gemessen in diesem Port |
|---|---|---|
| `test_core.py` (48) | — | ~3.8–4.0 s |
| `test_lost_track.py` (17) | — | ~12.6–14.3 s |
| `test_creep_orbit_and_escape_cap.py` (4) | 6.704 s (K3-Quelle) | ~4.3–6.1 s |
| `test_sheep_contact_fix.py` (4) | 4.412 s (Schaf-Quelle) | ~4.2–4.7 s |
| `test_combo_integration.py` (5) | ~30–60 s (6.2, aus Quellen) | 11.9 s (RED-Lauf) |
| `uturn_regression` Default (22 + 1 Skip) | — | ~18.2–18.7 s |
| `UTURN_CLOUD=1` (24 + 1 Skip) | optional, nur bei freien CPUs (Messreihe hat Vorrang) | nicht zwingend |
| `test_debug_viz.py` (43, mit Capture) | — | ~0.8 s |
| `test_racer_node.py` (21) | — | ~0.6 s |
| `test_executable_modes.py` (2) | — | ~0.02 s |
| Charakterisierung, vollständiger Lauf | ~330 s (Schaf-Pin-Quelle), 195–275 s (frühere Quellen) | bestimmender Anteil der Phase-C-Dauer |

Gesamt-Wall-Time für Phase C: **~6–10 min geschätzt** (Summe der gemessenen
Suite-Zeiten ~1 min + Char-Lauf ~330 s). Falls die Messreihe die CPUs
belegt, wird der optionale `UTURN_CLOUD=1`-Läuf und ggf. der Char-Lauf
versetzt/geschoben, nicht parallelisiert; alle Logs landen extern im
Results-Verzeichnis und werden nicht in das Paket committet.

## 9. Was ausdrücklich nicht geändert wird

- **Repo außerhalb des Pakets:** nichts außerhalb von
  `src/acorn_racer_swarm/` im Ziel-Worktree — insbesondere nicht Simulator
  (`acorn_maize_racer_gazebo`), Template, `dependencies.repos`, `sim.yaml`,
  Dockerfile/devcontainer.
- **`package.xml`:** unverändert — keine neuen Dependency-Einträge (neue
  Module nutzen ausschließlich stdlib und das vorhandene numpy).
- **Charakterisierungs-Pins/Referenz-JSONs:** nicht neu erzeugt
  (`--write-reference` verboten); `e4fa2ad` (Pin `6ac3f0a` + `scripts/
  behavior.py` als vierte Datei) wird byte-exakt aus der Quelle übernommen.
- **Keine neuen Schwellen/Zahlen:** alle Parameter, Formeln und Guards
  ausschließlich aus den fünf Quellen (Abschnitte 2/3); die „Nicht
  geändert“-Defaults-Liste in 3.1 gilt unverändert fort.
- **Bestands-Blöcke:** keine Umstrukturierung (C2); die `self`→`c`-Konvention
  der Behavior-Schicht bleibt wie in den Quellen; keine
  `recovery_*`/`sheep_*`/`lost_*`-Defaults jenseits der fünf Quellen.
- **Racer-Log:** keine neuen Keys `kcap`/`rcr` (nur im Debugdict);
  ausschließlich `lt=%s` ergänzt; `sheep_trigger_y` wird **nicht** im
  Racer deklariert (Kern-Default `0.85`).
- **Schaf-Timeout-Pfad:** 15-s-Timeout und 8-s-Cooldown unverändert;
  Non-Timeout-Release nur über A1/B1.
- **Frozen-Fixtures/Pins:** uturn-Frozen-Reds, `red_base`-/`green`-Evidenz,
  Char-Pins — unangetastet.
- **Controller-Fläche:** nur Sensoren/Odometrie/IMU/Cameras/`/cmd_vel`;
  keine Ground-Truth, keine Gazebo-State-Topics, keine Track-Dateien, keine
  Seeds, keine Evaluator-Reports, keine Netzwerkzugriffe zur Laufzeit.
- **Git/Infrastruktur:** kein Push, kein `main`/`HANDOVER`, keine
  Gazebo-/Docker-/Sim-Läufe in diesem Task; Logs nur extern
  (`combo_0190a6a`), niemals in das Paket
  committet.
- **Zukunftskandidaten:** `stillstand_leaf_release`,
  `start_escape_ground_gate` und die semantische Klassifikation werden
  **nicht** mitportiert (keine Parameter, keine Hooks, keine Debug-Keys
  dafür erfunden).

## 10. Abweichungen (Plan → Umsetzung)

1. **Uturn-Zählsemantik (Plan-Korrigendum, in 6.1 als „Plan-Korrigendum in
   Abweichungen“ angekündigt):** Unittests „Ran N tests“ **schließen
   Skipped-Tests aus**. RED Default: `Ran 22 (failures=15, skipped=1)` =
   7 ok + 15 FAIL + 1 Skip (23 gesammelt); GREEN Default:
   `Ran 22 (failures=12, skipped=1)` = 10 ok + 12 Frozen-Red + 1 Skip
   (23 gesammelt). Die Tabellen in 1.2/6.1 listen den Skip getrennt — die
   Zahlen stimmen 1:1 überein, hier wird nur die Semantik der „22“
   dokumentiert. Optional `UTURN_CLOUD=1`: 24 gelaufen (13 fail / 11 ok) +
   Skip.
2. **K4-Optionals-Doku mitportiert:** `test/plans/corr4_uturn_e636787.md`
   (`06140ec` + `9edc2af`-Korrektur) wurde gemeinsam mit dem Evidenz-Commit
   (`76fdc0a`) in **einem** Ziel-Commit übernommen — im Plan als „optional,
   keine Test-/Code-Wirkung“ markiert. Beide Blobs sind byte-exakt aus der
   Quelle (verifizert gegen `9edc2af` bzw. `76fdc0a`).
3. **Char-Live-Struktur-Gate rot (erwartbar, nicht „fixen“):** Die drei
   Live-Replays (v1/v2/synthetisch) schlagen am Struktur-Gate fehl
   (`ControllerParams/LidarMount differ ...`), weil der kombinierte
   `ControllerParams` die neuen Dataclass-Felder (`local_ground_object_
   bottom_tol`, 7× `recovery_creep_*`, `escape_max_spin_time`,
   `plan_slow_speed`, `sheep_release_free`, 14× `lost_*`) und die neuen
   Debug-Keys `lt`/`rcr`/`kcap` trägt. Erwartete Klassifikation laut G5:
   10 Tests, 3 Fail, ggf. 1 Skip (Harness-Manifest); **kein**
   `--write-reference`, keine Pin-/Referenz-Regeneration.
4. **Phase-A-Commitstruktur:** Testcommits wurden 1:1 per Cherry-Pick mit
   Original-Source-Messages portiert (K1 `c427717`, K2 `0bb22d6` +
   `4045aac`, K3 `ad04cc2`, K4 `e674e8c`, Schaf `0a208c4`); der neue
   `test_combo_integration.py` wurde separat committet. Die RED-Zahlen auf
   Basis `0190a6a` entsprechen der Tabelle 6.1 exakt (gemessen, Logs im
   Results-Verzeichnis, u. a. `red_uturn_default.log`: `Ran 22 (failures=15,
   skipped=1)`).
5. **Phase-B-Anwendungsmechanik:** K1 per `git apply` (nur `core.py`); K2
   per `git apply --3way` mit manueller Auflösung des C1-Konflikts (K1-Feld
   `local_ground_object_bottom_tol` zuerst, danach der 14-feldrige
   `lost_*`-Block in Quellreihenfolge — exakt die verbindliche Auflösung);
   K3 als zwei Produktionscommits wie empfohlen (Zwischenstand 3/4 grün,
   Wedged absichtlich rot, danach 4/4); K4/Schaf/Char als `cherry-pick -n`.
   Alle Commit-Messages wortgleich aus den Quell-Commits. Alle
   Zwischen-Grünprüfungen von 6.3 bestanden (gemessen, Logs extern).
6. **Byte-exakte Verifikation:** `scripts/lost_track.py` (Blob
   `72053a9d…`), `CMakeLists.txt`, `scripts/behavior.py`,
   `scripts/racer.py` sind byte-identisch zur K2-Quelle (`5a31756`); der
   Char-Baum ist identisch zu `e4fa2ad`; uturn-Evidenz und Plan-Doku
   identisch zu `76fdc0a`/`9edc2af`. `scripts/core.py` weicht von der
   `core.py` jeder einzelnen Quelle **nur** um die Hunke der anderen Quellen
   ab (C1-Feldreihenfolge wie oben dokumentiert); die finale Zeilenzählung
   trifft die G3-Gleichung exakt (`core.py` 1118, `behavior.py` 804,
   `lost_track.py` 297, `racer.py` 476, `CMakeLists.txt` 25).
7. **Querverweis-Nummerierung:** Der Entwurf zitiert die fehlenden
   Schlussabschnitte als „7/8/11“ (z. B. „Risiko in 8“, „siehe 7/8/11“,
   „Erwartung siehe 7“). Im finalen Dokument sind das die folgenden
   Abschnitte 7–10; die Verweise in 2/5/6 gelten damit als Inhaltsverweise
   auf diese vier Abschnitte (7 = Risiken/offene Punkte, 8 = Laufzeitgrenzen,
   9 = Was ausdrücklich nicht geändert wird, 10 = Abweichungen).
8. **Statuszeile des übernommenen Texts:** Die Kopfzeilen 3–7 beschreiben
   den Plan-Worktree-Zustand zum Zeitpunkt der Planerstellung
   (`swarm-plan-combo`, Branch `wip/plan-combo-0190a6a`); im Ziel-Paket ist
   diese Datei die wortgleiche Adoption und bindet die Zielkopie an denselben
   Inhalt.
9. **Integrationstest B-Latch-Frame (Erwartung 1 → 2 korrigiert):** Der
   Kombi-Integrationstest `test_sheep_wait_flicker_with_ground_guard`
   erwartet für SCEN_B im **erzwungenen** lokalen Bodenmodell
   (`local_ground_planar_tol=0.0`) das Latch auf Frame 2 statt Frame 1.
   Begründung (gemessen, Log `diag_sheep_frame0.log` im Results-Verzeichnis):
   In Frame 0 steht das Schaf außerhalb des 9-m-Bodengitters (Nahkante
   9.675 m bei Roboter-Startpose), die provisorische Hüllfläche des
   K1-Guards konvergiert einen Frame später aus den echten Bodenzellen
   (Frame-0-Größe max 0.592 m < 0.62-m-Schicht; erster Trigger-Frame 1);
   Latch = erster Trigger + `sheep_confirm_frames` = 2. Die Source-
   Erwartung `wf[0]==1` gilt für den Plane-Pfad (Default
   `planar_tol=0.08`, dort 4/4 grün); SCEN_A (Schaf innerhalb des Gitters)
   latcht auch im erzwungenen Modell auf Frame 1. Alle übrigen B-/A-
   Assertions (Release 148–154, min_free ≥ 0.9/2.5, v ≤ 0.05, kein `lt`
   auf Wait-Frames) bleiben unverändert.
