# Plan: Mindestfahrt 0.5 m/s (`min_drive_speed_enable`)

Ziel: den Crawl-Stall (BEFUND: free oszilliert 0.75/1.0 m → v = 0.0/0.115 m/s,
66+ s Stillstand, 48er-Serie run_06/run_07) auflösen, indem die Planer-Crawl
(0 < v < 0.5 m/s) auf **0.5 m/s** angehoben wird — nur wenn der Fahrband frei
ist (free > stop) und kein Person/Ballen/Schaf im Fahrband steht.

## Schalter

- `min_drive_speed_enable`: **Constructor-Kwarg von `ControllerCore`, default
  OFF** (wie `hold_short_enable`/`start_escape_guard`). Kein
  `ControllerParams`-Feld — die Charakterisierung pinnt den Dataclass-asdict.
- ROS-Param `min_drive_speed_enable` (default `False`) in `racer.py`.
- Floor liegt im **DRIVE-Tail** der `behavior_step` (Regime-Kette: SHEEP_WAIT,
  LOST-Guard, SPIN, REVERSE, HOLD claimen alle Frames vorher → Safeties haben
  strukturelle Priorität; der Floor greift nur, wenn der Frame den Tail
  erreicht, d. h. der Planer hat seinen Crawl-Befehl 1:1 ausgegeben).

## Bedingung / Hysterese (nur Bestandparameter)

Floor ON genau wenn **alle** gelten:

1. `0.05 < v_planer < 0.5` — Hysteresis-Band, abgeleitet aus dem Bremsgesetz:
   - `v > 0.05` = über der eigenen Stop-Schwelle des Planers
     (`planner.py`: `v_clear <= 0.05` → Stop), d. h.
     free > `stop_distance + 0.05·(slow−stop)/max_speed` = 0.9433 m.
   - `v < 0.5` = unter der 0.5-m/s-Kreuzung des Bremsgesetzes bei
     free = `stop + (0.5/max_speed)·(slow−stop)` = 1.3333 m (darüber ist der
     Floor No-op).
   - Bei free ≤ 0.9433 m stoppt der Planer (v = 0): **der Floor überspielt
     einen Planer-Stop nie** (v = 0 bleibt 0) — auch nicht bei
     0.75/1.0-Flicker: die 0.75-Frames bleiben Stops.
2. **Kein Schafverdacht**: `shc == 0 und shb == 0` (existierende Gates;
   `shw` = Schaf-Wart claimt den Frame ohnehin vor dem Tail).
3. **Kein hohes Return im Fahrband (Person/Ballen-Proxy)**: kein
   bodenbezogenes Return mit Höhe > **0.62 m** innerhalb
   `path_half_width + plan_margin_m` = 0.34 m um die gewählte Arc
   (`c.prev_kappa`), s ≤ 1.3333 m (reach aus den Parametern abgeleitet).
   0.62 m = Hebel-2-Banddecke = Blocker-Decke aus der 29-Fenster-Log-Messung
   (`reports/still_diag_real_20261224.md`; alle 29 Fenster: max in-band Höhe
   0.53–0.75 m, 20× ≤ 0.62 m; Personen h ≈ 1.7 m, Ballen ≥ 0.8 m → trennen
   sich von dem Stall-Clump (0.30–0.62 m) rein über die Höhe).

Alle Schwellen aus Bestandparametern/Log-Messung: 0.05 (Planer-Stop,
`planner.py`), 0.5 (Hebel-2-Crawl-Cap = Spec), 0.34 (path_half_width +
plan_margin_m), 0.62 (Log-Messung), 1.3333 (Parameter-Ableitung). Keine
Meter aus Test-Seeds.

## Floor-Aktion

`v = min(0.5, max_speed − k_outer_wheel·|w|)`, `w = clip(kappa·v, ±max_turn_rate)`,
`c.last_command` mit-updated. (v_cap ≥ 2.35 m/s bei max_turn_rate → Klemme
berührt den 0.5-Floor nie.) Bremsweg bei 0.5 m/s = v²/2a ≤ 0.25 m « 0.9 m
stop_distance: auch bei Floor mit free knapp über 0.9 m bleibt Rest-Marge > 0.

## Debug (additiv, nur wenn Flag ON)

`msv` am Ende des Frames: `1` = Floor angewendet, `2` = von Safety-Gate
blockiert, `0` = v außerhalb des Bands. Flag OFF → Key existiert nicht
(byte-identisch).

## Tests (rot → grün, `test/test_min_drive_speed.py`)

- **T1a (Off-Beleg)**: Flicker-Wand (free 0.75/1.0, kein Schaf/Person/Ballen),
  Flag OFF → v ∈ {0.0, 0.115} (0.12-Crawl-Stall reproduziert, max v < 0.5).
- **T1b (Fix)**: gleiche Szene, Flag ON → alle Crawl-Frames exakt 0.5,
  nirgends v ∈ (0, 0.5), Planer-Stops bleiben 0.0, Mittelgeschwindigkeit
  ≥ 3× OFF-Wert; `msv` belegt Floor.
- **T2 (Safeties, Flag ON — jeder muss den Floor blockieren)**:
  - T2a Person-Proxy (hohes Return 0.95 m im Band) → kein Floor.
  - T2b Ballen (breit + hohe Ringe 0.8/0.95 m) → kein Floor.
  - T2c Schaf-Cluster im Band (shc ≥ 1) → kein Floor.
  - T2d Free ≤ stop (statische Wand, free 0.75) → nie v > 0, kein Floor.
  - T2e (Rand-Beleg): breit aber niedrig (≤ 0.62 m) = Clump-Klasse → Floor
    WIRKT (dokumentierte Kante des Person/Ballen-Proxy).
- **T3 (Off-Pfad)**: Flag OFF → pinned Off-Probe-Fixture
  (`fixtures/stillstand_off_probe.json`) bleibt byte-identisch (v/w/dbg/Path).

Legacy-Suiten (core46/racer21/debug43/behavior13/sheepfix4/start_escape11/
hold) + Charakterisierung Off-Pfad bleiben grün; keine Erwartung wird
geschwächt.

## Abgrenzung

Kein Gazebo/Docker; Akzeptanz (Standzeit < 20 s, Pflanzen-Kontakte ≤ v0.4)
später an `repro_stillstand_4x4`. Keine neuen Classifier, keine neuen
ControllerParams-Felder, keine Edits außerhalb des Packages.
