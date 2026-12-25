# Retrospektive — process()-Seams (b02/b03/b04, 2026-12-25)

Dieses Dokument sammelt Verbesserungsvorschläge aus dem Durchlauf
Spec → Implementierung (b03) → Nachweis + Doku (b04: OFF/ON-Replay,
Runtime-Gate, Paket-Glossar, ADR 0003). Es werden **keine Regeln
außerhalb dieses Pakets** angewandt; Root-AGENTS, Repo-Dokumente oder
Simulator/Eval bleiben unberührt.

## Was gut funktioniert hat

- **Ownership-Frage codebasiert entschieden:** `last_free` wurde durch
  Lesen der Basis entschieden (Controller initialisiert/resettet,
  Planner schreibt, Behaviour-Release-Gate liest, Perception berührt
  es nicht) und im ADR festgehalten — nicht durch Konvention. Die
  Frame-Feldliste bleibt dadurch kurz, und die Frozen-/Feldregel
  („nur, was ein Frame selbst liefert“) bleibt überprüfbar.
- **Bit-exakte 1:1-Extraktion als Standard-Stil:** Perception und
  Planner wandern wortwörtlich (inkl. der gepinnten Debug-Rebuilds und
  der Guard-only-Keys); die Seam-Tests sind auf der Pre-Seam-Basis rot
  und danach grün und beweisen den Vertrag unabhängig vom
  Bit-Gleichheits-Proof.
- **Real-Recording-Replay als stärkster Diskriminator:** Alle
  existierenden realen Aufnahmen, Frame für Frame per SHA-256 über
  Feed, Kommando, `last_debug` und Gesamtzustand; OFF gegen die
  Basis, ON gegen den Referenz-Build (beide Schalter AN). Das Tooling
  des Ticket-10-Replays ließ sich direkt portieren (Subprozess pro
  Zustand, synthetisches Paket, umgeleiteter Bytecode-Cache).
- **Runtime-Gate im Messfenster mit vier verflochtenen Pässen**
  (OLD/NEW/OLD/NEW, fresh Controller je Pass): Der verflochtene
  Wiederholungspass fängt einen Capture-Ausreißer auf; das
  Gesamtmedian-Verhältnis liegt innerhalb der gemessenen
  Baseline-Variabilität (Cap 1.02), das Kommando-Guard ist bitgleich
  über alle Frames. Kennungen, Zahlen und Logs liegen in der lokalen
  Begleit-Evidenz, nicht im Paket.

## Verbesserungen für künftige Läufe

1. **Spread-Definition vor dem ersten Block festnageln:** Der erste
   Block lief mit der strengsten einseitigen Lesart (Schwelle =
   `min(OLD_2/OLD_1, 1.02)`) und der Kandidat fiel damit — obwohl die
   Baseline selbst in dieselbe Richtung drifted. Unter jener Lesart
   müsste jeder bitidentische Rebuild scheitern, wenn die Baseline
   nach unten driftet. Die Intent der Spec (Issue 01, User-Story 35:
   „normal timing noise cannot fail an unchanged rebuild") verlangt
   die Variabilitäts-Amplitude (max/min, immer ≥ 1) mit Cap 1.02;
   der einseitige Drift wird nur als Kontext berichtet. Zweiter Block
   mit korrigierter Definition: PASS. Lehren: Die strengste Lesart
   eines mehrdeutigen Kriteriums ist selbst eine Entscheidung —
   gegen die Spec-Intent prüfen, **bevor** der erste Messblock
   läuft; Messfenster sind ein knappes Gut.
2. **Node-Konstruktor-Kwarg ist kein Parameter:** Guard und Hold werden
   in den `ControllerCore(...)`-Call übergeben (Guard über den
   deklarierten Default, Hold als Literal-Kwarg), nicht über
   `declare_parameter`. Die erste Tooling-Version konstruierte
   `ControllerCore(mount, params)` — das ON-Paar wäre mit beiden
   Schaltern OFF gelaufen. Das Tooling rekonstruiert nun den
   literalen Node-Call per AST (inkl. Shape-Check) und nimmt den
   Byte-Hash der `racer.py` als zusätzliche ON-Paar-Prüfung.
3. **Komponentenreferenz vs. Zustandsdaten:** Der Seam-Kandidat trägt
   ein Zusatz-Attribut — die `_planner`-Komponentenreferenz (hält nur
   den Controller selbst). Der Gesamtzustand-Digest schließt sie aus,
   und ein harter Check `vars(_planner) == {'c': <Controller>}` bricht
   den Lauf laut ab, wenn der Planner je eigenen Zustand erhält. Der
   Digest deckt die gemeinsame Attribut-Menge; alles, was der Planner
   liest oder schreibt, liegt auf dem Controller und ist im Digest.
4. **`src/` ist gitignored:** Das Paket-Verzeichnis ist in Git
   bewusst leer (src/* gitignored); `git add` braucht den expliziten
   Dateipfad, ein Verzeichnis-Add wird abgelehnt. Beim Commit-Vorbereiten
   kurz die Status-Ausgabe lesen, statt das Add zu raten.

## Offene Empfehlungen (nicht angewendet)

- Der typisierte per-frame Debug-Report bleibt vertagt (Spec); er
  dockt natürlich an den neuen Phasen an, wenn er kommt.
- Die zweite Planner-Implementierung (realer Konsument der
  **Planner-Seam**) existiert auf einem separaten Branch (MPPI-Port),
  nicht in diesem Baum; die Seam ist hier durch Default-Pfad und
  synthetischen Fake-Adapter bewiesen. Beim späteren Docken den
  Adapter-Kwarg als einzigen Injektionspunkt behalten (kein
  ROS-Parameter).
- Issue-/Label-Status bleibt bis zur Push-Entscheidung offen; kein
  Push, kein Tag, keine Übernahme durch diese Tickets.
