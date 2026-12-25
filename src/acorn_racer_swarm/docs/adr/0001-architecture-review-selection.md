# Architektur-Review-Auswahl und Reihenfolge

**Entscheidung (2026-12-24, vom Nutzer bestätigt):** Für das Paket `acorn_racer_swarm` auf Stand `e4fa2ad` wird zuerst **Kandidat A** umgesetzt (geteilte Übergangshilfen in `behavior_step`), danach **Kandidat B** als eigener zweiter Schritt (`process()` in perception/planner/behavior-Seams), **Kandidat C** (`FrameReport` statt `last_debug`-Dict) wird vorerst zurückgestellt.

**Kontext:** Der HTML-Architekturbericht `architecture-review-20261224-2155.html` und die Exploration `arch_explore_e4fa2ad.md` wählen drei Deepening-Kandidaten. A hat das kleinste Risiko, bleibt innerhalb eines Moduls und trifft genau die laufenden Erweiterungen Startausbruch, Stillstand/leaf_release und lost_track; die Bitgleichheit ist über die gepinnte Charakterisierung nachweisbar. B ist ein eigener späterer Schritt für MPPI/Semantik. C wurde zurückgestellt, weil dafür die gepinnte Charakterisierungs-Referenz neu erzeugt werden müsste und das der Vorgabe „keine Erwartung anpassen“ widerspricht.

**Folgen:** Die Umsetzung von A beginnt erst, wenn Startausbruch und (falls fertig) Stillstand in ihren Branches committet sind, damit niemand `behavior.py` doppelt zusammenführt. GLOSSARY.md und ADRs liegen unter `src/acorn_racer_swarm/docs/`, nicht im Repo-Stamm. Kein Push, keine Übernahme in den Hauptzweig.

**Verweis:** Die Stufe-1-Detailentscheidung zu Kandidat A steht in ADR 0002 (`0002-behavior-regime-chain.md`).
