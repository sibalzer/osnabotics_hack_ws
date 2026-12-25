# Retrospektive — Regime-Chain-Refactor (Ticket #8/#9/#10, 2026-12-25)

Dieses Dokument sammelt Verbesserungsvorschläge aus dem kompletten
matt-pocock-Durchlauf (Grill → Spec → Tickets → Implementierung → Zwei-Achsen-
Review → Retro). Es werden **keine Regeln außerhalb dieses Pakets** angewandt;
Root-AGENTS, Repo-Dokumente oder Simulator/Eval bleiben unberührt.

## Was gut funktioniert hat

- **Bit-exakte Extraktion mit Seam-Tests:** Die Konsolidierung in
  `scripts/behavior.py` hält Kommando, Regime-Paar, Debug-Key-Reihenfolge und
  Zustands-Sentinels gegenüber Baseline und Refactor bitgleich. Tests laufen
  gegen beide Stände — nicht nur gegen den Kandidaten.
- **Unabhängige Zwei-Achsen-Review:** Standards- und Spec-Achse getrennt
  schreiben; keine Kriterien nach einem schwachen Lauf nachträglich ändern.
- **Real-Recording-Replay:** Vollständige reale Aufnahmen (18 Aufnahmen,
  29.510 Frames) Bild für Bild über Kommandos, Debug und Innenzustand zu
  vergleichen ist der stärkste und günstigste Diskriminator für rein
  bitgleiche Umbauten.
- **Ehrliche Historie:** Original-FAIL, formale Kontaktblockade, verworfene
  Kandidaten und Entscheidungs-Tags bleiben ungeändert erhalten.

## Verbesserungen für künftige Läufe

1. **Ergebnisbuchhaltung früh validieren:** Vor jeder statistischen Deutung
   Rohdaten gegen Aggregation prüfen (z. B. „vollständig“ = gestartet ∧
   `end_reason=time_limit`; `finished=false` ist bei einem 60-s-Zeitlimit-Lauf
   normal). Getrennte Stichprobenpositionen nicht doppelt iterieren,
   Kontakte distinct zählen (nicht `maize_touched + maize_damaged` doppelt).
2. **Stichprobengröße vorab begründen:** Kleine 8er-Smokes sind für
   Regressionsurteile ungeeignet; vorab eine Regel mit Effektgröße/SE sowie
   definierten Abbruch- und Kontaktkriterien festhalten. Bei Verdacht zuerst
   die günstige Bitidentitätsprüfung laufen lassen.
3. **Messkopien sichtbar und unveränderlich halten:** ein Commit nur für den
   Schalter-Toggle (oder Klartext-Default) pro Kandidat; externe Quellpfade
   getrennt vom Implementierungsbranch; Tags nie verschieben; Fehlversuche
   ungelöscht archivieren.
4. **Ketten ohne Leerlauf:** Systemd-Warteketten mit Env-Datei und
   ausdrücklichem Fallback (z. B. geplante 48er) starten, sobald der
   Vordermann endet. Messung nur seriell, Last/Container vor und während
   loggen.
5. **ROS-Domain-Isolation prüfen:** FastDDS-Domain-IDs über 232 scheitern
   mit „Calculated port number is too high“; isolierte Läufe brauchen
   gültige, kollisionsfreie Domains/Partitionen (z. B. 201–216).
6. **Kausalität erst messen, dann benennen:** Hypothesen wie „Gate bleibt
   aktiv“ anhand der Logs prüfen (gg/sg letzter Aktivframe) und widerrufen,
   wenn Daten widersprechen. Befund als Korrektur im Plan und Handover
   festhalten; frühere Messstände nicht umdeuten.
7. **Replay-Gate vor Gazebo:** Bei jedem Verhaltensfix zuerst reale
   Aufnahmen durchspielen und Auslösen/Dauer/Folgereaktion nachweisen; erst
   danach messen. Getrennte Fälle berichten (z. B. Gate-aktive vor-Latch-
   Fälle mit transienter Filterfortwirkung vs. komplett bitgleiche Fälle).
8. **Dokumentation konsistent halten:** Paket-README auf neue Module,
   Doku-Ordner und Testmodule hinweisen; ADR-Kontext ohne ephemere absolute
   Pfade schreiben, sobald übernommen. Eine veraltete WIP-Datei außerhalb des
   Pakets wird hier nur als Empfehlung notiert — nicht außerhalb des Pakets
   angefasst.
9. **Ton und Ablage:** Kleinere Doku-/Comment-Funde entweder im Paket
   beheben oder als Empfehlung hier festhalten; keine externen Regeln
   anwenden.

## Offene Empfehlungen (nicht angewendet)

- `WIP_BEHAVIOR_REFACTOR_STATUS.md` im Repo-Stamm beschreibt noch den
  Inline-Stand vor der Helper-Extraktion; Aktualisierung obliegt einer
  Entscheidung außerhalb dieses Pakets.
- ADR 0001 enthält lokale Evidence-Pfade; bei späterer Übernahme in den
  Hauptzweig durch stabile Verweise ersetzen.
- Issue-/Label-Status bleibt bis zur Push-Entscheidung offen.
