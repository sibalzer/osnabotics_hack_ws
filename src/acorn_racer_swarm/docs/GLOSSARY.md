# ACORN Swarm — Verhaltensregime

Domänensprache der Verhaltensschicht des ACORN-Renncontrollers. Sie benennt den Zustand des Roboters je Frame und die Übergänge zwischen diesen Zuständen.

## Regime und Trace

**Regime**:
Einer der sechs Zustände der Verhaltensschicht: NO_CLOUD, DRIVE, SHEEP_WAIT, SPIN, REVERSE, HOLD. Ein Cooldown ist kein Regime, sondern ein **Cooldown-Gate**.
_Avoid_: Modus, Phase, Verhaltenszustand

**Cooldown-Gate**:
Ein Zeit-Gate, das den Wiedereintritt in **Sheep-Wait** oder Recovery nach einem **Recovery-Abort** oder einer beendeten **Sheep-Wait** vorübergehend sperrt. Es ist eine Sperre, kein **Regime**.
_Avoid_: Cooldown-Regime, Abklingzustand, Cooldown-Phase

**Regime-Paar**:
Das geordnete Paar aus **Regime** und auslösendem Grund eines Frames, geschrieben als `(entry, issuing)`. Es benennt die Herkunft des Frame-Befehls.
_Avoid_: Trace, Label, Zustandspaar

**Regime-Kette**:
Die geordnete Folge der Prüfpunkte, an der ein Frame sein **Regime** erhält. Es gilt Erst-Owner-Prinzip: der erste Prüfpunkt, der einen Frame beansprucht, bestimmt dessen **Regime-Paar** und Befehl.
_Avoid_: if-Kette, Prioritätsliste, Pipeline

## Übergänge und Fenster

**Reverse-Start**:
Der Übergang in das **Regime** REVERSE, der ein neues Rückwärtsfenster eröffnet. Der Auslöser ist das jeweilige Start-Label (Halteende, Orbit, Stillstand).
_Avoid_: Reverse-Beginn, Rückwärtsstart

**Reverse-Weiterlauf**:
Ein Frame im bereits offenen **Regime** REVERSE, der das laufende Rückwärtsfenster fortsetzt, ohne es neu zu eröffnen.
_Avoid_: Reverse-Start, Reverse-Hold

**Recovery-Abort**:
Ein Abbruch von **Hold** oder einem **Reverse-Start**/**Reverse-Weiterlauf**, weil der hintere Freiraum nicht ausreicht. Es gibt die vier benannten Varianten AB1–AB4; ihre bewusst unterschiedlichen Zustandsfolgen werden nicht stillschweigend angeglichen.
_Avoid_: Abbruch, Rückwärts-Abbruch, Recovery-Reset

**Window-Expiry**:
Das reguläre Ablaufen eines aktiven **Spin-Escape**- oder Reverse-Fensters. Danach führt die **Regime-Kette** wieder normal weiter, und die Bewegungs-Historie ist zurückgesetzt.
_Avoid_: Timeout, Fensterende, Ablauf

**Spin-Cancel**:
Die vorzeitige Beendigung eines aktiven **Spin-Escape**-Fensters, weil der Korridor wieder passierbar ist. Die Bewegungs-Historie bleibt dabei unverändert, anders als bei der **Window-Expiry**.
_Avoid_: Spin-Abbruch, Not-Aus, Cancel

**Spin-Escape**:
Das begrenzte Drehen auf der Stelle, mit dem der Roboter nach einem **Recovery-Abort** aus einem vorn und hinten blockierten Korridor zu entkommen versucht.
_Avoid_: Escape, Spin, Kreisel

**Sheep-Wait**:
Das **Regime** SHEEP_WAIT, in dem der Roboter vor einem die Fahrspur kreuzenden Schafkörper wartet, bis die Spur frei ist oder ein Timeout das Warten beendet.
_Avoid_: Schafpause, Schafstopp, Wait

**Hold**:
Das **Regime** HOLD, in dem der Roboter vor einem blockierten Korridor stillsteht, während ein **Reverse-Start** oder ein **Recovery-Abort** vorbereitet wird.
_Avoid_: Halt, Stopp, Wartemodus
