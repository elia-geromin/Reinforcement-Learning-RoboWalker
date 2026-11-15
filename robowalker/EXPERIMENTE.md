# Experimente – Übersicht aller Trainingsläufe

Hier steht auf einen Blick, **welcher Lauf mit welchen Gewichten** trainiert wurde,
**was dabei herauskam** und **wo die Unterlagen** (Videos, Modelle, Beschreibung) liegen.
Die Formel und die Bedeutung der einzelnen Reward-Terme stehen in `README.md`,
Abschnitt „Modell und Reward“.

## So wird dokumentiert

1. **Start:** `train.py` schreibt automatisch
   - `runs/<name>/config.json` mit allen Einstellungen und **allen** Reward-Gewichten (`reward_weights`),
   - `runs/<name>/GEWICHTE.md` mit Startzeit, Beschreibung (`--note`), Startbefehl und einer Tabelle aller Gewichte (Abweichungen fett),
   - eine Zeile im **Startprotokoll** ganz unten in dieser Datei.
2. **Während des Trainings:** Videos entstehen alle 200'000 Schritte in `runs/<name>/videos/`.
3. **Nach dem Training/Abbruch:** In `runs/<name>/GEWICHTE.md` unter „Beobachtungen“ festhalten, was man
   sieht, und die Zeile in der **Übersicht** unten nachführen (Schritte, Status, Ergebnis).
4. **Archivieren** (wenn ein Ansatz abgeschlossen ist): Videos, `best_model.zip`, `final_model.zip`,
   `config.json`, `eval/evaluations.npz` und `GEWICHTE.md` nach `archiv/<datum>_<reward>_<name>/` kopieren
   bzw. verschieben. Checkpoints und Replay-Buffer bleiben in `runs/` (zu gross für Git).

Rewards verschiedener Varianten sind **nicht vergleichbar**. Verglichen wird über Tempo
(`walk/x_velocity`), Distanz (`walk/distance_x`), Standdauer und die Videos.

## Übersicht

| Lauf | Reward | Geändert gegenüber Basis | Schritte | Status | Ergebnis | Unterlagen |
|---|---|---|---|---|---|---|
| `sac_v1` | v1 | – (Basis v1) | 9,3 Mio. | archiviert | Rennt ca. 3 m/s, lehnt nach hinten, rechter Arm steif vorne, Trippelschritte, nur 40 % der Episoden ohne Sturz | [archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md](archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md) |
| `sac_v2` | v2.0 | – (Basis v2.0) | 2,0 Mio. | archiviert, **Fehlversuch** | Steht nur in T-Pose (Median 0,01 m pro Episode). Grund: Kappung `max(0, …)` machte den Reward fast immer genau 2,00 | [archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md](archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md) |
| `sac_v3` | v2.1 | – (Basis v2.1) | 2,4 Mio. | läuft, **hat aufgeholt** | Geht aufrecht und stabil: 100 % ohne Sturz, Ø 16,3 m in 20 s (ca. 0,81 m/s), Neigung 4° | [runs/sac_v3/GEWICHTE.md](runs/sac_v3/GEWICHTE.md) |
| `sac_v3a` | v2.1 | `w_arm=0.15`, `w_air=5`, `w_slip=0.1` | 2,5 Mio. | archiviert, gestoppt | Steht stabil (100 % ohne Sturz), trippelt nur mit ca. 0,16 m/s | [archiv/2026-11-14_reward_v2.1a_sac_v3a/GEWICHTE.md](archiv/2026-11-14_reward_v2.1a_sac_v3a/GEWICHTE.md) |
| `sac_v3c` | v2.1 | `w_upright=2`, `w_air=15` | 0,95 Mio. | läuft | Noch in der Fall-Phase (Sturz nach Ø 3 s), gleich weit wie `sac_v3b` bei gleicher Schrittzahl | [runs/sac_v3c/GEWICHTE.md](runs/sac_v3c/GEWICHTE.md) |
| `sac_v3d` | v2.1 | `w_upright=2`, `w_healthy=1.5` | 0,95 Mio. | läuft | Steht früh stabil (80 % ohne Sturz), Arme nach vorne, schiebt sich mit ca. 0,4 m/s vorwärts – ähnlich wie `sac_v3a` | [runs/sac_v3d/GEWICHTE.md](runs/sac_v3d/GEWICHTE.md) |
| `sac_v3e` | v2.1 | `w_upright=2`, `w_forward=5` | 0,95 Mio. | läuft | Fall-Phase: hastige Schritte, Sturz nach Ø 2,4 s, Neigung 11° | [runs/sac_v3e/GEWICHTE.md](runs/sac_v3e/GEWICHTE.md) |
| `sac_v3b` | v2.1 | `w_upright=2` | 3,5 Mio. | läuft, **bisher bester** | Geht aufrecht, Arme schwingen mit; 90 % ohne Sturz, Ø 16,2 m in 20 s (ca. 0,89 m/s, schnellster), Neigung 5° | [runs/sac_v3b/GEWICHTE.md](runs/sac_v3b/GEWICHTE.md) |

## Reward-Versionen

| Version | Kernidee | Problem |
|---|---|---|
| v1 | `2·v_x` ohne Obergrenze + Steh-Bonus 2 + schwache Aufrecht-Belohnung | Belohnt nur Tempo, nicht wie er sich bewegt → unmenschliches Rennen |
| v2.0 | Zieltempo 1,3 m/s, Haltung, Arme, Schritte, Rutschen, Glättung; `r = 2 + max(0, Summe)` | Summe fast immer negativ und auf 0 gekappt → kein Lernsignal, steht nur |
| v2.1 | wie v2.0, ohne Kappung, Strafen kleiner (`w_ctrl` 0,05, `w_smooth` 0,02, `w_angvel` 0,005), mehr Vorwärts-Bonus (`w_forward` 3, `w_healthy` 2,5) | wird mit `sac_v3` getestet |

## Learnings

Was wir aus den bisherigen Läufen gelernt haben (neueste zuerst):

| # | Learning | Belegt durch |
|---|---|---|
| 4 | **Formung nicht abschwächen.** Die Luftzeit-Belohnung macht Schritte erst lohnend. Halbiert man sie (mit Arm- und Rutsch-Strafe), bleibt er stehen: stabil stehen und den Steh-Bonus kassieren ist ein bequemes lokales Optimum. | `sac_v3a` |
| 3 | **Aufrecht-Belohnung stärker gewichten hilft.** Doppelte Aufrecht-Belohnung (`w_upright=2`) führt zum einzigen stabilen, menschenähnlichen Gehen. Wer aufrecht steht, kann stabil Schritte machen. | `sac_v3b` vs. `sac_v3` |
| 2 | **Shaping nie auf 0 kappen.** `r = Bonus + max(0, Formung)` ist fast immer konstant, dann gibt es kein Lernsignal. Strafen müssen klein genug sein, dass Vorwärtsgehen klar mehr bringt als Stehen. | `sac_v2` |
| 1 | **Nur Tempo belohnen gibt unmenschliches Rennen.** Ohne Zieltempo und Haltungs-Terme findet SAC eine schnelle, aber instabile Lösung (nach hinten lehnen, Arm steif). | `sac_v1` |
| – | Allgemein: SAC schwankt stark. Für Vergleiche immer `best_model` und mehrere Testläufe nehmen, nicht ein einzelnes Video. Nie zwei Prozesse im selben Lauf-Ordner. | alle |

## Runde 2: Varianten auf Basis von `sac_v3b` (gestartet nach dem 14.11.2026)

Ausgangslage: `w_upright=2` ist die beste Basis, er geht aber erst mit 0,7 m/s statt 1,3 m/s.
Jede Variante übernimmt `w_upright=2` und ändert **genau eine** weitere Sache. Verglichen wird
mit `sac_v3b` bei gleicher Schrittzahl (alle starten frisch, also z. B. bei 2,5 Mio.).

| Lauf | Änderung zu `sac_v3b` | Frage | Grundlage |
|---|---|---|---|
| `sac_v3c` | `w_air` 10 → **15** | Macht er mit stärker belohnten Schritten längere Schritte und wird dadurch schneller? | Gegenteil von `sac_v3a` (Learning 4) |
| `sac_v3d` | `w_healthy` 2,5 → **1,5** | Lernt er schneller zu gehen, wenn Stehen weniger einbringt? Risiko: stürzt öfter. | Steh-Optimum aus Learning 4 |
| `sac_v3e` | `w_forward` 3 → **5** | Wird er mit stärkerem Zug nach vorne schneller, ohne die Haltung zu verlieren? Risiko: Rückfall Richtung `sac_v1`. | Tempo ist die grösste Lücke |

Startbefehle (je ein eigenes Terminal):

```bash
caffeinate -i python train.py --name sac_v3c --steps 1000000000 --reward w_upright=2,w_air=15 --note "Runde 2: wie v3b, Luftzeit-Belohnung 15 statt 10"
caffeinate -i python train.py --name sac_v3d --steps 1000000000 --reward w_upright=2,w_healthy=1.5 --note "Runde 2: wie v3b, Steh-Bonus 1.5 statt 2.5"
caffeinate -i python train.py --name sac_v3e --steps 1000000000 --reward w_upright=2,w_forward=5 --note "Runde 2: wie v3b, Vorwaerts-Belohnung 5 statt 3"
```

Auswertung bei ca. 2,5 Mio. Schritten mit derselben Messung wie oben (Tempo, ohne Sturz,
Distanz, Neigung, Bilder) gegen `sac_v3b` bei 2,5 Mio.

## Runde 1: Varianten von v2.1

Drei Läufe parallel (je 1 CPU-Kern, je bis ca. 1 GB RAM), pro Variante **eine** Idee:

| Lauf | Frage | Erwartung |
|---|---|---|
| `sac_v3` | Lernt er mit v2.1 überhaupt zu gehen? | Tempo steigt Richtung 1,3 m/s |
| `sac_v3a` | Bremsen die vielen Zusatzterme (Arme, Luftzeit, Rutschen) das Lernen? Diese drei sind hier halbiert. | Lernt schneller zu gehen, eventuell etwas unschöner |
| `sac_v3b` | Geht er mit doppelt so starker Aufrecht-Belohnung aufrechter, ohne langsamer zu lernen? | Aufrechter Oberkörper, eventuell langsameres Lernen |

Startbefehle (jeweils in einem eigenen Terminal, im Ordner `robowalker/` mit aktivierter `.venv`):

```bash
caffeinate -i python train.py --name sac_v3a --steps 1000000000 --reward w_arm=0.15,w_air=5,w_slip=0.1 --note "v2.1, Formungs-Terme Arme/Luftzeit/Rutschen halbiert"
caffeinate -i python train.py --name sac_v3b --steps 1000000000 --reward w_upright=2 --note "v2.1, Aufrecht-Belohnung verdoppelt"
```

Auswertung nach ca. 3 Mio. Schritten: Videos bei gleichem Schritt nebeneinander anschauen,
in TensorBoard `walk/x_velocity` und `walk/distance_x` vergleichen. Die beste Variante
weiterlaufen lassen, die anderen archivieren.

## Vergleich 14.11.2026 (ca. 1,6–2,1 Mio. Schritte)

Gemessen mit `best_model`, je 10 Testläufe à max. 20 s, deterministische Policy.

| | `sac_v1` (v1, 9,3 Mio.) | `sac_v3` | `sac_v3a` | `sac_v3b` |
|---|---|---|---|---|
| Tempo | **ca. 3,4 m/s** | 0,65 m/s | 0,08 m/s | 0,58 m/s |
| Ohne Sturz | ca. 40 % | 0 % | 70 % | **90 %** |
| Distanz Ø in 20 s | am weitesten | 1,9 m | 1,2 m | 10,6 m |
| Oberkörper-Neigung | stark nach hinten | 8° | 5° | **5°** |
| Gangbild | Rennen/Rutschen, Arm steif vorne | Fallen nach vorne | Stehen, Arme vorne | **Gehen, Arme locker, abwechselnde Schritte** |

Fazit: `sac_v1` ist am schnellsten, aber unmenschlich und instabil. `sac_v3b` ist bisher
der einzige Lauf, der menschenähnlich und stabil geht, aber noch langsam. Eine stärkere
Aufrecht-Belohnung hilft also: Wer aufrecht steht, kann auch stabil Schritte machen.
Nächster Schritt: `sac_v3b` weitertrainieren und danach das Zieltempo schrittweise erhöhen
(siehe unten).

## Vergleich 14.11.2026, später (ca. 1,9–2,5 Mio. Schritte)

Gleiche Messung wie oben (`best_model`, 10 Testläufe à max. 20 s). In Klammern der Wert vom ersten Vergleich.

| | `sac_v3` (1,9 Mio.) | `sac_v3a` (2,5 Mio.) | `sac_v3b` (2,5 Mio.) |
|---|---|---|---|
| Tempo | 0,57 m/s (0,65) | 0,16 m/s (0,08) | **0,69 m/s** (0,58) |
| Ohne Sturz | 0 % (0 %) | **100 %** (70 %) | **100 %** (90 %) |
| Dauer bis Sturz Ø | 6,7 s (2,8 s) | 20 s | 20 s |
| Distanz Ø in 20 s | 3,9 m (1,9) | 3,3 m (1,2) | **13,8 m** (10,6) |
| Oberkörper-Neigung | 7° | 5° | **4°** |
| Gangbild | geht aufrecht, fällt aber noch | steht, Knie gebeugt, trippelt | **geht gleichmässig, Arme schwingen mit** |

Fazit: Alle drei sind besser geworden. `sac_v3b` bleibt klar vorne und wird stetig schneller
(+20 % Tempo), schwankt im Training aber noch stark (Videos bei 2,2 und 2,4 Mio. zeigen frühe
Stürze, das `best_model` ist trotzdem stabil). Das „Wunder“ ist am ehesten bei `sac_v3` in Sicht:
er hält sich mehr als doppelt so lange und geht statt zu fallen, liegt aber 0,5 Mio. Schritte
zurück. `sac_v3a` ist stabil, kommt vom Stehen aber kaum weg.

## Vergleich 15.11.2026 (Runde 1 bei 2,4–3,5 Mio., Runde 2 bei 0,95 Mio.)

Gleiche Messung (`best_model`, 10 Testläufe à max. 20 s).

| | `sac_v3` (2,4 Mio.) | `sac_v3b` (3,5 Mio.) | `sac_v3c` (0,95 Mio.) | `sac_v3d` (0,95 Mio.) | `sac_v3e` (0,95 Mio.) |
|---|---|---|---|---|---|
| Tempo | 0,81 m/s | **0,89 m/s** | 0,19 m/s | 0,41 m/s | 0,68 m/s |
| Ohne Sturz | **100 %** | 90 % | 0 % | 80 % | 0 % |
| Dauer bis Sturz Ø | 20 s | 18,2 s | 3,1 s | 17,5 s | 2,4 s |
| Distanz Ø in 20 s | **16,3 m** | 16,2 m | 0,6 m | 7,1 m | 1,6 m |
| Neigung | **4°** | 5° | 8° | 5° | 11° |
| Gangbild | geht aufrecht, Arme leicht angewinkelt | geht mit längeren Schritten, Arme schwingen | fällt nach wenigen Schritten | steht/schiebt, Arme nach vorne | hastige Schritte, fällt |

Zum fairen Vergleich der Runde 2: `sac_v3` und `sac_v3b` hielten sich bei 0,95 Mio. Schritten
in der Evaluation ebenfalls nur ca. 90 Schritte (1,8 s). `sac_v3c` (ca. 120) und `sac_v3e`
(ca. 100) liegen also **im Plan**, die Fall-Phase ist normal. `sac_v3d` hat schon früh
stabiles Stehen gelernt (Ø 530 Schritte), genau wie damals `sac_v3a`. Das ist ein Warnsignal
für das Steh-Optimum, obwohl er bereits etwas vorwärts kommt.

Fazit:
- **`sac_v3`** ist das „Wunder“: von 0 % auf 100 % ohne Sturz und fast so schnell wie `sac_v3b`.
  Die doppelte Aufrecht-Belohnung beschleunigt also vor allem den Anfang, das Endergebnis ist ähnlich.
- **`sac_v3b`** bleibt der schnellste (+29 % seit gestern), ist aber noch weit von 1,3 m/s entfernt.
- **Runde 2** ist noch zu früh für ein Urteil. Nächster Vergleich bei ca. 2,5 Mio. Schritten.

**Achtung Trainingstempo:** Vom 14.11. ca. 17:30 bis 15.11. ca. 14:00 schaffte jeder Lauf nur
ca. 20'000–25'000 Schritte pro Stunde (vorher ca. 400'000 bei 3 Läufen). Der Mac schlief nicht.
Sehr wahrscheinliche Ursache: drei offene `watch.py`-Fenster (MuJoCo-Viewer) zusätzlich zu
fünf Trainings. Seit sie geschlossen sind, sind es wieder ca. 110'000 pro Lauf und Stunde.
Darum: Viewer nur kurz zum Anschauen öffnen.

## Plan: schneller werden, ohne die Haltung zu verlieren

Das Zieltempo `v_target` ist 1,3 m/s, `sac_v3b` erreicht erst ca. 0,9 m/s. Er hat also noch
Luft nach oben und soll vorerst weiterlaufen. Sobald er stabil um 1,2–1,3 m/s geht, wird
das Zieltempo stufenweise erhöht. Jede Stufe ist ein neuer Lauf, der mit den Gewichten des
vorherigen startet (`--init-from`), z. B.:

```bash
caffeinate -i python train.py --name sac_v3b_v2 --init-from runs/sac_v3b --reward w_upright=2,v_target=2.0 --note "Stufe 2: Zieltempo 2,0 m/s"
caffeinate -i python train.py --name sac_v3b_v3 --init-from runs/sac_v3b_v2 --reward w_upright=2,v_target=3.0,w_flight=0 --note "Stufe 3: Rennen, Flugphase erlaubt"
```

Ab etwa 2 m/s gehört eine Flugphase (beide Füsse in der Luft) zum menschlichen Rennen,
darum wird `w_flight` dort auf 0 gesetzt.

## Startprotokoll (automatisch von train.py)

| Gestartet | Lauf | Abweichungen | Szene | Weitertrainiert von | Beschreibung | Gewichte |
|---|---|---|---|---|---|---|
| 13.11.2026 12:28 | `sac_v1` | Reward v1 | flat | - | Basis Reward v1 (nachgetragen) | [archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md](archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md) |
| 14.11.2026 07:59 | `sac_v2` | Reward v2.0 | flat | - | Basis Reward v2.0 (nachgetragen) | [archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md](archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md) |
| 14.11.2026 10:22 | `sac_v3` | Standard v2.1 | flat | - | Basis Reward v2.1 (nachgetragen) | [runs/sac_v3/GEWICHTE.md](runs/sac_v3/GEWICHTE.md) |
| 14.11.2026 10:30 | `sac_v3a` | w_arm=0.15, w_air=5, w_slip=0.1 | flat | - | v2.1, Formungs-Terme Arme/Luftzeit/Rutschen halbiert | [runs/sac_v3a/GEWICHTE.md](runs/sac_v3a/GEWICHTE.md) |
| 14.11.2026 10:31 | `sac_v3b` | w_upright=2 | flat | - | v2.1, Aufrecht-Belohnung verdoppelt | [runs/sac_v3b/GEWICHTE.md](runs/sac_v3b/GEWICHTE.md) |
| 14.11.2026 16:18 | `sac_v3c` | w_upright=2, w_air=15 | flat | - | Runde 2: wie v3b, Luftzeit-Belohnung 15 statt 10 | [runs/sac_v3c/GEWICHTE.md](runs/sac_v3c/GEWICHTE.md) |
| 14.11.2026 16:18 | `sac_v3d` | w_healthy=1.5, w_upright=2 | flat | - | Runde 2: wie v3b, Steh-Bonus 1.5 statt 2.5 | [runs/sac_v3d/GEWICHTE.md](runs/sac_v3d/GEWICHTE.md) |
| 14.11.2026 16:19 | `sac_v3e` | w_forward=5, w_upright=2 | flat | - | Runde 2: wie v3b, Vorwaerts-Belohnung 5 statt 3 | [runs/sac_v3e/GEWICHTE.md](runs/sac_v3e/GEWICHTE.md) |
