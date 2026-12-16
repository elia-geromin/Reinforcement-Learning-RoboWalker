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
   bzw. verschieben. Danach den ganzen Ordner `runs/<name>/` nach `runs_archiv/<name>/` verschieben
   (Checkpoints, Replay-Buffer, Logs; zu gross für Git, wird nicht versioniert). So enthält `runs/` nur laufende Trainings.

Rewards verschiedener Varianten sind **nicht vergleichbar**. Verglichen wird über Tempo
(`walk/x_velocity`), Distanz (`walk/distance_x`), Standdauer und die Videos.

## Übersicht

| Lauf | Reward | Geändert gegenüber Basis | Schritte | Status | Ergebnis | Unterlagen |
|---|---|---|---|---|---|---|
| `sac_v1` | v1 | – (Basis v1) | 9,3 Mio. | archiviert | Rennt ca. 3 m/s, lehnt nach hinten, rechter Arm steif vorne, Trippelschritte, nur 40 % der Episoden ohne Sturz | [archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md](archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md) |
| `sac_v2` | v2.0 | – (Basis v2.0) | 2,0 Mio. | archiviert, **Fehlversuch** | Steht nur in T-Pose (Median 0,01 m pro Episode). Grund: Kappung `max(0, …)` machte den Reward fast immer genau 2,00 | [archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md](archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md) |
| `sac_v3` | v2.1 | – (Basis v2.1) | 12,4 Mio. | archiviert, gestoppt 16.11. | Bester Stand bei 9 Mio.: 1,29 m/s, 90 % ohne Sturz. Danach **wieder schlechter**: steht am Schluss meist (final 0,01 m/s) | [archiv/2026-11-16_reward_v2.1_sac_v3/GEWICHTE.md](archiv/2026-11-16_reward_v2.1_sac_v3/GEWICHTE.md) |
| `sac_v3a` | v2.1 | `w_arm=0.15`, `w_air=5`, `w_slip=0.1` | 2,5 Mio. | archiviert, gestoppt | Steht stabil (100 % ohne Sturz), trippelt nur mit ca. 0,16 m/s | [archiv/2026-11-14_reward_v2.1a_sac_v3a/GEWICHTE.md](archiv/2026-11-14_reward_v2.1a_sac_v3a/GEWICHTE.md) |
| `sac_v3c` | v2.1 | `w_upright=2`, `w_air=15` | 16,1 Mio. | archiviert, gestoppt 16.11. | **Reward Hacking:** steht lange im Ausfallschritt, erst spät 0,75 m/s (90 % ohne Sturz), klar langsamster der Runde 2 | [archiv/2026-11-16_reward_v2.1c_sac_v3c/GEWICHTE.md](archiv/2026-11-16_reward_v2.1c_sac_v3c/GEWICHTE.md) |
| `sac_v3d` | v2.1 | `w_upright=2`, `w_healthy=1.5` | 37,3 Mio. | archiviert, gestoppt 18.11. | best_model (12,25 Mio.): 1,33 m/s, 100 % ohne Sturz, Ø 26,6 m in 20 s. Danach 25 Mio. Schritte Plateau, deterministisch unzuverlässig (final 0,22 m/s, 50 % ohne Sturz) | [archiv/2026-11-18_reward_v2.1d_sac_v3d/GEWICHTE.md](archiv/2026-11-18_reward_v2.1d_sac_v3d/GEWICHTE.md) |
| `sac_v3e` | v2.1 | `w_upright=2`, `w_forward=5` | 50,2 Mio. | beendet 20.11., **schnellster auf flachem Boden** | latest (37,2 Mio.): 1,44 m/s, 100 % ohne Sturz, Ø 28,7 m in 20 s; bei 50,2 Mio. 1,53 m/s. Trippelt mit fast gestreckten Knien; ab ca. 25 Mio. in der Eval leicht fallend | [runs/sac_v3e/GEWICHTE.md](runs/sac_v3e/GEWICHTE.md) |
| `sac_v3b` | v2.1 | `w_upright=2` | 40,8 Mio. | archiviert, gestoppt 18.11. | best_model (19,7 Mio.): 1,26 m/s, 100 % ohne Sturz, Ø 25,3 m. Danach Plateau, final steht nur noch (0,02 m/s) | [archiv/2026-11-18_reward_v2.1b_sac_v3b/GEWICHTE.md](archiv/2026-11-18_reward_v2.1b_sac_v3b/GEWICHTE.md) |
| `sac_v3f` | v2.1 | `w_upright=2`, `w_healthy=2` | 34,0 Mio. | beendet 20.11. | best_model (20,6 Mio.): 1,26 m/s, 90 % ohne Sturz; beugt ein Knie deutlich (rechts 26°). Bei 34 Mio. schwächer: 1,12 m/s, 60 % ohne Sturz | [runs/sac_v3f/GEWICHTE.md](runs/sac_v3f/GEWICHTE.md) |
| `sac_v3g` | v2.1 | `w_upright=2`, `w_healthy=2`, `w_knee=1` | 20,9 Mio. | archiviert, gestoppt 18.11. | Knie-Term wirkt nicht (`r_knee` ≈ 0,01, Knie gestreckt). best_model (8,7 Mio.): 1,28 m/s, 70 % ohne Sturz; latest 0,66 m/s, dreht vom Kurs ab | [archiv/2026-11-18_reward_v2.1g_sac_v3g/GEWICHTE.md](archiv/2026-11-18_reward_v2.1g_sac_v3g/GEWICHTE.md) |
| `sac_v4a`, `sac_v4b` | v2.1 + Höhenkarte | Runde 4: Zufallsgelände mit Lehrplan | 10,5 / 10,6 Mio. | beendet 20.11. | Allrounder 57 bzw. 52 (blinder `sac_v3e`: 40); Treppe und Rampe schafft keiner | [runs/sac_v4a/GEWICHTE.md](runs/sac_v4a/GEWICHTE.md) |
| `sac_v5o`, `a`, `b`, `c` | v2.1 + Höhenkarte | Runde 5: ab v4a, ohne Replay-Buffer | je ca. 0,95 Mio. | gestoppt, **Fehlversuch** | Alle vier beim Freigeben des Actors eingebrochen (Learning 10) | [runs/sac_v5o/GEWICHTE.md](runs/sac_v5o/GEWICHTE.md) |
| `sac_v6o`, `a`, `b`, `c` | v2.1 + Höhenkarte | Runde 6: wie Runde 5, mit Replay-Buffer | je ca. 6,8 Mio. | gestoppt 09.12. | Allrounder best 55–57, alle Bestwerte vor 0,35 Mio. (Learning 11) | [runs/sac_v6b/GEWICHTE.md](runs/sac_v6b/GEWICHTE.md) |
| `sac_v7a`, `sac_v7b` | v2.1 + Höhenkarte | Runde 7: ab v6b, Schutz gegen Q-Divergenz | 5,7 / 5,75 Mio. | gestoppt 09.12. | `sac_v7b` best (0,33 Mio.) ist der **beste SAC-Allrounder**: 61 (5 Versuche), 59 (20 Versuche) | [runs/sac_v7b/GEWICHTE.md](runs/sac_v7b/GEWICHTE.md) |
| `sac_v8a`, `sac_v8b` | v2.1 + Höhenkarte | Runde 8: ab v7b, Hindernis-Übung 30 % / 50 % | 0,36 / 0,71 Mio. | beendet 11.12. (Notbremse), **Ziel verfehlt** | Keine Verbesserung an Treppe (10) und Parcours (33–36), danach eingebrochen (Learning 17) | [runs/sac_v8b/GEWICHTE.md](runs/sac_v8b/GEWICHTE.md) |
| `ppo_mensch_c` | Imitation | siehe „Menschlicher Gang“ | 15 Mio. | fertig, **bester menschlicher Gang** | best (10,7 Mio.): 1,19 m/s, 100 % ohne Sturz (60 Versuche), 2,0 Schritte/s à 0,60 m, Knie 57° | [runs/ppo_mensch_c/GEWICHTE.md](runs/ppo_mensch_c/GEWICHTE.md) |
| `ppo_mensch_a`, `ppo_mensch_b` | Imitation | siehe „Menschlicher Gang“ | je 15 Mio. | fertig | best: gleicher Gang, aber 10 % bzw. 15 % Stürze beim Anlaufen | [runs/ppo_mensch_a/GEWICHTE.md](runs/ppo_mensch_a/GEWICHTE.md) |
| `ppo_mensch_q` | Imitation + Gelände | siehe „Menschlicher Gang auf schwierigem Gelände“ | best 6,0 Mio. | fertig, **bester Gelände-Bot** | Ziel ohne Sturz: Steine 97 %, Rampe 99 %, Treppe 81 %, Parcours 86 %; Gang flach etwas weniger natürlich als c | [runs/ppo_mensch_q/GEWICHTE.md](runs/ppo_mensch_q/GEWICHTE.md) |
| `ppo_mensch_d` bis `p`, `r` | Imitation + Gelände | siehe dort | – | beendet 16.12. | Zwischenstufen und Kontrollen auf dem Weg zu q | [runs/ppo_mensch_n/GEWICHTE.md](runs/ppo_mensch_n/GEWICHTE.md) |

## Reward-Versionen

| Version | Kernidee | Problem |
|---|---|---|
| v1 | `2·v_x` ohne Obergrenze + Steh-Bonus 2 + schwache Aufrecht-Belohnung | Belohnt nur Tempo, nicht wie er sich bewegt → unmenschliches Rennen |
| v2.0 | Zieltempo 1,3 m/s, Haltung, Arme, Schritte, Rutschen, Glättung; `r = 2 + max(0, Summe)` | Summe fast immer negativ und auf 0 gekappt → kein Lernsignal, steht nur |
| v2.1 | wie v2.0, ohne Kappung, Strafen kleiner (`w_ctrl` 0,05, `w_smooth` 0,02, `w_angvel` 0,005), mehr Vorwärts-Bonus (`w_forward` 3, `w_healthy` 2,5) | Basis aller SAC-Läufe ab `sac_v3`. Stabil und schnell, aber Trippeln mit gestreckten Knien (Learning 7) |

## Learnings

Was wir aus den bisherigen Läufen gelernt haben (neueste zuerst):

| # | Learning | Belegt durch |
|---|---|---|
| 17 | **Ein ruhiger Critic heisst nicht, dass der Bot noch geht.** Der Wächter sicherte bei v8a und v8b Stände, auf denen der Bot schon umfiel, und sprang fünfmal dorthin zurück. Eine Sicherung muss auch die Eval bestehen. | Runde 8, `sac_v8a/b` |
| 14 | **Menschlich gehen lernt er durch Vormachen, nicht durch Einzel-Belohnungen.** Mit Referenzbewegung, Schrittuhr, PD-Regler und PPO (16 Umgebungen) geht er nach ca. 10 Minuten mit 2 Schritten/s und gebeugten Knien. Stürze gibt es auf flachem Boden fast nur in den ersten rund 4 s nach dem Start aus dem Stand; Training mit Stössen und wechselnder Reibung (`ppo_mensch_c`) ergab den einzigen Stand ohne Sturz. Der letzte Stand ist in allen drei Läufen schlechter als `best_model`. | `ppo_mensch_a/b/c` |
| 10 | **Ohne Replay-Buffer nicht feintunen, auch nicht mit langem Einfrieren.** Nach 300'000 Schritten mit eingefrorenem Actor divergierten beim Freigeben die Q-Werte in allen vier Läufen (Critic-Fehler ×1'000 und mehr), und die Bots fielen von 12–15 s auf unter 2 s pro Versuch. Der Critic kennt dann nur die Aktionen der alten Policy. | Runde 5, `sac_v5o/a/b/c` |
| 8 | **Feintuning ist empfindlich.** Mit Zufallsdaten, voller Lernrate oder zu schwerem Einstieg ist ein guter Bot in wenigen tausend Schritten verdorben. | Runde 4, Fehlstart |
| 9 | **Der Replay-Buffer ist Teil des Lernstands.** Fortsetzen ohne ihn liess alle vier Mac-Läufe kurz nach Lernbeginn umfallen. | Bewertung 20.11. |
| 7 | **Schnell und stabil heisst nicht natürlich.** Alle guten Läufe gehen mit durchgestreckten Knien (Bewegungsumfang 1–12° statt ca. 60° beim Menschen) und trippeln mit 5–9 Schritten/s à 14–23 cm. Gestreckte Beine sind für sie günstig: Das Gewicht hängt am Gelenkanschlag des Knies, ohne Motorkraft (`w_ctrl`), und der Torso bleibt hoch und ruhig (`w_upright`). Kein Term belohnt Kniebeugung, und die Strafe für zu kurze Schritte (`w_air`, untere Grenze −0,1) ist mit ca. −0,1 pro Schritt zu schwach. Neu: optionaler Knie-Term `w_knee`. | Gangmessung 17.11. |
| 6 | **Läufe können wieder schlechter werden.** `sac_v3` war bei 4–9 Mio. Schritten am besten (1,29 m/s) und stand bei 12,4 Mio. meist nur noch. Darum immer `best_model` sichern und einen Lauf stoppen, wenn die Distanz über mehrere Millionen Schritte sinkt. Mit `w_upright=2` blieb das Gehen in allen Läufen dauerhaft. | `sac_v3` |
| 5 | **Zu viel Luftzeit-Belohnung führt zu Reward Hacking.** Mit `w_air=15` steht er lieber im Ausfallschritt (ein Fuss lange in der Luft) als echte Schritte zu riskieren und ist nach 16 Mio. Schritten der langsamste Lauf. Zusammen mit Learning 4: `w_air=10` liegt in einem guten Bereich, beide Richtungen schaden. | `sac_v3c` |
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

## Vergleich 16.11.2026 (Runde 2 bei 16 Mio.; `sac_v3` und `sac_v3c` danach gestoppt)

Gleiche Messung (10 Testläufe à max. 20 s, deterministisch, Seeds 0–9), dazu der Durchschnitt
der Training-Episoden (mit Erkundungsrauschen) über die letzten 2 Mio. Schritte.

| | `sac_v3` | `sac_v3b` | `sac_v3c` | `sac_v3d` | `sac_v3e` |
|---|---|---|---|---|---|
| Schritte gesamt | 12,4 Mio. | 18,6 Mio. | 16,1 Mio. | 16,1 Mio. | 16,2 Mio. |
| best_model von | 8,95 Mio. | 11,6 Mio. | 16,1 Mio. | 12,25 Mio. | 15,7 Mio. |
| Tempo | 1,29 m/s | 1,25 m/s | 0,75 m/s | **1,33 m/s** | 1,09 m/s |
| Ohne Sturz | 90 % | **100 %** | 90 % | **100 %** | **100 %** |
| Distanz Ø in 20 s | 23,3 m | 25,0 m | 13,6 m | **26,6 m** | 21,7 m |
| Neigung | 6° | 4° | 4° | **3°** | 4° |
| Training: Distanz Ø | 5,3 m ↓ | 12,6 m ↑ | 2,7 m | **13,7 m** ↑ | 10,5 m ↕ |
| Training: volle 20 s | 55 % | **71 %** | 60 % | 53 % | 52 % |
| aktueller Stand | final_model steht still (0,01 m/s) | geht | Ausfallschritt, steht | geht | geht oder steht |

Entscheid:
- **`sac_v3` gestoppt und archiviert.** Er war bei 4–9 Mio. Schritten am besten und baut seither ab (Learning 6). Das gute best_model ist gesichert.
- **`sac_v3c` gestoppt und archiviert.** Nach 16 Mio. Schritten klar der langsamste, steht lange im Ausfallschritt (Learning 5).
- **`sac_v3b`, `sac_v3d`, `sac_v3e` laufen weiter.** Alle drei erreichen mit dem best_model 100 % ohne Sturz. `sac_v3d` ist am schnellsten (Zieltempo 1,3 m/s erreicht), `sac_v3b` im Training am stabilsten und wird stetig besser.
- Ergebnis Runde 2: Den Steh-Bonus senken (`sac_v3d`) bringt Tempo, ohne die Haltung zu verlieren. Mehr Vorwärts-Belohnung (`sac_v3e`) bringt dagegen nichts zusätzlich.

Hinweis: Ein einzelnes Fortschritts-Video ist kein gutes Mass. Die Policies sind bimodal, je nach Stand gehen sie 12 m in 10 s oder bleiben stehen. Massgebend sind die Messung oben und die Training-Episoden.

## Gangmessung 17.11.2026: Warum `sac_v3b` und `sac_v3d` so gut abschneiden

Gemessen mit `best_model`, 3 Episoden à 20 s, deterministisch. Reward-Anteile Ø pro Schritt.

| | `sac_v3b` | `sac_v3d` | `sac_v3e` | `sac_v3` (Archiv) | Mensch, Gehen 1,3 m/s |
|---|---|---|---|---|---|
| Tempo | 1,25 m/s | 1,33 m/s | 1,36 m/s | 1,28 m/s | 1,3 m/s |
| Schritte pro s | 5,5 | 8,1 | 9,4 | 6,6 | ca. 1,9 |
| Schrittlänge | 0,23 m | 0,16 m | 0,14 m | 0,19 m | ca. 0,7 m |
| Knie-Bewegungsumfang (l / r) | 1° / 1° | 1° / 9° | 6° / 12° | 1° / 1° | ca. 60° |
| Flugphase (beide Füsse in der Luft) | 13 % | 24 % | 22 % | 28 % | 0 % |
| `r_forward` | +3,70 | +3,78 | +6,28 | +3,74 | |
| `r_upright` | +1,86 | +1,93 | +1,89 | +0,91 | |
| `r_healthy` | +2,50 | +1,50 | +2,50 | +2,50 | |
| `r_air` (Schrittlänge) | −0,06 | −0,13 | −0,15 | −0,09 | |
| `c_ctrl` (Energie) | −0,42 | −0,48 | −0,44 | −0,39 | |

Im Bild (Seitenansicht): Beide Beine bleiben gestreckt wie Stelzen, die Füsse stehen
schräg auf der Kante, der Vortrieb kommt aus Fussgelenk und Hüfte.

**Warum sie trotzdem so gut abschneiden:**
- **`w_upright=2` (b und d):** Der Aufrecht-Term bringt bei beiden fast das Maximum (1,9 von 2). Ein ruhiger, senkrechter Torso ist die beste Grundlage für Gleichgewicht. Darum lernten b und d früher stabil zu gehen und bauten später nicht ab wie `sac_v3` (dort nur 0,9 von 1).
- **Gestreckte Knie sind „billig“:** Das Gewicht ruht auf dem Gelenkanschlag, das kostet keine Motorkraft. Kurze, schnelle Schritte halten den Schwerpunkt immer über den Füssen, also kaum Sturzrisiko.
- **`w_healthy=1.5` (d):** Stehen bringt weniger, darum lohnt sich Tempo relativ mehr. d ist schneller als b, aber trippelt noch kürzer (8 statt 5,5 Schritte/s) und fällt im Training öfter.
- **Die Messgrösse belohnt genau das:** Tempo, Sturzfreiheit und Neigung werden gemessen, die Natürlichkeit des Gangs nicht.

## Runde 3: Hybrid aus `sac_v3b` und `sac_v3d`, mit und ohne Knie-Belohnung (ab 17.11.2026)

`sac_v3d` ist `sac_v3b` mit tieferem Steh-Bonus (2,5 → 1,5). b ist stabiler, d schneller.
Der Hybrid nimmt den Steh-Bonus genau dazwischen. Die zweite Variante ergänzt den neuen
Knie-Term (siehe `README.md`, Reward-Tabelle), um vom Stelzengang wegzukommen.

| Lauf | Änderung gegenüber v2.1 | Frage | Erwartung |
|---|---|---|---|
| `sac_v3f` | `w_upright=2`, `w_healthy=2` | Bekommt der Hybrid die Stabilität von b und das Tempo von d? | zwischen b und d, eher stabil |
| `sac_v3g` | `w_upright=2`, `w_healthy=2`, **`w_knee=1`** | Beugt er mit Knie-Belohnung die Knie im Schwung und macht längere, natürlichere Schritte? Vergleich mit `sac_v3f` (genau eine Änderung). | Knie-Umfang deutlich über 12°, weniger Schritte pro s; lernt evtl. etwas später |

`w_knee=1`: Bei menschenähnlichem Gehen (ein Bein ca. 40 % der Zeit im Schwung, Knie ca. 60°)
bringt der Term etwa +0,4 pro Schritt, also deutlich weniger als `r_forward` (ca. 3,9). Er
zählt nur mit Vorwärtstempo (`min(v_x/1,3, 1)`), damit nicht Stehen mit angezogenem Bein
belohnt wird (vgl. Reward Hacking bei `sac_v3c`).

Startbefehle (je ein eigenes Terminal, im Ordner `robowalker/` mit aktivierter `.venv`):

```bash
caffeinate -i python train.py --name sac_v3f --steps 1000000000 --reward w_upright=2,w_healthy=2 --note "Runde 3: Hybrid v3b/v3d, Steh-Bonus 2.0"
caffeinate -i python train.py --name sac_v3g --steps 1000000000 --reward w_upright=2,w_healthy=2,w_knee=1 --note "Runde 3: Hybrid + Knie-Belohnung im Schwung"
```

Auswertung: neben Tempo/Sturz/Neigung auch **Knie-Bewegungsumfang, Schritte pro s und
Schrittlänge** messen (wie in der Gangmessung oben), bei ca. 4 und 8 Mio. Schritten.

## Vergleich 18.11.2026 (Runde 2 bei 37–40 Mio., Runde 3 bei 21 Mio.)

Standardmessung (10 Episoden à 20 s, deterministisch, Seeds 0–9) für `best_model` **und**
`latest_model`; Gang mit 3 Episoden wie in der Gangmessung vom 17.11.

| Lauf | Modell | Tempo | ohne Sturz | Ø Distanz | Neigung | Schritte/s | Schrittlänge | Knie-Umfang l / r |
|---|---|---|---|---|---|---|---|---|
| `sac_v3b` | best 19,7 M | 1,26 m/s | 100 % | 25,3 m | 4° | 5,7 | 0,22 m | 1° / 1° |
| `sac_v3b` | latest 39,6 M | 1,27 m/s | 80 % | 20,6 m | 9° | 6,2 | 0,21 m | 1° / 1° |
| `sac_v3d` | best 12,25 M | 1,33 m/s | 100 % | 26,6 m | 3° | 8,1 | 0,16 m | 1° / 9° |
| `sac_v3d` | latest 37,2 M | 1,30 m/s | 90 % | 23,6 m | 6° | 8,9 | 0,14 m | 1° / 1° |
| `sac_v3e` | best 16,9 M | 1,31 m/s | 100 % | 26,2 m | 4° | 6,7 | 0,20 m | 8° / 18° |
| **`sac_v3e`** | **latest 37,2 M** | **1,44 m/s** | **100 %** | **28,7 m** | 5° | 7,0 | 0,21 m | 1° / 13° |
| `sac_v3f` | best 20,6 M | 1,26 m/s | 90 % | 23,0 m | 5° | 7,5 | 0,17 m | 1° / **26°** |
| `sac_v3f` | latest 21,0 M | 1,13 m/s | 90 % | 20,4 m | 4° | 7,4 | 0,15 m | 1° / 27° |
| `sac_v3g` | best 8,7 M | 1,28 m/s | 70 % | 18,7 m | 8° | 5,6 | 0,23 m | 1° / 8° |
| `sac_v3g` | latest 20,9 M | 0,66 m/s | 80 % | 12,4 m | 5° | 5,5 | 0,08 m | 1° / 1° |

**Befunde:**
- **`sac_v3e` hat alle überholt.** Am 16.11. war er mit 1,09 m/s der langsamste der Runde 2, jetzt ist er mit 1,44 m/s der schnellste und stürzt nie. Die höhere Vorwärts-Belohnung (`w_forward=5`) brauchte länger, zahlt sich aber aus. Sein `best_model` (16,9 Mio.) ist schlechter als `latest`.
- **`sac_v3b` stagniert:** Seit ca. 12 Mio. Schritten bleibt er bei rund 1,26 m/s, `latest` stürzt sogar öfter.
- **`sac_v3d` baut ab:** Sein bestes Modell ist 25 Mio. Schritte alt, `latest` ist langsamer, stürzt öfter und nutzt das Knie nicht mehr. Wie `sac_v3` (Learning 6).
- **Hybrid `sac_v3f` liegt nicht zwischen b und d,** sondern darunter (bei vergleichbaren 21 Mio. Schritten waren b und d schon bei 100 % ohne Sturz). Dafür beugt er als einziger ein Knie deutlich (rechts 26°), allerdings ohne Knie-Belohnung und nur auf einer Seite.
- **Die Knie-Belohnung von `sac_v3g` wirkt nicht.** `r_knee` liegt bei ca. 0,01 pro Schritt (möglich wäre bis 2), die Knie bleiben gestreckt. Ein wenig Beugen bringt kaum etwas (1° ≈ 0,02), kostet aber Stabilität, und ein Sturz kostet den ganzen Steh-Bonus. Die Strategie wurde darum nie entdeckt. `latest` ist zudem stark abgefallen (0,66 m/s, `c_heading` −0,66, er dreht vom Kurs ab).
- **`best_model` ist unzuverlässig:** Die Eval nutzt nur 5 Episoden. Ihr Score springt von Eval zu Eval stark (z. B. `sac_v3b`: 6818 → 479 → 6740), darum wird manchmal ein Zufallstreffer als „bestes“ Modell gespeichert (`sac_v3e`: best schlechter als latest).

**Empfehlung:** `sac_v3d` und `sac_v3g` stoppen und archivieren (am 18.11. umgesetzt, siehe `archiv/2026-11-18_…`). `sac_v3e` weiterlaufen lassen
(wird noch besser) und als Basis für die Tempo-Stufen nehmen (siehe Plan unten). `sac_v3b`
kann gestoppt werden, sobald CPU gebraucht wird. `sac_v3f` noch bis ca. 30 Mio. beobachten.
Für natürlichere Knie reicht `w_knee=1` nicht: entweder stärker (z. B. `w_knee=3`) oder mit
`--init-from runs/sac_v3f` starten, der das Knie schon beugt.

## Szenentest 18.11.2026: Wie gut laufen die Bots auf fremdem Gelände?

`python test_bots.py --video`: aktueller Stand (`latest_model`), 5 Versuche pro Szene, max. 30 s,
deterministisch, **ohne** Feintuning. Alle Bots wurden nur auf flachem Boden trainiert.

| Bot (Stand) | flat | rough | slope | stairs | ice* | parcours |
|---|---|---|---|---|---|---|
| `sac_v3b` (39,7 Mio.) | 100 %, 39,9 m | 0 %, 1,7 m | 0 %, 3,0 m | 0 %, 2,4 m | 0 %, 0,9 m | 0 %, 4,0 m (max. 7,1 m, Balken) |
| `sac_v3e` (37,3 Mio.) | 20 %, 8,9 m | 0 %, 2,8 m | 0 %, 1,4 m | 0 %, 1,0 m | 0 %, 1,6 m | 0 %, 1,5 m (max. 5,3 m) |
| `sac_v3f` (21,1 Mio.) | 100 %, 34,6 m | 0 %, 2,0 m | 0 %, 3,0 m | 0 %, 2,3 m | 0 %, 8,1 m (max. 35 m) | 0 %, 2,6 m (max. 3,7 m) |

Werte: Anteil Versuche ohne Sturz, Ø Distanz. *Eis nach der Korrektur unten gemessen.

- **Kein Bot übersteht fremdes Gelände.** Alle fallen beim ersten Hindernis (Stein, Rampe,
  erste Stufe). Erwartbar: Die Bots sind blind, und der Stelzengang mit gestreckten Knien
  und kurzen Schritten kann keine Höhenunterschiede ausgleichen.
- **`sac_v3f` kommt auf Eis am weitesten** (ein Versuch 35 m). Er beugt als einziger ein Knie.
- **`sac_v3e` ist im aktuellen Stand instabil:** Bei 37,2 Mio. noch 100 % ohne Sturz, bei
  37,3 Mio. nur 20 %. Die Policy schwankt also stark von Stand zu Stand (vgl. `sac_v3d`).
- **Fehler gefunden und behoben:** Die Szene `ice` war bisher wirkungslos. MuJoCo nimmt bei
  einem Kontakt die höhere Reibung der beiden Geoms, also die der Füsse (0,9). Seit
  dem 18.11. hat der Eis-Boden `priority=1`, seine Reibung von 0,25 gilt jetzt.

Nächster Schritt für Gelände: Feintuning eines guten Bots mit `--scene rough` bzw. `parcours` und
`--init-from`. Robuster Gang zuerst auf leicht unebenem Boden, dann Treppe.

## Runde 4: Gelände mit Höhenkarte und Lehrplan (vorbereitet 18.11.2026)

**Ziel:** Die Bots sollen am Ende „normal“ überall gehen können: auf Steinen, Rampen, Treppen,
über Balken. Der Szenentest vom 18.11. zeigte: Die flach trainierten, blinden Bots fallen
beim ersten Hindernis. Darum drei Änderungen:

1. **Höhenkarte („Augen“):** Option `height_scan=1` ergänzt die Beobachtung um 24 Werte, die
   Geländehöhe an 8 × 3 Punkten bis 1,2 m vor dem Roboter (relativ zum Boden unter ihm). Auf
   ebenem Boden alles 0.
2. **Zufallsgelände bei jeder Episode** (Szene `terrain`, `terrain.py`): Steine, Rampen, Treppen
   hoch/runter, Balken in zufälliger Reihenfolge. Jede Episode ist eine neue Strecke, dadurch
   kann der Bot nichts auswendig lernen. Der Parcours (`parcours`) wird **nie trainiert** und
   bleibt die Prüfstrecke.
3. **Lehrplan (Curriculum):** Schwierigkeit 0..1, beginnt bei 0 (fast flach). Kommt der Bot
   weiter als 60 % von 26 m (Zieltempo × 20 s), wird es 0,05 schwerer; schafft er weniger als
   25 %, 0,05 leichter. Stand im TensorBoard unter `terrain/level`. Videos und Eval laufen
   auf fester Schwierigkeit 0,5, damit sie vergleichbar bleiben.

**Übertragen der bisherigen Bots:** Mit Höhenkarte hat das Netz 75 statt 51 Eingänge.
`--init-from` erweitert die erste Schicht automatisch; die neuen Eingänge bekommen Gewicht 0.
Geprüft: Aktionen und Q-Werte sind danach exakt gleich wie beim Original. Der Bot startet also
mit seinem ganzen Können und lernt die Höhenkarte nach und nach zu nutzen. `--init-from` nimmt
jetzt auch eine bestimmte Datei, z. B. einen Checkpoint. Das ist wichtig, weil die neuesten Stände stark
schwanken (v3e stand beim Test um 15:30 nur noch).

| Lauf | Start ab | Szene | Änderung gegenüber Vorlage | Frage |
|---|---|---|---|---|
| `sac_v4a` | `sac_v3e` Checkpoint 37,2 Mio. (1,44 m/s, 100 % ohne Sturz) | `terrain` | `height_scan=1` | Lernt der schnellste Bot mit Höhenkarte und Lehrplan Gelände? |
| `sac_v4b` | `sac_v3f` best_model 20,6 Mio. (beugt das Knie bis 26°) | `terrain` | `height_scan=1` | Hilft ein Bot, der schon das Knie beugt, für Treppen? |

`sac_v3b` wurde dafür gestoppt und archiviert. `sac_v3e` und `sac_v3f` laufen auf flachem
Boden weiter (Vergleich).

Startbefehle (je ein eigenes Terminal, im Ordner `robowalker/` mit aktivierter `.venv`):

```bash
caffeinate -i python train.py --name sac_v4a --scene terrain --init-from runs/sac_v3e/checkpoints/model_37200000_steps.zip --steps 1000000000 --reward w_upright=2,w_forward=5,height_scan=1 --note "Runde 4: Gelände + Höhenkarte, ab v3e 37,2 Mio."
caffeinate -i python train.py --name sac_v4b --scene terrain --init-from runs/sac_v3f/best_model.zip --steps 1000000000 --reward w_upright=2,w_healthy=2,height_scan=1 --note "Runde 4: Gelände + Höhenkarte, ab v3f best (Knie)"
```

### Fehlstart 18.11.2026 16:02 und Korrekturen

Die ersten Starts von `sac_v4a` und `sac_v4b` verloren ihr Können sofort: Ab Schritt 10'000 fielen
beide nach ca. 0,9 s (Ø 0,1–0,4 m pro Episode). Drei Ursachen, mit Probeläufen (je 40'000–150'000
Schritte ab v3e 37,2 Mio.) gefunden und behoben:

| Ursache | Wirkung | Korrektur |
|---|---|---|
| SAC macht in den ersten 10'000 Schritten **Zufallsaktionen** (Aufwärmphase) | Replay-Buffer enthält nur Stürze, die ersten Lernschritte zerstören das Gehen | Aufwärmen mit der **übernommenen Policy** (20'000 Schritte) |
| Volle Lernrate, Actor lernt sofort mit, Erkundungsstärke steigt von 0,11 auf 0,24 | Critic passt noch nicht (Fehler 300–1400 statt ca. 150), Actor folgt ihm in die falsche Richtung | Actor die ersten **50'000** Schritte eingefroren, Lernrate **1e-4**, Erkundungsstärke **fest** |
| Lehrplan-Stufe 0 war nicht flach (1 cm Steine, 2 cm Stufen, 2° Rampen); Geländestreifen nur 6 m breit | Stelzengang fällt schon bei Stufe 0; seitliches Abdriften (ca. 3 m in 20 s) führte über den Rand | Stufe 0 = **ganz flach**, Schritte ±0,02 statt ±0,05, Streifen **16 m** breit |

Ergebnis der Probeläufe (deterministisch, 4 Versuche à 20 s, auf flachem Boden):

| Probe | ohne Sturz | Tempo |
|---|---|---|
| Original v3e 37,2 Mio. | 100 % | 1,44 m/s |
| `sac_v4a` Fehlstart (Zufalls-Aufwärmen), im Training | – | Ø 0,4 m pro Episode |
| nur Aufwärmen mit Policy, volle Lernrate, Zufallsgelände, 40'000 Schritte | 25 % | 1,34 m/s |
| geschützt, flacher Boden, 100'000 Schritte | **100 %** | 1,40 m/s |
| geschützt, Zufallsgelände mit flacher Stufe 0 (Streifen noch 6 m breit), 150'000 Schritte | **100 %** | 1,36 m/s |

Die Schutzmassnahmen sind jetzt Standard bei `--init-from` (`--warmup-steps 20000 --actor-warmup 50000
--finetune-lr 1e-4`, Erkundung fest; `--free-ent` gibt sie frei). Die Startbefehle oben bleiben gleich,
die alten Ordner `runs/sac_v4a` und `runs/sac_v4b` müssen vor dem Neustart entfernt werden.

**Learning 8:** Feintuning ist empfindlich. Ein guter Bot ist in wenigen tausend Schritten
verdorben, wenn er mit Zufallsdaten, voller Lernrate oder zu schwerem Einstieg weiterlernt.
Darum: Aufwärmen mit der eigenen Policy, zuerst nur den Critic anpassen, vorsichtige Lernrate und
ein Lehrplan, der genau dort beginnt, wo der Bot schon sicher ist.

Auswertung: `terrain/level` im TensorBoard, `python test_bots.py --scenes terrain parcours flat`
und `mjpython race.py --scene parcours`. Erfolg = Parcours-Ziel erreicht, flach weiterhin
1,3 m/s ohne Sturz, Knie-Umfang deutlich grösser als bisher.

## Bewertung 20.11.2026 auf dem PC: Wer wird der beste Allrounder?

Ziel ab jetzt: **ein Bot, der auf allen Geländearten geht.** Test der Mac-Stände (latest, je 5 Versuche à
30 s, deterministisch; Gelände 0,25 mit 8 Versuchen):

| Bot | flach | Gelände 0,25 | Gelände 0,5 | Parcours | Verlauf (Eval) |
|---|---|---|---|---|---|
| `sac_v3e` 50,2 Mio. | 1,53 m/s, 100 % | – | 0 % | Ziel 3/5 | Höhepunkt ca. 25 Mio., seither leicht fallend |
| `sac_v4a` 10,5 Mio. | 1,39 m/s, 100 % | 62 %, 1,25 m/s | 0 % | 0/5 (Balken) | stagniert seit ca. 5 Mio. |
| `sac_v4b` 10,6 Mio. | 1,05 m/s, 80 % | 25 %, 0,94 m/s | 0 % | Ziel 2/5 | stagniert seit ca. 3 Mio. |
| `sac_v3f` 34,0 Mio. | 1,12 m/s, 60 % | – | 0 % | 0/5 | schwankt |

Auf den Einzelszenen (Steine, Rampe, Treppe 8 cm, Eis) kommt **kein** Bot weiter als ca. 3 m.
`sac_v4a` hat das meiste Potential (Höhenkarte, Gelände-Erfahrung, Gang von v3e), steckt aber fest:

1. **Eis/Reibung** kommt im Training nie vor.
2. **Ein Schwierigkeitsregler für alles:** Treppen (30 % des Geländes) halten den Lehrplan bei ca. 0,3
   (Stufen bis 4,5 cm, Balken bis 3,6 cm). Die 8-cm-Treppe oder 10-cm-Balken kommen im Training kaum vor.
3. **Stelzengang:** Füsse werden kaum angehoben (Knie-Belohnung von v3g hat das nicht gelöst).
4. **Lehrplan verlangt Tempo** (60 % von 26 m in 20 s); vorsichtiges Steigen zählt nicht als Erfolg.
5. **`best_model` wurde blind gewählt:** Eval auf Stufe 0,5, wo alle Bots zu 0 % durchkommen.

### Fortsetzen ohne Replay-Buffer: alle vier Mac-Läufe kollabiert

Die Mac-Läufe kamen über Git auf den PC (`runs/` ohne Replay-Buffer) und wurden mit `--resume`
fortgesetzt (zuerst 50'000 Schritte Sammeln mit der eigenen Policy). **Alle vier fielen kurz nach
Lernbeginn um** (Ø Episode von 17–19 s auf 3–6 s; `sac_v3e` flach von 100 % auf 0 % ohne Sturz).
Ursache: Der Critic lernt anfangs nur aus 50'000 frischen statt 1 Mio. Erfahrungen und passt sich zu stark
an (Fehler 300 -> 600–750), die Erkundungsstärke verdoppelte sich (v4a 0,12 -> 0,24), der Actor folgte.
Dasselbe geschah bei `sac_v4c`/`sac_v4d` (Start ab v3g/v3b, Actor nach 50'000 Schritten frei).
Die kaputten PC-Stände liegen in `runs_archiv/2026-11-20_pc_resume_kollaps/`, die Lauf-Ordner sind
wieder auf dem Mac-Stand.

**Learning 9:** Der Replay-Buffer ist Teil des Lernstands. Ohne ihn ist Fortsetzen fast so riskant wie
Feintuning. Darum gilt jetzt bei `--init-from` **und** bei `--resume` ohne Buffer: 100'000 Schritte mit der
eigenen Policy sammeln, Actor **300'000** Schritte eingefroren, Lernrate 1e-4, Erkundung fest.
Weitere Fehler beim Fortsetzen, behoben: `best_model.zip` wurde von der ersten Auswertung
überschrieben (Bestwert ging verloren), Monitor- und Eval-Historie begannen neu, TensorBoard-Pfad vom Mac.

## Runde 5: Allrounder (ab 20.11.2026, PC)

Alle ab `sac_v4a` (Mac-Stand 10,5 Mio., `final_model`), Gelände mit Höhenkarte, neuer Schutz, und
**Allrounder-Auswertung** (`--eval-mix`: 8 Episoden über Schwierigkeit 0..0,7 und Reibung 0,3..1,1, ohne
Stösse; bestimmt `best_model`). Je eine Änderung pro Lauf:

| Lauf | Änderung | Frage |
|---|---|---|
| `sac_v5o` | keine (Kontrolle) | Hält der längere Schutz das Können, und lernt v4a mit neuem Start weiter? |
| `sac_v5a` | `friction_min=0.25` (Reibung 0,25–1,2 pro Episode), `push_force=80` (Stösse, im Mittel alle 3 s) | Wird er robust gegen Rutschen und Störungen? |
| `sac_v5b` | `level_mix=0.3` (Episoden-Stufe zufällig 0..Lehrplan+0,3), `curr_safe=1` (Aufstieg: ohne Sturz 35 % der Zieldistanz) | Kommt der Lehrplan über 0,4 hinaus? |
| `sac_v5c` | `w_clearance=1.5` (Schwungfuss bis 8 cm über Gelände anheben) | Lernt er Stufen und Balken statt Stelzengang? |

Start: `.\start_runde5.ps1 sac_v5a` (im Ordner `robowalker`). Auswertung: `python allround.py`
(10 Prüfungen: flach, Steine, Rampe, Treppe, Eis, Parcours, Gelände 0,3/0,6, Gelände rutschig,
Stösse; Gesamtnote 0–100). Ausgangslage (latest, Mac-Stand, je 4 Versuche; Zelle = Note / ohne Sturz):

| Bot | flach | Steine | Rampe | Treppe | Eis | Parcours | Gelände 0,3 | Gelände 0,6 | rutschig | Stösse | **Gesamt** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sac_v4a` 10,5 Mio. | 100 / 100 % | 45 / 0 % | 22 / 0 % | 10 / 0 % | 52 / 0 % | 33 / 0 % | 80 / 50 % | 51 / 0 % | 81 / 0 % | 100 / 100 % | **57** |
| `sac_v4b` 10,6 Mio. | 100 / 100 % | 32 / 25 % | 14 / 0 % | 10 / 0 % | 66 / 0 % | 66 / 50 % | 43 / 25 % | 31 / 0 % | 62 / 25 % | 100 / 100 % | **52** |
| `sac_v3e` 50,2 Mio. | 100 / 100 % | 16 / 0 % | 19 / 0 % | 12 / 0 % | 29 / 25 % | 55 / 50 % | 24 / 0 % | 17 / 0 % | 31 / 0 % | 100 / 100 % | **40** |
| `sac_v3f` 34,0 Mio. | 52 / 50 % | 6 / 0 % | 10 / 0 % | 8 / 0 % | 2 / 0 % | 10 / 0 % | 11 / 0 % | 5 / 0 % | 7 / 0 % | 99 / 75 % | **21** |

Die Höhenkarte zahlt sich aus: Beide Gelände-Bots liegen klar vor den blinden. Treppe (8 cm) und
Rampe schafft noch keiner. `sac_v4b` ist näher an `sac_v4a` als der Test vom Nachmittag vermuten liess
(besser auf Eis und im Parcours) und bleibt als Kandidat im Archiv.

Erfolg = Gesamtnote deutlich über v4a, ohne auf flachem Boden schlechter zu werden. Was sich bewährt,
wird danach kombiniert.

### Ergebnis 21.11.2026: alle vier beim Freigeben des Actors eingebrochen (gestoppt bei ca. 0,95 Mio.)

Ø Versuch im Training (Dauer / Distanz) und Critic-Fehler (`train/critic_loss`, Mittel pro 100'000 Schritte):

| Lauf | 0–300k (Actor eingefroren) | 300–400k | 900k | Critic-Fehler 200k -> 900k |
|---|---|---|---|---|
| `sac_v5o` | 12 s / 13 m | 1,7 s / 0,9 m | 11,7 s / 7,8 m | 1'000 -> 900'000 |
| `sac_v5a` | 12 s / 13 m | 1,4 s / 0,8 m | 5,1 s / 2,4 m | 1'200 -> 18 Mio. |
| `sac_v5b` | 14,8 s / 17 m | 1,9 s / 1,5 m | 13 s / 2,1 m (steht nur) | 750 -> 41'000 |
| `sac_v5c` | 12 s / 13 m | 1,6 s / 0,9 m | 6,9 s / 6,2 m | 1'100 -> 96 Mio. (steigend) |

- Schon eingefroren kam der Critic-Fehler nie unter 700–1'100 (Mac-`sac_v4a`: ca. 300).
- Bei 300'000 Schritten (Actor frei, Lernrate 1e-4, Erkundung fest 0,126) explodierten die
  Q-Schätzungen sofort: `actor_loss` von ca. −100 auf −30'000 bis −300'000, Critic-Fehler ×1'000 bis ×100'000.
- Der Lehrplan fiel auf Stufe ~0. Die Eval sank von ca. 4'900 auf 80–300 und erholte sich bis 0,95 Mio.
  nur auf 800–3'300.
- `best_model.zip` ist bei allen noch die eingefrorene v4a-Policy (275'000 Schritte). Die Fragen der
  Runde (Reibung, Stösse, gemischte Stufe, Fussfreiheit) bleiben damit unbeantwortet.

**Learning 10:** Längeres Einfrieren macht Feintuning ohne den alten Replay-Buffer nicht sicherer. Der
Critic sieht 300'000 Schritte lang nur die Aktionen einer einzigen festen Policy und schätzt alle anderen
Aktionen falsch ein. Sobald der Actor frei ist, steuert er genau auf diese überschätzten Aktionen zu, und
die Q-Werte divergieren. Fortsetzen also nur **mit** dem Replay-Buffer des Ausgangslaufs (für v4a liegt er
auf dem Mac, ca. 1,1 GB). Sonst den Actor höchstens sanft freigeben (Lernrate langsam hochfahren, an die
alte Policy binden).

## Runde 6: Runde 5 nochmals, mit dem Replay-Buffer von v4a (ab 08.12.2026, Mac)

Gleiche vier Fragen wie Runde 5, gleiche Gewichte, aber Start **mit** `runs/sac_v4a/replay_buffer.npz`
(1 Mio. Erfahrungen, neue Option `--init-buffer`). Der Critic passt damit von Anfang an zu den Daten, darum
genügt ein kurzer Schutz: 5'000 Schritte Aufwärmen, Actor 50'000 Schritte eingefroren, Lernrate 1e-4,
Erkundung fest. Die alten Erfahrungen werden in ca. 1 Mio. Schritten nach und nach überschrieben.

| Lauf | wie | Änderung |
|---|---|---|
| `sac_v6o` | `sac_v5o` | keine (Kontrolle) |
| `sac_v6a` | `sac_v5a` | Reibung 0,25–1,2, Stösse 80 N |
| `sac_v6b` | `sac_v5b` | gemischte Schwierigkeit, Lehrplan zählt sicheres Ankommen |
| `sac_v6c` | `sac_v5c` | Fussfreiheit `w_clearance=1.5` (Achtung: Buffer-Rewards noch ohne diesen Term) |

Start: `./start_runde6.sh sac_v6a` (Mac, im Ordner `robowalker`; nochmals aufrufen = fortsetzen) bzw.
`.\start_runde6.ps1 sac_v6a` (PC, Buffer vorher vom Mac kopieren).
Kurztest (12'000 Schritte, Actor ab 4'000 frei, Reibung + Stösse): Critic-Fehler 440 -> 210–270, Actor
ruhig (`actor_loss` ca. −520), Eval 5'400–5'600. Ohne Buffer lag der Critic-Fehler bei 700–1'100.

Erfolg = Gesamtnote in `allround.py` deutlich über 57 (v4a), flach weiterhin 100.

**Zwischenstand 08.12., 16:10 (ca. 0,7 Mio.):** Der Einbruch beim Freigeben des Actors ist weg, aber später
kommen wiederholt kleinere Einbrüche (Lehrplan auf 0, Critic-Fehler kurz hoch). `sac_v6b` blieb stabil
(Critic 290–380), `sac_v6o` (550k) und `sac_v6c` (330k) erholen sich. **`sac_v6a` divergierte ab 500k**
(Critic-Fehler 300 -> 640'000, `actor_loss` −30'000, Episoden 1,7 s) und wurde bei 719k gestoppt;
`best_model.zip` (6'934 bei 350k) ist der brauchbare Stand, `final_model.zip` der kaputte.
Bestwerte bisher alle bei 175k–350k: v6c 7'587, v6b 7'380, v6a 6'934, v6o 6'760.
Nächste Idee: SAC gegen Q-Divergenz absichern (kleinere Critic-Lernrate, Gradient Clipping, Abbruch bei
davonlaufendem Critic-Fehler).

### Ergebnis 09.12.2026: gestoppt bei ca. 6,8 Mio., kein Lauf über seinen frühen Bestwert hinaus

Zwischen 1 und 6,8 Mio. immer wieder Einbrüche (Critic-Fehler kurz ×3 bis ×20, Lehrplan auf 0).
`sac_v6c` kippte bei 3,4 Mio. endgültig (Critic-Fehler 1,7 Mio., danach Stehen ohne Vorwärtskommen),
`sac_v6o` und `sac_v6b` fielen gegen Ende auf Eval 1'400–2'800. Alle Bestwerte stammen aus 0,175–0,35 Mio.

Allrounder-Test (`allround.py --model best`, je 5 Versuche; v4a `latest` am selben Tag neu gemessen;
Zelle = Note / ohne Sturz; `tests/2026-12-09_1010` (nur lokal)):

| Bot | flach | Steine | Rampe | Treppe | Eis | Parcours | Gelände 0,3 | Gelände 0,6 | rutschig | Stösse | **Gesamt** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sac_v4a` 10,5 Mio. | 100 / 100 % | 32 / 0 % | 25 / 0 % | 9 / 0 % | 34 / 0 % | 37 / 0 % | 92 / 40 % | 39 / 0 % | 55 / 20 % | 100 / 100 % | **52** |
| `sac_v6o` best 0,3 Mio. | 100 / 100 % | 30 / 20 % | 94 / 0 % | 9 / 0 % | 18 / 0 % | 30 / 20 % | 77 / 40 % | 42 / 0 % | 51 / 0 % | 100 / 80 % | **55** |
| `sac_v6a` best 0,35 Mio. | 100 / 100 % | 35 / 40 % | 19 / 0 % | 9 / 0 % | 58 / 20 % | 36 / 0 % | 100 / 60 % | 35 / 0 % | 62 / 40 % | 100 / 100 % | **56** |
| `sac_v6b` best 0,35 Mio. | 100 / 100 % | 44 / 80 % | 25 / 80 % | 10 / 0 % | 80 / 80 % | 34 / 0 % | 64 / 20 % | 26 / 0 % | 89 / 60 % | 100 / 100 % | **57** |
| `sac_v6c` best 0,175 Mio. | 100 / 100 % | 60 / 40 % | 54 / 20 % | 11 / 0 % | 4 / 0 % | 35 / 0 % | 100 / 60 % | 24 / 20 % | 78 / 0 % | 100 / 100 % | **56** |

- Gesamtnoten nur knapp über v4a (52 -> 55–57), bei 5 Versuchen im Rauschen. v4a schwankt selbst
  zwischen 52 (heute, 5 Versuche) und 57 (20.11., 4 Versuche).
- Deutlich ist **`sac_v6b` (gemischte Schwierigkeit) beim Nicht-Stürzen**: Steine, Rampe und Eis 80 %, rutschig 60 %
  (v4a: 0 / 0 / 0 / 20 %). Er geht vorsichtiger, aber sicherer.
- `sac_v6a` (Reibung/Stösse) besser auf Eis und rutschig, `sac_v6c` (Fussfreiheit) besser auf Steinen und Rampe,
  aber schlecht auf Eis. Treppe schafft weiterhin keiner.

**Learning 11:** Der übernommene Replay-Buffer verhindert den Einbruch beim Freigeben, aber nicht spätere
Q-Divergenz. Ohne Stabilisierung von SAC verbessert langes Weitertrainieren nichts; der beste Stand liegt
kurz nach dem Start. Vor der nächsten Runde SAC absichern.

### Schutz gegen Q-Divergenz (09.12.2026, in `train.py`)

Ab jetzt Standard für neue SAC-Läufe:
1. **Critic-Lernrate halb so gross wie die des Actors** (`--critic-lr-factor 0.5`).
2. **Gradient Clipping auf Norm 100** (`--max-grad-norm 100`) für Actor und Critic. Gemessen: Critic-Gradienten
   500–1'400, Actor ca. 20. Beim Critic greift die Begrenzung also immer. Mit Adam heisst das: Die Richtung bleibt,
   aber einzelne Ausreisser-Batches haben kein Übergewicht mehr.
3. **Wächter** (`--guard 4`): Steigt der geglättete Critic-Fehler über das 4-Fache des Normalwerts (Median der
   letzten 20 ruhigen Sicherungen, alle 25'000 Schritte), springt er auf die letzte Sicherung zurück
   (Actor, Critic, Target, Optimizer). Danach bleibt der Actor 20'000 Schritte eingefroren, und die Lernrate wird mit 0,7
   multipliziert. Protokoll in `runs/<name>/guard.log`.

Getestet mit absichtlich scharfem Wächter: Er springt zuverlässig zurück, die Gewichte werden exakt wiederhergestellt,
Lernraten und Einfrieren stimmen. In Runde 6 hätte er ausgelöst bei v6a (500k, Critic 300 -> 20'000), v6b (1,8 Mio.,
-> 4'000–10'000) und v6c (3,4 Mio.), wahrscheinlich auch bei v6o (6,0 Mio., ca. 500 -> 2'000).

## Runde 7: ab v6b mit Schutz gegen Q-Divergenz (ab 09.12.2026, Mac)

Start bei `sac_v6b` best (0,35 Mio., Allrounder 57, kaum Stürze auf Steinen, Rampe und Eis) mit dem Replay-Buffer
von **`sac_v4a`** (`--init-buffer runs/sac_v4a/replay_buffer.npz`) und dem neuen Schutz (Critic-Lernrate x0,5,
Clipping 100, Wächter 4).
Nur zwei Läufe, damit der Mac schnell genug bleibt.

| Lauf | Änderung gegenüber v6b | Frage |
|---|---|---|
| `sac_v7a` | keine | Hält der Schutz das Training über Millionen Schritte stabil, und wird v6b besser? |
| `sac_v7b` | + Reibung 0,25–1,2, Stösse 80 N (wie v6a) | Lassen sich v6b-Robustheit und v6a-Eis-Können verbinden? |

Start: `./start_runde7.sh sac_v7a` (Mac; nochmals aufrufen = fortsetzen) bzw. `.\start_runde7.ps1 sac_v7a` (PC).
Erfolg = kein unkontrollierter Einbruch (Rücksprünge in `guard.log` zählen), Bestwerte auch nach 1 Mio. Schritten
noch steigend, Allrounder deutlich über 57.

**Fehlstart 09.12., 15:43 (nach `runs_archiv/2026-12-09_runde7_fehlstart/`):** Der erste Versuch nahm den Buffer
von v6b. Das war der Stand beim Stopp mit 6,8 Mio. Schritten, also Erfahrungen aus der schwachen Spätphase, die
nicht zu `best_model` (0,35 Mio.) passen. Schon bei eingefrorenem Actor stieg `actor_loss` von −544 auf +351.
Gleich nach der Freigabe (50k) brach der Bot ein, und der Critic-Fehler stieg bis 500 Mrd. Dazu kam ein Fehler im
Wächter: Bevor es einen Normalwert gab, sicherte er jeden Stand, auch den schon explodierten bei 75k, und sprang
dann immer wieder dorthin zurück. Korrigiert:
- Wächter sofort scharf (Referenz nach 5'000 Lernschritten), sichert nur ruhige Stände (< 2 x Normalwert);
  die erste Sicherung ist der Startstand.
- Freigabe-Prüfung: Hat sich `actor_loss` bis zur Freigabe um mehr als 50 % von der Referenz entfernt oder ist der
  Critic-Fehler über 2 x Normalwert, bleibt der Actor weitere 20'000 Schritte eingefroren (höchstens 4-mal).
- Getestet mit künstlicher Explosion (Critic-Gewichte x 30): sofortiger Rücksprung auf die letzte ruhige Sicherung.
- Buffer jetzt von v4a: v6b hatte bei 0,35 Mio. zu ca. 65 % genau diese Erfahrungen im Buffer. Kurztest:
  Critic-Fehler stabil bei ca. 350.

**Learning 12:** Ein Replay-Buffer passt nur zu dem Stand, an dem er gespeichert wurde. `best_model` und
`replay_buffer.npz` eines Laufs stammen meist aus verschiedenen Zeiten.

### Zwischenstand 09.12.2026 17:37 (ca. 1,7 Mio.) und Stopp von `sac_v7a` um 21:26 (5,7 Mio.)

Neustart um 15:57: Freigabe bei 50k ohne Einbruch. Allrounder der besten Modelle (`tests/2026-12-09_1737/`):

| Bot | Stand | Steine | Rampe | Eis | Gelände 0,3 | Gelände 0,3 rutschig | **Gesamt** |
|---|---|---|---|---|---|---|---|
| `sac_v6b` (Start) | 0,35 Mio. | 44 / 80 % | 25 / 80 % | 80 / 80 % | 64 / 20 % | 89 / 60 % | **57** |
| `sac_v7a` | 0,7 Mio. | 42 / 0 % | 14 / 0 % | 62 / 0 % | 67 / 20 % | 75 / 40 % | **54** |
| `sac_v7b` | 0,3 Mio. | 50 / 40 % | 21 / 0 % | 73 / 40 % | **100 / 80 %** | 87 / 60 % | **61** |

(Note / Anteil ohne Sturz. Flach und Stösse überall 100, Treppe ca. 10, Parcours ca. 35.)

- `sac_v7b` best ist mit **61** der bisher beste Allrounder; `sac_v7a` ist trotz höherem Eval-Wert (6'294 gegenüber
  Start 5'740) schwächer, weil es öfter stürzt.
- Beide Bestwerte stammen aus der ersten Million. `sac_v7a` danach ohne neuen Bestwert, 13 Rücksprünge (einer bei
  4,6 Mio. mit Critic-Fehler 38 Mio., sauber abgefangen) → gestoppt bei 5,7 Mio.
- **Schleife bei `sac_v7b`:** Ab 2,65 Mio. springt der Wächter immer wieder auf denselben Stand zurück (72 Rücksprünge
  bis 21:24, Lernrate am Boden 1e-5). Nach jedem Rücksprung steigt der Critic-Fehler etwas höher (1'400 → 4'700),
  weil der Buffer weiterläuft, der Stand aber nicht. Da nie mehr ein ruhiger Stand erreicht wird, gibt es keine neue
  Sicherung: Der Lauf lernt seit 18:31 nichts mehr.

**Learning 13:** Ein Wächter mit festem Normalwert und einer einzigen Rückfall-Sicherung kann sich festfahren. Er
braucht eine Notbremse: nach einigen Rücksprüngen auf denselben Stand den Lauf beenden (oder neu einordnen),
statt endlos zu wiederholen.

**Eingebaut 09.12., 21:30:** `sac_v7b` gestoppt bei 5,75 Mio. (bestes Modell weiterhin 325k, Allrounder 61). Der
Wächter beendet das Training jetzt nach **5 Rücksprüngen in Folge** auf dieselbe Sicherung (Zähler zurück auf 0, sobald
ein neuer ruhiger Stand gesichert wird). Im Log steht `NOTBREMSE`; `final_model` ist dann diese Sicherung, der
Replay-Buffer wird normal gespeichert. Test mit wiederholter künstlicher Explosion (Grenze 3): nach dem 3. Rücksprung
sauber beendet bei 5'801 von 12'000 Schritten.

## Runde 8: ab v7b best mit Hindernis-Übung (11.12.2026, Mac, abgeschlossen)

**Warum:** Treppe (ca. 10) und Parcours (ca. 35) sind bei allen Bots die grossen Lücken im Allrounder. Der Grund:
Der Lehrplan blieb bei ca. 0,3 stehen, und dort sind Stufen im Zufallsgelände höchstens 4,5 cm hoch (Balken 3,6
cm). Die Test-Treppe hat 8 cm, der Parcours 6 cm und Balken bis 10 cm: Der Bot hat solche Hindernisse nie
gesehen.

**Neu: `drill_mix`** (`robowalker_env.py`, `terrain.py`): Dieser Anteil der Trainings-Episoden ist eine
Hindernis-Übung. Darin gibt es mehr Treppen (45 % statt 30 % der Abschnitte) und Balken (20 % statt 10 %), deren
Höhe nicht vom Lehrplan abhängt, sondern zufällig 0,35–0,9 ist (Stufen ca. 3–13 cm). Steine und Rampen bleiben
auf Lehrplan-Stufe. Übungs-Episoden zählen nicht für den Lehrplan; Eval (`--eval-mix`) und `allround.py` sind
unverändert. Kurztest: normales Gelände (Stufe 0,3) max. 5,8-cm-Kanten, Übung 47 % der Kanten ≥ 6 cm.

| Lauf | Änderung gegenüber v7b | Frage |
|---|---|---|
| `sac_v8a` | + Hindernis-Übung 30 % | Lernt er Treppen, ohne das übrige Können zu verlieren? |
| `sac_v8b` | + Hindernis-Übung 50 % | Hilft mehr Übung mehr, oder leidet der Rest? |

Start bei `sac_v7b` best (0,33 Mio., Allrounder 61) mit dem Buffer von `sac_v4a` (wie Runde 7; v7b best hatte
zu ca. 70 % diese Erfahrungen im Buffer), Schutz mit Notbremse. Die Läufe enden von selbst nach **1,5 Mio.**
Schritten, da Bestwerte bisher nur in der ersten Million entstanden.
Start: `./start_runde8.sh sac_v8a` (Mac; nochmals aufrufen = fortsetzen) bzw. `.\start_runde8.ps1 sac_v8a` (PC).
Erfolg = Treppe und Parcours im Allrounder klar über 10 bzw. 35, Gesamt über 61. Da `best_model` über das Eval
ohne Treppen gewählt wird, auch `latest_model` und Checkpoints mit `allround.py` prüfen.

### Ergebnis (gelaufen 11.12.2026, ausgewertet 16.12.2026): Ziel verfehlt, beide durch die Notbremse beendet

`sac_v8a` endete bei 0,36 Mio., `sac_v8b` bei 0,71 Mio. Schritten (geplant 1,5 Mio.). Prüfungen von `allround.py`, aber
**20 Versuche** (Seeds 0–19) statt 5; Zelle = Note / ohne Sturz:

| Bot | flach | Steine | Rampe | Treppe | Eis | Parcours | Gelände 0,3 | Gelände 0,6 | rutschig | Stösse | **Gesamt** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sac_v7b` best (Start) | 100 / 100 % | 58 / 50 % | 22 / 0 % | 10 / 0 % | 79 / 65 % | 36 / 5 % | 83 / 60 % | 31 / 0 % | 69 / 25 % | 100 / 100 % | **59** |
| `sac_v8a` best 0,025 Mio. | = v7b | = v7b | = v7b | = v7b | = v7b | = v7b | = v7b | = v7b | = v7b | = v7b | **59** |
| `sac_v8a` final | 0 / 0 % | 3 / 0 % | 0 / 0 % | 0 / 0 % | 3 / 0 % | 0 / 0 % | 10 / 0 % | 2 / 0 % | 1 / 0 % | 8 / 5 % | **3** |
| `sac_v8b` 0,2 Mio. | 100 / 100 % | 39 / 15 % | 28 / 40 % | 10 / 5 % | 57 / 20 % | 33 / 0 % | 74 / 50 % | 40 / 10 % | 68 / 20 % | 100 / 100 % | **55** |
| `sac_v8b` best 0,35 Mio. | 100 / 100 % | 57 / 30 % | 14 / 0 % | 10 / 0 % | 61 / 50 % | 34 / 5 % | 80 / 55 % | 30 / 0 % | 63 / 10 % | 100 / 100 % | **55** |
| `sac_v8b` 0,4 Mio. | 100 / 100 % | 49 / 30 % | 14 / 0 % | 10 / 0 % | 86 / 85 % | 34 / 0 % | 75 / 45 % | 31 / 0 % | 70 / 25 % | 100 / 100 % | **57** |
| `sac_v8b` final | 11 / 0 % | 15 / 0 % | 2 / 0 % | 2 / 0 % | 1 / 0 % | 5 / 0 % | 3 / 0 % | 2 / 0 % | 1 / 0 % | 7 / 0 % | **5** |
| zum Vergleich: `ppo_mensch_q` | 100 / 100 % | 100 / 100 % | 99 / 0 %* | 77 / 0 %* | 91 / 90 % | 92 / 85 % | 100 / 100 % | 89 / 80 % | 100 / 100 % | 100 / 100 % | **95** |

*Rampe und Treppe enden in einer Kante. Wer oben ankommt und weitergeht, fällt hinunter und zählt als Sturz. Darum gibt es
`gelaendetest.py`, das beim Ziel aufhört.

- **Antwort auf beide Fragen: nein.** Die Hindernis-Übung brachte weder mit 30 % noch mit 50 % etwas: Die Treppe bleibt bei 10,
  der Parcours bei 33–36. Kein Stand ist besser als der Start.
- `sac_v8a` best ist **derselbe Bot** wie `sac_v7b` best (Gewichte der Policy identisch): Der Bestwert stammt von 25'000
  Schritten, da war der Actor noch eingefroren. Nach der Freigabe erreichte er ihn nie mehr.
- **Einbruch:** Die Eval fiel bei v8a zwischen 150'000 und 175'000 Schritten von 5'995 auf 224, bei v8b zwischen 475'000 und
  500'000 von 5'238 auf 35. Der Critic-Fehler stieg erst danach. Der Wächter sicherte darum genau diese kaputten Stände
  (175'000 bzw. 500'000) und sprang fünfmal dorthin zurück. Die Notbremse beendete die Läufe dann wie vorgesehen.
- Einschränkung: je ein Lauf pro Einstellung und nur wenige Schritte. Ob die Übung mit stabilem SAC helfen würde, ist offen.

**Learning 17:** Ein ruhiger Critic heisst nicht, dass der Bot noch geht. Der Wächter müsste eine Sicherung nur
annehmen, wenn auch die Eval stimmt.

**Folge:** Die SAC-Linie ist damit abgeschlossen. Das Ziel der Runde (Treppe und Parcours) hat danach `ppo_mensch_q` mit
Nachahmen und PPO erreicht, siehe „Menschlicher Gang auf schwierigem Gelände“.

## Menschlicher Gang: Imitation mit PPO (15.12.2026)

**Ziel:** gehen wie ein Mensch statt trippeln mit gestreckten Knien (Learning 7). Start frisch, ohne alte Gewichte.

- **Referenz** (`gangreferenz.py`): Gelenkwinkel über einen Schrittzyklus, von Hand gerundete Richtwerte aus der
  Ganganalyse (keine Messdaten einer Person). 1,0 s pro Doppelschritt, ca. 1,18 m/s.
- **Aktion** = Abweichung vom Referenzwinkel; ein PD-Regler rechnet daraus Drehmomente mit den bisherigen Motorgrenzen.
- **Beobachtung** + 2 Werte (sin/cos der Gangphase). **Reward** + `w_pose`, `w_jvel`, `w_phase`.
- **Start** im Training zu 70 % mitten im Gehen (`rsi`), in allen Tests immer im Stand.
- **PPO** mit 16 Umgebungen in einem Prozess: ca. 5'000 Schritte/s pro Lauf bei vier Läufen parallel, 15 Mio. in ca. 50 min.

Start: `./start_mensch.sh ppo_mensch_c` (nochmals aufrufen = fortsetzen). Messen: `python gangbild.py runs/ppo_mensch_c`.

| Lauf | Variante |
|---|---|
| `ppo_mensch_a` | nahe an der Referenz (`w_pose=3`) |
| `ppo_mensch_b` | lockere Referenz (`w_pose=1.5`), doppelte Kraft-Strafe |
| **`ppo_mensch_c`** | wie a + Reibung 0,4–1,2 und Stösse 80 N |
| `ppo_mensch_d` | Zufallsgelände mit Höhenkarte und Lehrplan (bei ca. 9,8 Mio. gestoppt, Startpunkt der Gelände-Läufe) |

**Ergebnis** (`best_model`, flach; Stürze: 60 Versuche à 20 s, Gang: 10 Versuche, ohne die ersten 3 s):

| | a (13,3 Mio.) | b (11,5 Mio.) | **c (10,7 Mio.)** | `sac_v3e` best* | Mensch (Richtwert) |
|---|---|---|---|---|---|
| ohne Sturz | 90 % | 85 % | **100 %** | 100 %* | 100 % |
| Tempo | 1,19 m/s | 1,17 m/s | 1,19 m/s | 1,34 m/s | 1,2–1,4 |
| Schritte/s | 2,0 | 2,0 | 2,0 | 5,8 | 1,8–2,0 |
| Schrittlänge | 0,60 m | 0,59 m | 0,60 m | 0,23 m | 0,6–0,75 |
| Knie-Umfang l / r | 55° / 58° | 59° / 57° | 56° / 58° | 12° / 22° | ca. 60° |
| Arm-Umfang | 43° | 50° | 45° | 14° | 20–40° |
| Doppelstand | 19 % | 21 % | 20 % | 0 % | 20–25 % |
| Flugphase | 0 % | 0 % | 0 % | 18 % | 0 % |
| Unterschied links/rechts (Schritt) | 4 % | 3 % | 10 % | – | < 5 % |

*`sac_v3e` nur 3 Versuche.

Härtetest `ppo_mensch_c` best (je 20 Versuche): 60 s flach 20/20 ohne Sturz, Stösse 80 N 19/20, Stösse 150 N 15/20,
Reibung 0,4 18/20, Reibung 0,25 (Eis) 7/20, **Steine (`rough`) 0/20 und Treppe 0/20**.

Letzter Stand (`final_model`, 60 Versuche): a 27, b 51, c 8 Stürze. Darum immer `best_model` verwenden.
Offen: Gelände, Arme schwingen etwas zu weit, c tritt links/rechts etwas ungleich. Tempo und Schrittlänge liegen
am unteren Rand, weil die Referenz mit 1,18 m/s geht.

## Menschlicher Gang auf schwierigem Gelände (15./16.12.2026, `ppo_mensch_e` bis `r`)

Start: `./start_mensch_gelaende.sh ppo_mensch_q` usw. Messen: `python gelaendetest.py runs/ppo_mensch_q`.

| Runde | Läufe | Start ab | Neu |
|---|---|---|---|
| 1 | e, f, g, h | `ppo_mensch_d` (bei ca. 9,8 Mio. gestoppt) | Hindernis-Übung 50 %, Reibung ab 0,2, Stösse; e/f/h: Vorlage hebt Füsse je nach Gelände (`gait_lift`), g: Kontrolle ohne |
| 2 | i, j, k, l | e, f, g, f | **Spurhaltung** (`follow_line`), Hindernis-Übung 70 % |
| 3 | m, n, p / o | j / k | **lange Treppen** gleich nach dem Start (`stair_mix`, 6–14 Stufen à 4–11 cm) |
| 4 | q, r | n, Checkpoint 6,8 Mio. | Feinschliff: Lernrate 5e-5, weniger Erkundung |

**Ergebnis** (Ziel ohne Sturz erreicht, je 100 Versuche mit Seeds, die nicht zur Auswahl dienten; `best_model`):

| | flach | Stösse 150 N | Eis 0,25 | Steine | Rampe | **Treppe 12 × 8 cm** | Parcours | Gelände 0,3 | Gelände 0,6 |
|---|---|---|---|---|---|---|---|---|---|
| `ppo_mensch_c` | 100 | 72 | 53 | 1 | 0 | 0 | 0 | 49 | 1 |
| `ppo_mensch_n` 6,8 Mio. (2 Messungen) | 100 | 99–100 | 91–93 | 99–100 | 100 | 52–67 | 91–95 | 100 | 89–92 |
| **`ppo_mensch_q` 6,0 Mio.** | 99 | 91 | 93 | 97 | 99 | **81** | 86 | 97 | 87 |

- `best_model` von q ist der Checkpoint 6,0 Mio., nach dem Gelände-Test gewählt (nicht nach der Trainings-Eval).
- Gang flach (q): 1,16 m/s, 2,0 Schritte/s à 0,58 m, Knie 53° / 60°, aber Doppelstand nur 13 % (c: 20 %) und
  links/rechts 19 % verschieden (c: 10 %). Für schönen Gang auf flachem Boden bleibt **`ppo_mensch_c`** die Wahl.
- Alle Bots vorher (auch SAC) blieben an der Treppe an der ersten Stufe hängen.

**Learning 15:** Erst nachsehen, wie er scheitert, dann trainieren. Rampe und Treppe scheiterten oft am seitlichen
Abdriften (er kennt y nicht), nicht am Steigen. Mit Spurhaltung stieg die Rampe von 0 auf 100 %.

**Learning 16:** Stände schwanken an der Treppe stark (n: 80 %, 25 %, 40 % im Abstand von je 0,4 Mio.). Auswahl
und Kontrolle brauchen getrennte Seeds: n hatte 80 % bei der Auswahl, 52–67 % in der Kontrolle.

Offen: Ob `gait_lift` nötig ist, ist nicht geklärt (Kontrolle g/k/o war ähnlich gut). Normal hohe Stufen (17 cm)
sind nicht getestet.

## Plan: schneller werden, ohne die Haltung zu verlieren (Mitte November, nicht umgesetzt)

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
| 14.11.2026 10:22 | `sac_v3` | Standard v2.1 | flat | - | Basis Reward v2.1 (nachgetragen) | [archiv/2026-11-16_reward_v2.1_sac_v3/GEWICHTE.md](archiv/2026-11-16_reward_v2.1_sac_v3/GEWICHTE.md) |
| 14.11.2026 10:30 | `sac_v3a` | w_arm=0.15, w_air=5, w_slip=0.1 | flat | - | v2.1, Formungs-Terme Arme/Luftzeit/Rutschen halbiert | [runs/sac_v3a/GEWICHTE.md](archiv/2026-11-14_reward_v2.1a_sac_v3a/GEWICHTE.md) |
| 14.11.2026 10:31 | `sac_v3b` | w_upright=2 | flat | - | v2.1, Aufrecht-Belohnung verdoppelt | [runs/sac_v3b/GEWICHTE.md](archiv/2026-11-18_reward_v2.1b_sac_v3b/GEWICHTE.md) |
| 14.11.2026 16:18 | `sac_v3c` | w_upright=2, w_air=15 | flat | - | Runde 2: wie v3b, Luftzeit-Belohnung 15 statt 10 | [archiv/2026-11-16_reward_v2.1c_sac_v3c/GEWICHTE.md](archiv/2026-11-16_reward_v2.1c_sac_v3c/GEWICHTE.md) |
| 14.11.2026 16:18 | `sac_v3d` | w_healthy=1.5, w_upright=2 | flat | - | Runde 2: wie v3b, Steh-Bonus 1.5 statt 2.5 | [archiv/2026-11-18_reward_v2.1d_sac_v3d/GEWICHTE.md](archiv/2026-11-18_reward_v2.1d_sac_v3d/GEWICHTE.md) |
| 14.11.2026 16:19 | `sac_v3e` | w_forward=5, w_upright=2 | flat | - | Runde 2: wie v3b, Vorwaerts-Belohnung 5 statt 3 | [runs/sac_v3e/GEWICHTE.md](runs/sac_v3e/GEWICHTE.md) |
| 17.11.2026 00:02 | `sac_v3g` | w_healthy=2, w_upright=2, w_knee=1 | flat | - | Runde 3: Hybrid + Knie-Belohnung im Schwung | [archiv/2026-11-18_reward_v2.1g_sac_v3g/GEWICHTE.md](archiv/2026-11-18_reward_v2.1g_sac_v3g/GEWICHTE.md) |
| 17.11.2026 00:02 | `sac_v3f` | w_healthy=2, w_upright=2 | flat | - | Runde 3: Hybrid v3b/v3d, Steh-Bonus 2.0 | [runs/sac_v3f/GEWICHTE.md](runs/sac_v3f/GEWICHTE.md) |
| 18.11.2026 16:02 | `sac_v4a` | w_forward=5, w_upright=2, height_scan=1 | terrain | model_37200000_steps.zip | Runde 4: Gelände + Höhenkarte, ab v3e 37,2 Mio. | [runs/sac_v4a/GEWICHTE.md](runs/sac_v4a/GEWICHTE.md) |
| 18.11.2026 16:02 | `sac_v4b` | w_healthy=2, w_upright=2, height_scan=1 | terrain | best_model.zip | Runde 4: Gelände + Höhenkarte, ab v3f best (Knie) | [runs/sac_v4b/GEWICHTE.md](runs/sac_v4b/GEWICHTE.md) |
| 20.11.2026 20:48 | `sac_v4c` | w_healthy=2, w_upright=2, w_knee=1, height_scan=1 | terrain | best_model.zip | Runde 4 PC: Gelände + Höhenkarte, ab v3g best (Knie-Belohnung) | `runs/sac_v4c/GEWICHTE.md` (nicht mehr vorhanden) |
| 20.11.2026 20:49 | `sac_v4d` | w_upright=2, height_scan=1 | terrain | best_model.zip | Runde 4 PC: Gelände + Höhenkarte, ab v3b best | `runs/sac_v4d/GEWICHTE.md` (nicht mehr vorhanden) |
| 20.11.2026 21:47 | `sac_v5o` | w_forward=5, w_upright=2, height_scan=1 | terrain | final_model.zip | Runde 5 Kontrolle: ab v4a, nur längerer Schutz + Allrounder-Auswertung | [runs/sac_v5o/GEWICHTE.md](runs/sac_v5o/GEWICHTE.md) |
| 20.11.2026 21:47 | `sac_v5a` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80 | terrain | final_model.zip | Runde 5: zufällige Reibung 0,25-1,2 + Stösse 80 N | [runs/sac_v5a/GEWICHTE.md](runs/sac_v5a/GEWICHTE.md) |
| 20.11.2026 21:48 | `sac_v5b` | w_forward=5, w_upright=2, height_scan=1, level_mix=0.3, curr_safe=1 | terrain | final_model.zip | Runde 5: gemischte Schwierigkeit + Lehrplan zählt sicheres Ankommen | [runs/sac_v5b/GEWICHTE.md](runs/sac_v5b/GEWICHTE.md) |
| 20.11.2026 21:48 | `sac_v5c` | w_forward=5, w_upright=2, height_scan=1, w_clearance=1.5 | terrain | final_model.zip | Runde 5: Belohnung Fussfreiheit im Schwung (8 cm) | [runs/sac_v5c/GEWICHTE.md](runs/sac_v5c/GEWICHTE.md) |
| 08.12.2026 08:50 | `sac_v6o` | w_forward=5, w_upright=2, height_scan=1 | terrain | final_model.zip | Runde 6 Kontrolle: ab v4a mit dessen Replay-Buffer | [runs/sac_v6o/GEWICHTE.md](runs/sac_v6o/GEWICHTE.md) |
| 08.12.2026 08:50 | `sac_v6a` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80 | terrain | final_model.zip | Runde 6: wie v5a (Reibung 0,25-1,2 + Stösse 80 N), mit v4a-Buffer | [runs/sac_v6a/GEWICHTE.md](runs/sac_v6a/GEWICHTE.md) |
| 08.12.2026 08:50 | `sac_v6c` | w_forward=5, w_upright=2, height_scan=1, w_clearance=1.5 | terrain | final_model.zip | Runde 6: wie v5c (Fussfreiheit 8 cm), mit v4a-Buffer (alte Rewards ohne Fussfreiheit) | [runs/sac_v6c/GEWICHTE.md](runs/sac_v6c/GEWICHTE.md) |
| 08.12.2026 08:50 | `sac_v6b` | w_forward=5, w_upright=2, height_scan=1, level_mix=0.3, curr_safe=1 | terrain | final_model.zip | Runde 6: wie v5b (gemischte Schwierigkeit + sicheres Ankommen), mit v4a-Buffer | [runs/sac_v6b/GEWICHTE.md](runs/sac_v6b/GEWICHTE.md) |
| 09.12.2026 15:43 | `sac_v7b` (Fehlstart) | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80, level_mix=0.3, curr_safe=1 | terrain | best_model.zip | Runde 7: ab v6b best + Reibung 0,25-1,2 und Stösse 80 N, mit Schutz | [runs_archiv/2026-12-09_runde7_fehlstart/sac_v7b/GEWICHTE.md](runs_archiv/2026-12-09_runde7_fehlstart/sac_v7b/GEWICHTE.md) |
| 09.12.2026 15:43 | `sac_v7a` (Fehlstart) | w_forward=5, w_upright=2, height_scan=1, level_mix=0.3, curr_safe=1 | terrain | best_model.zip | Runde 7: ab v6b best, gleiche Einstellungen, mit Schutz gegen Q-Divergenz | [runs_archiv/2026-12-09_runde7_fehlstart/sac_v7a/GEWICHTE.md](runs_archiv/2026-12-09_runde7_fehlstart/sac_v7a/GEWICHTE.md) |
| 09.12.2026 15:57 | `sac_v7a` | w_forward=5, w_upright=2, height_scan=1, level_mix=0.3, curr_safe=1 | terrain | best_model.zip | Runde 7: ab v6b best, gleiche Einstellungen, mit Schutz gegen Q-Divergenz | [runs/sac_v7a/GEWICHTE.md](runs/sac_v7a/GEWICHTE.md) |
| 09.12.2026 15:57 | `sac_v7b` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80, level_mix=0.3, curr_safe=1 | terrain | best_model.zip | Runde 7: ab v6b best + Reibung 0,25-1,2 und Stösse 80 N, mit Schutz | [runs/sac_v7b/GEWICHTE.md](runs/sac_v7b/GEWICHTE.md) |
| 11.12.2026 09:18 | `zz_drilltest` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80, level_mix=0.3, curr_safe=1, drill_mix=0.5 | terrain | best_model.zip | - | `runs/zz_drilltest/GEWICHTE.md` (nicht mehr vorhanden) |
| 11.12.2026 09:18 | `sac_v8b` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80, level_mix=0.3, curr_safe=1, drill_mix=0.5 | terrain | best_model.zip | Runde 8: ab v7b best + Hindernis-Übung 50 % | [runs/sac_v8b/GEWICHTE.md](runs/sac_v8b/GEWICHTE.md) |
| 11.12.2026 09:18 | `sac_v8a` | w_forward=5, w_upright=2, height_scan=1, friction_min=0.25, push_force=80, level_mix=0.3, curr_safe=1, drill_mix=0.3 | terrain | best_model.zip | Runde 8: ab v7b best + Hindernis-Übung 30 % | [runs/sac_v8a/GEWICHTE.md](runs/sac_v8a/GEWICHTE.md) |
| 15.12.2026 21:05 | `ppo_mensch_d` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, level_mix=0.3, curr_safe=1, gait_ref=1, action_scale=0.6, w_pose=2, w_jvel=0.25, w_phase=0.5, rsi=0.7 | terrain | - | Mensch: auf Zufallsgelände mit Höhenkarte und Lehrplan | [runs/ppo_mensch_d/GEWICHTE.md](runs/ppo_mensch_d/GEWICHTE.md) |
| 15.12.2026 21:05 | `ppo_mensch_a` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, gait_ref=1, w_pose=3, w_jvel=0.5, w_phase=1, rsi=0.7 | flat | - | Mensch: nahe an der Referenz | [runs/ppo_mensch_a/GEWICHTE.md](runs/ppo_mensch_a/GEWICHTE.md) |
| 15.12.2026 21:05 | `ppo_mensch_b` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_ctrl=0.1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, gait_ref=1, action_scale=0.5, w_pose=1.5, w_jvel=0.25, w_phase=0.5, rsi=0.7 | flat | - | Mensch: lockere Referenz, mehr Gewicht auf wenig Kraft | [runs/ppo_mensch_b/GEWICHTE.md](runs/ppo_mensch_b/GEWICHTE.md) |
| 15.12.2026 21:05 | `ppo_mensch_c` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, friction_min=0.4, push_force=80, gait_ref=1, w_pose=3, w_jvel=0.5, w_phase=1, rsi=0.7 | flat | - | Mensch: wie a + Reibung 0,4-1,2 und Stösse 80 N | [runs/ppo_mensch_c/GEWICHTE.md](runs/ppo_mensch_c/GEWICHTE.md) |
| 15.12.2026 22:15 | `ppo_mensch_f` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.5, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, rsi=0.5 | terrain | ppo_mensch_d | Mensch Gelände: Vorlage hebt Füsse, lockerer, Fussfreiheit | [runs/ppo_mensch_f/GEWICHTE.md](runs/ppo_mensch_f/GEWICHTE.md) |
| 15.12.2026 22:15 | `ppo_mensch_h` | w_forward=2, v_target=1, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.5, gait_ref=1, gait_cycle=1.15, action_scale=0.6, w_pose=2, w_jvel=0.25, w_phase=0.5, gait_lift=1, rsi=0.5 | terrain | ppo_mensch_d | Mensch Gelände: wie e, langsamerer Schritt (1,15 s, 1,0 m/s) | [runs/ppo_mensch_h/GEWICHTE.md](runs/ppo_mensch_h/GEWICHTE.md) |
| 15.12.2026 22:15 | `ppo_mensch_e` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.5, gait_ref=1, action_scale=0.6, w_pose=2, w_jvel=0.25, w_phase=0.5, gait_lift=1, rsi=0.5 | terrain | ppo_mensch_d | Mensch Gelände: Vorlage hebt Füsse | [runs/ppo_mensch_e/GEWICHTE.md](runs/ppo_mensch_e/GEWICHTE.md) |
| 15.12.2026 22:15 | `ppo_mensch_g` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.5, w_clearance=1, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, rsi=0.5 | terrain | ppo_mensch_d | Mensch Gelände, Kontrolle: feste Vorlage, nur Fussfreiheit | [runs/ppo_mensch_g/GEWICHTE.md](runs/ppo_mensch_g/GEWICHTE.md) |
| 15.12.2026 22:31 | `ppo_mensch_l` | v_target=0.9, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.7, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_f | Mensch Gelände 2: wie j, Zieltempo 0,9 m/s (kürzere Schritte) | [runs/ppo_mensch_l/GEWICHTE.md](runs/ppo_mensch_l/GEWICHTE.md) |
| 15.12.2026 22:31 | `ppo_mensch_k` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.7, w_clearance=1, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, follow_line=1, rsi=0.5 | terrain | ppo_mensch_g | Mensch Gelände 2, Kontrolle: ab g, feste Vorlage, Spurhaltung | [runs/ppo_mensch_k/GEWICHTE.md](runs/ppo_mensch_k/GEWICHTE.md) |
| 15.12.2026 22:31 | `ppo_mensch_i` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.7, gait_ref=1, action_scale=0.6, w_pose=2, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_e | Mensch Gelände 2: ab e, Spurhaltung, mehr Treppen | [runs/ppo_mensch_i/GEWICHTE.md](runs/ppo_mensch_i/GEWICHTE.md) |
| 15.12.2026 22:31 | `ppo_mensch_j` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.7, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_f | Mensch Gelände 2: ab f, Spurhaltung, mehr Treppen | [runs/ppo_mensch_j/GEWICHTE.md](runs/ppo_mensch_j/GEWICHTE.md) |
| 15.12.2026 23:17 | `ppo_mensch_p` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_upright=0.5, w_ctrl=0.02, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.5, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_j | Mensch Gelände 3: wie m, darf mehr Kraft brauchen und sich mehr vorlehnen | [runs/ppo_mensch_p/GEWICHTE.md](runs/ppo_mensch_p/GEWICHTE.md) |
| 15.12.2026 23:17 | `ppo_mensch_o` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.5, w_clearance=1, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, follow_line=1, rsi=0.5 | terrain | ppo_mensch_k | Mensch Gelände 3, Kontrolle: ab k, feste Vorlage, 50 % lange Treppen | [runs/ppo_mensch_o/GEWICHTE.md](runs/ppo_mensch_o/GEWICHTE.md) |
| 15.12.2026 23:17 | `ppo_mensch_n` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.7, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_j | Mensch Gelände 3: ab j, 70 % lange Treppen | [runs/ppo_mensch_n/GEWICHTE.md](runs/ppo_mensch_n/GEWICHTE.md) |
| 15.12.2026 23:17 | `ppo_mensch_m` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.5, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | ppo_mensch_j | Mensch Gelände 3: ab j, 50 % lange Treppen | [runs/ppo_mensch_m/GEWICHTE.md](runs/ppo_mensch_m/GEWICHTE.md) |
| 16.12.2026 00:42 | `ppo_mensch_r` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.6, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=2, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | model_6800000_steps.zip | Mensch Gelände 4: Feinschliff ab n 6,8 Mio., näher an der Vorlage | [runs/ppo_mensch_r/GEWICHTE.md](runs/ppo_mensch_r/GEWICHTE.md) |
| 16.12.2026 00:42 | `ppo_mensch_q` | w_forward=2, v_target=1.18, w_overspeed=2, w_healthy=1, w_smooth=0.05, w_arm=0, w_air=0, w_lateral=0.5, height_scan=1, friction_min=0.2, push_force=80, level_mix=0.6, curr_safe=1, drill_mix=0.4, stair_mix=0.6, w_clearance=0.5, gait_ref=1, action_scale=0.6, w_pose=1, w_jvel=0.25, w_phase=0.5, gait_lift=1, follow_line=1, rsi=0.5 | terrain | model_6800000_steps.zip | Mensch Gelände 4: Feinschliff ab n 6,8 Mio. | [runs/ppo_mensch_q/GEWICHTE.md](runs/ppo_mensch_q/GEWICHTE.md) |
