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
| `sac_v3` | v2.1 | – (Basis v2.1) | läuft | läuft seit 14.11. 10:22 | – | [runs/sac_v3/GEWICHTE.md](runs/sac_v3/GEWICHTE.md) |
| `sac_v3a` | v2.1 | `w_arm=0.15`, `w_air=5`, `w_slip=0.1` | – | geplant | – | `runs/sac_v3a/GEWICHTE.md` |
| `sac_v3b` | v2.1 | `w_upright=2` | – | geplant | – | `runs/sac_v3b/GEWICHTE.md` |

## Reward-Versionen

| Version | Kernidee | Problem |
|---|---|---|
| v1 | `2·v_x` ohne Obergrenze + Steh-Bonus 2 + schwache Aufrecht-Belohnung | Belohnt nur Tempo, nicht wie er sich bewegt → unmenschliches Rennen |
| v2.0 | Zieltempo 1,3 m/s, Haltung, Arme, Schritte, Rutschen, Glättung; `r = 2 + max(0, Summe)` | Summe fast immer negativ und auf 0 gekappt → kein Lernsignal, steht nur |
| v2.1 | wie v2.0, ohne Kappung, Strafen kleiner (`w_ctrl` 0,05, `w_smooth` 0,02, `w_angvel` 0,005), mehr Vorwärts-Bonus (`w_forward` 3, `w_healthy` 2,5) | wird mit `sac_v3` getestet |

## Aktuelle Fragestellung: Varianten von v2.1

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

## Startprotokoll (automatisch von train.py)

| Gestartet | Lauf | Abweichungen | Szene | Weitertrainiert von | Beschreibung | Gewichte |
|---|---|---|---|---|---|---|
| 13.11.2026 12:28 | `sac_v1` | Reward v1 | flat | - | Basis Reward v1 (nachgetragen) | [archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md](archiv/2026-11-14_reward_v1_sac_v1/GEWICHTE.md) |
| 14.11.2026 07:59 | `sac_v2` | Reward v2.0 | flat | - | Basis Reward v2.0 (nachgetragen) | [archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md](archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md) |
| 14.11.2026 10:22 | `sac_v3` | Standard v2.1 | flat | - | Basis Reward v2.1 (nachgetragen) | [runs/sac_v3/GEWICHTE.md](runs/sac_v3/GEWICHTE.md) |
| 14.11.2026 10:30 | `sac_v3a` | w_arm=0.15, w_air=5, w_slip=0.1 | flat | - | v2.1, Formungs-Terme Arme/Luftzeit/Rutschen halbiert | [runs/sac_v3a/GEWICHTE.md](runs/sac_v3a/GEWICHTE.md) |
| 14.11.2026 10:31 | `sac_v3b` | w_upright=2 | flat | - | v2.1, Aufrecht-Belohnung verdoppelt | [runs/sac_v3b/GEWICHTE.md](runs/sac_v3b/GEWICHTE.md) |
