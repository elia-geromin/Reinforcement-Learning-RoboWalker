# Archiv: Lauf `sac_v2` mit Reward v2.0 (14.11.2026), missglückt: er lernte nur Stehen

Dieser Lauf war der erste Versuch mit dem neuen Reward v2. Er wurde nach rund 2 Mio.
Schritten abgebrochen, weil der Roboter nur herumstand. Ursache war ein Fehler im
Reward, nicht im Training. Korrigiert ist das in Reward v2.1 (Lauf `sac_v3`, siehe
`README.md`, Abschnitt „Korrektur v2.0 → v2.1“).

Vorgänger: `../2026-11-14_reward_v1_sac_v1/GEWICHTE.md` (Reward v1, er rannte zu schnell
und unmenschlich).

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 11 Fortschritts-Videos, Schritt 0 bis 2,0 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, immer gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (1'425'000 Schritte) |
| `final_model.zip` | Stand beim Abbruch (2'021'081 Schritte) |
| `config.json` | Trainings-Parameter des Laufs |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs und Replay-Buffer liegen weiterhin unter `runs/sac_v2/`
(nicht versioniert).

## Trainings-Setup

| Parameter | Wert |
|---|---|
| Algorithmus | SAC (Stable-Baselines3), MLP 256×256, `learning_rate=3e-4`, `buffer_size=1'000'000`, `batch_size=256`, `gamma=0.99`, `tau=0.005`, `learning_starts=10'000` |
| Umgebungen | 1, Szene `flat`, Seed 0, Gerät CPU, frischer Start ohne Vorwissen |
| Schritte | ca. 2,02 Mio. (Start 14.11. 07:59, Abbruch am selben Tag) |
| Steuerung | 50 Hz (`frame_skip=4` × 5 ms), Episode max. 1000 Schritte = 20 s |
| Boden | `plane` 200 × 200 m (neu gegenüber v1) |

## Reward v2.0

```
shaping =  2.0  * min(v_x, 1.3)                      vorwärts bis Zieltempo 1,3 m/s
         - 1.0  * max(0, v_x - 1.3)                  zu schnell
         + 1.0  * exp(-(Neigung / 0.3 rad)^2)        Torso aufrecht
         - 0.5  * |Gier-Winkel Torso|                Oberkörper nicht verdreht
         - 0.01 * |omega_Torso|^2                    Oberkörper wackelt nicht
         - 0.1  * sum(a^2)                           Energie
         - 0.05 * sum((a - a_vorher)^2)              ruckfreie Motoren
         - 0.3  * Armabweichung^2                    Arme locker hängend
         + 10   * clip(Luftzeit - 0.3 s, -0.1, 0.3)  pro Fussaufsetzen: richtige Schritte
         - 0.5  * (beide Füsse in der Luft)          kein Hüpfen
         - 0.2  * sum(v_Fuss^2 bei Bodenkontakt)     kein Rutschen
         - 0.2  * |v_y|                              kein seitliches Abdriften

r = 2.0 (wenn nicht umgefallen) + max(0, shaping)     <- der Fehler
```

Umgefallen = Torso unter 0,75 m bzw. über 2,0 m über dem Boden **oder** mehr als 60° geneigt.

## Was in den Videos zu sehen ist

- Bis etwa 0,4 Mio. Schritte fällt er um, danach steht er meist die vollen 10 s.
- Im Video bei 2,0 Mio. steht er fast regungslos an Ort und Stelle, **beide Arme seitlich
  waagrecht ausgestreckt** (T-Pose zum Balancieren), der Oberkörper leicht verdreht.
  Er macht keinen einzigen Schritt.
- Training (letzte 0,5 Mio. Schritte): Median-Distanz pro Episode **0,01 m**, 47 % der
  Episoden ohne Sturz, Median-Reward pro Schritt **exakt 2,00**.

## Warum er nur stand

Der Reward pro Schritt war `2.0 + max(0, shaping)`. Damit sollte Umfallen am Anfang nie
attraktiv sein (wie `only_positive_rewards` in legged_gym). Gemessen mit dem Modell bei
ca. 2 Mio. Schritten war `shaping` aber bei **91 %** aller Schritte negativ (im Mittel −0,73):

| Term | pro Schritt |
|---|---|
| Energie `0.1 * Σa²` | −0,91 (allein fürs Stehen und Balancieren) |
| Arme | −0,13 |
| Oberkörper verdreht, Wackeln, Rutschen, Flug, Abdrift | ca. −0,2 |
| Aufrecht | +0,70 |
| Vorwärts | −0,11 (leicht rückwärts) |

Die negative Summe wurde auf 0 gekappt. Der Reward war damit fast immer genau 2,00,
egal ob er stand, zappelte, die Arme ausstreckte oder vorwärts ging. Ohne Unterschied im
Reward gibt es für SAC nichts zu lernen ausser „nicht umfallen“. Darum blieben auch die
Arm-Strafe (T-Pose) und alle anderen Formungs-Terme wirkungslos.

## Korrektur in v2.1

- Keine Kappung mehr: `r = w_healthy + shaping`
- `w_ctrl` 0,1 → 0,05, `w_smooth` 0,05 → 0,02, `w_angvel` 0,01 → 0,005 (Strafen dürfen das Lernsignal nicht überdecken)
- `w_forward` 2,0 → 3,0, `w_healthy` 2,0 → 2,5

Damit gemessen pro Schritt: Stehen (dieses Modell) etwa 1,0, zufälliges Zappeln etwa 1,0,
schnelles Rennen aus v1 etwa 1,2, sauberes Gehen mit 1,3 m/s grob 6 (Schätzung).
Vorwärtsgehen lohnt sich also klar, und Leben bleibt immer positiv.

## Altes Modell ansehen

`python evaluate.py archiv/2026-11-14_reward_v2.0_sac_v2 --model final`. Die
angezeigten Reward-Werte stammen dann vom aktuellen Reward v2.1, vergleichbar sind
nur Distanz und Geschwindigkeit.
