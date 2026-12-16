# Lauf `sac_v3e`

Gestartet: 14.11.2026 16:19
Beschreibung: Runde 2: wie v3b, Vorwaerts-Belohnung 5 statt 3

Abweichungen vom Standard-Reward v2.1: `w_forward=5`, `w_upright=2`

Startbefehl: `python train.py --name sac_v3e --reward w_forward=5,w_upright=2`

| Einstellung | Wert |
|---|---|
| Algorithmus | SAC |
| Szene | flat |
| Umgebungen | 1 |
| Seed | 0 |
| Weitertrainiert von | - (frischer Start) |

## Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | **5** | 3 |
| `v_target` | 1.3 | 1.3 |
| `w_overspeed` | 1 | 1 |
| `w_healthy` | 2.5 | 2.5 |
| `w_upright` | **2** | 1 |
| `upright_sigma` | 0.3 | 0.3 |
| `w_heading` | 0.5 | 0.5 |
| `w_angvel` | 0.005 | 0.005 |
| `w_ctrl` | 0.05 | 0.05 |
| `w_smooth` | 0.02 | 0.02 |
| `w_arm` | 0.3 | 0.3 |
| `w_air` | 10 | 10 |
| `air_target` | 0.3 | 0.3 |
| `w_flight` | 0.5 | 0.5 |
| `w_slip` | 0.2 | 0.2 |
| `w_lateral` | 0.2 | 0.2 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Beendet am 20.11.2026 bei 50,2 Mio. Schritten. Schnellster Bot auf flachem Boden (37,2 Mio.: 1,44 m/s, 100 % ohne Sturz), trippelt aber mit fast gestreckten Knien. Vergleiche: `EXPERIMENTE.md`, „Vergleich 18.11.2026“ und „Bewertung 20.11.2026“.

### Zwischenstand 15.11.2026, ca. 0,95 Mio. Schritte

- best_model (0,95 Mio.): 0 von 10 ohne Sturz, Sturz nach Ø 2,4 s, Tempo bis zum Sturz ca. 0,68 m/s, Neigung 11° (stärker nach vorne als die anderen).
- Fall-Phase wie `sac_v3`/`sac_v3b` bei gleicher Schrittzahl. Die stärkere Neigung passt zum stärkeren Zug nach vorne.
