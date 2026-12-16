# Lauf `sac_v3f`

Gestartet: 17.11.2026 00:02
Beschreibung: Runde 3: Hybrid v3b/v3d, Steh-Bonus 2.0

Abweichungen vom Standard-Reward v2.1: `w_healthy=2`, `w_upright=2`

Startbefehl: `python train.py --name sac_v3f --reward w_healthy=2,w_upright=2`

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
| `w_forward` | 3 | 3 |
| `v_target` | 1.3 | 1.3 |
| `w_overspeed` | 1 | 1 |
| `w_healthy` | **2** | 2.5 |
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
| `w_knee` | 0 | 0 |
| `knee_target` | 1 | 1 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Beendet am 20.11.2026 bei 34,0 Mio. Schritten. Bei 20,6 Mio. 1,26 m/s und 90 % ohne Sturz, beugt rechts das Knie bis 26°; am Schluss schwächer (1,12 m/s, 60 %). Details: `EXPERIMENTE.md`, „Vergleich 18.11.2026“ und „Bewertung 20.11.2026“.
