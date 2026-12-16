# RoboWalker

Ein simulierter humanoider Roboter (ca. 1,58 m, 46 kg, 20 Motoren) lernt mit
Reinforcement Learning, wie ein Mensch zu gehen: zuerst auf flachem Boden, dann auch auf
Steinen, Rampen, Treppen und Eis. Physik: MuJoCo. Training: PPO und SAC mit Stable-Baselines3.

![RoboWalker von vorne und hinten](robowalker/preview_fhnw.png)

## Ergebnis

| Bot | Verfahren | Gang |
|---|---|---|
| `sac_v3e` (vorher) | SAC, selbst gebaute Belohnung | schnell und stabil, aber 5,8 Trippelschritte pro Sekunde mit fast gestreckten Knien |
| `ppo_mensch_c` | PPO, ahmt eine Referenzbewegung nach | natürlichster Gang auf flachem Boden: 2,0 Schritte pro Sekunde à 0,60 m, Knie beugen sich |
| `ppo_mensch_q` | wie `c`, zusätzlich auf Gelände trainiert | kommt auch über schwieriges Gelände, geht flach etwas weniger natürlich |

Ziel erreicht ohne Sturz, je 100 Versuche (`gelaendetest.py`):

| | `ppo_mensch_c` | `ppo_mensch_q` |
|---|---|---|
| Flach | 100 % | 99 % |
| Starke Stösse (150 N) | 72 % | 91 % |
| Eis | 53 % | 93 % |
| Steine | 1 % | 97 % |
| Rampe | 0 % | 99 % |
| Treppe (12 Stufen à 8 cm) | 0 % | 81 % |
| Parcours | 0 % | 86 % |

Videos: [vorher](robowalker/praesentation/videos/vorher.mp4) ·
[nachher](robowalker/praesentation/videos/nachher.mp4) ·
[Treppe vorher](robowalker/praesentation/videos/treppe_alt.mp4) ·
[Treppe nachher](robowalker/praesentation/videos/treppe_neu.mp4)

## Schnellstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r robowalker/requirements.txt
cd robowalker
python gelaendetest.py -n5 runs/ppo_mensch_q                      # Gelände-Test
mjpython watch.py runs/ppo_mensch_c --model best                  # live zusehen (macOS)
mjpython watch.py runs/ppo_mensch_q --model best --scene stairs   # auf der Treppe
```

Unter Linux und Windows `python` statt `mjpython` verwenden.

## Wo finde ich was?

- [MANAGEMENT_SUMMARY.md](MANAGEMENT_SUMMARY.md): das Projekt auf einer Seite
- [robowalker/README.md](robowalker/README.md): Anleitung, Projektstruktur, Modell und Belohnung
- [robowalker/EXPERIMENTE.md](robowalker/EXPERIMENTE.md): alle Trainingsläufe mit Messwerten und Learnings
- [Präsentation](robowalker/praesentation/RoboWalker_RL_v2.pptx) und [PDF-Fassung](robowalker/praesentation/RoboWalker_RL_v2.pdf)
- `robowalker/runs/` und `robowalker/archiv/`: trainierte Modelle

Lizenz: [MIT](LICENSE)
