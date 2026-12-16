# Management Summary

**Projekt:** RoboWalker, Modul Reinforcement Learning · **Autor:** Elia Geromin · **Stand:** 16. Dezember 2026

## Ausgangslage und Ziel

Ein simulierter humanoider Roboter (1,58 m, 46 kg, 20 Motoren) soll selbst lernen, wie ein Mensch zu gehen:
zuerst auf flachem Boden, danach auch auf Steinen, Rampen, Treppen und Eis. Trainiert wird mit Reinforcement
Learning in der Physiksimulation MuJoCo.

## Vorgehen

1. **Nur Belohnung (SAC):** In acht Versuchsrunden lernte der Roboter über eine selbst gebaute Belohnung aus
   Tempo, Haltung, Schritten und Energie. Später kamen Höhenkarte und Zufallsgelände dazu.
2. **Mit Vorbild (PPO):** Der Roboter wird zusätzlich dafür belohnt, einer Referenzbewegung des menschlichen
   Gangs zu folgen. Das Gleichgewicht muss er selbst lernen.
3. **Gelände:** Der neue Gang wurde gezielt auf Hindernissen weitertrainiert, mit Höhenkarte, Spurhaltung und
   Treppen-Übung.

## Ergebnisse

**Der Gang ist auf flachem Boden nahe am Menschen.** Der beste Roboter ohne Vorbild war stabil, trippelte aber mit
fast gestreckten Knien.

| | Ohne Vorbild (`sac_v3e`) | Mit Vorbild (`ppo_mensch_c`) | Mensch (Richtwert) |
|---|---|---|---|
| Schritte pro Sekunde | 5,8 | 2,0 | 1,8–2,0 |
| Schrittlänge | 0,23 m | 0,60 m | 0,60–0,75 m |
| Kniebeugung links / rechts | 12° / 22° | 56° / 58° | ca. 60° |
| Tempo | 1,34 m/s | 1,19 m/s | 1,2–1,4 m/s |

**Schwieriges Gelände gelingt nach gezieltem Training meistens.** Ziel ohne Sturz erreicht, je 100 Versuche:

| | Nur flach trainiert (`ppo_mensch_c`) | Auf Gelände trainiert (`ppo_mensch_q`) |
|---|---|---|
| Flach | 100 % | 99 % |
| Eis | 53 % | 93 % |
| Steine | 1 % | 97 % |
| Rampe | 0 % | 99 % |
| Treppe (12 Stufen à 8 cm) | 0 % | 81 % |
| Parcours | 0 % | 86 % |

## Wichtigste Erkenntnisse

- **Der Roboter tut, was belohnt wird, nicht was gemeint ist.** Wird nur Tempo belohnt, rennt er unnatürlich.
  Eine zu starke Belohnung für Luftzeit führte dazu, dass er im Ausfallschritt stehen blieb.
- **Das Vorbild brachte den Durchbruch.** Mit Referenzbewegung und PPO dauerte das Training rund eine Stunde, zuvor
  Tage. Eine Belohnung für gebeugte Knie allein hatte nicht gewirkt.
- **Er kann nur, was er geübt hat.** Ohne Geländetraining scheiterte er an Steinen, Rampe und Treppe fast immer.
- **Mehr Training ist nicht automatisch besser.** Viele Läufe wurden später wieder schlechter. Darum zählt der beste
  gesicherte Stand, geprüft mit separaten Testläufen.

## Grenzen

- Alle Ergebnisse stammen aus der Simulation. Ein echter Roboter wurde nicht getestet.
- Der Gelände-Roboter geht auf flachem Boden etwas weniger natürlich und ungleichmässiger. Es gibt darum zwei beste
  Modelle statt eines für alles.
- Die Treppe hat 8 cm hohe Stufen. Übliche Stufen von rund 17 cm wurden nicht getestet.
- Algorithmus und Vorbild wurden gleichzeitig gewechselt. Wie viel jede Änderung einzeln beiträgt, ist nicht gemessen.

## Fazit und Ausblick

Das Ziel ist auf flachem Boden erreicht und auf Gelände weitgehend: Der Roboter geht mit menschenähnlichem Takt,
Schritt und Knieeinsatz und bewältigt die meisten Hindernisse. Nächste Schritte wären ein einziges Modell, das
überall so natürlich geht wie auf flachem Boden, und höhere Treppenstufen.

**Mehr dazu:** [Projektübersicht und Videos](README.md) ·
[Versuchsprotokoll](robowalker/EXPERIMENTE.md) ·
[Präsentation](robowalker/praesentation/RoboWalker_RL_v2.pdf)
