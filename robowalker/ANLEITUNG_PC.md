# Zweiter Rechner (Windows-PC) einrichten und Leistung vergleichen

Ziel: herausfinden, wie schnell RoboWalker auf dem PC (Ryzen 5 2600X, RTX 2060 Super) trainiert,
im Vergleich zum Mac (Apple M5). Dafür misst `bench.py` auf jedem Rechner dieselben Dinge und
speichert das Ergebnis in `bench_results/`. Danach zeigt `python bench.py --compare` alles in einer Tabelle.

Es gibt **zwei Teile**:

- **A. Windows direkt:** so, wie wir heute trainieren (Prozessor, SB3). Zeigt, wie viele Läufe der PC parallel schafft.
- **B. Linux in Windows (WSL2) mit Grafikkarte:** Test für MuJoCo MJX (tausende Roboter gleichzeitig auf der RTX 2060 Super).
  Zeigt, ob sich ein Umbau auf GPU-Training lohnt. JAX mit CUDA läuft nur unter Linux, darum WSL2.

Teil A dauert ca. 30 min (inkl. Installation), Teil B ca. 1 h.

---

## Vorbereitung auf dem Mac (einmal)

Für einen fairen Vergleich braucht es auch eine Messung vom Mac, **ohne laufende Trainings**,
z. B. in der Pause zwischen zwei Runden:

```bash
cd ~/Github/Reinforcement-Learning-RoboWalker/robowalker && source ../.venv/bin/activate && python bench.py --label mac_m5
```

Dann `bench_results/mac_m5.json` committen und pushen (oder mir sagen, dann mache ich es).

---

## A. Windows direkt (Prozessor)

1. **Installieren** (falls noch nicht vorhanden):
   - Python **3.12** von https://www.python.org/downloads/ (bei der Installation „Add python.exe to PATH“ ankreuzen)
   - Git von https://git-scm.com/download/win
   - aktueller NVIDIA-Treiber (für Teil B nötig, schadet hier nicht)

2. **Projekt holen und einrichten** (PowerShell öffnen):

   ```powershell
   cd $HOME
   git clone https://github.com/elia-geromin/Reinforcement-Learning-RoboWalker.git
   cd Reinforcement-Learning-RoboWalker
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r robowalker\requirements.txt
   python -m pip install "mujoco==3.13.0"
   ```

   Die zweite Zeile legt dieselbe MuJoCo-Version wie auf dem Mac fest (sonst kommt 4.x). So ist
   die Physik identisch und Modelle verhalten sich auf beiden Rechnern gleich.

   Falls `Activate.ps1` blockiert wird: einmal `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ausführen.

3. **Optional: PyTorch mit CUDA**, damit auch SAC auf der Grafikkarte getestet wird. Auf
   https://pytorch.org/get-started/locally/ „Stable, Windows, Pip, Python, CUDA 12.x“ wählen und den
   angezeigten Befehl ausführen (er ersetzt das normale torch). Prüfen:

   ```powershell
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

4. **Test starten** (alle anderen Programme möglichst schliessen):

   ```powershell
   cd robowalker
   python bench.py --label pc_windows
   ```

   Dauer ca. 5–10 min. Teil 5 (MJX) meldet hier „nicht installiert“, das ist normal.

5. **Ergebnis hochladen:**

   ```powershell
   git add bench_results
   git commit -m "Benchmark PC Windows"
   git push
   ```

---

## B. WSL2 mit Grafikkarte (MJX)

1. **WSL2 installieren** (PowerShell als Administrator):

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

   Neu starten, dann „Ubuntu“ im Startmenü öffnen und Benutzername/Passwort festlegen.
   Die Grafikkarte ist in WSL2 automatisch verfügbar, wenn der normale Windows-NVIDIA-Treiber
   installiert ist. **Keinen** Linux-Treiber in Ubuntu installieren. Prüfen in Ubuntu:

   ```bash
   nvidia-smi
   ```

2. **Projekt in Ubuntu einrichten:**

   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-pip git
   git clone https://github.com/elia-geromin/Reinforcement-Learning-RoboWalker.git
   cd Reinforcement-Learning-RoboWalker
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r robowalker/requirements.txt
   python -m pip install "jax[cuda12]" "mujoco==3.13.0" "mujoco-mjx==3.13.0"
   python -c "import jax; print(jax.devices())"
   ```

   Die letzte Zeile muss eine `CudaDevice` zeigen, sonst sieht JAX die Grafikkarte nicht.

3. **Test starten:**

   ```bash
   cd robowalker
   python bench.py --label pc_wsl
   ```

   Interessant sind vor allem Teil 5 (MJX: Schritte pro s mit 256 / 1024 / 4096 Robotern) und die Zeile
   „Zufallsgelände in MJX“.

4. **Ergebnis hochladen:**

   ```bash
   git add bench_results && git commit -m "Benchmark PC WSL" && git push
   ```

   (Beim ersten Push fragt Git nach Benutzername und Token. Alternativ die JSON-Datei aus
   `bench_results/` auf anderem Weg auf den Mac kopieren.)

---

## Vergleichen (auf dem Mac)

```bash
cd ~/Github/Reinforcement-Learning-RoboWalker && git pull && cd robowalker && source ../.venv/bin/activate && python bench.py --compare
```

Die Tabelle steht danach auch in `bench_results/VERGLEICH.md`.

**So liest man sie:**

| Spalte | Bedeutung |
|---|---|
| SAC 1 Lauf | Trainingsschritte pro Stunde für einen Lauf wie heute. Für gutes Gehen braucht es ca. 10–20 Mio. |
| bester Parallel-Wert | alle gleichzeitigen Läufe zusammen. Lohnt sich, um mehrere Varianten zu testen |
| SAC GPU | SB3 auf der Grafikkarte. Erwartung: kaum schneller, weil die Netze klein sind |
| MJX (GPU) | Physik-Schritte pro s mit vielen Robotern gleichzeitig (ohne Lernen). Ab ca. 20'000/s lohnt sich der Umbau auf GPU-Training deutlich |
| MJX Gelände | ob das Zufallsgelände (Höhenfeld) in MJX geht. Wenn nicht, bräuchte die GPU-Version ein anderes Gelände-Modell |

## Auf dem PC trainieren (Teil A)

Läufe startet man wie auf dem Mac, nur ohne `caffeinate` (unter Windows stattdessen in den
Energieoptionen den Ruhezustand ausschalten), z. B.:

```powershell
python train.py --name sac_v4c --scene terrain --init-from <pfad> --steps 1000000000 --reward ... --note "..."
```

Zuschauen: `python watch.py runs\<lauf>` bzw. `python race.py` (unter Windows ohne `mjpython`).
Die Ordner `runs/` sind nicht in Git: Um einen Lauf vom Mac auf dem PC fortzusetzen oder als Start
zu nehmen (`--init-from`), muss der Lauf-Ordner bzw. die Checkpoint-Datei kopiert werden.
