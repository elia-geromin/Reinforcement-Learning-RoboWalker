"""
Live-Fenster (MuJoCo-Viewer) für Training und Zuschauen.

Wird von train.py (--live) und watch.py verwendet.
macOS: der interaktive Viewer braucht "mjpython" statt "python" (kommt mit dem mujoco-Paket):
    mjpython train.py --live
    mjpython watch.py runs/sac_v1

Bedienung im Fenster: Maus ziehen = Kamera drehen, Scrollen = Zoom.
Fenster schliessen beendet nur die Anzeige, das Training läuft weiter.
"""

import sys
import time

import mujoco


class LiveViewer:
    def __init__(self, model, data, title_hint=""):
        self.model = model
        self.handle = None
        self.closed = False
        try:
            import mujoco.viewer
            self.handle = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        except RuntimeError as e:
            if sys.platform == "darwin" and "mjpython" in str(e):
                raise SystemExit(
                    "\nAuf dem Mac muss das Live-Fenster mit 'mjpython' gestartet werden, z.B.:\n"
                    f"    mjpython {' '.join(sys.argv)}\n"
                ) from e
            raise
        torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        with self.handle.lock():
            cam = self.handle.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING   # Kamera folgt dem Roboter
            cam.trackbodyid = torso
            cam.distance = 3.5
            cam.azimuth = 90       # von der Seite
            cam.elevation = -12
        self._last_sync = 0.0
        self._last_text = 0.0

    @property
    def running(self):
        if self.handle is None or self.closed:
            return False
        if not self.handle.is_running():
            self.closed = True
            print("Live-Fenster geschlossen – läuft ohne Anzeige weiter.")
            return False
        return True

    def show(self, texts_left, texts_right, realtime_dt=None):
        """Bild aktualisieren. texts: Zeilen (Liste von Strings) für links/rechts oben."""
        if not self.running:
            return
        now = time.perf_counter()
        if now - self._last_text > 0.5:  # set_texts wartet aufs nächste Bild -> nur 2x pro Sekunde
            self._last_text = now
            self._set_texts(texts_left, texts_right)
        self.handle.sync()
        if realtime_dt:  # auf Echtzeit bremsen
            wait = realtime_dt - (time.perf_counter() - self._last_sync)
            if wait > 0:
                time.sleep(wait)
        self._last_sync = time.perf_counter()

    def _set_texts(self, texts_left, texts_right):
        try:
            self.handle.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   "\n".join(texts_left), "\n".join(texts_right)))
        except AttributeError:
            pass  # ältere mujoco-Version ohne Text-Overlay

    def update_terrain(self, env):
        """Szene terrain: nach jedem Reset das neue Gelände ins Fenster laden."""
        hid = getattr(env, "_hfield_id", -1)
        if hid >= 0 and self.handle is not None and self.running:
            self.handle.update_hfield(hid)

    def close(self):
        if self.handle is not None:
            self.handle.close()
