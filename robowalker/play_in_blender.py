"""
RoboWalker – gelernte Bewegung in Blender abspielen.

Verwendung:
  1. Mit evaluate.py eine rollout.npz erzeugen (liegt dann in runs/<lauf>/rollout.npz).
  2. robowalker.blend öffnen (oder vorher build_humanoid_blender.py ausführen).
  3. Scripting-Tab -> dieses Skript öffnen -> "Run Script" -> Leertaste zum Abspielen.

Ohne Angabe von ROLLOUT_PATH wird die neueste runs/*/rollout.npz im Projektordner genommen.
Jeder MuJoCo-Body bekommt pro Frame einen Keyframe (Position + Rotation) auf das gleichnamige Empty.
"""

import glob
import os

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROLLOUT_PATH = ""        # leer = neueste runs/*/rollout.npz
FOLLOW_CAMERA = True     # Kamera läuft mit der Figur mit


def project_dir():
    if bpy.data.filepath:
        return os.path.dirname(bpy.data.filepath)
    for text in bpy.data.texts:
        if text.filepath:
            return os.path.dirname(bpy.path.abspath(text.filepath))
    return os.getcwd()


def find_rollout():
    if ROLLOUT_PATH:
        return bpy.path.abspath(ROLLOUT_PATH)
    base = project_dir()
    found = glob.glob(os.path.join(base, "runs", "*", "rollout.npz")) + glob.glob(os.path.join(base, "rollout.npz"))
    if not found:
        raise FileNotFoundError("Keine rollout.npz gefunden. Zuerst evaluate.py ausführen oder ROLLOUT_PATH setzen.")
    return max(found, key=os.path.getmtime)


def ensure_robot():
    if "torso" in bpy.data.objects:
        return
    script = os.path.join(project_dir(), "build_humanoid_blender.py")
    print("Figur fehlt – baue sie mit", script)
    exec(compile(open(script).read(), script, "exec"), {"__name__": "__main__", "__file__": script})


def main():
    path = find_rollout()
    ensure_robot()
    data = np.load(path)
    names = [str(n) for n in data["body_names"]]
    xpos, xquat = data["xpos"], data["xquat"]
    fps = int(data["fps"])
    n_frames = xpos.shape[0]

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, n_frames

    bodies = [(i, bpy.data.objects[n]) for i, n in enumerate(names) if n in bpy.data.objects]
    index = {n: i for i, n in enumerate(names)}
    for _, obj in bodies:
        obj.animation_data_clear()
        obj.rotation_mode = "QUATERNION"

    follow = None
    cam = scene.camera
    if FOLLOW_CAMERA and cam is not None:
        follow = bpy.data.objects.get("RW_Follow")
        if follow is None:
            follow = bpy.data.objects.new("RW_Follow", None)
            (cam.users_collection[0] if cam.users_collection else scene.collection).objects.link(follow)
        follow.animation_data_clear()
        follow.location = (0, 0, 0)
        if cam.parent != follow:
            mw = cam.matrix_world.copy()
            cam.parent = follow
            cam.matrix_parent_inverse = Matrix.Identity(4)
            cam.matrix_world = mw

    prev_q = {}
    for f in range(n_frames):
        world = {}
        for i, obj in bodies:
            q = Quaternion(xquat[f, i])
            if i in prev_q and prev_q[i].dot(q) < 0:   # Vorzeichen stetig halten -> keine Sprünge
                q.negate()
            prev_q[i] = q
            world[obj.name] = Matrix.Translation(Vector(xpos[f, i])) @ q.to_matrix().to_4x4()

        for i, obj in bodies:
            m = world[obj.name]
            if obj.parent is not None and obj.parent.name in world:
                m = world[obj.parent.name].inverted() @ m
            loc, rot, _ = m.decompose()
            if obj.name in prev_q and obj.rotation_quaternion.dot(rot) < 0 and f > 0:
                rot.negate()
            obj.location = loc
            obj.rotation_quaternion = rot
            obj.keyframe_insert("location", frame=f + 1)
            obj.keyframe_insert("rotation_quaternion", frame=f + 1)

        if follow is not None and "torso" in index:
            tx, ty = xpos[f, index["torso"]][:2]
            follow.location = (tx, ty, 0)
            follow.keyframe_insert("location", frame=f + 1)

    scene.frame_set(1)
    print(f"Rollout geladen: {path} ({n_frames} Frames, {n_frames / fps:.1f} s). Leertaste = Abspielen.")


main()
