"""
RoboWalker – baut den Humanoiden aus humanoid.xml in Blender auf.

Verwendung (Blender 4.x / 5.x):
  1. humanoid.xml und dieses Skript in denselben Ordner legen.
  2. In Blender: Workspace "Scripting" -> Text -> Open -> dieses Skript -> "Run Script".
     (Oder XML_PATH unten auf den vollständigen Pfad setzen.)

Aufbau in Blender:
  - Pro MuJoCo-Body ein Empty (z.B. "thigh_l"), hierarchisch verschachtelt wie im XML.
  - Die sichtbaren Teile (Meshes) hängen an diesen Empties.
  -> Später für die RL-Wiedergabe: die Posen jedes Bodys aus MuJoCo auf die
     gleichnamigen Empties keyen, dann bewegt sich die ganze Figur.

Das Skript kann beliebig oft ausgeführt werden; die Collection "RoboWalker"
wird dabei jedes Mal neu erstellt.
"""

import math
import os
import xml.etree.ElementTree as ET

import bmesh
import bpy
from mathutils import Matrix, Vector

# ---------------------------------------------------------------- Einstellungen
XML_PATH = ""            # leer = humanoid.xml neben Skript bzw. .blend-Datei
COLLECTION = "RoboWalker"
SETUP_SCENE = True       # Boden, Licht, Kamera anlegen

# Schriftzug "FHNW" auf Bauch, Rücken und Kopf (rein optisch, nur in Blender)
ADD_LOGOS = True
LOGO_TEXT = "FHNW"
# (Name, Body, Art, Mitte der Fläche, Breite, Blickrichtung/Parameter)
LOGOS = [
    # Bauch: Vorderseite der Beckenbox (pelvis: pos 0 0 -0.06, halbe Grösse 0.08 0.13 0.05)
    ("logo_bauch",  "pelvis", "flat",   (0.080, 0.0, -0.060), 0.170, "front"),
    # Rücken: Rückseite der Brustbox (chest: pos 0 0 0.07, halbe Grösse 0.09 0.14 0.13)
    ("logo_ruecken", "torso", "flat",   (-0.090, 0.0, 0.090), 0.190, "back"),
    # Kopf: Stirn über dem Visier, um die Kopfkugel (Radius 0.1) gewölbt
    ("logo_kopf",   "head",   "sphere", (0.0, 0.0, 0.0),      0.075, (0.10, 0.62)),  # (Radius, Höhenwinkel rad)
]

# Blender-Materialien (Farbe, Metallic, Roughness, Emission)
MATERIALS = {
    "shell": ((0.82, 0.84, 0.87), 0.6, 0.30, 0.0),
    "frame": ((0.18, 0.19, 0.22), 0.8, 0.40, 0.0),
    "joint": ((0.95, 0.55, 0.10), 0.3, 0.35, 0.0),
    "visor": ((0.10, 0.75, 0.95), 0.0, 0.20, 6.0),
    "logo":  ((0.03, 0.03, 0.035), 0.1, 0.45, 0.0),
}


# ---------------------------------------------------------------- Hilfsfunktionen
def find_xml():
    candidates = []
    if XML_PATH:
        candidates.append(XML_PATH)
    if bpy.data.filepath:
        candidates.append(bpy.path.abspath("//humanoid.xml"))
    for text in bpy.data.texts:  # Pfad des im Texteditor geöffneten Skripts
        if text.filepath and text.name.endswith(".py"):
            candidates.append(os.path.join(os.path.dirname(bpy.path.abspath(text.filepath)), "humanoid.xml"))
    try:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "humanoid.xml"))
    except NameError:
        pass
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError("humanoid.xml nicht gefunden. Bitte XML_PATH oben im Skript setzen.\nGesucht: %s" % candidates)


def vec(s, n=3):
    vals = [float(x) for x in s.split()]
    return vals + [0.0] * (n - len(vals))


def get_material(name):
    mat = bpy.data.materials.get("RW_" + name)
    if mat:
        return mat
    color, metallic, rough, emission = MATERIALS.get(name, MATERIALS["shell"])
    mat = bpy.data.materials.new("RW_" + name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = (*color, 1.0)  # Farbe im Solid-Viewport
    return mat


def make_mesh(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    return me


def capsule_mesh(name, radius, half_len):
    """Kapsel entlang lokaler z-Achse: UV-Kugel, deren Hälften auseinandergezogen werden."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    for v in bm.verts:
        if v.co.z > 1e-6:
            v.co.z += half_len
        elif v.co.z < -1e-6:
            v.co.z -= half_len
    return make_mesh(name, bm)


def sphere_mesh(name, radius):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    return make_mesh(name, bm)


def box_mesh(name, hx, hy, hz):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((2 * hx, 2 * hy, 2 * hz)), verts=bm.verts)
    me = make_mesh(name, bm)
    for poly in me.polygons:
        poly.use_smooth = False
    return me


def link(obj, coll, parent=None):
    coll.objects.link(obj)
    if parent is not None:
        obj.parent = parent
        obj.matrix_parent_inverse = Matrix.Identity(4)


# ---------------------------------------------------------------- Geometrie
def build_geom(g, body_obj, coll, index):
    gtype = g.get("type", "sphere")
    name = g.get("name") or "%s_geom%d" % (body_obj.name, index)
    size = vec(g.get("size", "0.05"))
    mat = get_material(g.get("material", "shell"))
    loc = Vector(vec(g.get("pos", "0 0 0")))
    rot = Matrix.Identity(3)

    if gtype == "capsule":
        if g.get("fromto"):
            ft = vec(g.get("fromto"), 6)
            a, b = Vector(ft[:3]), Vector(ft[3:])
            loc = (a + b) / 2
            axis = b - a
            half = axis.length / 2
            rot = Vector((0, 0, 1)).rotation_difference(axis.normalized()).to_matrix()
        else:
            half = size[1]
        me = capsule_mesh(name, size[0], half)
    elif gtype == "sphere":
        me = sphere_mesh(name, size[0])
    elif gtype == "box":
        me = box_mesh(name, *size)
    else:
        print("Geom-Typ '%s' (%s) wird übersprungen" % (gtype, name))
        return

    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(mat)
    link(obj, coll, body_obj)
    obj.matrix_local = Matrix.Translation(loc) @ rot.to_4x4()

    if gtype == "box":  # abgerundete Kanten für einen saubereren Look
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = min(size) * 0.35
        bev.segments = 3
        bev.limit_method = "ANGLE"


BODIES = {}  # Body-Name -> Empty


def build_body(elem, parent_obj, coll):
    name = elem.get("name")
    empty = bpy.data.objects.new(name, None)
    BODIES[name] = empty
    empty.empty_display_type = "SPHERE"
    empty.empty_display_size = 0.03
    link(empty, coll, parent_obj)
    empty.location = Vector(vec(elem.get("pos", "0 0 0")))
    empty.rotation_mode = "QUATERNION"

    # Gelenkinfos als Custom Properties speichern (hilfreich für Posing & Wiedergabe)
    for j in elem.findall("joint"):
        empty["joint_" + j.get("name")] = "axis=%s range=%s" % (j.get("axis", ""), j.get("range", ""))

    for i, g in enumerate(elem.findall("geom")):
        build_geom(g, empty, coll, i)
    for child in elem.findall("body"):
        build_body(child, empty, coll)
    return empty


# ---------------------------------------------------------------- Schriftzug FHNW
LOGO_DEPTH = 0.0012   # halbe Materialstärke der Buchstaben (m)


def text_bmesh(text):
    """Text -> bmesh in der XY-Ebene, zentriert, Breite 1, Dicke 2*LOGO_DEPTH (bei Breite 1)."""
    cu = bpy.data.curves.new("RW_logo_tmp", "FONT")
    cu.body = text
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.offset = 0.035       # Buchstaben etwas fetter
    cu.extrude = 0.02
    cu.resolution_u = 6
    tmp = bpy.data.objects.new("RW_logo_tmp", cu)
    bpy.context.scene.collection.objects.link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp, do_unlink=True)
    bpy.data.curves.remove(cu)

    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    cx, cy, w = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs)
    for v in bm.verts:
        v.co.x = (v.co.x - cx) / w
        v.co.y = (v.co.y - cy) / w
        v.co.z = v.co.z / 0.02   # Dicke auf -1..1 normieren
    return bm


def refine(bm, max_len):
    """Lange Kanten unterteilen, damit sich der Text sauber um eine Kugel legt."""
    groups = {}
    for e in bm.edges:
        d = e.verts[0].co - e.verts[1].co
        cuts = math.ceil(math.hypot(d.x, d.y) / max_len) - 1   # nur Länge in der Textebene
        if cuts > 0:
            groups.setdefault(cuts, []).append(e)
    for cuts, edges in groups.items():
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=False)
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")


def build_logo(name, body, kind, center, width, param, coll):
    bm = text_bmesh(LOGO_TEXT)
    depth = LOGO_DEPTH
    if kind == "flat":
        # Text-x -> nach rechts aus Sicht des Betrachters, Text-y -> oben, Text-z -> Flächennormale
        if param == "front":   # Betrachter vorne (+x)
            right, normal = Vector((0, 1, 0)), Vector((1, 0, 0))
        else:                  # Betrachter hinten (-x)
            right, normal = Vector((0, -1, 0)), Vector((-1, 0, 0))
        up = Vector((0, 0, 1))
        c = Vector(center)
        for v in bm.verts:
            x, y, z = v.co
            v.co = c + right * (x * width) + up * (y * width) + normal * (z * depth + 0.4 * depth)
    else:
        radius, elev = param
        bmesh.ops.scale(bm, vec=Vector((width, width, 1.0)), verts=bm.verts)
        refine(bm, 0.003)
        for v in bm.verts:
            x, y, z = v.co
            r = radius + z * depth + 0.4 * depth
            phi = elev + y / radius                      # Höhenwinkel
            theta = x / (radius * math.cos(elev))        # Azimut (nach links/rechts)
            v.co = Vector(center) + r * Vector((math.cos(phi) * math.cos(theta),
                                                math.cos(phi) * math.sin(theta),
                                                math.sin(phi)))
    me = make_mesh(name, bm)
    for poly in me.polygons:
        poly.use_smooth = kind != "flat"
    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(get_material("logo"))
    link(obj, coll, BODIES[body])
    return obj


def build_logos(coll):
    for name, body, kind, center, width, param in LOGOS:
        if body in BODIES:
            build_logo(name, body, kind, center, width, param, coll)
        else:
            print("Body '%s' für %s nicht gefunden" % (body, name))


# ---------------------------------------------------------------- Szene
def setup_scene(coll):
    scene = bpy.context.scene

    bpy.ops.mesh.primitive_plane_add(size=20)
    floor = bpy.context.active_object
    floor.name = "RW_Floor"
    for c in floor.users_collection:
        c.objects.unlink(floor)
    coll.objects.link(floor)
    fmat = bpy.data.materials.get("RW_floor") or bpy.data.materials.new("RW_floor")
    fmat.use_nodes = True
    nodes = fmat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 40
    checker.inputs["Color1"].default_value = (0.045, 0.05, 0.06, 1)
    checker.inputs["Color2"].default_value = (0.07, 0.078, 0.09, 1)
    fmat.node_tree.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    floor.data.materials.append(fmat)

    key = bpy.data.objects.new("RW_KeyLight", bpy.data.lights.new("RW_KeyLight", "AREA"))
    key.data.energy = 450
    key.data.size = 3
    key.location = (2.5, -2.5, 3.5)
    key.rotation_euler = (math.radians(45), 0, math.radians(45))
    coll.objects.link(key)

    rim = bpy.data.objects.new("RW_RimLight", bpy.data.lights.new("RW_RimLight", "AREA"))
    rim.data.energy = 300
    rim.data.size = 2
    rim.location = (-2.5, 2.0, 2.5)
    rim.rotation_euler = (math.radians(-50), 0, math.radians(-135))
    coll.objects.link(rim)

    cam = bpy.data.objects.new("RW_Camera", bpy.data.cameras.new("RW_Camera"))
    cam.data.lens = 60
    cam.location = (3.0, -2.4, 1.25)
    target = Vector((0, 0, 0.8))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(cam)
    scene.camera = cam

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.05, 0.06, 0.08, 1)
        bg.inputs["Strength"].default_value = 0.6


def main():
    xml_path = find_xml()
    root = ET.parse(xml_path).getroot()

    old = bpy.data.collections.get(COLLECTION)
    if old:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(old)
    coll = bpy.data.collections.new(COLLECTION)
    bpy.context.scene.collection.children.link(coll)

    worldbody = root.find("worldbody")
    BODIES.clear()
    for body in worldbody.findall("body"):
        build_body(body, None, coll)

    if ADD_LOGOS:
        build_logos(coll)

    if SETUP_SCENE:
        setup_scene(coll)

    print("RoboWalker aus %s aufgebaut (%d Objekte)." % (xml_path, len(coll.objects)))


main()
