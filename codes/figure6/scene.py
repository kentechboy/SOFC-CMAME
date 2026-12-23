"""Render the lower voltage margins as blocks, coloured by the two-sided interval test."""

import bpy

import csv
import math
import sys
from pathlib import Path

from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

root = Path(__file__).resolve().parent
with (root / "margins.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 4520
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 16
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 2
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.render.image_settings.color_depth = "8"
sc.render.resolution_percentage = 100
width = int(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else 2200
sc.render.resolution_x = width
sc.render.resolution_y = int(0.8 * width)
sc.render.filepath = "//surface.png"
world = bpy.data.worlds.new("Diffuse sky")
world.use_nodes = True
world.node_tree.nodes.get("Background").inputs[0].default_value = (0.66, 0.72, 0.79, 1)
world.node_tree.nodes.get("Background").inputs[1].default_value = 0.84
sc.world = world


def material(name, c):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*c, 1)
    node = mat.node_tree.nodes.get("Principled BSDF")
    node.inputs[0].default_value = mat.diffuse_color
    node.inputs["Roughness"].default_value = 0.84
    node.inputs["Specular"].default_value = 0.16
    return mat


palette = {
    k: material(k, c)
    for k, c in {
        "pass": (0.002, 0.188, 0.179),
        "open": (0.39, 0.477, 0.555),
        "fail": (0.61, 0.115, 0.018),
    }.items()
}
side = {
    k: material(k + " / risers", tuple(0.77 * c for c in v.diffuse_color[:3]))
    for k, v in palette.items()
}
X, Y, Z = 8.0, 5.6, 0.49


def point(j, q, m):
    return Vector(((j - 0.15) * 32, (q - 50) * 0.224, (m + 4.5) * Z))


states = ["fail", "open", "pass"]


def strip(k):
    verts = []
    faces = []
    material_indices = []
    cells = [r for r in rows if round(float(r["j0"]) * 160) == k]
    assert cells[0]["q0"] == "50.0" and cells[-1]["q1"] == "75.0"
    for r in cells:
        a, b, q0, q1 = [float(r[name]) for name in ["j0", "j1", "q0", "q1"]]
        low = int(r["lower_100nV"]) / 1.0e8
        status_index = states.index(r["status"])
        v = len(verts)
        assert -4.5 < low < 4
        corners = ((a, q0), (b, q0), (b, q1), (a, q1))
        for height in (-4.5, low):
            verts.extend(point(j, q, height) for j, q in corners)
        # The base and top wind in opposite directions for outward normals.
        faces.append((v + 3, v + 2, v + 1, v))
        faces.append((v + 4, v + 5, v + 6, v + 7))
        for i in range(4):
            first, second = v + i, v + (i + 1) % 4
            faces.append((first, second, second + 4, first + 4))
        material_indices.extend([status_index + 3, status_index] + [status_index + 3] * 4)
    mesh = bpy.data.meshes.new("Feed cells")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"Current strip {k:02d}", mesh)
    sc.collection.objects.link(obj)
    obj["strip"] = k
    for group in [palette, side]:
        for state in states:
            mesh.materials.append(group[state])
    for poly, index in zip(mesh.polygons, material_indices):
        poly.material_index = index
    bevel = obj.modifiers.new("Edge highlight", "BEVEL")
    bevel.width = 0.002
    bevel.segments = 1


for k in range(24, 64):
    strip(k)


def orient(o, d):
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


cam = bpy.data.cameras.new("Orthographic data camera")
cam.type = "ORTHO"
cam.ortho_scale = 10.25
c = bpy.data.objects.new("Data camera", cam)
sc.collection.objects.link(c)
sc.camera = c
theta = math.radians(21)
phi = math.radians(25)
eye = Vector((math.sin(theta) * math.cos(phi), -math.cos(theta) * math.cos(phi), math.sin(phi)))
target = Vector((X / 2, Y / 2, 4.2 * Z))
c.location = target + eye * 26
orient(c, -eye)
for name, loc, energy, size in [("Key", (-1, -3, 12), 1400, 7), ("Fill", (11, 3, 9), 800, 6)]:
    light = bpy.data.lights.new(name, "AREA")
    light.energy = energy
    light.size = size
    o = bpy.data.objects.new(name, light)
    sc.collection.objects.link(o)
    o.location = loc
    orient(o, target - o.location)
bpy.context.view_layer.update()
with (root / "projection.tex").open("w") as f:

    def project(label, j, q, m):
        uv = world_to_camera_view(sc, c, point(j, q, m))
        assert 0 < uv.x < 1 and 0 < uv.y < 1
        f.write(f"\\coordinate ({label}) at ({uv.x * 200:.5f},{uv.y * 160:.5f});\n")

    for j in (15, 20, 25, 30, 35, 40):
        project(f"x{j}", j / 100, 50, -4.5)
    for q in (50, 60, 70, 75):
        project(f"y{q}", 0.40, q, -4.5)
    for k, m in enumerate([-4.5, -4, -2, 0, 2, 4]):
        for label, j, q in [("z", 0.15, 50), ("b", 0.15, 75), ("e", 0.4, 75)]:
            project(f"{label}{k}", j, q, m)
    for q in (60, 70):
        edges = []
        for k in range(24, 64):
            (row,) = [
                r
                for r in rows
                if float(r["q0"]) <= q < float(r["q1"]) and int(float(r["j0"]) * 160) == k
            ]
            for i in [k, k + 1]:
                label = f"path{q}n{len(edges)}"
                project(label, i / 160, q, int(row["lower_100nV"]) / 1e8)
                edges.append(f"({label})")
        f.write("\\def\\" + ("sixty" if q == 60 else "seventy") + "{" + "--".join(edges) + "}\n")
bpy.data.texts.new("margins.csv").write((root / "margins.csv").read_text())
bpy.context.preferences.filepaths.save_version = 0
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.spaces.active.shading.color_type = "MATERIAL"
bpy.ops.wm.save_as_mainfile(filepath=str(root / "Operating_margin.blend"))
bpy.ops.render.render(write_still=True)
