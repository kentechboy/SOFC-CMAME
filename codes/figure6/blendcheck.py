"""Check each saved block against its voltage interval and current strip."""

from pathlib import Path
import csv

import bpy

p = Path(bpy.data.filepath).parent / "margins.csv"
assert bpy.data.texts["margins.csv"].as_string() == p.read_text()
with p.open() as stream:
    rows = list(csv.DictReader(stream))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
assert sorted(o["strip"] for o in meshes) == list(range(24, 64))
assert len(rows) == 4520 and bpy.context.scene.camera.data.type == "ORTHO"
checked = 0
for obj in meshes:
    strip = [r for r in rows if round(float(r["j0"]) * 160) == obj["strip"]]
    mesh = obj.data
    assert len(mesh.vertices) == 8 * len(strip) and len(mesh.polygons) == 6 * len(strip)
    for i, r in enumerate(strip):
        top = mesh.polygons[i * 6 + 1]
        assert mesh.materials[top.material_index].name == r["status"]
        lower, upper = int(r["lower_100nV"]), int(r["upper_100nV"])
        assert r["status"] == ("pass" if lower >= 0 else "fail" if upper < 0 else "open")
        for v, (j, q) in zip(
            top.vertices, [("j0", "q0"), ("j1", "q0"), ("j1", "q1"), ("j0", "q1")]
        ):
            coord = obj.matrix_world @ mesh.vertices[v].co
            assert abs(coord.x - (float(r[j]) - 0.15) * 32) < 1e-6
            assert abs(coord.y - (float(r[q]) - 50) * 0.224) < 1e-6
            assert abs(coord.z - (lower / 1e8 + 4.5) * 0.49) < 1e-6
        checked += 1
assert checked == 4520
print("PASS saved Blender coordinates, heights, classifications and embedded data for 4520 blocks")
