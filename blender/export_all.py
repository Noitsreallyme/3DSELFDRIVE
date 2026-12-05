import bpy, os, json
D = "/Users/macm1/Documents/SelfDrivingPhone/sdviz/assets/"
exec(open(D + "blender/sdlib.py").read())
OUT = D + "models/"
os.makedirs(OUT, exist_ok=True)
for c in ("Vehicles", "Props", "Road"):
    bpy.data.collections[c].hide_viewport = False
    bpy.data.collections[c].hide_render = False

# tidy: drop orphan data, validate booleaned meshes, mesh name = object name
for me in list(bpy.data.meshes):
    if me.users == 0:
        bpy.data.meshes.remove(me)
for o in bpy.data.objects:
    if o.type == "MESH":
        o.data.validate(clean_customdata=False)
        o.data.name = o.name

roots = ["EgoCar", "Sedan", "SUV", "Pickup", "BoxTruck", "Bus",
         "TrafficLight", "TrafficLightHead", "StopSign", "Cone",
         "Lane_Dash_White", "Lane_Solid_White", "Lane_Solid_Yellow", "Lane_DoubleYellow",
         "StopLine", "Crosswalk_Bar", "RoadEdge_Curb", "Road_Lane"]
saved = {}
for n in roots:
    r = bpy.data.objects[n]
    saved[n] = r.location.copy()
    r.location = (0, 0, 0)
bpy.context.view_layer.update()
# apply rotation/scale on every mesh (locations kept: they are the pivots, e.g. wheel hubs)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
apply_transforms(meshes)

manifest = {}
for n in roots:
    r = bpy.data.objects[n]
    path = OUT + n + ".glb"
    export_glb(r, path)
    objs = [r] + list(r.children_recursive)
    ms = sorted({s.material.name for o in objs if o.type == "MESH" for s in o.material_slots if s.material})
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs if o.type == "MESH")
    # world-space bounds
    import mathutils
    pts = [o.matrix_world @ mathutils.Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
    if pts:
        lo = [min(p[i] for p in pts) for i in range(3)]
        hi = [max(p[i] for p in pts) for i in range(3)]
        # report in glTF axes: x, y(up)=blender z, z(forward)=-blender y
        size = [round(hi[0] - lo[0], 3), round(hi[2] - lo[2], 3), round(hi[1] - lo[1], 3)]
    else:
        size = None
    manifest[n] = {"file": "models/" + n + ".glb", "nodes": [o.name for o in objs],
                   "materials": ms, "triangles": tris, "size_xyz_m_gltf": size,
                   "bytes": os.path.getsize(path)}
for n in roots:
    bpy.data.objects[n].location = saved[n]
json.dump(manifest, open(D + "manifest.json", "w"), indent=2)
bpy.ops.wm.save_as_mainfile(filepath=D + "blender/sdviz_assets.blend", copy=True)
print(json.dumps({k: (v["triangles"], v["size_xyz_m_gltf"], v["bytes"]) for k, v in manifest.items()}))
