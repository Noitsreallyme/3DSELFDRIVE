# sdviz asset helpers, executed inside Blender (bpy + bmesh).
# Conventions (Blender side):  +Z up, vehicle front faces -Y, +X is the vehicle's left.
# glTF export (+Y up) turns that into: +Y up, front faces +Z, +X left (glTF standard).
# Units are metres. Every asset's root origin sits on the ground (z=0) at its footprint centre.
import bpy, bmesh, math
from mathutils import Vector, Matrix

# ---------------------------------------------------------------- materials
PALETTE = {
    # name: (base rgb, roughness, metallic, emission rgb or None)
    "Paint":        ((0.80, 0.80, 0.82), 0.45, 0.0, None),   # swappable at runtime
    "Trim":         ((0.035, 0.037, 0.042), 0.8, 0.0, None),
    "Glass":        ((0.05, 0.07, 0.09), 0.15, 0.0, None),
    "Tire":         ((0.02, 0.02, 0.022), 0.95, 0.0, None),
    "Rim":          ((0.16, 0.165, 0.175), 0.35, 0.6, None),
    "HeadLight":    ((1.0, 0.97, 0.90), 0.3, 0.0, (1.0, 0.97, 0.90)),
    "TailLight":    ((0.75, 0.02, 0.02), 0.3, 0.0, (1.0, 0.03, 0.02)),
    "Amber":        ((1.0, 0.45, 0.02), 0.3, 0.0, (1.0, 0.45, 0.02)),
    "Metal":        ((0.42, 0.44, 0.47), 0.5, 1.0, None),
    "Housing":      ((0.03, 0.035, 0.03), 0.7, 0.0, None),
    "Lamp_Red":     ((0.90, 0.05, 0.04), 0.25, 0.0, (1.0, 0.06, 0.04)),
    "Lamp_Yellow":  ((1.0, 0.70, 0.05), 0.25, 0.0, (1.0, 0.72, 0.05)),
    "Lamp_Green":   ((0.05, 0.90, 0.45), 0.25, 0.0, (0.05, 1.0, 0.50)),
    "Sign_Red":     ((0.72, 0.03, 0.04), 0.6, 0.0, None),
    "Sign_White":   ((0.95, 0.95, 0.95), 0.6, 0.0, None),
    "Cone_Orange":  ((1.0, 0.28, 0.02), 0.7, 0.0, None),
    "Reflective":   ((0.95, 0.95, 0.95), 0.4, 0.0, None),
    "Marking_White":((0.97, 0.97, 0.97), 0.8, 0.0, None),
    "Marking_Yellow":((0.95, 0.70, 0.08), 0.8, 0.0, None),
    "Concrete":     ((0.84, 0.85, 0.84), 0.9, 0.0, None),
    "Asphalt":      ((0.70, 0.73, 0.73), 0.95, 0.0, None),   # light-theme road (dashboard look)
    "Grass":        ((0.66, 0.72, 0.66), 1.0, 0.0, None),
    "Interior":     ((0.06, 0.06, 0.065), 0.9, 0.0, None),
}

def mat(name):
    """Get or create a flat Principled-BSDF-only material from PALETTE."""
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    rgb, rough, metal, emis = PALETTE[name]
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL"):
            nt.nodes.remove(n)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) or nt.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
    if not out.inputs[0].is_linked:
        nt.links.new(bsdf.outputs[0], out.inputs[0])
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emis:
        bsdf.inputs["Emission Color"].default_value = (*emis, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.0
    else:
        bsdf.inputs["Emission Strength"].default_value = 0.0
    m.diffuse_color = (*rgb, 1.0)
    return m

# ---------------------------------------------------------------- object plumbing
def coll(name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c

def wipe_collection(name):
    c = bpy.data.collections.get(name)
    if c is None:
        return coll(name)
    for o in list(c.all_objects):
        bpy.data.objects.remove(o, do_unlink=True)
    return c

def obj_from_bm(bm, name, collection, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    for m in mats:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    collection.objects.link(o)
    for p in me.polygons:
        p.use_smooth = False
    return o

def empty(name, collection, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "PLAIN_AXES"
    e.empty_display_size = 0.5
    e.location = loc
    collection.objects.link(e)
    return e

def parent_keep(child, parent):
    mw = child.matrix_world.copy()
    child.parent = parent
    child.matrix_world = mw

# ---------------------------------------------------------------- primitives (bmesh)
def add_box(bm, center, size, mi=0, bevel=0.0):
    r = bmesh.ops.create_cube(bm, size=1.0)
    vs = r["verts"]
    bmesh.ops.scale(bm, vec=Vector(size), verts=vs)
    bmesh.ops.translate(bm, vec=Vector(center), verts=vs)
    faces = list({f for v in vs for f in v.link_faces})
    for f in faces:
        f.material_index = mi
    if bevel > 0:
        edges = list({e for v in vs for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect="EDGES", profile=0.5)
    return vs

def add_cyl(bm, center, radius, depth, segs=12, axis="Z", mi=0, radius2=None, cap=True):
    r = bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segs,
                              radius1=radius, radius2=radius if radius2 is None else radius2, depth=depth)
    vs = r["verts"]
    if axis == "X":
        bmesh.ops.rotate(bm, verts=vs, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
    elif axis == "Y":
        bmesh.ops.rotate(bm, verts=vs, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"))
    bmesh.ops.translate(bm, vec=Vector(center), verts=vs)
    for f in {f for v in vs for f in v.link_faces}:
        f.material_index = mi
    return vs

def loft(bm, rings, mi_fn=None, cap_start=True, cap_end=True):
    """rings: list of lists of (x,y,z); all same length; closed loops. Returns (vert rings, side faces grid)."""
    vr = [[bm.verts.new(p) for p in ring] for ring in rings]
    n = len(rings[0])
    grid = []
    for i in range(len(vr) - 1):
        row = []
        for j in range(n):
            a, b = vr[i][j], vr[i][(j + 1) % n]
            c, d = vr[i + 1][(j + 1) % n], vr[i + 1][j]
            f = bm.faces.new((a, b, c, d))
            if mi_fn:
                f.material_index = mi_fn(i, j)
            row.append(f)
        grid.append(row)
    caps = []
    if cap_start:
        caps.append(bm.faces.new(list(reversed(vr[0]))))
    if cap_end:
        caps.append(bm.faces.new(vr[-1]))
    return vr, grid, caps

def finish(bm):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

# ---------------------------------------------------------------- wheels
def wheel_mesh(name, collection, radius, width, rim_ratio=0.62, segs=16, tire_mi=0, rim_mi=1, mats=None, side=1):
    """Wheel centred at origin, axle along X. side=+1 for left wheels (outer face at +X), -1 for right."""
    bm = bmesh.new()
    hw = width / 2
    # tire: lofted ring profile (tread + sidewall chamfers)
    prof = [  # (x offset, radius)
        (-hw, radius * 0.86), (-hw * 0.82, radius), (hw * 0.82, radius), (hw, radius * 0.86),
        (hw, radius * rim_ratio), (-hw, radius * rim_ratio)]
    rings = []
    for k in range(segs):
        a = 2 * math.pi * k / segs
        rings.append([(x, math.cos(a) * r, math.sin(a) * r) for (x, r) in prof])
    # build tire as revolve: faces between consecutive angle rings
    vr = [[bm.verts.new(p) for p in ring] for ring in rings]
    for k in range(segs):
        A, B = vr[k], vr[(k + 1) % segs]
        for j in range(len(prof)):
            j2 = (j + 1) % len(prof)
            f = bm.faces.new((A[j], A[j2], B[j2], B[j]))
            f.material_index = tire_mi
    # rim disc on outer face, slightly recessed, with 5 spoke-ish hub
    ox = side * hw * 0.55
    rim = add_cyl(bm, (ox, 0, 0), radius * rim_ratio, hw * 0.25, segs=segs, axis="X", mi=rim_mi)
    hub = add_cyl(bm, (ox + side * hw * 0.18, 0, 0), radius * rim_ratio * 0.28, hw * 0.2, segs=8, axis="X", mi=tire_mi)
    # inner dark disc so you can't see through
    add_cyl(bm, (-side * hw * 0.55, 0, 0), radius * rim_ratio, hw * 0.1, segs=segs, axis="X", mi=tire_mi)
    finish(bm)
    return obj_from_bm(bm, name, collection, mats)

# ---------------------------------------------------------------- vehicle body loft
def body_loft(bm, stations, mi_paint=0, mi_glass=1, mi_trim=2):
    """
    stations: list of dicts along the vehicle from FRONT (-Y) to REAR (+Y):
      y, zb (bottom), zs (sill/cladding top), zbelt (window line), zr (roof/top),
      wb (half width at bottom/sill), wbelt (half width at belt), wr (half width at top),
      optional zw/ww (waist shoulder bulge), crown (roof centre rise),
      glass_side (bool), glass_top (bool: top faces toward NEXT station are glass)
    Ring (looking from the front, right side first, clockwise): 11 verts.
    """
    rings = []
    for s in stations:
        zw = s.get("zw", s["zs"] + (s["zbelt"] - s["zs"]) * 0.55)
        ww = s.get("ww", max(s["wb"], s["wbelt"]) * 1.012)
        cr = s.get("crown", 0.025)
        y = s["y"]
        ring = [
            (-s["wb"] * 0.93, y, s["zb"]),   # 0 bottom R
            (-s["wb"], y, s["zs"]),          # 1 sill R
            (-ww, y, zw),                    # 2 waist R
            (-s["wbelt"], y, s["zbelt"]),    # 3 belt R
            (-s["wr"], y, s["zr"]),          # 4 roof R
            (0.0, y, s["zr"] + cr),          # 5 roof centre
            (s["wr"], y, s["zr"]),           # 6 roof L
            (s["wbelt"], y, s["zbelt"]),     # 7 belt L
            (ww, y, zw),                     # 8 waist L
            (s["wb"], y, s["zs"]),           # 9 sill L
            (s["wb"] * 0.93, y, s["zb"]),    # 10 bottom L
        ]
        rings.append(ring)

    def mi(i, j):
        s, n = stations[i], stations[i + 1]
        if j in (0, 9, 10):
            return mi_trim
        if j in (3, 6) and s.get("glass_side") and n.get("glass_side"):
            return mi_glass
        if j in (4, 5) and s.get("glass_top"):
            return mi_glass
        return mi_paint
    vr, grid, caps = loft(bm, rings, mi)
    for c in caps:
        c.material_index = mi_paint
    return vr, grid, caps

def inset_material_faces(bm, mi, thickness, depth=0.0):
    faces = [f for f in bm.faces if f.material_index == mi]
    if not faces:
        return []
    res = bmesh.ops.inset_region(bm, faces=faces, thickness=thickness, depth=depth, use_even_offset=True)
    # faces created by inset (the frame) become trim; inner faces keep glass
    return res["faces"]

# ---------------------------------------------------------------- export
def export_glb(root, path, extra_objs=()):
    bpy.ops.object.select_all(action="DESELECT")
    objs = [root] + list(root.children_recursive) + list(extra_objs)
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_yup=True,
        export_apply=True, export_texcoords=True, export_normals=True, export_tangents=False,
        export_materials="EXPORT", export_cameras=False, export_lights=False,
        export_animations=False, export_extras=True)
    bpy.ops.object.select_all(action="DESELECT")

def apply_transforms(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")
