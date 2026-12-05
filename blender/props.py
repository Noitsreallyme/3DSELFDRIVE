# Traffic light rig, stop sign, cone, road markings, road edge. Run after sdlib.py.
import bpy, bmesh, math
from mathutils import Vector, Matrix

def ring_pts(r, z, n, y=None, phase=0.0):
    return [(math.cos(phase + 2 * math.pi * k / n) * r, math.sin(phase + 2 * math.pi * k / n) * r, z) for k in range(n)]

# ------------------------------------------------------------------ traffic light
def visor(bm, center, r_in, r_out, length, segs=8, mi=0):
    """Open-bottom hood (upper ~200deg arc) projecting toward -Y from center."""
    cx, cy, cz = center
    a0, a1 = math.radians(-10), math.radians(190)
    arcs = []
    for yy in (cy, cy - length):
        inner, outer = [], []
        for k in range(segs + 1):
            a = a0 + (a1 - a0) * k / segs
            inner.append(bm.verts.new((cx + math.cos(a) * r_in, yy, cz + math.sin(a) * r_in)))
            outer.append(bm.verts.new((cx + math.cos(a) * r_out, yy, cz + math.sin(a) * r_out)))
        arcs.append((inner, outer))
    (i0, o0), (i1, o1) = arcs
    for k in range(segs):
        for a, b in ((i0, i1), (o1, o0)):
            f = bm.faces.new((a[k], a[k + 1], b[k + 1], b[k])); f.material_index = mi
        f = bm.faces.new((i1[k], i1[k + 1], o1[k + 1], o1[k])); f.material_index = mi   # front lip
        f = bm.faces.new((o0[k], o0[k + 1], i0[k + 1], i0[k])); f.material_index = mi   # back
    for k in (0, segs):
        f = bm.faces.new((i0[k], o0[k], o1[k], i1[k])); f.material_index = mi

LAMP_SPACING = 0.34
LAMP_R = 0.115

def traffic_head(collection, name):
    """Head root sits at the housing centre. Faces -Y (glTF +Z). Lamps: red top, yellow, green bottom."""
    root = empty(name, collection)
    bm = bmesh.new()
    add_box(bm, (0, 0, 0), (0.40, 0.26, 1.08), mi=0, bevel=0.03)          # housing
    add_box(bm, (0, 0.10, 0), (0.62, 0.025, 1.30), mi=0, bevel=0.012)     # back plate
    add_box(bm, (0, 0.124, 0), (0.56, 0.012, 1.24), mi=1)                 # reflective border stripe
    for i in range(3):
        z = LAMP_SPACING * (1 - i)
        add_cyl(bm, (0, -0.128, z), LAMP_R + 0.02, 0.012, segs=16, axis="Y", mi=0)   # lamp bezel
        visor(bm, (0, -0.13, z), LAMP_R + 0.025, LAMP_R + 0.045, 0.20, segs=8, mi=0)
    finish(bm)
    housing = obj_from_bm(bm, name + "_Housing", collection, [mat("Housing"), mat("Reflective")])
    housing.parent = root
    for i, (state, m) in enumerate((("red", "Lamp_Red"), ("yellow", "Lamp_Yellow"), ("green", "Lamp_Green"))):
        z = LAMP_SPACING * (1 - i)
        bm = bmesh.new()
        # slightly domed lens: cone frustum with flat front
        add_cyl(bm, (0, 0, 0), LAMP_R, 0.03, segs=16, axis="Y", mi=0, radius2=LAMP_R * 0.86)
        finish(bm)
        lamp = obj_from_bm(bm, f"{name}_Lamp_{state.capitalize()}", collection, [mat(m)])
        lamp.location = (0, -0.145, z)
        lamp.parent = root
        lamp["sdviz_role"] = "lamp"
        lamp["lamp_state"] = state
    root["sdviz_asset"] = name
    return root

def traffic_rig(collection):
    """Mast-arm rig. Origin at pole base; arm runs along +X over the road; head faces -Y."""
    root = empty("TrafficLight", collection)
    bm = bmesh.new()
    add_cyl(bm, (0, 0, 3.0), 0.12, 6.0, segs=12, mi=0, radius2=0.09)           # tapered pole
    add_box(bm, (0, 0, 0.12), (0.44, 0.44, 0.24), mi=0, bevel=0.03)          # base
    add_cyl(bm, (2.4, 0, 5.75), 0.07, 4.8, segs=10, axis="X", mi=0, radius2=0.05)  # mast arm
    add_cyl(bm, (0.0, 0, 6.02), 0.10, 0.06, segs=12, mi=0)                    # cap
    # diagonal brace
    v = add_cyl(bm, (0, 0, 0), 0.03, 1.6, segs=6, mi=0)
    bmesh.ops.rotate(bm, verts=v, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(62), 3, "Y"))
    bmesh.ops.translate(bm, vec=(0.72, 0, 5.38), verts=v)
    # hanger
    add_box(bm, (3.9, 0, 5.62), (0.05, 0.05, 0.22), mi=0)
    finish(bm)
    pole = obj_from_bm(bm, "TrafficLight_Pole", collection, [mat("Metal")])
    pole.parent = root
    head = traffic_head(collection, "TrafficLight_Head")
    head.location = (3.9, 0, 4.92)
    head.parent = root
    root["sdviz_asset"] = "TrafficLight"
    return root, head

# ------------------------------------------------------------------ stop sign
def stop_sign(collection):
    root = empty("StopSign", collection)
    H = 2.15
    R = 0.75 / 2 / math.cos(math.pi / 8)
    bm = bmesh.new()
    ph = math.pi / 8
    # back plate (white border) + metal back
    for (r, y0, y1, mi) in ((R, 0.0, 0.02, 1), (R * 0.90, -0.004, 0.0, 0)):
        a = [bm.verts.new((x, y0, z + H)) for (x, z, _) in ring_pts(r, 0, 8, phase=ph)]
        b = [bm.verts.new((x, y1, z + H)) for (x, z, _) in ring_pts(r, 0, 8, phase=ph)]
        fa = bm.faces.new(a); fa.material_index = mi
        fb = bm.faces.new(list(reversed(b))); fb.material_index = 2 if mi == 1 else mi
        for k in range(8):
            f = bm.faces.new((a[k], a[(k + 1) % 8], b[(k + 1) % 8], b[k])); f.material_index = mi
    add_box(bm, (0, 0.045, H / 2 + 0.2), (0.06, 0.06, H + 0.4), mi=2)        # square post
    add_box(bm, (0, 0.03, H + 0.2), (0.08, 0.025, 0.06), mi=2)
    add_box(bm, (0, 0.03, H - 0.2), (0.08, 0.025, 0.06), mi=2)
    finish(bm)
    sign = obj_from_bm(bm, "StopSign_Plate", collection, [mat("Sign_Red"), mat("Sign_White"), mat("Metal")])
    sign.parent = root
    # STOP lettering, converted to a flat mesh
    cu = bpy.data.curves.new("StopText", "FONT")
    cu.body = "STOP"
    cu.align_x = "CENTER"; cu.align_y = "CENTER"
    cu.size = 0.25
    cu.extrude = 0.0
    cu.space_character = 1.05
    cu.resolution_u = 2
    t = bpy.data.objects.new("StopSign_Text", cu)
    collection.objects.link(t)
    t.rotation_euler = (math.pi / 2, 0, 0)
    t.location = (0, -0.006, H - 0.005)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(t.evaluated_get(dg))
    me.transform(t.matrix_world)
    bpy.data.objects.remove(t, do_unlink=True)
    me.materials.clear(); me.materials.append(mat("Sign_White"))
    txt = bpy.data.objects.new("StopSign_Text", me)
    collection.objects.link(txt)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = False
    txt.parent = root
    root["sdviz_asset"] = "StopSign"
    return root

# ------------------------------------------------------------------ cone
def cone(collection):
    root = empty("Cone", collection)
    bm = bmesh.new()
    add_box(bm, (0, 0, 0.018), (0.38, 0.38, 0.036), mi=0, bevel=0.02)
    n = 16
    H0, H1, R0, R1 = 0.036, 0.70, 0.16, 0.028
    zs = [H0, 0.20, 0.30, 0.40, 0.46, H1]       # bands: orange, WHITE, orange, white, orange
    rings = []
    for z in zs:
        t = (z - H0) / (H1 - H0)
        rings.append(ring_pts(R0 + (R1 - R0) * t, z, n))
    band = {0: 0, 1: 1, 2: 0, 3: 1, 4: 0}
    loft(bm, rings, mi_fn=lambda i, j: band[i], cap_start=False, cap_end=True)
    finish(bm)
    o = obj_from_bm(bm, "Cone_Mesh", collection, [mat("Cone_Orange"), mat("Reflective")])
    o.parent = root
    root["sdviz_asset"] = "Cone"
    return root

# ------------------------------------------------------------------ markings and road edge
Z_MARK = 0.006

def flat_strip(bm, x0, x1, y0, y1, mi=0, z=Z_MARK):
    vs = [bm.verts.new(p) for p in ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))]
    f = bm.faces.new(vs); f.material_index = mi
    if f.normal.z < 0:
        f.normal_flip()
    return f

def marking(collection, name, strips, matname, note):
    """strips: list of (x0, x1, y0, y1). Length runs along Y (forward = -Y)."""
    bm = bmesh.new()
    for s in strips:
        flat_strip(bm, *s)
    o = obj_from_bm(bm, name, collection, [mat(matname)])
    o["sdviz_asset"] = name
    o["note"] = note
    return o

def curb(collection):
    """1 m unit along Y. Road-side curb face at x=0 rising to +X; shoulder strip beyond."""
    prof = [(0.0, 0.0), (0.03, 0.15), (0.06, 0.16), (0.28, 0.16), (0.30, 0.15), (1.30, 0.15), (1.30, 0.0)]
    bm = bmesh.new()
    a = [bm.verts.new((x, -0.5, z)) for x, z in prof]
    b = [bm.verts.new((x, 0.5, z)) for x, z in prof]
    for k in range(len(prof) - 1):
        f = bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))
        f.material_index = 0 if prof[k][0] < 0.29 else 1
    bm.faces.new(list(reversed(a))).material_index = 0
    bm.faces.new(b).material_index = 0
    finish(bm)
    o = obj_from_bm(bm, "RoadEdge_Curb", collection, [mat("Concrete"), mat("Grass")])
    o["sdviz_asset"] = "RoadEdge_Curb"
    o["note"] = "1 m unit along forward axis; road edge at x=0, kerb rises toward +X (glTF +X = left). Mirror X for the right side."
    return o

def road_segment(collection):
    bm = bmesh.new()
    flat_strip(bm, -1.85, 1.85, -0.5, 0.5, z=0.0)
    o = obj_from_bm(bm, "Road_Lane", collection, [mat("Asphalt")])
    o["sdviz_asset"] = "Road_Lane"
    o["note"] = "One 3.7 m wide lane, 1 m long unit; scale along forward axis."
    return o
