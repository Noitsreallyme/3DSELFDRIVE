# Builds the vehicle set. Run inside Blender after sdlib.py:
#   exec(open(".../sdlib.py").read()); exec(open(".../vehicles.py").read())
import bpy, bmesh, math
from mathutils import Vector

MI_PAINT, MI_GLASS, MI_TRIM, MI_HEAD, MI_TAIL, MI_AMBER = range(6)
BODY_MATS = ["Paint", "Glass", "Trim", "HeadLight", "TailLight", "Amber"]

def S(y, zb, zs, zbelt, zr, wb, wbelt, wr, gs=False, gt=False):
    return dict(y=y, zb=zb, zs=zs, zbelt=zbelt, zr=zr, wb=wb, wbelt=wbelt, wr=wr, glass_side=gs, glass_top=gt)

def glass_frames(bm, thickness=0.045, depth=-0.012, individual=True):
    """Frame each side window on its own (gives pillars); top glass (windshield/roof/rear) as one region."""
    glass = [f for f in bm.faces if f.material_index == MI_GLASS]
    side = [f for f in glass if abs(f.normal.z) < 0.55]
    top = [f for f in glass if abs(f.normal.z) >= 0.55]
    new = []
    if side:
        new += bmesh.ops.inset_individual(bm, faces=side, thickness=thickness, depth=depth, use_even_offset=True)["faces"]
    if top:
        new += bmesh.ops.inset_region(bm, faces=top, thickness=thickness, depth=depth, use_even_offset=True)["faces"]
    for f in new:
        f.material_index = MI_TRIM

def light(bm, center, size, mi, bevel=0.0):
    add_box(bm, center, size, mi=mi, bevel=bevel)

def cut_wheel_wells(body, wheels, radius, depth_in=0.32):
    """Boolean-carve a pocket for each wheel (from the outside in), lined with Trim."""
    col = body.users_collection[0]
    for (x, y, z) in wheels:
        bm = bmesh.new()
        side = 1 if x > 0 else -1
        w = 0.9
        add_cyl(bm, (x + side * (w / 2 - depth_in), y, z), radius, w, segs=14, axis="X", mi=0)
        cutter = obj_from_bm(bm, "_cutter", col, [mat("Trim")])
        mod = body.modifiers.new("well", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.object = cutter
        mod.material_mode = "TRANSFER"
        mod.use_self = True
        mod.use_hole_tolerant = True
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)

def make_vehicle(name, collection, stations, wheel_r, wheel_w, track, axles, extras=None,
                 well_r=None, extra_bodies=None, frame_thick=0.045, z_wheel=None):
    """axles: list of y positions. Front wheels are those with y < 0."""
    root = empty(name, collection)
    bm = bmesh.new()
    body_loft(bm, stations, MI_PAINT, MI_GLASS, MI_TRIM)
    if extra_bodies:
        extra_bodies(bm)
    finish(bm)
    glass_frames(bm, thickness=frame_thick)
    if extras:
        extras(bm)
    finish(bm)
    body = obj_from_bm(bm, name + "_Body", collection, [mat(m) for m in BODY_MATS])
    zc = wheel_r if z_wheel is None else z_wheel
    wpos = []
    for ay in axles:
        for sx in (1, -1):
            wpos.append((sx * track / 2, ay, zc))
    cut_wheel_wells(body, wpos, (well_r or wheel_r * 1.12), depth_in=wheel_w * 0.9 + 0.08)
    for p in body.data.polygons:
        p.use_smooth = False
    body.parent = root
    # wheels
    for (x, y, z) in wpos:
        fr = "F" if y == min(axles) else ("R" if y == max(axles) else "M")
        idx = ""
        if len(axles) > 2 and fr == "R":
            idx = str(sorted(axles).index(y))
        lr = "L" if x > 0 else "R"
        w = wheel_mesh(f"{name}_Wheel_{fr}{lr}{idx}", collection, wheel_r, wheel_w, rim_ratio=0.68,
                       side=(1 if x > 0 else -1), mats=[mat("Tire"), mat("Rim")])
        w.location = (x, y, z)
        w.parent = root
        w["sdviz_role"] = "wheel"
        w["wheel_radius"] = wheel_r
    body["sdviz_role"] = "body"
    body["paint_material"] = "Paint"
    root["sdviz_asset"] = name
    return root

# =====================================================================  EGO: EV crossover
def ego_extras(bm):
    # full-width front light bar + rear light bar (signature look)
    light(bm, (0, -2.425, 0.585), (1.40, 0.03, 0.035), MI_HEAD)
    light(bm, (0.74, -2.36, 0.62), (0.20, 0.06, 0.05), MI_HEAD)
    light(bm, (-0.74, -2.36, 0.62), (0.20, 0.06, 0.05), MI_HEAD)
    light(bm, (0, 2.44, 0.80), (1.56, 0.03, 0.04), MI_TAIL)
    # lower front intake + rear diffuser
    add_box(bm, (0, -2.36, 0.36), (1.20, 0.06, 0.12), mi=MI_TRIM)
    add_box(bm, (0, 2.36, 0.38), (1.30, 0.06, 0.10), mi=MI_TRIM)
    # mirrors
    for sx in (1, -1):
        add_box(bm, (sx * 1.02, -0.62, 0.98), (0.14, 0.09, 0.08), mi=MI_PAINT, bevel=0.015)
        add_box(bm, (sx * 0.95, -0.62, 0.96), (0.06, 0.04, 0.03), mi=MI_TRIM)

EGO = [  # sleek fastback EV crossover, 4.84 m x 1.96 m x 1.60 m
    S(-2.42, 0.36, 0.44, 0.63, 0.67, 0.76, 0.78, 0.70),
    S(-2.34, 0.28, 0.40, 0.73, 0.78, 0.90, 0.91, 0.84),
    S(-2.05, 0.25, 0.40, 0.80, 0.85, 0.95, 0.95, 0.88),
    S(-1.35, 0.25, 0.40, 0.87, 0.91, 0.97, 0.95, 0.86, gt=True),
    S(-0.45, 0.25, 0.40, 0.93, 1.53, 0.98, 0.93, 0.68, gs=True, gt=True),
    S(0.40, 0.25, 0.40, 0.94, 1.58, 0.98, 0.93, 0.68, gs=True, gt=True),
    S(1.20, 0.25, 0.40, 0.96, 1.48, 0.98, 0.93, 0.70, gs=True, gt=True),
    S(1.98, 0.26, 0.40, 0.98, 1.14, 0.97, 0.94, 0.80),
    S(2.33, 0.30, 0.42, 0.95, 1.04, 0.93, 0.92, 0.80),
    S(2.43, 0.37, 0.46, 0.88, 0.96, 0.85, 0.86, 0.74, ),
]

# =====================================================================  SEDAN
def sedan_extras(bm):
    for sx in (1, -1):
        light(bm, (sx * 0.66, -2.335, 0.70), (0.34, 0.04, 0.07), MI_HEAD)
        light(bm, (sx * 0.86, -2.25, 0.70), (0.05, 0.10, 0.05), MI_AMBER)
        light(bm, (sx * 0.62, 2.335, 0.86), (0.40, 0.04, 0.08), MI_TAIL)
        add_box(bm, (sx * 0.99, -0.55, 0.95), (0.12, 0.08, 0.07), mi=MI_TRIM, bevel=0.01)
    add_box(bm, (0, -2.345, 0.50), (0.80, 0.04, 0.16), mi=MI_TRIM)       # grille
    add_box(bm, (0, -2.32, 0.30), (1.50, 0.08, 0.06), mi=MI_TRIM)        # chin
    add_box(bm, (0, 2.33, 0.36), (1.50, 0.08, 0.08), mi=MI_TRIM)         # rear bumper strip

SEDAN = [
    S(-2.34, 0.30, 0.40, 0.66, 0.72, 0.82, 0.85, 0.78),
    S(-2.22, 0.24, 0.38, 0.74, 0.79, 0.90, 0.91, 0.84),
    S(-1.30, 0.22, 0.38, 0.84, 0.88, 0.91, 0.91, 0.84, gt=True),
    S(-0.45, 0.22, 0.38, 0.88, 1.42, 0.91, 0.90, 0.66, gs=True),
    S(0.35, 0.22, 0.38, 0.89, 1.45, 0.91, 0.90, 0.66, gs=True),
    S(1.05, 0.22, 0.38, 0.90, 1.38, 0.91, 0.90, 0.66, gs=True, gt=True),
    S(1.70, 0.23, 0.38, 0.92, 0.98, 0.90, 0.90, 0.80),
    S(2.25, 0.28, 0.40, 0.90, 0.95, 0.87, 0.88, 0.78),
    S(2.34, 0.34, 0.44, 0.84, 0.90, 0.80, 0.82, 0.72),
]

# =====================================================================  SUV (boxy)
def suv_extras(bm):
    for sx in (1, -1):
        light(bm, (sx * 0.70, -2.455, 0.86), (0.32, 0.04, 0.10), MI_HEAD)
        light(bm, (sx * 0.90, 2.42, 1.05), (0.08, 0.04, 0.42), MI_TAIL)
        add_box(bm, (sx * 1.07, -0.75, 1.12), (0.14, 0.10, 0.10), mi=MI_TRIM, bevel=0.01)
        add_box(bm, (sx * 0.68, 0.30, 1.88), (0.05, 2.6, 0.05), mi=MI_TRIM)   # roof rails
    add_box(bm, (0, -2.43, 0.74), (0.90, 0.04, 0.24), mi=MI_TRIM)              # grille
    add_box(bm, (0, -2.40, 0.40), (1.70, 0.10, 0.16), mi=MI_TRIM)              # bumper
    add_box(bm, (0, 2.42, 0.42), (1.70, 0.10, 0.16), mi=MI_TRIM)
    add_box(bm, (0, 2.48, 0.95), (0.40, 0.08, 0.40), mi=MI_TRIM, bevel=0.02)   # spare-wheel cover look

SUV = [
    S(-2.44, 0.36, 0.50, 0.88, 0.94, 0.92, 0.94, 0.86),
    S(-2.30, 0.30, 0.50, 0.94, 1.00, 0.98, 1.00, 0.92),
    S(-1.35, 0.30, 0.50, 1.02, 1.07, 1.00, 1.00, 0.92, gt=True),
    S(-0.85, 0.30, 0.50, 1.06, 1.84, 1.00, 0.99, 0.84, gs=True),
    S(0.05, 0.30, 0.50, 1.06, 1.86, 1.00, 0.99, 0.84, gs=True),
    S(0.95, 0.30, 0.50, 1.06, 1.86, 1.00, 0.99, 0.84, gs=True),
    S(1.90, 0.30, 0.50, 1.06, 1.84, 1.00, 0.99, 0.84, gs=True, gt=True),
    S(2.34, 0.32, 0.50, 1.04, 1.70, 0.98, 0.98, 0.86),
    S(2.44, 0.38, 0.52, 1.00, 1.60, 0.92, 0.94, 0.82),
]

# =====================================================================  PICKUP (cab loft + bed box)
def pickup_bed(bm):
    # bed: separate box with recessed floor
    vs = add_box(bm, (0, 1.70, 0.86), (1.98, 2.06, 0.62), mi=MI_PAINT)
    top = [f for f in {f for v in vs for f in v.link_faces} if f.normal.z > 0.9]
    res = bmesh.ops.inset_region(bm, faces=top, thickness=0.07, depth=0.0)
    bmesh.ops.translate(bm, vec=(0, 0, -0.30), verts=list({v for f in top for v in f.verts}))
    for f in top:
        f.material_index = MI_TRIM
    for f in {f for v in {v for f in top for v in f.verts} for f in v.link_faces}:
        if f not in top and f.normal.z < 0.5:
            f.material_index = MI_TRIM

def pickup_extras(bm):
    for sx in (1, -1):
        light(bm, (sx * 0.72, -2.958, 0.96), (0.34, 0.04, 0.12), MI_HEAD)
        light(bm, (sx * 0.95, 2.71, 1.00), (0.08, 0.04, 0.34), MI_TAIL)
        add_box(bm, (sx * 1.10, -0.85, 1.32), (0.16, 0.12, 0.14), mi=MI_TRIM, bevel=0.01)
        add_box(bm, (sx * 1.03, 0.10, 0.55), (0.10, 3.6, 0.06), mi=MI_TRIM)    # running boards
    add_box(bm, (0, -2.95, 0.80), (1.40, 0.04, 0.36), mi=MI_TRIM)             # big grille
    add_box(bm, (0, -2.92, 0.46), (2.00, 0.14, 0.18), mi=MI_TRIM)             # bumper
    add_box(bm, (0, 2.74, 0.48), (2.00, 0.14, 0.14), mi=MI_TRIM)

PICKUP = [
    S(-2.94, 0.40, 0.56, 1.06, 1.12, 0.96, 0.98, 0.92),
    S(-2.80, 0.36, 0.56, 1.12, 1.18, 1.00, 1.00, 0.96),
    S(-1.55, 0.36, 0.56, 1.18, 1.22, 1.00, 1.00, 0.94, gt=True),
    S(-1.00, 0.36, 0.56, 1.22, 1.95, 1.00, 1.00, 0.86, gs=True),
    S(-0.15, 0.36, 0.56, 1.22, 1.97, 1.00, 1.00, 0.86, gs=True),
    S(0.50, 0.36, 0.56, 1.22, 1.95, 1.00, 1.00, 0.86, gs=True),
    S(0.60, 0.36, 0.56, 1.22, 1.20, 1.00, 1.00, 0.95),
]

# =====================================================================  BOX TRUCK (cab + cargo box)
def boxtruck_body(bm):
    add_box(bm, (0, 1.55, 1.95), (2.40, 5.30, 2.50), mi=MI_PAINT, bevel=0.04)    # cargo box (Paint = livery)
    add_box(bm, (0, 1.55, 0.62), (1.00, 5.20, 0.28), mi=MI_TRIM)                 # chassis rail
    add_box(bm, (0, 4.18, 0.60), (2.30, 0.10, 0.12), mi=MI_TRIM)                 # rear bumper

def boxtruck_extras(bm):
    for sx in (1, -1):
        light(bm, (sx * 0.82, -2.48, 0.86), (0.30, 0.04, 0.14), MI_HEAD)
        light(bm, (sx * 1.05, 4.21, 0.90), (0.18, 0.03, 0.10), MI_TAIL)
        light(bm, (sx * 1.18, 4.21, 3.15), (0.04, 0.03, 0.04), MI_AMBER)
        add_box(bm, (sx * 1.25, -1.55, 1.70), (0.06, 0.08, 0.40), mi=MI_TRIM)
    add_box(bm, (0, -2.50, 0.70), (1.20, 0.04, 0.40), mi=MI_TRIM)
    add_box(bm, (0, -2.46, 0.40), (2.20, 0.14, 0.20), mi=MI_TRIM)
    add_box(bm, (0, 4.21, 1.90), (0.02, 0.02, 2.30), mi=MI_TRIM)                 # door seam

BOXTRUCK = [  # cab only; cargo box added as extra body
    S(-2.49, 0.40, 0.60, 1.20, 1.26, 1.06, 1.08, 1.02),
    S(-2.35, 0.36, 0.60, 1.30, 1.40, 1.10, 1.10, 1.04, gt=True),
    S(-1.95, 0.36, 0.60, 1.45, 2.55, 1.10, 1.10, 1.00, gs=True),
    S(-1.05, 0.36, 0.60, 1.45, 2.60, 1.10, 1.10, 1.00, gs=True),
    S(-1.00, 0.36, 0.60, 1.45, 2.60, 1.10, 1.10, 1.00),
]

# =====================================================================  BUS
def bus_extras(bm):
    for sx in (1, -1):
        light(bm, (sx * 0.95, -6.02, 0.75), (0.30, 0.04, 0.14), MI_HEAD)
        light(bm, (sx * 1.10, 6.02, 0.95), (0.12, 0.04, 0.40), MI_TAIL)
        add_box(bm, (sx * 1.36, -5.75, 2.30), (0.06, 0.10, 0.40), mi=MI_TRIM)
    add_box(bm, (0, -6.03, 2.85), (1.60, 0.03, 0.22), mi=MI_AMBER)              # destination sign
    add_box(bm, (0, -6.00, 0.42), (2.40, 0.12, 0.22), mi=MI_TRIM)
    add_box(bm, (0, 6.00, 0.42), (2.40, 0.12, 0.22), mi=MI_TRIM)
    add_box(bm, (0, 0.0, 3.08), (1.60, 3.0, 0.16), mi=MI_TRIM, bevel=0.03)      # roof HVAC pod

def bus_stations():
    st = [S(-6.02, 0.36, 0.62, 1.00, 2.90, 1.20, 1.25, 1.20, gt=True),
          S(-5.90, 0.32, 0.62, 1.05, 3.00, 1.26, 1.27, 1.22, gs=True)]
    ys = [-5.0, -3.75, -2.5, -1.25, 0.0, 1.25, 2.5, 3.75, 5.0]
    for y in ys:
        st.append(S(y, 0.32, 0.62, 1.25, 3.00, 1.27, 1.27, 1.22, gs=True))
    st.append(S(5.90, 0.32, 0.62, 1.25, 3.00, 1.26, 1.27, 1.22, gs=True, gt=True))
    st.append(S(6.02, 0.36, 0.62, 1.25, 2.85, 1.20, 1.25, 1.18))
    return st
