"""Render the glowing wireframe car for the Godot camera-alert card.

Run inside Blender (5.x). Imports models/EgoCar.glb into a scene "CamAlert", draws it with
Freestyle lines (visible lines bright, hidden lines faint, a faint fresnel fill), renders a
transparent 1600x1000 PNG, adds a soft bloom with numpy, and prints the projected pixel position
of our camera (the phone behind the windshield) and of the view-cone arc.

Then crop/scale for Godot (from the 3DSELFDRIVE/godot folder):
  ffmpeg -i OUT_glow.png -vf "crop=1000:730:300:190,scale=800:584:flags=lanczos" -pix_fmt rgba textures/alert_car.png
The printed PHONE / ARC values (half-size, crop-relative) go into scripts/camera_alert.gd.
"""
import bpy, math, json
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ASSETS = "/Users/macm1/Documents/SelfDrivingPhone/sdviz/assets"
OUT = "/tmp/alert_car.png"
OUT_GLOW = "/tmp/alert_car_glow.png"
PHONE = (0.0, -0.62, 1.40)            # Blender space (front is -Y): top centre of the windshield
CONE = dict(length=6.0, z=0.55, half_angle=24.0, n=13)
CROP = dict(x=300, y=190, scale=0.4)  # crop origin in the render, and render -> half-size scale


def fill_material(name, base, gain):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    mul = nt.nodes.new("ShaderNodeMath")
    em.inputs["Color"].default_value = (1, 1, 1, 1)
    lw.inputs["Blend"].default_value = 0.5
    mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = gain
    mul.inputs[2].default_value = base
    nt.links.new(lw.outputs["Facing"], mul.inputs[0])
    nt.links.new(mul.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    try:
        m.surface_render_method = "BLENDED"
    except Exception:
        pass
    return m


def build():
    sc = bpy.data.scenes.new("CamAlert")
    bpy.context.window.scene = sc
    bpy.ops.import_scene.gltf(filepath=f"{ASSETS}/models/EgoCar.glb")
    body = sc.objects["EgoCar_Body"]
    for o in sc.objects:
        if o.type != "MESH":
            continue
        for i in range(len(o.data.materials)):
            # one material per slot so material boundaries (window frames, lights) draw lines
            glass = o == body and o.data.materials[i].name == "Glass"
            base, gain = (0.0, 0.05) if glass else ((0.015, 0.22) if o == body else (0.01, 0.10))
            o.data.materials[i] = fill_material(f"WF_{o.name}_{i}", base, gain)

    r = sc.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1600, 1000, 100
    r.film_transparent = True
    r.use_freestyle = True
    r.line_thickness_mode = "ABSOLUTE"
    r.line_thickness = 1.0
    vl = sc.view_layers[0]
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    fs.crease_angle = math.radians(150)
    for name, vis, thick, alpha in (("Visible", "VISIBLE", 4.8, 1.0), ("Hidden", "HIDDEN", 2.6, 0.3)):
        ls = fs.linesets.new(name)
        ls.select_by_visibility = True
        ls.visibility = vis
        for k in ("silhouette", "border", "crease", "material_boundary"):
            setattr(ls, "select_" + k, True)
        st = bpy.data.linestyles.new(name + "Style")
        st.color = (0.93, 0.97, 1.0)
        st.thickness = thick
        st.alpha = alpha
        ls.linestyle = st

    cam = bpy.data.objects.new("AlertCam", bpy.data.cameras.new("AlertCam"))
    cam.data.lens = 50
    cam.data.sensor_fit = "HORIZONTAL"
    sc.collection.objects.link(cam)
    sc.camera = cam
    target, el, dist = Vector((0, -1.4, 0.6)), math.radians(25), 13.5
    cam.location = target + Vector((0, math.cos(el) * dist, math.sin(el) * dist))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return sc, cam


def _box(a, r, axis):
    c = np.cumsum(a, axis=axis, dtype=np.float64)
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.pad(c, pad, mode="edge")
    n = a.shape[axis]
    return ((np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
             - np.take(c, np.arange(0, n), axis=axis)) / (2 * r + 1)).astype(np.float32)


def _blur(a, s):
    r = max(1, int(s * 0.87))
    for _ in range(3):
        a = _box(_box(a, r, 0), r, 1)
    return a


def bloom(src, dst, sigmas=((3, 0.55), (10, 0.35), (30, 0.2)), tint=(0.85, 0.93, 1.0)):
    img = bpy.data.images.load(src, check_existing=False)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(img)
    a = px[..., 3:4]
    src4 = np.concatenate([px[..., :3] * a, a], axis=2)
    bright = src4 * np.clip((a - 0.4) / 0.6, 0, 1)   # only the lines glow, not the faint fill
    g = sum(_blur(bright, s) * k for s, k in sigmas)
    g[..., :3] *= np.array(tint, np.float32)
    o = src4 + g * (1 - a)
    A = np.clip(o[..., 3:4], 0, 1)
    rgb = np.where(A > 1e-4, np.clip(o[..., :3] / np.maximum(A, 1e-4), 0, 1), 0)
    out = bpy.data.images.new("bloom_out", w, h, alpha=True)
    out.pixels[:] = np.concatenate([rgb, A], axis=2).ravel()
    out.filepath_raw = dst
    out.file_format = "PNG"
    out.save()
    bpy.data.images.remove(out)


def project(sc, cam):
    W, H = sc.render.resolution_x, sc.render.resolution_y

    def half(v):
        c = world_to_camera_view(sc, cam, Vector(v))
        return [round((c.x * W - CROP["x"]) * CROP["scale"], 1), round(((1 - c.y) * H - CROP["y"]) * CROP["scale"], 1)]

    ha, L, n = CONE["half_angle"], CONE["length"], CONE["n"]
    arc = []
    for k in range(n):
        a = math.radians(-ha + 2 * ha * k / (n - 1))
        arc.append(half((math.sin(a) * L, PHONE[1] - math.cos(a) * L, CONE["z"])))
    return {"phone": half(PHONE), "arc": arc}


sc, cam = build()
sc.render.filepath = OUT
bpy.ops.render.render(write_still=True, scene=sc.name)
bloom(OUT, OUT_GLOW)
print(json.dumps(project(sc, cam)))
