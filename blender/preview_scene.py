# Re-imports the exported .glb files into a fresh "Preview" scene (round-trip check) and stages a
# chase-camera shot in the light, minimal dashboard style.
import bpy, math, os
A = "/Users/macm1/Documents/SelfDrivingPhone/sdviz/assets/"
M = A + "models/"

old = bpy.data.scenes.get("Preview")
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.scenes.remove(old)
sc = bpy.data.scenes.new("Preview")
bpy.context.window.scene = sc
world = bpy.data.worlds.get("PreviewWorld") or bpy.data.worlds.new("PreviewWorld")
sc.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.80, 0.84, 0.84, 1)
bg.inputs[1].default_value = 1.0

def imp(name, loc=(0, 0, 0), rot_z=0.0, scale=None):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=M + name + ".glb")
    new = [o for o in bpy.data.objects if o not in before]
    roots = [o for o in new if o.parent is None]
    for r in roots:
        r.location = loc
        r.rotation_euler = (r.rotation_euler[0], r.rotation_euler[1], rot_z)
        if scale:
            r.scale = scale
    return roots[0]

# ground + road
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -0.01))
g = bpy.context.object; g.name = "Ground"
gm = bpy.data.materials.new("PreviewGround"); gm.use_nodes = True
next(n for n in gm.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.74, 0.78, 0.78, 1)
g.data.materials.append(gm)
L = 160
for x in (-3.7, 0.0, 3.7):
    imp("Road_Lane", (x, -40, 0), scale=(1, L, 1))   # glTF import keeps Y-up->Z-up, length along -Y
for x in (-1.85, 1.85):
    for k in range(14):
        imp("Lane_Dash_White", (x, 20 - k * 12, 0))
imp("Lane_Solid_White", (-5.55, -40, 0), scale=(1, L, 1))
imp("Lane_Solid_White", (5.55, -40, 0), scale=(1, L, 1))
imp("RoadEdge_Curb", (5.6, -40, 0), scale=(1, L, 1))
imp("RoadEdge_Curb", (-5.6, -40, 0), scale=(-1, L, 1))
imp("StopLine", (0, -46, 0))
imp("StopLine", (3.7, -46, 0))
for k in range(8):
    imp("Crosswalk_Bar", (-4.5 + k * 1.3, -50, 0))

# path ribbon (renderer-side element, preview only)
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -22, 0.012))
rb = bpy.context.object; rb.name = "PathRibbon"; rb.scale = (1.9, 44, 1)
rm = bpy.data.materials.new("PreviewPath"); rm.use_nodes = True
b = next(n for n in rm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
b.inputs["Base Color"].default_value = (0.25, 0.62, 0.92, 1); b.inputs["Roughness"].default_value = 1
rb.data.materials.append(rm)

ego = imp("EgoCar", (0, 0, 0))
imp("Sedan", (-3.7, -14, 0))
imp("SUV", (3.7, -9, 0))
imp("BoxTruck", (-3.7, -30, 0))
imp("Pickup", (3.7, -26, 0))
imp("Bus", (-3.9, 14, 0), rot_z=0.0)
imp("TrafficLight", (6.6, -47, 0), rot_z=0.0)
for k in range(4):
    imp("Cone", (2.6 + 0.0 * k, -36 - k * 2.2, 0))
imp("StopSign", (6.5, -40, 0))

# sun, soft
sun = bpy.data.lights.new("PreviewSun", "SUN"); sun.energy = 3.2; sun.angle = math.radians(12)
so = bpy.data.objects.new("PreviewSun", sun); sc.collection.objects.link(so)
so.rotation_euler = (math.radians(40), math.radians(10), math.radians(30))

cam = bpy.data.cameras.new("ChaseCam"); cam.lens = 30
co = bpy.data.objects.new("ChaseCam", cam); sc.collection.objects.link(co)
co.location = (0, 13.5, 7.8)
co.rotation_euler = (math.radians(68), 0, 0)
sc.camera = co
sc.render.resolution_x, sc.render.resolution_y = 1600, 900
try:
    sc.render.engine = "BLENDER_EEVEE"
except TypeError as e:
    print(e)
sc.view_settings.view_transform = "Standard" if "Standard" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else sc.view_settings.view_transform
print("preview ready", len(sc.objects))
