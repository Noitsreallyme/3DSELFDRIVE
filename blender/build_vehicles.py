import bpy
D = "/Users/macm1/Documents/SelfDrivingPhone/sdviz/assets/blender/"
exec(open(D + "sdlib.py").read())
exec(open(D + "vehicles.py").read())
PALETTE["Paint_Ego"] = ((0.025, 0.028, 0.032), 0.22, 0.35, None)

c = wipe_collection("Vehicles")
SPECS = [
    # name, stations, wheel_r, wheel_w, track, axles, extras, extra_bodies, default paint rgb
    ("EgoCar",   EGO,      0.38, 0.255, 1.70, [-1.50, 1.50], ego_extras, None, None),
    ("Sedan",    SEDAN,    0.34, 0.225, 1.58, [-1.40, 1.40], sedan_extras, None, (0.80, 0.80, 0.82)),
    ("SUV",      SUV,      0.40, 0.260, 1.72, [-1.48, 1.52], suv_extras, None, (0.80, 0.80, 0.82)),
    ("Pickup",   PICKUP,   0.42, 0.275, 1.76, [-1.95, 1.75], pickup_extras, pickup_bed, (0.80, 0.80, 0.82)),
    ("BoxTruck", BOXTRUCK, 0.48, 0.300, 1.92, [-1.75, 2.90], boxtruck_extras, boxtruck_body, (0.80, 0.80, 0.82)),
    ("Bus",      bus_stations(), 0.50, 0.300, 2.06, [-3.70, 3.30], bus_extras, None, (0.80, 0.80, 0.82)),
]
x = 0.0
roots = {}
for name, st, wr, ww, tr, ax, ex, eb, _ in SPECS:
    r = make_vehicle(name, c, st, wr, ww, tr, ax, extras=ex, extra_bodies=eb)
    roots[name] = r
b = bpy.data.objects["EgoCar_Body"]
b.data.materials[0] = mat("Paint_Ego")
b["paint_material"] = "Paint_Ego"
# preview layout only (roots are reset to origin before export)
for i, n in enumerate(["EgoCar", "Sedan", "SUV", "Pickup", "BoxTruck", "Bus"]):
    roots[n].location = (i * 3.4 - 8.5, 0, 0)
print({n: len(bpy.data.objects[n + "_Body"].data.polygons) for n in roots})
