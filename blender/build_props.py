import bpy
D = "/Users/macm1/Documents/SelfDrivingPhone/sdviz/assets/blender/"
exec(open(D + "sdlib.py").read())
exec(open(D + "props.py").read())

c = wipe_collection("Props")
rig, rig_head = traffic_rig(c)
head = traffic_head(c, "TrafficLightHead")   # standalone head, origin at housing centre
ss = stop_sign(c)
cn = cone(c)

m = wipe_collection("Road")
W = 0.15
marks = [
    marking(m, "Lane_Dash_White", [(-W / 2, W / 2, -1.5, 1.5)], "Marking_White", "One 3.0 m dash (US: 3 m dash, 9 m gap). Centred."),
    marking(m, "Lane_Solid_White", [(-W / 2, W / 2, -0.5, 0.5)], "Marking_White", "1 m unit; scale along forward axis."),
    marking(m, "Lane_Solid_Yellow", [(-W / 2, W / 2, -0.5, 0.5)], "Marking_Yellow", "1 m unit; scale along forward axis."),
    marking(m, "Lane_DoubleYellow", [(-0.17, -0.05, -0.5, 0.5), (0.05, 0.17, -0.5, 0.5)], "Marking_Yellow", "1 m unit; two 12 cm lines, 10 cm apart."),
    marking(m, "StopLine", [(-1.8, 1.8, -0.225, 0.225)], "Marking_White", "Across one 3.6 m lane, 45 cm deep."),
    marking(m, "Crosswalk_Bar", [(-0.25, 0.25, -1.5, 1.5)], "Marking_White", "One ladder bar 0.5 x 3 m; repeat every 1 m across the road."),
]
cb = curb(m)
rd = road_segment(m)

# preview layout
rig.location = (-6, 8, 0); head.location = (-1.5, 8, 1.2); ss.location = (1.5, 8, 0); cn.location = (3.5, 8, 0)
for i, o in enumerate(marks + [cb, rd]):
    o.location = (-7 + i * 2.0, 13, 0)
print("ok", [o.name for o in c.objects])
