# sdviz scene assets

Stylized low-poly, flat-shaded assets for the on-device renderer, built in Blender 5.3 from the
scripts in `blender/` (fully reproducible: run `build_vehicles.py`, `build_props.py`,
`export_all.py` inside Blender). Source scene: `blender/sdviz_assets.blend`.
Look: light dashboard theme (pale road, dark glossy ego car, grey traffic), see `previews/`.

## Conventions (all files)

- glTF 2.0 binary (`.glb`), metres, **+Y up, front faces +Z, +X is the object's left** (glTF standard).
- Root node = asset name, at the origin, on the ground (y = 0) at the footprint centre.
  Exception: `TrafficLightHead` has its origin at the housing centre (place it at the lifted 3D point).
- Rotation and scale are applied on every node; only translations remain (wheel hubs, lamp centres).
- Principled BSDF only → plain `pbrMetallicRoughness` factors. **No textures**, no extensions
  except possibly `KHR_materials_emissive_strength` (currently strength 1.0, so not emitted).
- Flat shading: every triangle has its own normals (faceted look; good for a toon/cel shader).
- Custom properties are exported as node `extras` (`sdviz_role`, `lamp_state`, `wheel_radius`, `paint_material`).
- `manifest.json` lists every file's nodes, materials, triangle count and size.
- Check any file with `python3 tools/check_glb.py models/*.glb` (no dependencies).

## Vehicles

`EgoCar`, `Sedan`, `SUV`, `Pickup`, `BoxTruck`, `Bus` — about 2k triangles each.

| node | what |
|---|---|
| `<Name>_Body` | body; materials `Paint` (or `Paint_Ego`), `Glass`, `Trim`, `HeadLight`, `TailLight`, `Amber` |
| `<Name>_Wheel_FL/FR/RL/RR` | origin at the hub, axle along X; spin about X. `extras.wheel_radius` |

- **Swappable paint:** override the base colour of the material named `Paint` (`Paint_Ego` on the ego car).
  Everything else on the body keeps its own material, so one uniform per draw is enough.
- `HeadLight`, `TailLight`, `Amber` are emissive (emissiveFactor = colour). Brake lights: scale `TailLight` emission.
- Detector class mapping suggestion: car → Sedan/SUV (pick by box aspect or randomly per track id),
  truck → Pickup or BoxTruck, bus → Bus.

## Traffic light

- `TrafficLight`: mast-arm rig, origin at pole base, arm runs +X, head faces +Z (towards oncoming traffic).
- `TrafficLightHead`: head only, origin at housing centre (1.3 m tall with back plate).
- Lamps are separate nodes with their own materials so each can be toggled per detected state:
  `*_Lamp_Red` / `Lamp_Red`, `*_Lamp_Yellow` / `Lamp_Yellow`, `*_Lamp_Green` / `Lamp_Green`
  (`extras.lamp_state` = red/yellow/green). Exported fully lit (emissiveFactor = lamp colour).
  For "off", set emissive to 0 and darken base colour (about ×0.15).

## Signs and props

- `StopSign`: 0.75 m octagon at 2.15 m, face toward +Z. Nodes `StopSign_Plate`, `StopSign_Text`.
- `Cone`: 0.70 m, orange with two reflective bands.

## Road pieces (flat, tile them)

| file | size | note |
|---|---|---|
| `Lane_Dash_White` | 0.15 × 3.0 m | one dash, centred (US: 3 m dash, 9 m gap) |
| `Lane_Solid_White`, `Lane_Solid_Yellow` | 0.15 × 1 m | 1 m unit: scale along Z |
| `Lane_DoubleYellow` | 0.34 × 1 m | 1 m unit |
| `StopLine` | 3.6 × 0.45 m | across one lane |
| `Crosswalk_Bar` | 0.5 × 3 m | repeat every 1 m |
| `RoadEdge_Curb` | 1.3 × 1 m | road edge at x = 0, kerb rises to +X; mirror X (scale −1) for the other side, flip winding/cull accordingly |
| `Road_Lane` | 3.7 × 1 m | one lane of road surface |

Markings sit 6 mm above y = 0 to avoid z-fighting with the road; still use a small polygon offset.
For the procedural lane ribbons from the lane model you can skip these meshes and just reuse the
`Marking_White` / `Marking_Yellow` colours.

## People

- `Person`: 1.75 m pedestrian, mid-stride, faces +Z. Node `Person_Body`; materials `Shirt` (swappable like `Paint`), `Pants`, `Skin`, `Hair`, `Trim`.
- `Cyclist`: bicycle + rider. Nodes `Cyclist_Bike` (`Paint` frame), `Cyclist_Rider`, `Cyclist_Wheel_F/R` (open spoked wheels, hub origin, spin about X).
- `Motorcyclist`: motorcycle + rider. Nodes `Motorcyclist_Bike`, `Motorcyclist_Rider`, `Motorcyclist_Wheel_F/R`.
- Detector classes: person → Person, bicycle → Cyclist, motorcycle → Motorcyclist.
