class_name Road
extends Node3D
## Stylized road built from the Blender kit: pale asphalt, dashed lane lines that
## scroll with ego speed, solid edge lines and curbs. Forward is -Z.
## The fixed layout below (one oncoming lane, one lane each side of ours) is only shown in the demo
## replay; with the live camera only the lane model's detected lines are drawn (lane_lines.gd).

const LANE_W := 3.7
const LANES_LEFT := 2    # lanes to the left of ours (the outermost ONCOMING of them carry oncoming traffic)
const LANES_RIGHT := 1
const ONCOMING := 1      # oncoming lanes, split from ours by a double yellow center line
const NEAR_Z := 30.0     # behind the camera
const FAR_Z := -220.0
const DASH_PERIOD := 12.0  # US: 3 m dash + 9 m gap

var _dash_mm: MultiMeshInstance3D
var _markings: Node3D
var _offset := 0.0
# Light theme: white paint vanishes on the pale road, so markings are drawn as soft grey lines.
var _line_mat: StandardMaterial3D
var _yellow_mat: StandardMaterial3D


func _ready() -> void:
	_line_mat = StandardMaterial3D.new()
	_line_mat.albedo_color = Color("9aa3a8")
	_line_mat.roughness = 1.0
	_yellow_mat = StandardMaterial3D.new()
	_yellow_mat.albedo_color = Color("c9a640")
	_yellow_mat.roughness = 1.0
	var length := NEAR_Z - FAR_Z
	var mid_z := (NEAR_Z + FAR_Z) / 2.0
	var left_edge := -LANE_W * (LANES_LEFT + 0.5)
	var right_edge := LANE_W * (LANES_RIGHT + 0.5)

	# ground (shoulders / everything outside the road): same pale tone as the sky so it melts into fog
	var ground := MeshInstance3D.new()
	var gp := PlaneMesh.new()
	gp.size = Vector2(600, 600)
	ground.mesh = gp
	ground.position = Vector3(0, -0.02, mid_z)
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color("d9dee0")
	gm.roughness = 1.0
	ground.material_override = gm
	add_child(ground)

	# road surface: one stretched Road_Lane tile per lane (1 m unit along Z)
	var lane_mesh := _mesh_from("res://models/Road_Lane.glb")
	for i in range(-LANES_LEFT, LANES_RIGHT + 1):
		var mi := MeshInstance3D.new()
		mi.mesh = lane_mesh
		mi.position = Vector3(i * LANE_W, 0, mid_z)
		mi.scale = Vector3(1, 1, length)
		add_child(mi)

	# painted markings (fixed layout): only for the demo replay. Live, the lane model's
	# detections are drawn instead (lane_lines.gd), so we never show lines that aren't there.
	_markings = Node3D.new()
	add_child(_markings)

	# solid white edge lines
	var solid := _mesh_from("res://models/Lane_Solid_White.glb")
	for x in [left_edge, right_edge]:
		var mi := MeshInstance3D.new()
		mi.mesh = solid
		mi.material_override = _line_mat
		mi.position = Vector3(x, 0, mid_z)
		mi.scale = Vector3(1, 1, length)
		_markings.add_child(mi)

	# double yellow center line between our direction and the oncoming lanes
	if ONCOMING > 0:
		var cx := (-LANES_LEFT + ONCOMING - 0.5) * LANE_W
		for dx in [-0.15, 0.15]:
			var mi := MeshInstance3D.new()
			mi.mesh = solid
			mi.material_override = _yellow_mat
			mi.position = Vector3(cx + dx, 0.002, mid_z)
			mi.scale = Vector3(1, 1, length)
			_markings.add_child(mi)

	# curbs: the kerb rises toward +X with the road edge at x = 0; rotate the left one 180 deg
	var curb := _mesh_from("res://models/RoadEdge_Curb.glb")
	for side in [-1, 1]:
		var mi := MeshInstance3D.new()
		mi.mesh = curb
		mi.position = Vector3(right_edge if side > 0 else left_edge, 0, mid_z)
		mi.scale = Vector3(1, 1, length)
		if side < 0:
			mi.rotation.y = PI
		_markings.add_child(mi)

	# dashed lines between lanes: one MultiMesh, scrolled by moving its node
	var dash := _mesh_from("res://models/Lane_Dash_White.glb")
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = dash
	var xs: Array = []
	for i in range(-LANES_LEFT, LANES_RIGHT):
		if ONCOMING > 0 and i == -LANES_LEFT + ONCOMING - 1:
			continue  # that's the double yellow
		xs.append((i + 0.5) * LANE_W)
	var per_line := int(ceil(length / DASH_PERIOD)) + 1
	mm.instance_count = xs.size() * per_line
	var k := 0
	for x in xs:
		for j in per_line:
			mm.set_instance_transform(k, Transform3D(Basis(), Vector3(x, 0, NEAR_Z - j * DASH_PERIOD)))
			k += 1
	_dash_mm = MultiMeshInstance3D.new()
	_dash_mm.multimesh = mm
	_dash_mm.material_override = _line_mat
	_markings.add_child(_dash_mm)


## Show/hide the fixed-layout markings (demo replay only; live mode draws detected lanes).
func set_fixed_markings(on: bool) -> void:
	_markings.visible = on


## Move markings toward the camera by `dz` meters (ego driving forward).
func scroll(dz: float) -> void:
	_offset = fposmod(_offset + dz, DASH_PERIOD)
	_dash_mm.position.z = _offset


static func _mesh_from(path: String) -> Mesh:
	var scene: PackedScene = load(path)
	var root := scene.instantiate()
	var mi := _first_mesh(root)
	var m: Mesh = mi.mesh if mi else BoxMesh.new()
	root.free()
	return m


static func _first_mesh(n: Node) -> MeshInstance3D:
	if n is MeshInstance3D:
		return n
	for c in n.get_children():
		var r := _first_mesh(c)
		if r:
			return r
	return null
