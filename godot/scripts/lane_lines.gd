class_name LaneLines
extends Node3D
## Live lane lines: only what the lane model sees right now (no fixed layout, nothing invented).
## Each detected line is a flat ribbon on the road following x(z) = a + b z + c z^2 (ego frame;
## Godot forward is -Z). Solid, dashed (3 m dash / 9 m gap, scrolling with our speed) and double
## lines, white or yellow; road edges as a soft kerb line. Lines fade in and out with confidence
## and glide between perception updates so they never jump.

const WIDTH := 0.15
const DASH := 3.0
const PERIOD := 12.0
const STEP := 1.0          # meters per ribbon segment
const SLOTS := 6

var _mesh := ImmediateMesh.new()
var _mi := MeshInstance3D.new()
var _white: StandardMaterial3D
var _yellow: StandardMaterial3D
var _edge: StandardMaterial3D
var _cur := {}     # slot -> {a, b, c, zn, zf, alpha, type}
var _goal := {}    # slot -> latest detection (Dictionary from PerceptionFrame) or absent
var _phase := 0.0
var _stop_z := NAN
var _stop_alpha := 0.0


func _ready() -> void:
	_white = _mat(Color("9aa3a8"))
	_yellow = _mat(Color("c9a640"))
	_edge = _mat(Color("7d868c"))
	_mi.mesh = _mesh
	_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_mi)


func _mat(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = 1.0
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.vertex_color_use_as_albedo = true  # per-vertex alpha = fade
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	return m


## New perception frame (live). Slots not in it fade out.
func set_frame(s: PerceptionFrame) -> void:
	_goal.clear()
	for l in s.lanes:
		_goal[int(l["slot"])] = l
	_stop_z = s.stop_z


func clear() -> void:
	_goal.clear()
	_stop_z = NAN


## dz: meters we drove this frame (dash scrolling).
func tick(delta: float, dz: float) -> void:
	_phase = fposmod(_phase + dz, PERIOD)
	var k := 1.0 - exp(-delta * 6.0)
	for slot in SLOTS:
		var g = _goal.get(slot)
		var c = _cur.get(slot)
		if g != null:
			if c == null or float(c["alpha"]) < 0.05:
				c = {"a": g["a"], "b": g["b"], "c": g["c"], "zn": g["z_near"], "zf": g["z_far"], "alpha": 0.0, "type": g["type"]}
			else:
				for key in ["a", "b", "c"]:
					c[key] = lerpf(c[key], g[key], k)
				c["zn"] = lerpf(c["zn"], g["z_near"], k)
				c["zf"] = lerpf(c["zf"], g["z_far"], k)
				c["type"] = g["type"]
			c["alpha"] = lerpf(c["alpha"], clampf(float(g["conf"]) * 1.2, 0.3, 1.0), 1.0 - exp(-delta * 4.0))
			_cur[slot] = c
		elif c != null:
			c["alpha"] = maxf(0.0, c["alpha"] - delta * 2.5)
			if c["alpha"] <= 0.0:
				_cur.erase(slot)
	_stop_alpha = clampf(_stop_alpha + (delta * 3.0 if not is_nan(_stop_z) else -delta * 3.0), 0.0, 1.0)
	_rebuild()


func _rebuild() -> void:
	_mesh.clear_surfaces()
	var by_mat := {}
	for slot in _cur:
		var c: Dictionary = _cur[slot]
		var mat: StandardMaterial3D
		var t: int = int(c["type"])
		if slot >= 4:
			mat = _edge
		elif t in [3, 4, 5]:
			mat = _yellow
		else:
			mat = _white
		if not by_mat.has(mat):
			by_mat[mat] = []
		by_mat[mat].append(c)
	for mat in by_mat:
		var any := false
		for c in by_mat[mat]:
			if float(c["alpha"]) > 0.02:
				any = true
		if not any:
			continue
		_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, mat)
		for c in by_mat[mat]:
			var t: int = int(c["type"])
			var dashed := t in [1, 4]
			var double := t in [2, 5]
			var w := WIDTH * (1.6 if mat == _edge else 1.0)
			if double:
				_ribbon(c, -0.12, w, false)
				_ribbon(c, 0.12, w, false)
			else:
				_ribbon(c, 0.0, w, dashed)
		_mesh.surface_end()
	if _stop_alpha > 0.02 and not is_nan(_stop_z):
		_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _white)
		var z := -_stop_z
		_mesh.surface_set_color(Color(1, 1, 1, _stop_alpha))
		_quad(Vector3(-1.8, 0.012, z - 0.25), Vector3(1.8, 0.012, z - 0.25), Vector3(1.8, 0.012, z + 0.25), Vector3(-1.8, 0.012, z + 0.25))
		_mesh.surface_end()


func _x(c: Dictionary, z: float) -> float:
	return c["a"] + c["b"] * z + c["c"] * z * z


## Flat ribbon along the line, `off` meters sideways, from z_near (or 2 m behind the camera, so
## lines run under our car) to z_far. Dashed: 3 m on / 9 m off, scrolling with our speed.
func _ribbon(c: Dictionary, off: float, w: float, dashed: bool) -> void:
	var z0 := minf(float(c["zn"]), 2.0) - 4.0
	var z1 := float(c["zf"])
	if z1 <= z0:
		return
	var alpha := float(c["alpha"])
	var z := z0
	while z < z1:
		var zb := minf(z + STEP, z1)
		if dashed:
			var ph := fposmod(z + _phase, PERIOD)
			if ph >= DASH:
				z = z + (PERIOD - ph)  # skip the gap
				continue
			zb = minf(zb, z + (DASH - ph))
		# fade out toward the far end
		var fa := alpha * clampf((z1 - z) / 8.0, 0.0, 1.0)
		_mesh.surface_set_color(Color(1, 1, 1, fa))
		var xa := _x(c, maxf(z, 0.0)) + off
		var xb := _x(c, maxf(zb, 0.0)) + off
		_quad(Vector3(xa - w / 2, 0.01, -z), Vector3(xa + w / 2, 0.01, -z), Vector3(xb + w / 2, 0.01, -zb), Vector3(xb - w / 2, 0.01, -zb))
		z = zb


func _quad(p0: Vector3, p1: Vector3, p2: Vector3, p3: Vector3) -> void:
	for p in [p0, p1, p2, p0, p2, p3]:
		_mesh.surface_add_vertex(p)
