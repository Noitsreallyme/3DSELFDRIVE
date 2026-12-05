class_name PredPaths
extends MeshInstance3D
## Where each car / person / bike is predicted to go in the next 3 s: a thin line on the road
## from the object along its predicted path, fading out with time. Drawn every render frame
## from the actors' current (smoothed) positions, so it glides with them.

const COLORS := {
	"vehicle": Color(0.2, 0.24, 0.28),    # dark slate: reads on the pale road, still quieter than our blue path
	"person": Color(0.93, 0.45, 0.2),     # orange: people get attention
	"two_wheeler": Color(0.93, 0.45, 0.2),
}
const WIDTH := 0.4
const MIN_LEN := 1.5   # don't draw for things that aren't moving

var _mesh := ImmediateMesh.new()
var _mat := StandardMaterial3D.new()


func _ready() -> void:
	mesh = _mesh
	_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat.vertex_color_use_as_albedo = true
	_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_mat.render_priority = 1
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


static func group(cls: String) -> String:
	if cls == "person":
		return "person"
	if cls in ["bicycle", "motorcycle"]:
		return "two_wheeler"
	return "vehicle"


func draw(actors: Array) -> void:
	_mesh.clear_surfaces()
	var began := false
	for a in actors:
		var act: Actor = a
		if act.pred_rel.size() < 2 or act.scale.x < 0.5:
			continue
		var last := act.pred_rel[act.pred_rel.size() - 1]
		if Vector2(last.x, last.z).length() < MIN_LEN:
			continue
		if not began:
			_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _mat)
			began = true
		var col: Color = COLORS[group(act.cls)]
		var pts := PackedVector3Array([act.position])
		for q in act.pred_rel:
			pts.append(act.position + q)
		var n := pts.size()
		for i in n - 1:
			var p0 := pts[i]
			var p1 := pts[i + 1]
			var d := p1 - p0
			d.y = 0.0
			if d.length() < 0.01:
				continue
			var side := Vector3(-d.z, 0.0, d.x).normalized() * WIDTH * 0.5
			var a0 := 0.9 * (1.0 - 0.8 * float(i) / (n - 1))
			var a1 := 0.9 * (1.0 - 0.8 * float(i + 1) / (n - 1))
			var c0 := Color(col, a0)
			var c1 := Color(col, a1)
			var y := Vector3(0, 0.03, 0)
			var v := [p0 - side + y, p0 + side + y, p1 + side + y, p1 - side + y]
			for idx in [0, 1, 2, 0, 2, 3]:
				_mesh.surface_set_color(c0 if idx < 2 else c1)
				_mesh.surface_add_vertex(v[idx])
	if began:
		_mesh.surface_end()
