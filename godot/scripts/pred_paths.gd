class_name PredPaths
extends MeshInstance3D
## Where each car / person / bike is predicted to go in the next 1.5 s: a wide dark band on the
## road from its front bumper along the predicted path (perception predicts 3 s; the rest is
## used for scoring and the ego path, but drawn it ends up too far out to read). Drawn every render frame
## from the actors' current (smoothed) positions, so it glides with them.

const COLORS := {
	"vehicle": Color(0.06, 0.08, 0.11),   # near-black: strong contrast on the pale road
	"person": Color(0.93, 0.45, 0.2),     # orange: people get attention
	"two_wheeler": Color(0.93, 0.45, 0.2),
}
const WIDTH := 1.0
const MIN_LEN := 1.0   # don't draw for things that aren't moving (beyond the bumper)
const SHOW_POINTS := 3 # 0.5, 1.0, 1.5 s: longer paths end up far out at a grazing angle
const ALPHA := 1.0
# half length of each model, so the path starts at its front bumper, not under it
const HALF_LEN := {"car": 2.3, "truck": 3.2, "bus": 6.0, "motorcycle": 1.1, "bicycle": 0.9, "person": 0.35}

var _mesh := ImmediateMesh.new()
var _mat := StandardMaterial3D.new()


func _ready() -> void:
	mesh = _mesh
	_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat.vertex_color_use_as_albedo = true
	_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_mat.render_priority = 2
	# always on top and never fogged: tall bodies (bus, box truck) would otherwise hide the band
	# from the high chase camera, and fog turned the far part mid-grey
	_mat.no_depth_test = true
	_mat.disable_fog = true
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
		var n_show := mini(act.pred_rel.size(), SHOW_POINTS)
		var last := act.pred_rel[n_show - 1]
		var dir := Vector3(last.x, 0.0, last.z)
		var half: float = HALF_LEN.get(act.cls, 1.0)
		if dir.length() < half + MIN_LEN:
			continue
		dir = dir.normalized()
		if not began:
			_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _mat)
			began = true
		var col: Color = COLORS[group(act.cls)]
		var pts := PackedVector3Array([act.position + dir * half])
		for k in n_show:
			var q := act.pred_rel[k]
			if Vector3(q.x, 0.0, q.z).dot(dir) > half:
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
			# solid, only the last segment fades out
			var c0 := Color(col, ALPHA)
			var c1 := Color(col, ALPHA if i < n - 2 else 0.35)
			var y := Vector3(0, 0.08, 0)
			var v := [p0 - side + y, p0 + side + y, p1 + side + y, p1 - side + y]
			for idx in [0, 1, 2, 0, 2, 3]:
				_mesh.surface_set_color(c0 if idx < 2 else c1)
				_mesh.surface_add_vertex(v[idx])
	if began:
		_mesh.surface_end()
