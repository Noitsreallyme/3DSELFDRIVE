class_name PathRibbon
extends MeshInstance3D
## The bright blue planned-path ribbon from the ego car's nose forward.
## Shortens to stop behind a lead vehicle or a red light, and can bend by `curvature` (1/m).

@export var width := 1.9
@export var color := Color(0.25, 0.66, 0.96, 0.6)
@export var start_z := -3.0     # just ahead of the ego car's nose
@export var segments := 40

var length := 45.0
var curvature := 0.0
var _mat: StandardMaterial3D


func _ready() -> void:
	_mat = StandardMaterial3D.new()
	_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_mat.vertex_color_use_as_albedo = true
	_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_mat.render_priority = 1
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	rebuild()


func rebuild() -> void:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
	for i in segments + 1:
		var f := float(i) / segments
		var d := f * length
		# arc: lateral offset x = c * d^2 / 2 (small-angle), heading = c * d
		var x := curvature * d * d * 0.5
		var heading := curvature * d
		var side := Vector3(cos(heading), 0, sin(heading)) * width * 0.5
		var center := Vector3(x, 0.03, start_z - d)
		var a := color.a * clampf((1.0 - f) * 3.0, 0.0, 1.0)  # fade out over the last third
		var c := Color(color.r, color.g, color.b, a)
		st.set_color(c)
		st.add_vertex(center - side)
		st.set_color(c)
		st.add_vertex(center + side)
	mesh = st.commit()
	mesh.surface_set_material(0, _mat)


## Smoothly retarget length/curvature; rebuild only when it changed visibly.
func steer(target_length: float, target_curvature: float, delta: float) -> void:
	var k := 1.0 - exp(-delta * 4.0)
	var nl := lerpf(length, target_length, k)
	var nc := lerpf(curvature, target_curvature, k)
	if absf(nl - length) > 0.05 or absf(nc - curvature) > 1e-5:
		length = nl
		curvature = nc
		rebuild()
