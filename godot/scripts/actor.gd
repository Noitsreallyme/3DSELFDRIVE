class_name Actor
extends Node3D
## One tracked object in the 3D scene. Smoothly follows its perception target,
## pops in when it appears, and fades out (shrinks) when it stops being seen.

const MODELS := {
	"car": ["res://models/Sedan.glb", "res://models/SUV.glb"],
	"truck": ["res://models/Pickup.glb", "res://models/BoxTruck.glb"],
	"bus": ["res://models/Bus.glb"],
	"person": ["res://models/Person.glb"],
	"bicycle": ["res://models/Cyclist.glb"],
	"motorcycle": ["res://models/Motorcyclist.glb"],
	"tl": ["res://models/TrafficLightHead.glb"],
	"stop_sign": ["res://models/StopSign.glb"],
	"cone": ["res://models/Cone.glb"],
}
const LAMPS := ["Red", "Yellow", "Green"]
const GRACE_S := 0.6  # keep showing a lost object this long

var track_id := -1
var cls := ""
var target := Vector3.ZERO      # Godot space
var last_seen := 0.0
var _model: Node3D
var _lamps := {}                # "Red" -> MeshInstance3D
var _off_mat: StandardMaterial3D
var _appear := 0.0
var _tl_state := ""
## predicted path (Godot space, relative to `target`) at 0.5..3 s; empty = none
var pred_rel := PackedVector3Array()
var _yaw_goal := NAN


static func family(c: String) -> String:
	return "tl" if c.begins_with("tl_") else c


func setup(id: int, c: String, off_mat: StandardMaterial3D) -> void:
	track_id = id
	cls = c
	_off_mat = off_mat
	var fam := family(c)
	if MODELS.has(fam):
		var choices: Array = MODELS[fam]
		var scene: PackedScene = load(choices[id % choices.size()])
		_model = scene.instantiate()
	else:
		_model = _primitive(fam)
	add_child(_model)
	# Imported glTF models face +Z; traffic ahead drives the same way we do (-Z),
	# so turn vehicles around. Signs and lights face +Z = toward us already.
	if fam in ["car", "truck", "bus", "motorcycle", "bicycle"]:
		_model.rotation.y = PI
	if fam == "tl":
		for l in LAMPS:
			var m := _model.find_child("*Lamp_%s" % l, true, false)
			if m is MeshInstance3D:
				_lamps[l] = m
	scale = Vector3.ONE * 0.01


## Objects without a dedicated model yet: simple neutral shapes in the same palette.
func _primitive(fam: String) -> Node3D:
	var mi := MeshInstance3D.new()
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.42, 0.45, 0.5)
	match fam:
		"person":
			var cap := CapsuleMesh.new()
			cap.radius = 0.25
			cap.height = 1.7
			mi.mesh = cap
			mi.position.y = 0.85
			mat.albedo_color = Color(0.85, 0.35, 0.7)
		"bicycle", "motorcycle":
			var box := BoxMesh.new()
			box.size = Vector3(0.6, 1.3, 1.9 if fam == "bicycle" else 2.1)
			mi.mesh = box
			mi.position.y = 0.65
			mat.albedo_color = Color(0.85, 0.35, 0.7)
		_:
			var b := BoxMesh.new()
			b.size = Vector3(1, 1, 1)
			mi.mesh = b
			mi.position.y = 0.5
	mi.material_override = mat
	return mi


## pos is in Godot space already. pred: (x, z) ego-frame points from perception (may be empty).
## world_paths: true when our own speed is known, so paths are motion over ground (then they
## also turn the model to face where it is going: oncoming traffic, crossing cars, turning).
func set_observation(pos: Vector3, c: String, now: float, pred := PackedVector2Array(), ego_pos := Vector3.ZERO, world_paths := false) -> void:
	target = pos
	pred_rel.clear()
	for q in pred:
		pred_rel.append(Vector3(q.x - ego_pos.x, 0.0, -q.y + ego_pos.z))
	_yaw_goal = NAN
	if world_paths and pred_rel.size() >= 2 and family(c) in ["car", "truck", "bus", "motorcycle", "bicycle", "person"]:
		# face where it will be in 3 s, once it is clearly moving (people walk slowly: lower bar)
		var d := pred_rel[pred_rel.size() - 1]
		if Vector2(d.x, d.z).length() > (1.2 if family(c) == "person" else 4.0):
			_yaw_goal = atan2(d.x, d.z)
	last_seen = now
	if family(c) == "tl":
		set_light_state(c)
	if _appear == 0.0:
		position = pos  # first sighting: no slide-in from the origin


func set_light_state(c: String) -> void:
	if c == _tl_state:
		return
	_tl_state = c
	var lit := c.trim_prefix("tl_").capitalize()  # "Red", "Yellow", "Green", "Off"
	for l in _lamps:
		var m: MeshInstance3D = _lamps[l]
		# null = the model's own emissive lamp material; _off_mat = dark glass
		m.material_override = null if l == lit else _off_mat


## Returns false when the actor should be removed.
func tick(delta: float, now: float, scroll: float) -> bool:
	# Perception runs at ~10-20 Hz, rendering at 30-60: glide toward the target.
	# `scroll` (ego motion this frame) keeps static objects moving smoothly between updates.
	var static_obj := family(cls) in ["tl", "stop_sign", "cone"]
	if static_obj:
		target.z += scroll
	var k := 1.0 - exp(-delta * 8.0)
	position = position.lerp(target, k)
	if _model and not is_nan(_yaw_goal):
		_model.rotation.y = lerp_angle(_model.rotation.y, _yaw_goal, 1.0 - exp(-delta * 4.0))
	var age := now - last_seen
	if age < GRACE_S:
		_appear = min(1.0, _appear + delta * 5.0)
	else:
		_appear = max(0.0, _appear - delta * 4.0)
		if _appear <= 0.0:
			return false
	var s: float = ease(_appear, -2.0)
	scale = Vector3.ONE * max(s, 0.01)
	return true
