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
var _yaw_goal := NAN
var _prev_t := -1.0
var _filt := Vector3.ZERO       # filtered position (Godot space)
var _odo := 0.0                 # how far we have driven since this actor appeared (m)
var _hist: Array = []           # [[t, over-ground position]] for the last ~2 s
var _move_votes := 0
var _moving := false
var _flip_votes := 0
var _cue_yaw := NAN             # heading from the detector's yaw head or the box-shape guess (Godot yaw)
var _cue_votes := 0
var _sized := false
var cls_mismatch := 0           # frames in a row the detector called it another family
const MOVERS := ["car", "truck", "bus", "motorcycle", "bicycle", "person"]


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


## pos is in Godot space already. t: frame time (s); ego_speed: ours in m/s (< 0 unknown).
## Position: a noise-aware filter (small jitter is smoothed hard, real motion passes quickly).
## Heading: vehicles face our direction of travel by default and only turn to face where they are
## actually going once they have moved over the ground clearly more than the distance noise, for
## several updates in a row. A reversal (oncoming) needs ~1.5 s of consistent motion. A parked
## car therefore never spins or flips, however much its distance estimate wobbles.
func set_observation(pos: Vector3, c: String, now: float, t := -1.0, ego_speed := -1.0) -> void:
	last_seen = now
	if family(c) == "tl":
		set_light_state(c)
	var dist := absf(pos.z)
	if _appear == 0.0 or _prev_t < 0.0:
		_filt = pos
		position = pos  # first sighting: no slide-in from the origin
	else:
		# per-axis noise: depth wobbles ~3-4 % of distance, lateral far less
		var sz := 0.15 + 0.035 * dist
		var sx := 0.08 + 0.01 * dist
		var d := pos - _filt
		_filt.z += d.z * (0.12 if absf(d.z) < 2.0 * sz else 0.45)
		_filt.x += d.x * (0.2 if absf(d.x) < 2.0 * sx else 0.5)
		_filt.y = pos.y
	target = _filt
	if t >= 0.0 and _prev_t >= 0.0:
		var dt := t - _prev_t
		if dt > 0.0 and dt < 0.5 and ego_speed >= 0.0:
			_odo += ego_speed * dt
		elif dt >= 0.5 or dt < 0.0:
			_hist.clear()  # gap or replay restart: start over
	_prev_t = t
	if t < 0.0 or ego_speed < 0.0 or not (family(c) in MOVERS):
		return
	# over-ground position (undo our own motion: we drive toward -Z)
	var w := Vector3(_filt.x, 0.0, _filt.z - _odo)
	_hist.append([t, w])
	while _hist.size() > 2 and t - float(_hist[0][0]) > 2.0:
		_hist.pop_front()
	var old: Array = _hist[0]
	var span := t - float(old[0])
	if span < 1.0:
		return
	var disp: Vector3 = w - (old[1] as Vector3)
	var person := family(c) == "person"
	var thr := (0.5 + 0.04 * dist) if person else (1.2 + 0.08 * dist)
	var vmin := 0.6 if person else 1.8
	var moving_now := disp.length() > thr and disp.length() / span > vmin
	_move_votes = clampi(_move_votes + (1 if moving_now else -1), 0, 6)
	if _move_votes >= 3:
		_moving = true
	elif _move_votes == 0:
		_moving = false
	if not _moving or not moving_now:
		_flip_votes = 0
		return  # hold the current heading
	var cand := atan2(disp.x, disp.z)
	var cur := PI if is_nan(_yaw_goal) else _yaw_goal
	if absf(angle_difference(cur, cand)) > deg_to_rad(100.0):
		# a reversal: only after it has been consistent for a while
		# (~15 updates in a row at 10-20 Hz, each already above the noise threshold)
		# and clearly beyond what an error in our own speed could fake
		if disp.length() < 2.0 * thr:
			_flip_votes = 0
			return
		_flip_votes += 1
		if _flip_votes < 15:
			return
	_flip_votes = 0
	_yaw_goal = cur + angle_difference(cur, cand) * 0.5


## Orientation cues for objects that are not (yet) seen moving:
## heading_ego: from the detector's 3D yaw head (ego frame, 0 = facing our way, + = right), NAN if none;
## box_ar: box width / height in pixels, for the shape guess when there is no yaw head;
## size: (width, height, length) in m from the size head (picks Sedan vs SUV, Pickup vs Box truck).
func set_cues(heading_ego: float, box_ar: float, size := Vector3.ZERO) -> void:
	var fam := family(cls)
	if not fam in ["car", "truck", "bus", "motorcycle", "bicycle"]:
		return
	if size != Vector3.ZERO and not _sized and _appear < 0.5:
		_sized = true
		_pick_variant(fam, size)
	var goal := NAN
	if not is_nan(heading_ego):
		goal = PI - heading_ego  # ego heading -> Godot yaw (models face +Z; PI = facing away from us)
	elif not is_nan(box_ar) and fam in ["car", "truck", "bus"]:
		goal = _shape_yaw(box_ar)
	if is_nan(goal):
		return
	# hysteresis: a new cue must hold for a few frames before the car turns
	if is_nan(_cue_yaw) or absf(angle_difference(_cue_yaw, goal)) < deg_to_rad(20.0):
		_cue_yaw = goal if is_nan(_cue_yaw) else _cue_yaw + angle_difference(_cue_yaw, goal) * 0.2
		_cue_votes = 0
	else:
		_cue_votes += 1
		if _cue_votes >= 5:
			_cue_yaw = goal
			_cue_votes = 0
	if not _moving:
		_yaw_goal = _cue_yaw


## Box-shape guess (until the yaw head is trained): how wide the box is for its height tells how
## much of the car's side we see. alpha (observed yaw) from width/height = (L|sin a| + W|cos a|) / H,
## then heading = alpha + ray angle, choosing the sign/direction closest to parallel with our road
## (parked and passing cars mostly are). A side-on car parked across a driveway comes out sideways.
func _shape_yaw(box_ar: float) -> float:
	var fam := family(cls)
	var L := 4.5; var W := 1.85; var H := 1.5
	if fam == "truck":
		L = 7.5; W = 2.5; H = 3.2
	elif fam == "bus":
		L = 12.0; W = 2.55; H = 3.2
	var a := 0.0
	var best := 1e9
	for i in 68:  # 0..67 deg, where width/height is monotonic
		var t := deg_to_rad(float(i))
		var r := (L * sin(t) + W * cos(t)) / H
		if absf(r - box_ar) < best:
			best = absf(r - box_ar)
			a = t
	var theta := atan2(target.x, -target.z)  # ray angle in the ego frame (x right, z forward)
	var pick := NAN
	var pd := 1e9
	for cand in [theta + a, theta - a]:
		var d := absf(angle_difference(0.0, cand))
		var d2 := absf(angle_difference(PI, cand))
		if minf(d, d2) < pd:
			pd = minf(d, d2)
			pick = cand if d <= d2 else cand + PI  # keep the 'facing our way' representative
	if pick > PI:
		pick -= TAU
	# heading psi (ego) -> Godot yaw; for the 180-degree twin prefer facing away (we can't tell front/back)
	var psi: float = wrapf(pick, -PI, PI)
	if absf(psi) > PI / 2.0:
		psi = wrapf(psi + PI, -PI, PI)
	return PI - psi


func _pick_variant(fam: String, size: Vector3) -> void:
	var path := ""
	if fam == "car":
		path = "res://models/SUV.glb" if size.y > 1.62 else "res://models/Sedan.glb"
	elif fam == "truck":
		path = "res://models/BoxTruck.glb" if size.z > 6.5 or size.y > 2.6 else "res://models/Pickup.glb"
	if path == "" or not ResourceLoader.exists(path):
		return
	var rot := _model.rotation if _model else Vector3(0, PI, 0)
	if _model:
		_model.queue_free()
	var scene: PackedScene = load(path)
	_model = scene.instantiate()
	_model.rotation = rot
	add_child(_model)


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
		_model.rotation.y = lerp_angle(_model.rotation.y, _yaw_goal, 1.0 - exp(-delta * 1.5))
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
