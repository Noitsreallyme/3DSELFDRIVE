extends Node3D
## SDViz 3D view. Renders the *understanding*, not the pixels: a stylized light
## road, our dark ego car from a high chase camera, a blue path ribbon, and every
## tracked object as a low-poly model at its lifted 3D position.
##
## Frames: perception gives the ego frame (x right, y up, z forward, meters,
## origin on the road under the phone). Godot forward is -Z, so (x, y, z) -> (x, y, -z).

const STATIC_CLASSES := ["tl_red", "tl_yellow", "tl_green", "tl_off", "stop_sign", "cone"]
const VEHICLES := ["car", "truck", "bus", "motorcycle", "bicycle"]
const EGO_CENTER_Z := 0.55   # ego car center is ~0.55 m behind the phone (camToBumper 1.9 m, car 4.9 m)
const BG := Color("dce1e3")

var source: PerceptionSource
var hud: Hud
var road: Road
var ribbon: PathRibbon
var paths: PredPaths
var ego: Node3D
var _ego_wheels: Array = []
var _actors := {}            # track id -> Actor
var _off_mat: StandardMaterial3D
var _speed := -1.0           # m/s, < 0 unknown
var _speed_seen_at := 0.0
var _static_hist := {}       # id -> [time_s, z]
var _last_state: PerceptionFrame
var _alerted := {}           # alert key -> time


func _ready() -> void:
	_build_world()
	source = PerceptionSource.new()
	source.state_received.connect(_on_state)
	source.status_changed.connect(func(t): hud.set_status(t))
	add_child(source)  # after connecting: its _ready() already reports status
	hud.record_toggled.connect(_on_record)


func _build_world() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = BG
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color.WHITE
	env.ambient_light_energy = 0.45
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_light_color = BG
	env.fog_depth_begin = 45.0
	env.fog_depth_end = 150.0
	env.fog_sky_affect = 1.0
	env.glow_enabled = true   # lamps, brake lights
	env.glow_intensity = 0.5
	env.glow_hdr_threshold = 1.2  # only emissive lamps glow; pale road must not bloom
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-60, 30, 0)
	sun.light_energy = 0.8
	sun.shadow_enabled = true
	sun.shadow_opacity = 0.35   # soft, pale contact shadows like the reference
	sun.directional_shadow_max_distance = 90.0
	add_child(sun)

	road = Road.new()
	add_child(road)

	ego = (load("res://models/EgoCar.glb") as PackedScene).instantiate()
	ego.rotation.y = PI  # model faces +Z, we drive toward -Z
	ego.position = Vector3(0, 0, EGO_CENTER_Z)
	add_child(ego)
	for w in ["FL", "FR", "RL", "RR"]:
		var n := ego.find_child("*Wheel_%s" % w, true, false)
		if n:
			_ego_wheels.append(n)

	ribbon = PathRibbon.new()
	ribbon.start_z = EGO_CENTER_Z - 2.45
	add_child(ribbon)

	paths = PredPaths.new()
	add_child(paths)

	var cam := Camera3D.new()
	cam.fov = 52.0
	cam.far = 400.0
	cam.position = Vector3(0, 7.5, 10.5)
	add_child(cam)
	cam.look_at(Vector3(0, 0, -15), Vector3.UP)
	cam.current = true

	_off_mat = StandardMaterial3D.new()
	_off_mat.albedo_color = Color(0.08, 0.085, 0.09)
	_off_mat.roughness = 0.4

	hud = Hud.new()
	add_child(hud)


static func to_godot(p: Vector3) -> Vector3:
	return Vector3(p.x, p.y, -p.z)


func _on_state(s: PerceptionFrame) -> void:
	_last_state = s
	var now := Time.get_ticks_msec() / 1000.0
	_update_speed(s, now)
	for o in s.objects:
		var id: int = o["id"]
		var cls: String = o["cls"]
		var p := to_godot(o["pos"])
		if not cls.begins_with("tl_"):
			p.y = 0.0  # models have their origin on the ground; only light heads float
		var a: Actor = _actors.get(id)
		if a == null or Actor.family(a.cls) != Actor.family(cls):
			if a:
				a.queue_free()
			a = Actor.new()
			add_child(a)
			a.setup(id, cls, _off_mat)
			_actors[id] = a
		# ego-frame position the path is relative to (prediction uses the raw y=0 ground point)
		var ego_pos := Vector3(o["pos"].x, 0.0, o["pos"].z)
		a.set_observation(p, cls, now, o.get("pred", PackedVector2Array()), ego_pos, s.speed_mps >= 0.0)
	_alerts(s, now)


## Ego speed: when we drive, stationary things (lights, signs, cones) approach at our speed.
func _update_speed(s: PerceptionFrame, now: float) -> void:
	if s.speed_mps >= 0.0:
		_speed = s.speed_mps
		_speed_seen_at = now
		return
	var samples: Array = []
	var seen := {}
	for o in s.objects:
		if o["cls"] in STATIC_CLASSES:
			var id: int = o["id"]
			var z: float = o["pos"].z
			seen[id] = true
			if _static_hist.has(id):
				var h: Array = _static_hist[id]
				var dt: float = s.time_s - float(h[0])
				if dt > 0.05 and dt < 1.0:
					samples.append((float(h[1]) - z) / dt)
			_static_hist[id] = [s.time_s, z]
	for id in _static_hist.keys():
		if not seen.has(id):
			_static_hist.erase(id)
	if samples.size() > 0:
		samples.sort()
		var v: float = clampf(samples[samples.size() / 2], 0.0, 70.0)
		_speed = v if _speed < 0.0 else lerpf(_speed, v, 0.2)
		_speed_seen_at = now
	elif now - _speed_seen_at > 4.0:
		_speed = -1.0  # no reference objects for a while: say "unknown", don't guess


func _alerts(s: PerceptionFrame, now: float) -> void:
	for o in s.objects:
		var p: Vector3 = o["pos"]
		if p.z > 70.0 or absf(p.x) > 6.0:
			continue
		var key := ""
		match o["cls"]:
			"tl_red":
				key = "Red light ahead"
			"tl_yellow":
				key = "Light turning yellow"
			"stop_sign":
				key = "Stop sign ahead"
			"tl_green":
				if _alerted.has("Red light ahead") and now - float(_alerted["Red light ahead"]) < 30.0:
					key = "Light is green"
		if key != "" and (not _alerted.has(key) or now - float(_alerted[key]) > 12.0):
			_alerted[key] = now
			hud.toast(key)


func _process(delta: float) -> void:
	var now := Time.get_ticks_msec() / 1000.0
	var v := maxf(_speed, 0.0)
	var dz := v * delta
	road.scroll(dz)
	for w in _ego_wheels:
		(w as Node3D).rotate_object_local(Vector3.RIGHT, dz / 0.36)

	for id in _actors.keys():
		var a: Actor = _actors[id]
		if not a.tick(delta, now, dz):
			a.queue_free()
			_actors.erase(id)

	_steer_ribbon(delta)
	paths.draw(_actors.values())
	hud.set_speed(_speed)
	if _last_state:
		hud.set_perf(Engine.get_frames_per_second(), _last_state)


## Path ribbon stops short of a lead vehicle or a person in our lane (now or predicted within
## 2 s), or a red/yellow light ahead.
func _steer_ribbon(delta: float) -> void:
	var length := 45.0
	for id in _actors:
		var a: Actor = _actors[id]
		var fwd := -a.target.z  # meters ahead of the phone
		if fwd < 3.0:
			continue
		var fam := Actor.family(a.cls)
		# in our lane now, or predicted to be within the next 2 s (cutting in, stepping out)
		var in_lane := absf(a.target.x) < (1.6 if fam in VEHICLES else 2.0)
		for k in mini(a.pred_rel.size(), 4):
			var q: Vector3 = a.target + a.pred_rel[k]
			if absf(q.x) < 1.6 and -q.z > 3.0:
				in_lane = true
		if fam in VEHICLES and in_lane:
			length = minf(length, fwd - 2.25 - 2.5 + ribbon.start_z)  # rear bumper minus a 2.5 m gap
		elif fam == "person" and in_lane:
			length = minf(length, fwd - 4.0 + ribbon.start_z)         # stop well short of people
		elif a.cls in ["tl_red", "tl_yellow"] and absf(a.target.x) < 8.0:
			length = minf(length, fwd - 10.0 + ribbon.start_z)  # stop line ~10 m before a mast-arm light
	ribbon.steer(maxf(length, 2.0), 0.0, delta)


func _on_record(on: bool) -> void:
	if on:
		var path := source.start_recording()
		hud.toast("Recording drive" if path != "" else "Recording needs the phone", 2.0)
	else:
		source.stop_recording()
