class_name CameraAlert
extends Control
## Bottom-left camera health card. A glowing wireframe of our car seen from above and behind
## (rendered in Blender by tools/camera_alert_car.py -> textures/alert_car.png),
## with our camera (the phone behind the windshield) lit up in the alert colour, its view cone
## on the road ahead, and the warning text. Slides in and fades when the camera system degrades
## or goes offline; slides out when it recovers.
## States and reasons come from the phone (CameraHealth.kt) or the replay; see PerceptionFrame.

enum State { OK, DEGRADED, OFFLINE }

const TITLES := {
	State.DEGRADED: "CAMERA SYSTEM DEGRADED — DRIVE WITH CAUTION",
	State.OFFLINE: "CAMERA SYSTEM OFFLINE",
}
## reason code -> subtitle (codes match CameraHealth.kt)
const REASONS := {
	0: "",
	1: "Low light: detection range reduced",
	2: "Camera view blurred or blocked",
	3: "Camera frame rate low",
	4: "Phone overheating: running slower",
	5: "Low detection confidence",
	6: "No camera frames: driver assistance unavailable",
	7: "Camera error: driver assistance unavailable",
}
const AMBER := Color("ffb020")
const RED := Color("ff4d4f")
const W := 440.0
const H := 344.0
const SLIDE := 56.0
const CAR_TEX := preload("res://textures/alert_car.png")
const ALERT_SOUND := preload("res://sounds/error.wav")

## Image layout: the render is 800x584; these points are in its 400x292 half-size space
## (projected from the Blender camera), mapped into the card by _img().
const PHONE := Vector2(200.0, 95.8)
const ARC := [
	Vector2(322.0, 26.9), Vector2(301.8, 24.4), Vector2(281.5, 22.4), Vector2(261.2, 20.8),
	Vector2(240.8, 19.7), Vector2(220.4, 19.0), Vector2(200.0, 18.8), Vector2(179.6, 19.0),
	Vector2(159.2, 19.7), Vector2(138.8, 20.8), Vector2(118.5, 22.4), Vector2(98.2, 24.4),
	Vector2(78.0, 26.9),
]
const IMG_SCALE := 0.9
const IMG_SRC_TOP := 10.0      # half-size px cut from the top of the render (empty)
const IMG_POS := Vector2(40.0, 16.0)

var state: int = State.OK
var reason := 0
var _disp: int = State.DEGRADED  # what the card shows (kept while it fades out)
var _shown := 0.0      # 0 hidden .. 1 fully in
var _t := 0.0
var _title: Label
var _sub: Label
var _base_x := 0.0
var _font: Font
var _sound: AudioStreamPlayer
var _sounded: int = State.OK  # last state the chime played for


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	custom_minimum_size = Vector2(W, H)
	size = Vector2(W, H)
	_font = get_theme_default_font()
	_title = _mk_label(15, Color.WHITE)
	_title.position = Vector2(58, H - 74)
	_title.size = Vector2(W - 72, 22)
	_title.clip_text = true
	_sub = _mk_label(13, Color(1, 1, 1, 0.6))
	_sub.position = Vector2(58, H - 48)
	_sub.size = Vector2(W - 72, 20)
	_sub.clip_text = true
	_sound = AudioStreamPlayer.new()
	_sound.stream = ALERT_SOUND
	add_child(_sound)
	modulate.a = 0.0
	visible = false


func _mk_label(sz: int, col: Color) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", sz)
	l.add_theme_color_override("font_color", col)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(l)
	return l


## Largest font size (<= start) that fits the text on one line in the label's width.
func _fit(l: Label, text: String, start: int, smallest: int) -> void:
	var s := start
	while s > smallest and _font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, s).x > l.size.x:
		s -= 1
	l.add_theme_font_size_override("font_size", s)
	l.text = text


## Called every perception frame (or by the stall watchdog). Holds the worst recent state.
func set_state(s: int, r: int) -> void:
	state = s
	reason = r
	# chime once when an alert appears or changes level (degraded <-> offline), never on loop
	if s != _sounded:
		if s != State.OK:
			_sound.play()
		_sounded = s
	if s != State.OK:
		_disp = s
		_fit(_title, TITLES[s], 15, 11)
		_fit(_sub, REASONS.get(r, ""), 13, 10)


func is_showing() -> bool:
	return _shown > 0.01


func _process(delta: float) -> void:
	if _base_x == 0.0:
		_base_x = position.x
	_t += delta
	var goal := 0.0 if state == State.OK else 1.0
	_shown = move_toward(_shown, goal, delta / 0.45)
	var e := ease(_shown, -2.2)  # ease in-out
	visible = _shown > 0.0
	modulate.a = e
	position.x = _base_x - SLIDE * (1.0 - e)
	if visible:
		queue_redraw()


## half-size render coords -> card coords
func _img(p: Vector2) -> Vector2:
	return IMG_POS + (p - Vector2(0, IMG_SRC_TOP)) * IMG_SCALE


func _draw() -> void:
	var off := _disp == State.OFFLINE
	var accent := RED if off else AMBER
	# appear: the car "draws itself" in with a short brightness ramp after the card lands
	var intro := clampf((_shown - 0.5) * 2.0, 0.0, 1.0)

	# --- card: dark smoked glass ---
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.05, 0.06, 0.07, 0.86)
	sb.set_corner_radius_all(20)
	sb.border_color = Color(1, 1, 1, 0.07)
	sb.set_border_width_all(1)
	sb.shadow_color = Color(0, 0, 0, 0.25)
	sb.shadow_size = 14
	draw_style_box(sb, Rect2(Vector2.ZERO, Vector2(W, H)))
	# faint accent haze behind the car, strongest at the camera
	var cam := _img(PHONE)
	for k in 6:
		var rr := 150.0 - k * 22.0
		draw_circle(cam + Vector2(0, 30), rr, Color(accent, 0.012 + 0.006 * k))

	# --- view cone on the road ahead of our camera ---
	var speed := 1.7 if off else 0.9
	var pulse := 0.5 + 0.5 * sin(_t * TAU * speed)
	var arc := PackedVector2Array()
	for p in ARC:
		arc.append(_img(p))
	if not off:
		# degraded: dim, shimmering fill with a scan line sweeping across
		var flick := 0.75 + 0.25 * sin(_t * 23.0) * sin(_t * 7.0)
		var pts := PackedVector2Array([cam])
		var cols := PackedColorArray([Color(accent, 0.55 * intro * flick)])
		for p in arc:
			pts.append(cam.lerp(p, 0.75 + 0.25 * pulse))
			cols.append(Color(accent, 0.0))
		draw_polygon(pts, cols)
		var u := fmod(_t * 0.55, 1.0)
		var i := int(u * (arc.size() - 1))
		var f := u * (arc.size() - 1) - i
		var tip := arc[i].lerp(arc[mini(i + 1, arc.size() - 1)], f)
		_glow_line(cam, cam.lerp(tip, 0.75 + 0.25 * pulse), accent, 0.5 * intro)
		draw_polyline(PackedVector2Array([cam, arc[0]]), Color(accent, 0.35 * intro), 1.2, true)
		draw_polyline(PackedVector2Array([cam, arc[arc.size() - 1]]), Color(accent, 0.35 * intro), 1.2, true)
	else:
		# offline: no view, just a dashed outline of where it should be, struck through
		_dashed(cam, arc[0], Color(accent, 0.45 * intro))
		_dashed(cam, arc[arc.size() - 1], Color(accent, 0.45 * intro))
		for k in arc.size() - 1:
			if k % 2 == 0:
				draw_line(arc[k], arc[k + 1], Color(accent, 0.45 * intro), 1.4, true)
		var c := cam.lerp(arc[arc.size() / 2], 0.55)
		var s := 9.0
		_glow_line(c + Vector2(-s, -s * 0.7), c + Vector2(s, s * 0.7), accent, intro)
		_glow_line(c + Vector2(-s, s * 0.7), c + Vector2(s, -s * 0.7), accent, intro)

	# --- the car ---
	var dest := Rect2(IMG_POS, Vector2(400.0, 292.0 - IMG_SRC_TOP) * IMG_SCALE)
	var src := Rect2(Vector2(0, IMG_SRC_TOP * 2.0), Vector2(800.0, 584.0 - IMG_SRC_TOP * 2.0))
	var car_a := (0.8 if off else 0.95) * (0.35 + 0.65 * intro)
	draw_texture_rect_region(CAR_TEX, dest, src, Color(1, 1, 1, car_a))

	# --- our camera: a hot point of light behind the windshield ---
	var beat := pulse
	if off:
		# expanding ping rings
		for k in 2:
			var ph := fmod(_t * 0.8 + k * 0.5, 1.0)
			_ellipse(cam, 6.0 + 34.0 * ph, Color(accent, 0.5 * (1.0 - ph) * intro), 1.5)
	for k in 7:
		var rr := (26.0 + 10.0 * beat) * (1.0 - k / 7.0)
		draw_circle(cam, rr, Color(accent, (0.035 + 0.02 * beat) * intro))
	draw_circle(cam, 4.6, Color(accent, intro))
	draw_circle(cam, 2.4, Color(1, 0.97, 0.9, intro))

	# --- warning triangle next to the text ---
	var tri_c := Vector2(32, H - 50)
	var tri := PackedVector2Array([tri_c + Vector2(0, -14), tri_c + Vector2(15, 12), tri_c + Vector2(-15, 12)])
	draw_colored_polygon(tri, accent)
	draw_line(tri_c + Vector2(0, -5), tri_c + Vector2(0, 4), Color(0.05, 0.06, 0.07), 2.5, true)
	draw_circle(tri_c + Vector2(0, 8), 1.6, Color(0.05, 0.06, 0.07))


## a bright line with a soft halo
func _glow_line(a: Vector2, b: Vector2, col: Color, k: float) -> void:
	draw_line(a, b, Color(col, 0.12 * k), 7.0, true)
	draw_line(a, b, Color(col, 0.25 * k), 3.5, true)
	draw_line(a, b, Color(col.lightened(0.4), 0.95 * k), 1.6, true)


func _dashed(a: Vector2, b: Vector2, col: Color) -> void:
	var n := 7
	for k in n:
		if k % 2 == 0:
			draw_line(a.lerp(b, float(k) / n), a.lerp(b, float(k + 1) / n), col, 1.4, true)


## flattened ring on the road plane around the camera
func _ellipse(c: Vector2, r: float, col: Color, w: float) -> void:
	var pts := PackedVector2Array()
	for k in 33:
		var a := TAU * k / 32.0
		pts.append(c + Vector2(cos(a) * r, sin(a) * r * 0.42))
	draw_polyline(pts, col, w, true)
