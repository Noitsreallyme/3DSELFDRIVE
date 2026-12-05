class_name CameraAlert
extends Control
## Bottom-left camera health card: a top-down wireframe of our car with the camera (the phone
## behind the windshield) highlighted and pulsing, its field of view, and the warning text.
## Slides in and fades when the camera system degrades or goes offline; slides out when it recovers.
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
const AMBER := Color("f5a524")
const RED := Color("e5484d")
const LINE := Color(1, 1, 1, 0.85)
const W := 360.0
const H := 300.0
const SLIDE := 48.0

var state: int = State.OK
var reason := 0
var _disp: int = State.DEGRADED  # what the card shows (kept while it fades out)
var _shown := 0.0      # 0 hidden .. 1 fully in
var _t := 0.0
var _title: Label
var _sub: Label
var _base_x := 0.0


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	custom_minimum_size = Vector2(W, H)
	size = Vector2(W, H)
	_title = _mk_label(15, Color.WHITE)
	_title.position = Vector2(58, H - 92)
	_title.size = Vector2(W - 76, 44)
	_title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_sub = _mk_label(13, Color(1, 1, 1, 0.62))
	_sub.position = Vector2(58, H - 44)
	_sub.size = Vector2(W - 76, 30)
	_sub.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	modulate.a = 0.0
	visible = false


func _mk_label(sz: int, col: Color) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", sz)
	l.add_theme_color_override("font_color", col)
	add_child(l)
	return l


## Called every perception frame (or by the stall watchdog). Holds the worst recent state.
func set_state(s: int, r: int) -> void:
	state = s
	reason = r
	if s != State.OK:
		_disp = s
		_title.text = TITLES[s]
		_sub.text = REASONS.get(r, "")


func is_showing() -> bool:
	return _shown > 0.01


func _process(delta: float) -> void:
	if _base_x == 0.0:
		_base_x = position.x
	_t += delta
	var goal := 0.0 if state == State.OK else 1.0
	_shown = move_toward(_shown, goal, delta / 0.35)
	var e := ease(_shown, -2.2)  # ease in-out
	visible = _shown > 0.0
	modulate.a = e
	position.x = _base_x - SLIDE * (1.0 - e)
	if visible:
		queue_redraw()


func _draw() -> void:
	var accent := RED if _disp == State.OFFLINE else AMBER
	# card
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.09, 0.105, 0.115, 0.92)
	sb.set_corner_radius_all(18)
	sb.border_color = Color(accent, 0.55)
	sb.border_width_left = 3
	draw_style_box(sb, Rect2(Vector2.ZERO, Vector2(W, H)))

	# --- our car, top-down wireframe, nose up ---
	var cx := W * 0.5
	var top := 26.0
	var cw := 78.0     # body width
	var cl := 150.0    # body length
	var body := Rect2(cx - cw / 2, top, cw, cl)
	_round_rect(body, 22.0, LINE, 2.0)
	# windshield + roof + rear window
	var ws_y := top + 44.0
	draw_line(Vector2(cx - cw / 2 + 8, ws_y), Vector2(cx + cw / 2 - 8, ws_y), LINE, 2.0, true)
	draw_line(Vector2(cx - cw / 2 + 14, ws_y - 18), Vector2(cx + cw / 2 - 14, ws_y - 18), Color(LINE, 0.5), 1.5, true)
	draw_line(Vector2(cx - cw / 2 + 12, top + cl - 34), Vector2(cx + cw / 2 - 12, top + cl - 34), Color(LINE, 0.6), 1.5, true)
	draw_line(Vector2(cx - cw / 2 + 8, ws_y), Vector2(cx - cw / 2 + 12, top + cl - 34), Color(LINE, 0.35), 1.0, true)
	draw_line(Vector2(cx + cw / 2 - 8, ws_y), Vector2(cx + cw / 2 - 12, top + cl - 34), Color(LINE, 0.35), 1.0, true)
	# mirrors
	for sgn in [-1.0, 1.0]:
		var mx: float = cx + sgn * (cw / 2 + 7)
		draw_line(Vector2(cx + sgn * cw / 2, ws_y + 4), Vector2(mx, ws_y + 2), LINE, 2.0, true)
		draw_line(Vector2(mx, ws_y - 3), Vector2(mx, ws_y + 7), LINE, 3.0, true)
	# wheels (short strokes outside the body)
	for wy in [top + 30.0, top + cl - 30.0]:
		for sgn in [-1.0, 1.0]:
			var wx: float = cx + sgn * (cw / 2 + 2)
			draw_line(Vector2(wx, wy - 11), Vector2(wx, wy + 11), Color(LINE, 0.7), 4.0, true)

	# --- the camera: phone behind the windshield, pulsing ---
	var pulse := 0.5 + 0.5 * sin(_t * TAU * (1.6 if _disp == State.OFFLINE else 1.0))
	var cam := Vector2(cx, ws_y + 6)
	# field of view wedge, dimmer when degraded, struck through when offline
	var fov_len := 70.0 if _disp == State.OFFLINE else 70.0 * (0.55 + 0.45 * pulse)
	var half := deg_to_rad(36.0)
	var fov := PackedVector2Array([cam])
	for k in 9:
		var a := -PI / 2 - half + 2 * half * k / 8.0
		fov.append(cam + Vector2(cos(a), sin(a)) * fov_len)
	draw_colored_polygon(fov, Color(accent, 0.10 + 0.12 * pulse))
	draw_polyline(fov + PackedVector2Array([cam]), Color(accent, 0.55), 1.5, true)
	if _disp == State.OFFLINE:
		var c := cam + Vector2(0, -fov_len * 0.6)
		draw_line(c + Vector2(-16, -16), c + Vector2(16, 16), RED, 3.0, true)
		draw_line(c + Vector2(-16, 16), c + Vector2(16, -16), RED, 3.0, true)
	# glow + camera body
	draw_circle(cam, 9.0 + 7.0 * pulse, Color(accent, 0.18 * (1.0 - pulse) + 0.08))
	draw_rect(Rect2(cam - Vector2(9, 4), Vector2(18, 8)), Color(accent, 0.75 + 0.25 * pulse))
	draw_circle(cam, 2.2, Color(0.09, 0.1, 0.11))

	# --- warning triangle next to the text ---
	var tri_c := Vector2(32, H - 72)
	var tri := PackedVector2Array([tri_c + Vector2(0, -14), tri_c + Vector2(15, 12), tri_c + Vector2(-15, 12)])
	draw_colored_polygon(tri, accent)
	draw_line(tri_c + Vector2(0, -5), tri_c + Vector2(0, 4), Color(0.09, 0.1, 0.11), 2.5, true)
	draw_circle(tri_c + Vector2(0, 8), 1.6, Color(0.09, 0.1, 0.11))


func _round_rect(r: Rect2, rad: float, col: Color, w: float) -> void:
	var pts := PackedVector2Array()
	var corners := [
		[r.position + Vector2(r.size.x - rad, rad), -PI / 2, 0.0],
		[r.position + Vector2(r.size.x - rad, r.size.y - rad), 0.0, PI / 2],
		[r.position + Vector2(rad, r.size.y - rad), PI / 2, PI],
		[r.position + Vector2(rad, rad), PI, 1.5 * PI],
	]
	for c in corners:
		for k in 7:
			var a: float = lerpf(c[1], c[2], k / 6.0)
			pts.append(c[0] + Vector2(cos(a), sin(a)) * rad)
	pts.append(pts[0])
	draw_polyline(pts, col, w, true)
