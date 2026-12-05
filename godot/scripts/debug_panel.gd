class_name DebugPanel
extends CanvasLayer
## Debug menu (button "DEBUG", bottom right). Everything needed to demo and diagnose on a phone
## or tablet: switch live camera / demo replay, replay speed and pause, perception and model
## timing, a bird's-eye view of what is detected, the self-learning panel, alert test buttons,
## and an event log.

const CLASS_COLORS := {
	"car": Color("3fa9f5"), "truck": Color("3fa9f5"), "bus": Color("3fa9f5"),
	"person": Color("f08a3c"), "bicycle": Color("f08a3c"), "motorcycle": Color("f08a3c"),
	"tl_red": Color("e5484d"), "tl_yellow": Color("f5a524"), "tl_green": Color("30a46c"), "tl_off": Color("889096"),
	"stop_sign": Color("e5484d"), "cone": Color("f5a524"),
}
const CAM_NAMES := ["OK", "DEGRADED", "OFFLINE"]

var source: PerceptionSource
var hud: Hud
var _btn: Button
var _panel: PanelContainer
var _stats: Label
var _learn: Label
var _log: Label
var _bev: Control
var _live_btn: Button
var _demo_btn: Button
var _last: PerceptionFrame
var _frames := 0
var _pfps := 0.0
var _pfps_t := 0.0
var _refresh := 0.0


func _init(src: PerceptionSource, h: Hud) -> void:
	source = src
	hud = h
	layer = 20


func _ready() -> void:
	_btn = Button.new()
	_btn.text = "DEBUG"
	_btn.toggle_mode = true
	_btn.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
	_btn.offset_left = -130
	_btn.offset_top = -130
	_btn.offset_right = -24
	_btn.offset_bottom = -82
	_btn.add_theme_stylebox_override("normal", _box(Color(1, 1, 1, 0.85), 12, 10))
	_btn.add_theme_stylebox_override("pressed", _box(Color("1d2226"), 12, 10))
	_btn.add_theme_color_override("font_color", Color("1d2226"))
	_btn.add_theme_color_override("font_pressed_color", Color.WHITE)
	_btn.toggled.connect(func(on): _panel.visible = on)
	add_child(_btn)

	_panel = PanelContainer.new()
	_panel.add_theme_stylebox_override("panel", _box(Color(0.08, 0.09, 0.1, 0.93), 16, 14))
	_panel.set_anchors_preset(Control.PRESET_RIGHT_WIDE)
	_panel.offset_left = -470
	_panel.offset_right = -24
	_panel.offset_top = 70
	_panel.offset_bottom = -140
	_panel.visible = false
	add_child(_panel)
	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_panel.add_child(scroll)
	var v := VBoxContainer.new()
	v.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	v.add_theme_constant_override("separation", 8)
	scroll.add_child(v)

	v.add_child(_title("SOURCE"))
	var row := HBoxContainer.new()
	_live_btn = _button("Live camera", func(): source.use_live(true))
	_demo_btn = _button("Demo replay", func(): source.use_live(false))
	row.add_child(_live_btn)
	row.add_child(_demo_btn)
	v.add_child(row)
	var row2 := HBoxContainer.new()
	var speed := OptionButton.new()
	for sp in ["0.5x", "1x", "2x", "4x"]:
		speed.add_item(sp)
	speed.select(1)
	speed.item_selected.connect(func(i): source.replay_speed = [0.5, 1.0, 2.0, 4.0][i])
	row2.add_child(_small("Replay speed"))
	row2.add_child(speed)
	var pause := CheckButton.new()
	pause.text = "Pause"
	pause.toggled.connect(func(on): source.paused = on)
	row2.add_child(pause)
	row2.add_child(_button("Restart", func(): source.use_live(false)))
	v.add_child(row2)

	v.add_child(_title("DISPLAY"))
	var perf := CheckButton.new()
	perf.text = "Stats line (top right)"
	perf.button_pressed = true
	perf.toggled.connect(func(on): hud.set_perf_visible(on))
	v.add_child(perf)

	v.add_child(_title("PERCEPTION"))
	_stats = _small("")
	v.add_child(_stats)
	v.add_child(_title("BIRD'S-EYE VIEW (what is detected, 60 m)"))
	_bev = Control.new()
	_bev.custom_minimum_size = Vector2(400, 260)
	_bev.draw.connect(_draw_bev)
	v.add_child(_bev)

	v.add_child(_title("SELF-LEARNING (our own path)"))
	_learn = _small("")
	v.add_child(_learn)

	v.add_child(_title("ALERT TESTS (6 s)"))
	var row3 := HBoxContainer.new()
	row3.add_child(_button("Degraded: blur", func(): hud.test_camera(1, 2)))
	row3.add_child(_button("Degraded: dark", func(): hud.test_camera(1, 1)))
	v.add_child(row3)
	var row4 := HBoxContainer.new()
	row4.add_child(_button("Offline", func(): hud.test_camera(2, 6)))
	row4.add_child(_button("Overheating", func(): hud.test_camera(1, 4)))
	row4.add_child(_button("Clear", func(): hud.test_camera(0, 0, 0.1)))
	v.add_child(row4)

	v.add_child(_title("DEVICE"))
	v.add_child(_small("%s · %s · %s\nscreen %s · renderer %s" % [
		OS.get_model_name(), OS.get_name(), OS.get_processor_name(),
		str(DisplayServer.screen_get_size()), str(ProjectSettings.get_setting("rendering/renderer/rendering_method"))]))

	v.add_child(_title("LOG"))
	_log = _small("")
	_log.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_log.custom_minimum_size = Vector2(400, 0)
	v.add_child(_log)


func on_state(s: PerceptionFrame) -> void:
	_last = s
	_frames += 1


func _process(delta: float) -> void:
	var now := Time.get_ticks_msec() / 1000.0
	if now - _pfps_t >= 1.0:
		_pfps = _frames / (now - _pfps_t) if _pfps_t > 0.0 else 0.0
		_frames = 0
		_pfps_t = now
	if not _panel.visible:
		return
	_refresh -= delta
	if _refresh > 0.0:
		return
	_refresh = 0.2
	_live_btn.disabled = not source.has_plugin
	_live_btn.modulate = Color(1, 1, 1, 1.0 if source.live else 0.6)
	_demo_btn.modulate = Color(1, 1, 1, 1.0 if not source.live else 0.6)
	var s := _last
	var txt := "source: %s%s\nrender %d fps · perception %.1f fps\n" % [
		"LIVE camera" if source.live else "demo replay (%d frames)" % source.replay_frame_count,
		"  (plugin missing: not an Android build)" if not source.has_plugin else "",
		Engine.get_frames_per_second(), _pfps]
	if s:
		var counts := {}
		for o in s.objects:
			counts[o["cls"]] = int(counts.get(o["cls"], 0)) + 1
		var cs := PackedStringArray()
		for k in counts:
			cs.append("%s %d" % [k, counts[k]])
		txt += "net %.1f ms on %s · phone fps %.1f\n" % [s.infer_ms, "GPU (Vulkan)" if s.gpu else "CPU", s.fps]
		txt += "objects %d: %s\n" % [s.objects.size(), ", ".join(cs)]
		txt += "pitch %.1f° · roll %.1f° · speed %s\n" % [s.pitch_deg, s.roll_deg,
			"unknown" if s.speed_mps < 0 else "%.1f m/s (%d mph)" % [s.speed_mps, roundi(s.speed_mps * 2.23694)]]
		txt += "camera: %s (reason %d)" % [CAM_NAMES[clampi(s.cam_state, 0, 2)], s.cam_reason]
		if source.live:
			txt += " · last frame %.2f s ago" % source.seconds_since_frame()
		var l := "distance learned: %.2f km\n" % s.learned_km
		if not is_nan(s.ego_err) and not is_nan(s.ego_err_physics) and s.ego_err_physics > 0.0:
			l += "path error: learned %.2f m · physics alone %.2f m (%+d%%)\n" % [s.ego_err, s.ego_err_physics,
				roundi((s.ego_err / s.ego_err_physics - 1.0) * 100.0)]
		else:
			l += "path error: not scored yet (needs a few seconds of driving with a known speed)\n"
		l += "predicted path: %s\nrecording: %s" % [
			"%d points, %.1f m in 3 s" % [s.ego_path.size(), s.ego_path[s.ego_path.size() - 1].length()] if s.ego_path.size() > 0 else "none (speed unknown)",
			"yes" if s.recording else "no"]
		_learn.text = l
	_stats.text = txt
	var lines := PackedStringArray()
	var n: int = source.log_lines.size()
	for i in range(maxi(0, n - 30), n):
		var e: Array = source.log_lines[i]
		lines.append("%7.1f  %s" % [e[0], e[1]])
	_log.text = "\n".join(lines)
	_bev.queue_redraw()


func _draw_bev() -> void:
	var r := Rect2(Vector2.ZERO, _bev.size)
	_bev.draw_rect(r, Color(0.13, 0.145, 0.16))
	var ox := r.size.x / 2.0
	var oy := r.size.y - 16.0
	var k := (r.size.y - 24.0) / 60.0   # px per meter
	for lx in [-5.55, -1.85, 1.85, 5.55]:
		_bev.draw_line(Vector2(ox + lx * k, oy), Vector2(ox + lx * k, 4), Color(1, 1, 1, 0.12), 1.0)
	for d in [20, 40]:
		_bev.draw_line(Vector2(4, oy - d * k), Vector2(r.size.x - 4, oy - d * k), Color(1, 1, 1, 0.07), 1.0)
		_bev.draw_string(ThemeDB.fallback_font, Vector2(6, oy - d * k - 3), "%d m" % d, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(1, 1, 1, 0.35))
	_bev.draw_rect(Rect2(ox - 0.95 * k, oy - 1.0 * k, 1.9 * k, 4.6 * k), Color(1, 1, 1, 0.8))
	if _last == null:
		return
	if _last.ego_path.size() > 0:
		var pts := PackedVector2Array([Vector2(ox, oy)])
		for q in _last.ego_path:
			pts.append(Vector2(ox + q.x * k, oy - q.y * k))
		_bev.draw_polyline(pts, Color("3fa9f5"), 3.0, true)
	for o in _last.objects:
		var p: Vector3 = o["pos"]
		if p.z < 0 or p.z > 60 or absf(p.x) > r.size.x / 2.0 / k:
			continue
		var c: Color = CLASS_COLORS.get(o["cls"], Color.WHITE)
		var pt := Vector2(ox + p.x * k, oy - p.z * k)
		_bev.draw_circle(pt, 5.0, c)
		_bev.draw_string(ThemeDB.fallback_font, pt + Vector2(7, 4), "%s %.0fm" % [o["cls"], p.z], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(1, 1, 1, 0.6))


func _title(t: String) -> Label:
	var l := Label.new()
	l.text = t
	l.add_theme_font_size_override("font_size", 12)
	l.add_theme_color_override("font_color", Color("3fa9f5"))
	return l


func _small(t: String) -> Label:
	var l := Label.new()
	l.text = t
	l.add_theme_font_size_override("font_size", 13)
	l.add_theme_color_override("font_color", Color(1, 1, 1, 0.85))
	return l


func _button(t: String, cb: Callable) -> Button:
	var b := Button.new()
	b.text = t
	b.pressed.connect(cb)
	return b


func _box(col: Color, radius: int, pad: int) -> StyleBoxFlat:
	var b := StyleBoxFlat.new()
	b.bg_color = col
	b.set_corner_radius_all(radius)
	b.set_content_margin_all(pad)
	return b
