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
# distance / calibration section
var _calib: Label
var _cam_view: Control
var _ztable: Label
var _height: SpinBox
var _pitch: HSlider
var _pitch_lbl: Label
var _park: SpinBox
var _calib_synced := false
var _suggest_h := NAN
var _auto: Label
var _auto_t := 0.0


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

	v.add_child(_title("MODELS (live camera)"))
	var opb := CheckButton.new()
	opb.text = "openpilot driving model (comma.ai): lanes, edges, lead, path"
	opb.button_pressed = true
	opb.toggled.connect(_op_toggled)
	v.add_child(opb)
	var rr := HBoxContainer.new()
	rr.add_child(_small("openpilot max rate"))
	var rate := OptionButton.new()
	for r in ["2 Hz", "5 Hz", "10 Hz", "20 Hz"]:
		rate.add_item(r)
	rate.select(2)
	rate.item_selected.connect(_op_rate)
	rr.add_child(rate)
	v.add_child(rr)
	var lnb := CheckButton.new()
	lnb.text = "Our lane model (paint types)"
	lnb.button_pressed = true
	lnb.toggled.connect(_lanes_toggled)
	v.add_child(lnb)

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

	_build_calibration(v)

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


func _op_toggled(on: bool) -> void:
	var pl := source.plugin()
	if pl:
		pl.setOpenpilot(on)
	source.log_event("openpilot model %s" % ("on" if on else "off"))


func _op_rate(i: int) -> void:
	var pl := source.plugin()
	if pl:
		pl.setOpenpilotRate([2.0, 5.0, 10.0, 20.0][i])


func _lanes_toggled(on: bool) -> void:
	var pl := source.plugin()
	if pl:
		pl.setLanes(on)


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
		if source.live:
			var ln := PackedStringArray()
			for l in s.lanes:
				ln.append("%d:%s %.0f%%" % [l["slot"], PerceptionFrame.LANE_TYPES[clampi(int(l["type"]), 0, 6)], float(l["conf"]) * 100.0])
			txt += "lanes: %s\n" % ((", ".join(ln) if ln.size() > 0 else "none seen (nothing drawn)") if s.lanes_available
				else "lane model not installed (no lines drawn)")
		if source.live:
			var ops: String = ["not installed (add op_driving.onnx, see docs)", "running", "off", "ERROR (see log)"][clampi(s.op_state, 0, 3)]
			txt += "openpilot: %s" % ops
			if s.op_state == 1:
				txt += " · %.0f ms/run · last result %.1f s ago" % [s.op_ms, s.op_age if not is_nan(s.op_age) else -1.0]
				if not is_nan(s.op_lead.x) and s.op_lead.x > 0.5:
					txt += "\n  lead car %.1f m ahead (p %.0f%%)" % [s.op_lead.y, s.op_lead.x * 100.0]
			txt += "\n"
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
	_update_calibration(s)
	_cam_view.queue_redraw()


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
	if _last.op_plan.size() > 0:
		var pp := PackedVector2Array([Vector2(ox, oy)])
		for q in _last.op_plan:
			pp.append(Vector2(ox + q.x * k, oy - q.y * k))
		_bev.draw_polyline(pp, Color("f5a524"), 2.0, true)  # openpilot's planned path
	for o in _last.objects:
		var p: Vector3 = o["pos"]
		if p.z < 0 or p.z > 60 or absf(p.x) > r.size.x / 2.0 / k:
			continue
		var c: Color = CLASS_COLORS.get(o["cls"], Color.WHITE)
		var pt := Vector2(ox + p.x * k, oy - p.z * k)
		_bev.draw_circle(pt, 5.0, c)
		_bev.draw_string(ThemeDB.fallback_font, pt + Vector2(7, 4), "%s %.0fm" % [o["cls"], p.z], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(1, 1, 1, 0.6))


# ---------------------------------------------------------------- distance / calibration

func _build_calibration(v: VBoxContainer) -> void:
	v.add_child(_title("DISTANCE / CALIBRATION"))
	v.add_child(_small("Self-calibrates while you drive (camera height + tilt from the cars it sees).\nManual changes below lock that value until you press Back to auto."))
	_auto = _small("")
	_auto.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_auto.custom_minimum_size = Vector2(400, 0)
	v.add_child(_auto)
	v.add_child(_button("Back to auto (height + tilt)", _back_to_auto))
	_calib = _small("")
	_calib.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_calib.custom_minimum_size = Vector2(400, 0)
	v.add_child(_calib)

	v.add_child(_small("Camera view: boxes, and the horizon the distance math assumes (dashed).\nOn a flat road it should sit on the real horizon / where the lanes meet."))
	_cam_view = Control.new()
	_cam_view.custom_minimum_size = Vector2(400, 225)
	_cam_view.draw.connect(_draw_cam_view)
	v.add_child(_cam_view)

	var r1 := HBoxContainer.new()
	r1.add_child(_small("Camera height (m)"))
	_height = SpinBox.new()
	_height.min_value = 0.5
	_height.max_value = 3.0
	_height.step = 0.05
	_height.value = 1.3
	_height.tooltip_text = "Lens height above the road. Sedan windshield ~1.2-1.3 m, SUV ~1.5-1.7 m."
	r1.add_child(_height)
	r1.add_child(_button("Apply", func(): _apply_mount(_height.value, _cur_pitch())))
	v.add_child(r1)

	var r2 := HBoxContainer.new()
	_pitch_lbl = _small("Pitch offset +0.0°")
	_pitch_lbl.custom_minimum_size = Vector2(150, 0)
	r2.add_child(_pitch_lbl)
	_pitch = HSlider.new()
	_pitch.min_value = -10.0
	_pitch.max_value = 10.0
	_pitch.step = 0.1
	_pitch.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_pitch.value_changed.connect(func(x): _pitch_lbl.text = "Pitch offset %+.1f°" % x)
	_pitch.drag_ended.connect(func(_changed): _apply_mount(_cur_height(), _pitch.value))
	r2.add_child(_pitch)
	r2.add_child(_button("Zero", _zero_pitch))
	v.add_child(r2)

	v.add_child(_small("Park check: stop straight behind a parked car, tape-measure from the\nphone lens to its rear bumper, enter it, then press Calibrate."))
	var r3 := HBoxContainer.new()
	r3.add_child(_small("Distance (m)"))
	_park = SpinBox.new()
	_park.min_value = 2.0
	_park.max_value = 30.0
	_park.step = 0.1
	_park.value = 5.0
	r3.add_child(_park)
	r3.add_child(_button("Calibrate", _park_calibrate))
	v.add_child(r3)
	var r4 := HBoxContainer.new()
	r4.add_child(_button("Use size-prior height", _use_size_height))
	r4.add_child(_button("Log calibration", _log_calibration))
	v.add_child(r4)

	v.add_child(_small("Per object: fused distance, road-plane distance (box bottom),\nsize-prior distance (box height vs typical size). Road and size are to the\nnear face and should agree; center adds half the object's length."))
	_ztable = _small("")
	_ztable.add_theme_font_override("font", _mono())
	_ztable.add_theme_font_size_override("font_size", 12)
	v.add_child(_ztable)


func _mono() -> Font:
	var f := SystemFont.new()
	f.font_names = PackedStringArray(["monospace", "Roboto Mono", "Droid Sans Mono", "Courier New"])
	return f


func _zero_pitch() -> void:
	_pitch.set_value_no_signal(0.0)
	_pitch_lbl.text = "Pitch offset +0.0°"
	_apply_mount(_cur_height(), 0.0)


func _cur_height() -> float:
	return _last.cam_height if _last and _last.has_calib else _height.value


func _cur_pitch() -> float:
	return _last.pitch_offset_deg if _last and _last.has_calib else _pitch.value


func _back_to_auto() -> void:
	var pl := source.plugin()
	if pl == null:
		source.log_event("calib: live camera only")
		return
	pl.setAutoCalibration(true, true)
	source.log_event("calib: self-calibration on for height and tilt")


func _update_auto() -> void:
	var pl := source.plugin()
	if pl == null or not source.live:
		_auto.text = "auto: live camera only"
		return
	var j = JSON.parse_string(str(pl.getAutoCalibration()))
	if not (j is Dictionary):
		_auto.text = "auto: starting..."
		return
	var st := "LEARNING" if int(j.get("fits", 0)) == 0 else "ACTIVE"
	if not bool(j.get("autoHeight", true)) and not bool(j.get("autoPitch", true)):
		st = "OFF (manual)"
	_auto.text = "auto: %s · height %.2f m ±%.2f %s · tilt %+.1f° ±%.1f %s\n%d car samples this run · %d refits · evidence %.0f%s" % [
		st, float(j.get("height", 0)), float(j.get("heightSigma", 0)), "" if bool(j.get("autoHeight", true)) else "(manual, locked)",
		float(j.get("pitchOffsetDeg", 0)), float(j.get("pitchSigmaDeg", 0)), "" if bool(j.get("autoPitch", true)) else "(manual, locked)",
		int(j.get("samples", 0)), int(j.get("fits", 0)), float(j.get("evidence", 0)),
		" · fit spread %.0f%%" % float(j.get("residualPct")) if float(j.get("residualPct", -1)) >= 0 else ""]


func _use_size_height() -> void:
	if is_nan(_suggest_h):
		source.log_event("calib: need 3+ vehicles in view (and a height-type error) for a size-prior height")
		return
	_height.set_value_no_signal(_suggest_h)
	_apply_mount(_suggest_h, _cur_pitch())


func _log_calibration() -> void:
	var pl := source.plugin()
	if pl == null:
		source.log_event("calib: live camera only")
		return
	source.log_event("calib: " + str(pl.getCalibration()).replace("\n", " "))


func _apply_mount(h: float, pitch: float) -> void:
	var pl := source.plugin()
	if pl == null:
		source.log_event("calib: live camera only (no plugin in this build)")
		return
	var lateral := 0.0
	var j = JSON.parse_string(str(pl.getCalibration()))
	if j is Dictionary:
		lateral = float(j.get("lateralOffset", 0.0))
	pl.setMount(h, pitch, lateral)
	source.log_event("calib: height %.2f m · pitch offset %+.1f° (saved)" % [h, pitch])


func _park_calibrate() -> void:
	var pl := source.plugin()
	if pl == null or not source.live:
		source.log_event("calib: switch to Live camera first")
		return
	var before := _lead_z()
	var off: float = pl.calibrateDistance(_park.value)
	if is_nan(off):
		source.log_event("calib: no car straight ahead (or answer > 15°). Center the car in view and retry.")
		return
	_pitch.set_value_no_signal(off)
	_pitch_lbl.text = "Pitch offset %+.1f°" % off
	source.log_event("calib: car ahead read %s, you measured %.1f m -> pitch offset %+.2f° (saved)" % [
		"%.1f m" % before if not is_nan(before) else "?", _park.value, off])


## Nearest car/truck/bus roughly in our lane (same rule as Perception.calibrateDistance).
func _lead_obj() -> Dictionary:
	if _last == null:
		return {}
	var best := {}
	for o in _last.objects:
		var p: Vector3 = o["pos"]
		if o["cls"] in ["car", "truck", "bus"] and absf(p.x) < 1.6 and p.z > 0.0:
			if best.is_empty() or p.z < (best["pos"] as Vector3).z:
				best = o
	return best


## Road-plane distance to the near face of the car ahead (what the park check measures).
func _lead_z() -> float:
	var o := _lead_obj()
	return float(o.get("z_plane", NAN)) if not o.is_empty() else NAN


func _update_calibration(s: PerceptionFrame) -> void:
	if s == null or not s.has_calib:
		_auto.text = "auto: live camera only" if not source.live else "auto: waiting for camera..."
		if source.live:
			_calib.text = "waiting for frames from the camera..."
		else:
			_calib.text = "Live camera only. The demo replay has no calibration data;\nswitch to Live camera to calibrate distance."
		_ztable.text = ""
		_suggest_h = NAN
		return
	_auto_t -= 0.2
	if _auto_t <= 0.0:
		_auto_t = 1.0
		_update_auto()
	# follow self-calibration unless the user is editing
	if not _calib_synced or not _height.get_line_edit().has_focus():
		_height.set_value_no_signal(s.cam_height)
	if not _calib_synced or not _pitch.has_focus():
		_pitch.set_value_no_signal(s.pitch_offset_deg)
		_pitch_lbl.text = "Pitch offset %+.1f°" % s.pitch_offset_deg
	_calib_synced = true
	var src := "?"
	if s.focal_source >= 0:
		src = ["GUESS (no lens data, distances may be off)", "lens specs", "factory intrinsics"][clampi(s.focal_source, 0, 2)]
	var t := "focal %.0f px (%s)\n" % [s.focal_px, src]
	t += "height %.2f m · pitch used %+.1f° (gravity %+.1f°, offset %+.1f°)\n" % [
		s.cam_height, s.pitch_total_deg, s.pitch_total_deg - s.pitch_offset_deg, s.pitch_offset_deg]
	t += "horizon at %.0f%% of frame height · frame aspect %.2f" % [s.horizon_y * 100.0, s.aspect]
	var lead := _lead_obj()
	if not lead.is_empty():
		t += "\ncar ahead, to its rear bumper: road %.1f m · size prior %.1f m" % [
			float(lead.get("z_plane", NAN)), float(lead.get("z_size", NAN))]
	_calib.text = t

	# per-object table and a size-prior sanity hint
	var rows := PackedStringArray(["%-10s %6s %6s %6s %5s" % ["class", "center", "road", "size", "s/r"]])
	var ratios: Array[float] = []
	var near_r: Array[float] = []
	var far_r: Array[float] = []
	var objs := s.objects.duplicate()
	objs.sort_custom(func(a, b): return (a["pos"] as Vector3).z < (b["pos"] as Vector3).z)
	for o in objs:
		var zp := float(o.get("z_plane", NAN))
		var zs := float(o.get("z_size", NAN))
		var ratio := zs / zp if zp > 0.5 and not is_nan(zs) else NAN
		if rows.size() <= 10:
			rows.append("%-10s %6.1f %6s %6s %5s" % [str(o["cls"]).substr(0, 10), (o["pos"] as Vector3).z,
				"%.1f" % zp if not is_nan(zp) else "-", "%.1f" % zs if not is_nan(zs) else "-",
				"%.2f" % ratio if not is_nan(ratio) else "-"])
		# cars have the most reliable size prior
		if o["cls"] in ["car", "truck", "bus"] and not is_nan(ratio) and ratio > 0.3 and ratio < 3.0:
			ratios.append(ratio)
			if zp < 15.0:
				near_r.append(ratio)
			else:
				far_r.append(ratio)
	var hint := ""
	_suggest_h = NAN
	if ratios.size() >= 3:
		var med := _median(ratios)
		hint = "\nmedian size/road %.2f over %d vehicles: " % [med, ratios.size()]
		if absf(med - 1.0) < 0.12:
			hint += "consistent."
		else:
			hint += "road-plane distances look too %s. " % ("SHORT" if med > 1.0 else "LONG")
			if near_r.size() >= 2 and far_r.size() >= 2 and absf(_median(far_r) - _median(near_r)) > 0.2:
				hint += "Error grows with distance: pitch is off (use the park check)."
			else:
				_suggest_h = clampf(s.cam_height * med, 0.6, 2.5)
				hint += "Roughly constant: height may be wrong (size prior suggests %.2f m)." % _suggest_h
	else:
		hint = "\n(need 3+ vehicles in view for the size-prior check)"
	_ztable.text = "\n".join(rows) + hint


func _median(a: Array[float]) -> float:
	var b := a.duplicate()
	b.sort()
	return b[int(b.size() / 2.0)]


func _draw_cam_view() -> void:
	var full := Rect2(Vector2.ZERO, _cam_view.size)
	_cam_view.draw_rect(full, Color(0.13, 0.145, 0.16))
	var asp := _last.aspect if _last and _last.has_calib else 16.0 / 9.0
	var w := full.size.x
	var h := w / asp
	if h > full.size.y:
		h = full.size.y
		w = h * asp
	var r := Rect2((full.size.x - w) / 2.0, (full.size.y - h) / 2.0, w, h)
	_cam_view.draw_rect(r, Color(0.07, 0.08, 0.09))
	_cam_view.draw_rect(r, Color(1, 1, 1, 0.25), false, 1.0)
	if _last == null or not _last.has_calib:
		_cam_view.draw_string(ThemeDB.fallback_font, r.position + Vector2(10, 20), "live camera only",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(1, 1, 1, 0.5))
		return
	# image center cross (principal point approx.)
	var c := r.get_center()
	_cam_view.draw_line(c - Vector2(8, 0), c + Vector2(8, 0), Color(1, 1, 1, 0.3))
	_cam_view.draw_line(c - Vector2(0, 8), c + Vector2(0, 8), Color(1, 1, 1, 0.3))
	# assumed horizon, tilted by roll
	if not is_nan(_last.horizon_y):
		var y := r.position.y + clampf(_last.horizon_y, -0.5, 1.5) * h
		var tilt := tan(deg_to_rad(_last.roll_deg)) * w / 2.0
		var a := Vector2(r.position.x, y + tilt)
		var b := Vector2(r.end.x, y - tilt)
		_cam_view.draw_dashed_line(a, b, Color("f5a524"), 2.0, 8.0)
		_cam_view.draw_string(ThemeDB.fallback_font, Vector2(r.position.x + 4, y - 4), "horizon (assumed)",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color("f5a524"))
	var lead := _lead_obj()
	for o in _last.objects:
		if not o.has("box"):
			continue
		var bx: Rect2 = o["box"]
		var br := Rect2(r.position + bx.position * r.size, bx.size * r.size)
		var col: Color = CLASS_COLORS.get(o["cls"], Color.WHITE)
		var is_lead: bool = not lead.is_empty() and o["id"] == lead["id"]
		_cam_view.draw_rect(br, col, false, 3.0 if is_lead else 1.5)
		_cam_view.draw_string(ThemeDB.fallback_font, br.position + Vector2(2, -3), "%.0fm" % (o["pos"] as Vector3).z,
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, col)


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
