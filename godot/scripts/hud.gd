class_name Hud
extends CanvasLayer
## Minimal light-theme UI: speed card top-left, blue status pill, dark toast
## bottom-left for alerts ("Red light ahead"), tiny perf line.

var _speed: Label
var _unit: Label
var _pill: Label
var _perf: Label
var _toast: PanelContainer
var _toast_label: Label
var _toast_until := 0.0
var _rec: Button
var _cam: CameraAlert

signal record_toggled(on: bool)


func _ready() -> void:
	var root := Control.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(root)

	# speed card
	var card := PanelContainer.new()
	card.add_theme_stylebox_override("panel", _box(Color(1, 1, 1, 0.88), 18, 18))
	card.position = Vector2(28, 24)
	root.add_child(card)
	var v := VBoxContainer.new()
	card.add_child(v)
	_speed = _label("--", 56, Color("1d2226"))
	_unit = _label("mph", 18, Color("6b7479"))
	v.add_child(_speed)
	v.add_child(_unit)

	# status pill
	_pill = _label("", 16, Color.WHITE)
	var pill := PanelContainer.new()
	pill.add_theme_stylebox_override("panel", _box(Color("3fa9f5"), 14, 10))
	pill.position = Vector2(28, 150)
	pill.add_child(_pill)
	root.add_child(pill)

	# perf line (top right)
	_perf = _label("", 14, Color("6b7479"))
	_perf.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_perf.offset_left = -720
	_perf.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	_perf.offset_right = -24
	_perf.offset_top = 20
	_perf.offset_bottom = 44
	_perf.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	root.add_child(_perf)

	# toast (bottom left, dark)
	_toast = PanelContainer.new()
	_toast.add_theme_stylebox_override("panel", _box(Color("24292d"), 14, 16))
	_toast.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_toast.offset_left = 28
	_toast.offset_top = -100
	_toast.grow_vertical = Control.GROW_DIRECTION_BEGIN
	_toast_label = _label("", 20, Color.WHITE)
	_toast.add_child(_toast_label)
	_toast.visible = false
	root.add_child(_toast)

	# camera health card (bottom left; the toast moves above it while it shows)
	_cam = CameraAlert.new()
	_cam.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_cam.offset_left = 28
	_cam.offset_top = -CameraAlert.H - 24
	_cam.offset_right = 28 + CameraAlert.W
	_cam.offset_bottom = -24
	root.add_child(_cam)

	# record button (bottom right, small)
	_rec = Button.new()
	_rec.text = "● REC"
	_rec.toggle_mode = true
	_rec.set_anchors_preset(Control.PRESET_BOTTOM_RIGHT)
	_rec.offset_left = -130
	_rec.offset_top = -72
	_rec.offset_right = -24
	_rec.offset_bottom = -24
	_rec.add_theme_stylebox_override("normal", _box(Color(1, 1, 1, 0.85), 12, 10))
	_rec.add_theme_stylebox_override("pressed", _box(Color("e5484d"), 12, 10))
	_rec.add_theme_color_override("font_color", Color("1d2226"))
	_rec.toggled.connect(func(on): record_toggled.emit(on))
	root.add_child(_rec)


func set_speed(mps: float) -> void:
	_speed.text = "--" if mps < 0 else str(roundi(mps * 2.23694))


func set_status(t: String) -> void:
	_pill.text = t


func set_perf(fps_render: float, s: PerceptionFrame) -> void:
	_perf.text = "%d fps · net %.0f ms %s · pitch %.1f°" % [roundi(fps_render), s.infer_ms, "GPU" if s.gpu else "CPU", s.pitch_deg]
	if s.learned_km > 0.0:
		# self-learning: how far it has learned from, and how much better than physics it predicts our path
		_perf.text += "\nlearning your driving · %.1f km" % s.learned_km
		if not is_nan(s.ego_err) and not is_nan(s.ego_err_physics) and s.ego_err_physics > 0.0:
			_perf.text += " · path error %.1f m (%+d%% vs physics)" % [s.ego_err, roundi((s.ego_err / s.ego_err_physics - 1.0) * 100.0)]
		if s.recording:
			_perf.text += " · ● recording"
	if not is_nan(s.pred_ade):
		# how far off our motion predictions were from where things actually went (this session)
		_perf.text += "\nprediction error · avg %.1f m · at 3 s %.1f m" % [s.pred_ade, s.pred_fde]


## 0 ok, 1 degraded, 2 offline; reason codes in camera_alert.gd
var _cam_override_until := 0.0

func set_camera(state: int, reason: int) -> void:
	if Time.get_ticks_msec() / 1000.0 < _cam_override_until:
		return
	_cam.set_state(state, reason)


## Debug: force an alert state for `seconds` (ignores real signals meanwhile).
func test_camera(state: int, reason: int, seconds := 6.0) -> void:
	_cam_override_until = 0.0
	_cam.set_state(state, reason)
	_cam_override_until = Time.get_ticks_msec() / 1000.0 + seconds


func set_perf_visible(on: bool) -> void:
	_perf.visible = on


func toast(text: String, seconds := 2.5) -> void:
	_toast_label.text = text
	_toast.visible = true
	_toast_until = Time.get_ticks_msec() / 1000.0 + seconds


func _process(_d: float) -> void:
	_toast.offset_top = -100 - (CameraAlert.H + 16 if _cam.is_showing() else 0)
	if _toast.visible and Time.get_ticks_msec() / 1000.0 > _toast_until:
		_toast.visible = false


func _label(t: String, size: int, col: Color) -> Label:
	var l := Label.new()
	l.text = t
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", col)
	return l


func _box(col: Color, radius: int, pad: int) -> StyleBoxFlat:
	var b := StyleBoxFlat.new()
	b.bg_color = col
	b.set_corner_radius_all(radius)
	b.set_content_margin_all(pad)
	return b
