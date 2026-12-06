class_name PerceptionSource
extends Node
## Feeds PerceptionFrames to the scene. On the phone it reads our Android plugin
## (camera -> SDNet -> tracker -> 3D lift). Everywhere else (the editor on your
## computer) it replays a recorded drive, so the look can be tuned without a car.

signal state_received(state: PerceptionFrame)
signal status_changed(text: String)

const PLUGIN := "SDVizPerception"

@export var replay_path := "res://replays/demo.jsonl"
@export var replay_loop := true

var live := false
var _plugin: Object
var _names := PackedStringArray()
var _last_frame := -1
var _last_frame_at := -1.0   # seconds; for the "no camera frames" watchdog
var camera_error := false
var has_plugin := false
var replay_speed := 1.0
var paused := false
var replay_frame_count: int:
	get: return _frames.size()
## event log for the debug panel: [time_s, text]
var log_lines: Array = []

# replay
var _frames: Array = []  # Array[PerceptionFrame]
var _replay_t := 0.0
var _replay_i := 0


func _ready() -> void:
	status_changed.connect(func(t): log_event(t))
	_load_replay(replay_path)   # always loaded: the demo works without a camera or a model
	if Engine.has_singleton(PLUGIN):
		has_plugin = true
		_plugin = Engine.get_singleton(PLUGIN)
		_plugin.connect("perception_error", func(msg):
			camera_error = true
			status_changed.emit("Perception error: %s" % msg)
			# no model / no camera: fall back to the demo drive so there is always something to see
			if live:
				use_live(false)
				status_changed.emit("Demo replay (camera unavailable)"))
		_plugin.connect("perception_started", func(): status_changed.emit("Live"))
		use_live(true)
	else:
		status_changed.emit("Demo replay · %d frames" % _frames.size())


## The Android plugin singleton, or null off-device (debug menu calibration calls).
func plugin() -> Object:
	return _plugin if has_plugin else null


func log_event(text: String) -> void:
	log_lines.append([Time.get_ticks_msec() / 1000.0, text])
	if log_lines.size() > 200:
		log_lines.pop_front()


## Switch between the phone camera (live) and the recorded demo drive.
func use_live(on: bool) -> void:
	if on and has_plugin:
		live = true
		camera_error = false
		_last_frame_at = -1.0
		_plugin.start()
		status_changed.emit("Starting camera…")
	else:
		live = false
		_replay_i = 0
		_replay_t = 0.0
		status_changed.emit("Demo replay · %d frames" % _frames.size())


func _process(delta: float) -> void:
	if live:
		_poll_plugin()
	else:
		_step_replay(delta)


func _poll_plugin() -> void:
	var frame: int = _plugin.getFrameCount()
	if frame == _last_frame:
		return
	_last_frame = frame
	_last_frame_at = Time.get_ticks_msec() / 1000.0
	if _names.is_empty():
		_names = PackedStringArray(_plugin.getClassNames())
		if _names.is_empty():
			return
	var s := PerceptionFrame.from_packed(_plugin.getLatest(), _names)
	if s:
		state_received.emit(s)


func _load_replay(path: String) -> void:
	var f := FileAccess.open(path, FileAccess.READ)
	if f == null:
		status_changed.emit("No replay at %s" % path)
		return
	_frames.clear()
	while not f.eof_reached():
		var line := f.get_line().strip_edges()
		if line.is_empty():
			continue
		var d = JSON.parse_string(line)
		if d is Dictionary:
			_frames.append(PerceptionFrame.from_dict(d))


func _step_replay(delta: float) -> void:
	if _frames.is_empty() or paused:
		return
	_replay_t += delta * replay_speed
	var t0: float = _frames[0].time_s
	# emit every frame whose timestamp has passed
	while _replay_i < _frames.size() and _frames[_replay_i].time_s - t0 <= _replay_t:
		state_received.emit(_frames[_replay_i])
		_replay_i += 1
	if _replay_i >= _frames.size() and replay_loop:
		_replay_i = 0
		_replay_t = 0.0


## Live only: seconds since the last camera frame (-1 before the first one).
func seconds_since_frame() -> float:
	if not live or _last_frame_at < 0.0:
		return -1.0
	return Time.get_ticks_msec() / 1000.0 - _last_frame_at


func start_recording() -> String:
	return _plugin.startRecording() if live else ""


func stop_recording() -> void:
	if live:
		_plugin.stopRecording()
