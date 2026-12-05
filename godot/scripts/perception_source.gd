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

# replay
var _frames: Array = []  # Array[PerceptionFrame]
var _replay_t := 0.0
var _replay_i := 0


func _ready() -> void:
	if Engine.has_singleton(PLUGIN):
		_plugin = Engine.get_singleton(PLUGIN)
		_plugin.connect("perception_error", func(msg):
			camera_error = true
			status_changed.emit("Perception error: %s" % msg))
		_plugin.connect("perception_started", func(): status_changed.emit("Live"))
		live = true
		_plugin.start()
		status_changed.emit("Starting camera…")
	else:
		_load_replay(replay_path)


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
	while not f.eof_reached():
		var line := f.get_line().strip_edges()
		if line.is_empty():
			continue
		var d = JSON.parse_string(line)
		if d is Dictionary:
			_frames.append(PerceptionFrame.from_dict(d))
	status_changed.emit("Replay · %d frames" % _frames.size())


func _step_replay(delta: float) -> void:
	if _frames.is_empty():
		return
	_replay_t += delta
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
