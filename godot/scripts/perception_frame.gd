class_name PerceptionFrame
extends RefCounted
## One frame of perception output, in the ego frame (meters):
## x = right, y = up, z = forward. Godot draws forward as -Z (see main.gd).

const STRIDE := 9  # must match SceneState.STRIDE in android/perception/.../Perception.kt

var time_s: float = 0.0
var infer_ms: float = 0.0
var gpu: bool = false
var fps: float = 0.0
var pitch_deg: float = 0.0
var roll_deg: float = 0.0
var speed_mps: float = -1.0  ## < 0 = unknown (estimated in main.gd from stationary objects)
## Array of Dictionary: {id:int, cls:String, pos:Vector3 (ego frame), score:float}
var objects: Array = []


## From the Android plugin: SceneState.pack() layout
## [version, time_s, infer_ms, gpu, fps, pitch, roll, n, n x (id, cls, x, y, z, length, width, height, score)]
static func from_packed(a: PackedFloat32Array, names: PackedStringArray) -> PerceptionFrame:
	if a.size() < 8:
		return null
	var s := PerceptionFrame.new()
	s.time_s = a[1]
	s.infer_ms = a[2]
	s.gpu = a[3] > 0.5
	s.fps = a[4]
	s.pitch_deg = a[5]
	s.roll_deg = a[6]
	var n := int(a[7])
	for i in n:
		var b := 8 + i * STRIDE
		if b + STRIDE > a.size():
			break
		var ci := int(a[b + 1])
		s.objects.append({
			"id": int(a[b]),
			"cls": names[ci] if ci < names.size() else "car",
			"pos": Vector3(a[b + 2], a[b + 3], a[b + 4]),
			"score": a[b + 8],
		})
	return s


## From a recorded drive (.jsonl written by Perception.startRecording) or a demo replay.
static func from_dict(d: Dictionary) -> PerceptionFrame:
	var s := PerceptionFrame.new()
	s.time_s = float(d.get("t", 0)) / 1000.0
	s.infer_ms = float(d.get("ms", 0))
	s.pitch_deg = float(d.get("pitch", 0))
	s.roll_deg = float(d.get("roll", 0))
	s.speed_mps = float(d.get("speed", -1))
	for o in d.get("objs", []):
		s.objects.append({
			"id": int(o.get("id", 0)),
			"cls": str(o.get("cls", "car")),
			"pos": Vector3(float(o.get("x", 0)), float(o.get("y", 0)), float(o.get("z", 0))),
			"score": float(o.get("score", 1)),
		})
	return s
