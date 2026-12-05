class_name PerceptionFrame
extends RefCounted
## One frame of perception output, in the ego frame (meters):
## x = right, y = up, z = forward. Godot draws forward as -Z (see main.gd).

const HEADER_V1 := 8
const STRIDE_V1 := 9
const HEADER_V2 := 12
const HEADER := 14  # must match SceneState.HEADER / STRIDE in android/perception/.../Perception.kt
const STRIDE := 23
const PRED_N := 6   # predicted points per object, at 0.5, 1.0 ... 3.0 s

var time_s: float = 0.0
var infer_ms: float = 0.0
var gpu: bool = false
var fps: float = 0.0
var pitch_deg: float = 0.0
var roll_deg: float = 0.0
var speed_mps: float = -1.0  ## < 0 = unknown (estimated in main.gd from stationary objects)
## live motion-prediction score this session (m): mean error over 0.5..3 s, error at 3 s; NaN = not yet
var pred_ade: float = NAN
var pred_fde: float = NAN
## camera health: 0 ok, 1 degraded, 2 offline; reason code (see camera_alert.gd / CameraHealth.kt)
var cam_state := 0
var cam_reason := 0
## Array of Dictionary: {id:int, cls:String, pos:Vector3 (ego frame), score:float,
##   pred: PackedVector2Array of (x, z) ego frame at 0.5..3 s (empty = no prediction yet)}
var objects: Array = []


## From the Android plugin: SceneState.pack() layout (version 3; 2 lacks the last two header fields)
## header: [3, time_s, infer_ms, gpu, fps, pitch, roll, n, speed, pred_ade, pred_fde, pred_n, cam_state, cam_reason]
## then n x (id, cls, x, y, z, length, width, height, score, vx, vz, 6 x (px, pz))
static func from_packed(a: PackedFloat32Array, names: PackedStringArray) -> PerceptionFrame:
	if a.size() < HEADER_V1:
		return null
	var v2 := int(a[0]) >= 2
	var ver := int(a[0])
	var header := HEADER if ver >= 3 else (HEADER_V2 if v2 else HEADER_V1)
	var stride := STRIDE if v2 else STRIDE_V1
	var s := PerceptionFrame.new()
	s.time_s = a[1]
	s.infer_ms = a[2]
	s.gpu = a[3] > 0.5
	s.fps = a[4]
	s.pitch_deg = a[5]
	s.roll_deg = a[6]
	if v2 and a.size() >= HEADER_V2:
		s.speed_mps = a[8]
		s.pred_ade = a[9]
		s.pred_fde = a[10]
	if ver >= 3 and a.size() >= HEADER:
		s.cam_state = int(a[12])
		s.cam_reason = int(a[13])
	var n := int(a[7])
	for i in n:
		var b := header + i * stride
		if b + stride > a.size():
			break
		var ci := int(a[b + 1])
		var pred := PackedVector2Array()
		if v2 and not is_nan(a[b + 11]):
			for k in PRED_N:
				pred.append(Vector2(a[b + 11 + 2 * k], a[b + 12 + 2 * k]))
		s.objects.append({
			"id": int(a[b]),
			"cls": names[ci] if ci < names.size() else "car",
			"pos": Vector3(a[b + 2], a[b + 3], a[b + 4]),
			"score": a[b + 8],
			"pred": pred,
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
	s.pred_ade = float(d.get("ade", NAN))
	s.pred_fde = float(d.get("fde", NAN))
	s.cam_state = int(d.get("cam", 0))
	s.cam_reason = int(d.get("cam_reason", 0))
	for o in d.get("objs", []):
		var pred := PackedVector2Array()
		for q in o.get("pred", []):
			pred.append(Vector2(float(q[0]), float(q[1])))
		s.objects.append({
			"id": int(o.get("id", 0)),
			"cls": str(o.get("cls", "car")),
			"pos": Vector3(float(o.get("x", 0)), float(o.get("y", 0)), float(o.get("z", 0))),
			"score": float(o.get("score", 1)),
			"pred": pred,
		})
	return s
