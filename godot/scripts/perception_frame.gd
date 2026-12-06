class_name PerceptionFrame
extends RefCounted
## One frame of perception output, in the ego frame (meters):
## x = right, y = up, z = forward. Godot draws forward as -Z (see main.gd).

const HEADER_V1 := 8
const STRIDE_V1 := 9
const HEADER_V2 := 12
const HEADER_V3 := 14
const HEADER_V4 := 30
const STRIDE_V4 := 23
const HEADER_V5 := 37
const HEADER_V6 := 82
const STRIDE_V6 := 29
const HEADER := 100  # must match SceneState.HEADER / STRIDE in android/perception/.../Perception.kt
const STRIDE := 30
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
## our own predicted path (x, z ego frame at 0.5..3 s), learned from how you drive; empty = unknown
var ego_path := PackedVector2Array()
var learned_km := 0.0
var ego_err := NAN          ## learned path error (m), scored before training on it
var ego_err_physics := NAN  ## same for physics alone (keep speed and turn rate)
var recording := false
## distance calibration diagnostics (v5, live only; NaN / 0 when unknown)
var horizon_y := NAN       ## horizon row, 0..1 of frame height (from gravity pitch + offset)
var pitch_total_deg := NAN ## pitch used for distance (gravity + offset), + = looking down
var focal_px := 0.0        ## fx in pixels at the frame width
var cam_height := 0.0      ## camera height above the road (m)
var pitch_offset_deg := 0.0
var focal_source := -1     ## 0 guess, 1 lens specs, 2 factory intrinsics, -1 unknown
var aspect := 16.0 / 9.0   ## frame width / height
var has_calib := false
## lanes (v6, live only): what the lane model sees right now. Nothing here = draw no lines.
var lanes_available := false
## Array of Dictionary {slot:int (0 left-left, 1 ego-left, 2 ego-right, 3 right-right, 4 left edge,
##   5 right edge), type:int (LANE_TYPES), conf:float, a, b, c: x(z) = a + b z + c z^2 (m, ego frame),
##   z_near, z_far}
var lanes: Array = []
var stop_z := NAN    ## stop line ahead (m) or NAN
var cross_z := NAN   ## crosswalk ahead (m) or NAN
## comma.ai openpilot model (v7, live only): 0 not installed, 1 running, 2 off, 3 error
var op_state := 0
var op_ms := 0.0
var op_age := NAN
var op_lead := Vector3(NAN, NAN, NAN)   ## (probability, ahead m, lateral m + = right)
var op_plan := PackedVector2Array()     ## (x right, z forward) at 0.5..3 s
const LANE_TYPES := ["solid_white", "dashed_white", "double_white", "solid_yellow", "dashed_yellow", "double_yellow", "other"]
## Array of Dictionary: {id:int, cls:String, pos:Vector3 (ego frame), score:float,
##   pred: PackedVector2Array of (x, z) ego frame at 0.5..3 s (empty = no prediction yet),
##   v5 only: z_plane (distance from the box bottom on the road), z_size (distance from the
##   class size prior), box: Rect2 in 0..1 of the frame}
var objects: Array = []


## From the Android plugin: SceneState.pack() layout (version 5; older versions have shorter headers)
## header: [5, time_s, infer_ms, gpu, fps, pitch, roll, n, speed, pred_ade, pred_fde, pred_n, cam_state, cam_reason,
##          6 x (ego_x, ego_z), learned_km, ego_err, ego_err_physics, recording,
##          horizon_y, pitch_total, focal_px, cam_height, pitch_offset, focal_source, aspect]
## then n x (id, cls, x, y, z, length, width, height, score, vx, vz, 6 x (px, pz),
##           z_plane, z_size, box x1, y1, x2, y2)
static func from_packed(a: PackedFloat32Array, names: PackedStringArray) -> PerceptionFrame:
	if a.size() < HEADER_V1:
		return null
	var v2 := int(a[0]) >= 2
	var ver := int(a[0])
	var header := HEADER if ver >= 7 else (HEADER_V6 if ver == 6 else (HEADER_V5 if ver == 5 else (HEADER_V4 if ver == 4 else (HEADER_V3 if ver == 3 else (HEADER_V2 if v2 else HEADER_V1)))))
	var stride := STRIDE if ver >= 7 else (STRIDE_V6 if ver >= 5 else (STRIDE_V4 if v2 else STRIDE_V1))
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
	if ver >= 3 and a.size() >= HEADER_V3:
		s.cam_state = int(a[12])
		s.cam_reason = int(a[13])
	if ver >= 4 and a.size() >= HEADER_V4:
		if not is_nan(a[14]):
			for k in 6:
				s.ego_path.append(Vector2(a[14 + 2 * k], a[15 + 2 * k]))
		s.learned_km = a[26]
		s.ego_err = a[27]
		s.ego_err_physics = a[28]
		s.recording = a[29] > 0.5
	if ver >= 5 and a.size() >= HEADER_V5:
		s.has_calib = true
		s.horizon_y = a[30]
		s.pitch_total_deg = a[31]
		s.focal_px = a[32]
		s.cam_height = a[33]
		s.pitch_offset_deg = a[34]
		s.focal_source = int(a[35])
		if a[36] > 0.1:
			s.aspect = a[36]
	if ver >= 6 and a.size() >= HEADER_V6:
		s.lanes_available = a[37] > 0.5
		for k in 6:
			var b := 38 + 7 * k
			if a[b] > 0.0 and not is_nan(a[b + 2]):
				s.lanes.append({"slot": k, "type": int(a[b + 1]), "conf": a[b], "a": a[b + 2], "b": a[b + 3],
					"c": a[b + 4], "z_near": a[b + 5], "z_far": a[b + 6]})
		s.stop_z = a[80]
		s.cross_z = a[81]
	if ver >= 7 and a.size() >= HEADER:
		s.op_state = int(a[82])
		s.op_ms = a[83]
		s.op_lead = Vector3(a[84], a[85], a[86])
		if not is_nan(a[87]):
			for k in 6:
				s.op_plan.append(Vector2(a[87 + 2 * k], a[88 + 2 * k]))
		s.op_age = a[99]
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
		var o := {
			"id": int(a[b]),
			"cls": names[ci] if ci < names.size() else "car",
			"pos": Vector3(a[b + 2], a[b + 3], a[b + 4]),
			"score": a[b + 8],
			"pred": pred,
		}
		if ver >= 5:
			o["z_plane"] = a[b + 23]
			o["z_size"] = a[b + 24]
			o["box"] = Rect2(a[b + 25], a[b + 26], a[b + 27] - a[b + 25], a[b + 28] - a[b + 26])
			o["size"] = Vector3(a[b + 6], a[b + 7], a[b + 5])  # width, height, length (m)
		if ver >= 7:
			o["heading"] = a[b + 29]  # ego frame, 0 = facing our way, + = right; NAN = unknown
		s.objects.append(o)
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
	for q in d.get("ego", []):
		s.ego_path.append(Vector2(float(q[0]), float(q[1])))
	s.learned_km = float(d.get("learn_km", 0.0))
	s.ego_err = float(d.get("ego_err", NAN))
	s.ego_err_physics = float(d.get("ego_err_phys", NAN))
	s.recording = bool(d.get("rec", false))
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
