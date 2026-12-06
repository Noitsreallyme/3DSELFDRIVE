@tool
extends EditorExportPlugin

# AARs built from android/ by godot/tools/copy_plugin.sh
const LIBS := [
	"sdviz_perception/bin/perception-release.aar",
	"sdviz_perception/bin/godot-plugin-release.aar",
]
const CAMERAX := "1.4.1"


func _get_name() -> String:
	return "SDVizPerception"


func _supports_platform(platform: EditorExportPlatform) -> bool:
	return platform is EditorExportPlatformAndroid


func _get_android_libraries(platform: EditorExportPlatform, debug: bool) -> PackedStringArray:
	return PackedStringArray(LIBS)


func _get_android_dependencies(platform: EditorExportPlatform, debug: bool) -> PackedStringArray:
	return PackedStringArray([
		"androidx.camera:camera-core:%s" % CAMERAX,
		"androidx.camera:camera-camera2:%s" % CAMERAX,
		"androidx.camera:camera-lifecycle:%s" % CAMERAX,
		"androidx.core:core-ktx:1.15.0",
		"com.microsoft.onnxruntime:onnxruntime-android:1.28.0",
	])
