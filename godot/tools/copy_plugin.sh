#!/usr/bin/env bash
# Build the Android perception plugin and copy it (plus the model) into the Godot project.
#   bash godot/tools/copy_plugin.sh
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
(cd "$R/android" && ./fetch_ncnn.sh && ./gradlew -q :perception:assembleRelease :godot-plugin:assembleRelease)
B="$R/godot/addons/sdviz_perception/bin"
cp "$R/android/perception/build/outputs/aar/perception-release.aar" "$B/"
cp "$R/android/godot-plugin/build/outputs/aar/godot-plugin-release.aar" "$B/"
# The model ships inside the perception AAR's assets via android/models (see perception/build.gradle.kts).
echo "plugin AARs copied to $B"
