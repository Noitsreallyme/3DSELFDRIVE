#!/usr/bin/env bash
# Check that the phone's motion prediction (Motion.kt) scores a drive exactly like predict/motion.py.
#   bash android/hosttest/motion/run.sh drive.jsonl [motion.json]
# Needs a JDK and the Kotlin compiler jars: set KOTLIN_LIB to a folder with
# kotlin-compiler-embeddable-*.jar, kotlin-stdlib-*.jar, kotlin-reflect-*.jar, kotlin-script-runtime-*.jar,
# trove4j-*.jar, annotations-*.jar, kotlinx-coroutines-core-jvm-*.jar (a Gradle distribution's lib/ has them).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$HERE/../../..
L=${KOTLIN_LIB:?set KOTLIN_LIB}
CP=$(ls $L/kotlin-compiler-embeddable-*.jar $L/kotlin-stdlib-[0-9]*.jar $L/kotlin-reflect-*.jar $L/kotlin-script-runtime-*.jar $L/trove4j-*.jar $L/annotations-*.jar $L/kotlinx-coroutines-core-jvm-*.jar | tr '\n' :)
STD=$(ls $L/kotlin-stdlib-[0-9]*.jar | head -1)
OUT=$(mktemp -d)
java -cp "$CP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -cp "$STD" -d "$OUT" \
  "$HERE/Json.kt" "$HERE/Main.kt" "$ROOT/android/perception/src/main/java/dev/sdviz/perception/Motion.kt" 2>&1 | grep -v '^warning' || true
echo "Kotlin: $(java -cp "$OUT:$STD" MainKt "$@")"
python3 - "$@" <<PY
import sys; sys.path.insert(0, "$ROOT/predict")
from eval_replay import evaluate; from motion import MotionNet
r = evaluate([sys.argv[1]], MotionNet.load(sys.argv[2]) if len(sys.argv) > 2 else None)
f = lambda m: (r[m]['ade'], r[m]['fde']) if m in r else (float('nan'),) * 2
print("Python: cv ADE %.4f FDE %.4f n %d | static ADE %.4f FDE %.4f | net ADE %.4f FDE %.4f"
      % (*f('cv'), r['cv']['n'] if 'cv' in r else 0, *f('static'), *f('net')))
PY
