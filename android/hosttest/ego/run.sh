#!/usr/bin/env bash
# Run the phone's self-learning (EgoLearner.kt) over drives on a desktop JVM and watch it learn.
#   python predict/ego_sim.py --out /tmp/ego && KOTLIN_LIB=<gradle>/lib bash android/hosttest/ego/run.sh /tmp/ego/*.jsonl
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$HERE/../../..
L=${KOTLIN_LIB:?set KOTLIN_LIB (a Gradle distribution lib/ folder)}
CP=$(ls $L/kotlin-compiler-embeddable-*.jar $L/kotlin-stdlib-[0-9]*.jar $L/kotlin-reflect-*.jar $L/kotlin-script-runtime-*.jar $L/trove4j-*.jar $L/annotations-*.jar $L/kotlinx-coroutines-core-jvm-*.jar | tr '\n' :)
STD=$(ls $L/kotlin-stdlib-[0-9]*.jar | head -1)
OUT=$(mktemp -d)
java -cp "$CP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -cp "$STD" -d "$OUT" \
  "$HERE/Json.kt" "$HERE/Main.kt" "$ROOT/android/perception/src/main/java/dev/sdviz/perception/EgoLearner.kt" 2>&1 | grep -v '^warning' || true
java -cp "$OUT:$STD" MainKt "$OUT/ego_learner.txt" "$@"
