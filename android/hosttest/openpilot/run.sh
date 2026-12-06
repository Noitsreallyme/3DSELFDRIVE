#!/usr/bin/env bash
# Host test for the phone's openpilot glue (OpParse.kt).
#   KOTLIN_LIB=<gradle>/lib bash android/hosttest/openpilot/run.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$HERE/../../..
L=${KOTLIN_LIB:?set KOTLIN_LIB (a Gradle distribution lib/ folder)}
CP=$(ls $L/kotlin-compiler-embeddable-*.jar $L/kotlin-stdlib-[0-9]*.jar $L/kotlin-reflect-*.jar $L/kotlin-script-runtime-*.jar $L/trove4j-*.jar $L/annotations-*.jar $L/kotlinx-coroutines-core-jvm-*.jar | tr '\n' :)
STD=$(ls $L/kotlin-stdlib-[0-9]*.jar | head -1)
OUT=$(mktemp -d)
java -cp "$CP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -cp "$STD" -d "$OUT" \
  "$HERE/Main.kt" "$ROOT/android/perception/src/main/java/dev/sdviz/perception/OpParse.kt" "$ROOT/android/perception/src/main/java/dev/sdviz/perception/Lanes.kt" 2>&1 | grep -v '^warning' || true
java -cp "$OUT:$STD" MainKt
