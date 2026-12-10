#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

SDK="${ANDROID_SDK:-/home/adrib/Android/Sdk}"
BUILD_TOOLS="${SDK}/build-tools/36.0.0"
PLATFORM_JAR="${SDK}/platforms/android-36/android.jar"
KOTLIN_STDLIB="/usr/share/kotlin/lib/kotlin-stdlib.jar"
OUT="${OUT:-/tmp/vocom-android-runner-build}"

rm -rf "$OUT"
mkdir -p "$OUT"

# Compile the runner sources against android.jar, then dex all of their
# Kotlin classes (including inner classes) plus kotlin-stdlib into one classes.dex.
SOURCES=(LoopRunner.kt LoopAndroid.kt ProbeDump.kt AssemblyStream.kt TseClient.kt)
kotlinc -nowarn -classpath "$PLATFORM_JAR" -d "$OUT" "${SOURCES[@]}"

# Dex the implementation classes only; exclude host-only test code if present.
DEX_INPUTS=$(find "$OUT" -name '*.class' ! -name 'LoopRunnerTest*.class' | sort)
for required in LoopRunner LoopAndroid ProbeDump; do
  echo "$DEX_INPUTS" | grep -q "/com/vocom/$required.class" || {
    echo "ERROR: missing compile output for com.vocom.$required" >&2
    exit 1
  }
done
"$BUILD_TOOLS/d8" --min-api 24 \
  --lib "$PLATFORM_JAR" \
  --output "$OUT" \
  $DEX_INPUTS \
  "$KOTLIN_STDLIB"

echo "Built $OUT/classes.dex"
