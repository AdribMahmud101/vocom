#!/usr/bin/env bash
# Host-side cross-build for the warm ASR + TTS daemons (aarch64 Android).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-/home/adrib/bench/hexagon/ndk/27.0.12077973}
MNN_SOURCE_ROOT=${MNN_SOURCE_ROOT:-/home/adrib/bench/MNN-pinned}
MNN_LIB_DIR=${MNN_LIB_DIR:-/home/adrib/work/mnn_3.6.1_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a}
CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
TTSDIR="$MNN_SOURCE_ROOT/apps/frameworks/mnn_tts"

mkdir -p "$ROOT/dist"
[ -x "$CXX" ] || { echo "NDK clang++ missing: $CXX" >&2; exit 1; }
[ -d "$TTSDIR" ] || { echo "MNN source missing: $TTSDIR" >&2; exit 1; }
[ -f "$MNN_LIB_DIR/libMNN_Express.so" ] || { echo "MNN libs missing in $MNN_LIB_DIR" >&2; exit 1; }
[ -f "$ROOT/prebuilt/asr-lib/libsherpa-onnx-c-api.so" ] || {
  echo "Run: adb -s 192.168.0.104:5555 pull /data/local/tmp/vocom-edge/lib/libsherpa-onnx-c-api.so $ROOT/prebuilt/asr-lib/" >&2
  exit 1;
}

echo "==> [1/2] warm-asr-daemon (cargo ndk, arm64-v8a, API 28)"
export ANDROID_NDK_HOME
export SHERPA_ONNX_LIB_DIR="$ROOT/prebuilt/asr-lib"
(cd "$ROOT/asr-daemon" && cargo ndk -t arm64-v8a -P 28 build --release)
cp "$ROOT/asr-daemon/target/aarch64-linux-android/release/warm-asr-daemon" "$ROOT/dist/"

echo "==> [2/2] warm-tts-daemon (NDK clang++, MNN + Supertonic language patch)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$TTSDIR/src/supertonic/mnn_supertonic_tts_impl.cpp" "$tmp/mnn_supertonic_tts_impl.cpp"
patch --quiet "$tmp/mnn_supertonic_tts_impl.cpp" "$ROOT/tts-daemon/supertonic-language.patch"
"$CXX" -std=c++17 -O2 \
  -I"$MNN_SOURCE_ROOT/include" \
  -I"$TTSDIR/include" \
  -I"$MNN_SOURCE_ROOT/apps/frameworks/3rd_party/include" \
  -I"$MNN_SOURCE_ROOT/apps/Android/MnnTaoAvatar/app/src/main/cpp/tts/include" \
  "$ROOT/tts-daemon/tts_daemon.cpp" \
  "$tmp/mnn_supertonic_tts_impl.cpp" \
  "$TTSDIR/src/mnn_tts_logger.cpp" \
  -L"$MNN_LIB_DIR" -lMNN_Express -lMNN -llog \
  -o "$ROOT/dist/warm-tts-daemon"

echo "==> [3/3] warm-client (CLI shim backend)"
"$CXX" -O2 "$ROOT/tts-daemon/client.c" -o "$ROOT/dist/warm-client"

echo "==> built:"
ls -lh "$ROOT/dist/warm-asr-daemon" "$ROOT/dist/warm-tts-daemon" "$ROOT/dist/warm-client"
file "$ROOT/dist/warm-asr-daemon" "$ROOT/dist/warm-tts-daemon" "$ROOT/dist/warm-client"
