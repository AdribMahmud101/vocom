#!/usr/bin/env bash
# Cross-build stream-asr-daemon + stream-bench for aarch64 Android.
# Same recipe as asr-bench/stream-harness and warm-daemons:
#   NDK r27, cargo ndk 4.x with -P 28, sherpa-onnx(-sys) pinned 1.13.6,
#   arm64 libsherpa-onnx-c-api.so + libonnxruntime.so pulled from the phone.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-/home/adrib/bench/hexagon/ndk/27.0.12077973}
DEV=${DEV:-192.168.0.104:5555}
# Link against byte-identical copies of the on-device .so files.
LIBDIR=${LIBDIR:-/home/adrib/vocom/asr-bench/stream-harness/prebuilt}

mkdir -p "$LIBDIR" "$ROOT/dist"

if [ ! -f "$LIBDIR/libsherpa-onnx-c-api.so" ] || [ ! -f "$LIBDIR/libonnxruntime.so" ]; then
  echo "==> pulling arm64 sherpa/ORT libs from the device"
  adb -s "$DEV" pull /data/local/tmp/vocom-edge/lib/libsherpa-onnx-c-api.so "$LIBDIR/"
  adb -s "$DEV" pull /data/local/tmp/vocom-edge/lib/libonnxruntime.so "$LIBDIR/"
fi

echo "==> linked-against libs:"
( cd "$LIBDIR" && sha256sum libsherpa-onnx-c-api.so libonnxruntime.so )

[ -x "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang" ] || {
  echo "NDK missing: $ANDROID_NDK_HOME" >&2; exit 1; }

export ANDROID_NDK_HOME
export SHERPA_ONNX_LIB_DIR="$LIBDIR"
export SHERPA_ONNX_ARCHIVE_DIR="$LIBDIR"

echo "==> cargo ndk -t arm64-v8a -P 28 build --release"
cd "$ROOT"
cargo ndk -t arm64-v8a -P 28 build --release

cp target/aarch64-linux-android/release/stream-asr-daemon "$ROOT/dist/"
cp target/aarch64-linux-android/release/stream-bench "$ROOT/dist/"
echo "==> built:"
ls -lh "$ROOT/dist/"
file "$ROOT/dist/stream-asr-daemon" "$ROOT/dist/stream-bench"
sha256sum "$ROOT/dist/stream-asr-daemon" "$ROOT/dist/stream-bench"
