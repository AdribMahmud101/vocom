#!/usr/bin/env bash
# Deploy + start the warm daemons on the phone. Wireless adb only.
# Does NOT touch /data/local/tmp/vocom-edge binaries, llama-server, or the
# running headless voice loop.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
ADB_TARGET=${ADB_TARGET:-192.168.0.104:5555}
BASE=/data/local/tmp/warm-daemons
MNN_LIB_DIR=${MNN_LIB_DIR:-/home/adrib/work/mnn_3.6.1_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a}
ADB="adb -s $ADB_TARGET"

$ADB shell "mkdir -p $BASE/bin $BASE/lib $BASE/out"
for f in warm-asr-daemon warm-tts-daemon warm-client; do
  $ADB push "$ROOT/dist/$f" "$BASE/bin/$f" >/dev/null
done
for f in vocom-asr vocom-tts; do
  $ADB push "$ROOT/shims/$f" "$BASE/bin/$f" >/dev/null
done
for f in device-start.sh device-stop.sh device-bench.sh; do
  $ADB push "$ROOT/scripts/$f" "$BASE/$f" >/dev/null
done
for lib in libMNN.so libMNN_Express.so libc++_shared.so; do
  $ADB push "$MNN_LIB_DIR/$lib" "$BASE/lib/$lib" >/dev/null
done
$ADB shell "chmod 755 $BASE/bin/* $BASE/device-start.sh $BASE/device-stop.sh $BASE/device-bench.sh"
$ADB shell "su -c 'sh $BASE/device-start.sh'"
