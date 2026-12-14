#!/usr/bin/env bash
set -euo pipefail
umask 077
serial=${1:?Pass the OnePlus serial shown by adb devices}
cd -- "$(dirname -- "$0")/.."
sdk=${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}
export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$sdk/ndk/29.0.14206865}
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
cargo ndk -t arm64-v8a -P 28 build --release --locked --bin paradee-tts-daemon
javac --release 8 -cp "$sdk/platforms/android-34/android.jar" -d "$stage" android/ParadeePlayback.java
"$sdk/build-tools/36.0.0/d8" --min-api 28 --output "$stage" "$stage/ParadeePlayback.class"
mv "$stage/classes.dex" "$stage/playback.dex"
cp target/aarch64-linux-android/release/paradee-tts-daemon "$stage/paradee-synth"
cp scripts/paradee-say "$stage/paradee-say"
tar -C "$stage" -cf - paradee-synth playback.dex paradee-say |
  adb -s "$serial" shell -T "su -c 'set -e
    umask 077
    base=/data/adb/paradee-say
    source=/data/local/tmp/paradee-tts
    mkdir -p \"\$base/lib\"
    chmod 700 \"\$base\" \"\$base/lib\"
    tar --no-same-owner -C \"\$base\" -xf -
    cp \"\$source/paradee_int8.onnx\" \"\$source/config.json\" \"\$source/g2p.onnx\" \"\$source/g2p.json.gz\" \"\$base/\"
    cp /data/local/tmp/lib/libonnxruntime.so /data/local/tmp/lib/libc++_shared.so \"\$base/lib/\"
    chmod 600 \"\$base\"/*.onnx \"\$base\"/*.json \"\$base\"/*.gz \"\$base/playback.dex\" \"\$base/lib\"/*.so
    chmod 700 \"\$base/paradee-synth\" \"\$base/paradee-say\"'"
