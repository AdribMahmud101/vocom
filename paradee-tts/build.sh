#!/bin/bash
# paradee-tts build: android arm64 binaries (daemon + client).
set -euo pipefail
cd "$(dirname "$0")"
export ANDROID_NDK_HOME=/home/adrib/bench/hexagon/ndk/27.0.12077973
export ANDROID_SDK_ROOT=/home/adrib/bench/hexagon/android-sdk
cargo ndk -t arm64-v8a -P 28 build --release
mkdir -p dist
cp target/aarch64-linux-android/release/paradee-tts-daemon dist/
cp target/aarch64-linux-android/release/paradee-tts-client dist/
echo "built: dist/paradee-tts-daemon dist/paradee-tts-client"
