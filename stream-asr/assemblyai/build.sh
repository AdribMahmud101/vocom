#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

OUT="${1:-/tmp/assemblyai-stream}"
if [ -n "${CC:-}" ]; then
  LINKER="$CC"
else
  : "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME or CC to the Android aarch64 clang compiler}"
  LINKER="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang"
fi

export CC_aarch64_linux_android="$LINKER"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$LINKER"
cargo build --release --target aarch64-linux-android
cp target/aarch64-linux-android/release/assemblyai-stream "$OUT"
echo "Built $OUT"
