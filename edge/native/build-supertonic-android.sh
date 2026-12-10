#!/usr/bin/env bash
set -euo pipefail

: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the Android NDK directory}"
: "${MNN_SOURCE_ROOT:?Set MNN_SOURCE_ROOT to the MNN source checkout}"
: "${MNN_LIB_DIR:?Set MNN_LIB_DIR to the Android arm64 MNN shared library directory}"

here=$(cd "$(dirname "$0")" && pwd)
tts="$MNN_SOURCE_ROOT/apps/frameworks/mnn_tts"
compiler="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
out="${1:-$here/vocom-tts}"
# Supertonic 3 requires language tags after text normalization. The MNN
# implementation currently omits them, so patch a temporary source copy.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$tts/src/supertonic/mnn_supertonic_tts_impl.cpp" "$tmp/supertonic.cpp"
patch --quiet "$tmp/supertonic.cpp" "$here/supertonic-language.patch"

"$compiler" -std=c++17 -O2 \
  -I"$MNN_SOURCE_ROOT/include" \
  -I"$tts/include" \
  -I"$MNN_SOURCE_ROOT/apps/frameworks/3rd_party/include" \
  -I"$MNN_SOURCE_ROOT/apps/Android/MnnTaoAvatar/app/src/main/cpp/tts/include" \
  "$here/supertonic_main.cpp" "$tmp/supertonic.cpp" \
  "$tts/src/mnn_tts_logger.cpp" \
  -L"$MNN_LIB_DIR" -lMNN_Express -lMNN -llog -o "$out"
