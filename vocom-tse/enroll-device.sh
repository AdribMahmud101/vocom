#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "usage: $0 <owner_voice.wav> [adb_serial]" >&2
  exit 2
fi
WAV="$1"
SERIAL="${2:-eb3cea7b}"
ADB=(adb -s "$SERIAL")

"${ADB[@]}" push "$WAV" /data/local/tmp/vocom-tse/owner_enroll.wav
"${ADB[@]}" shell "su -c '
mkdir -p /data/adb/vocom-secrets
ORT_DYLIB_PATH=/data/local/tmp/lib/libonnxruntime.so LD_LIBRARY_PATH=/data/local/tmp/lib \
  /data/local/tmp/vocom-tse/vocom-tse enroll \
  --model /data/local/tmp/vocom-tse/enroll.onnx \
  --wav /data/local/tmp/vocom-tse/owner_enroll.wav \
  --out /data/adb/vocom-secrets/owner.emb --threads 4
rm -f /data/local/tmp/vocom-tse/owner_enroll.wav
pid=\$(pidof vocom-tse || true)
[ -n \"\$pid\" ] && kill \$pid || true
'"
echo "Enrolled owner voiceprint to /data/adb/vocom-secrets/owner.emb on $SERIAL"
