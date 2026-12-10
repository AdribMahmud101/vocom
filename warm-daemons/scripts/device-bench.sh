#!/system/bin/sh
# File-based latency gate: three consecutive ASR and TTS requests through the
# warm daemon shims. Wall time comes from the client's CLOCK_MONOTONIC timer
# (toybox date does not reliably support %N), and is printed for every request.
set -u
BASE=/data/local/tmp/warm-daemons
ASR_MODEL=${WARM_ASR_MODEL:-/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8}
TTS_MODEL=${WARM_TTS_MODEL:-/data/local/tmp/vocom-edge-tts}
WAV=/data/local/tmp/vocom-edge/turn.wav
TEXT='Could you please tell me a little about the weather forecast for tomorrow afternoon and whether it might rain during our planned walk near the river?'

client_ms() {
  sed -n 's/.*wall=\([0-9][0-9]*\)ms.*/\1/p' "$1" | head -1
}

echo "=== ASR (cold baseline 2014 ms; warm requests must be far below) ==="
i=1
while [ $i -le 3 ]; do
  out=$("$BASE/bin/vocom-asr" "$ASR_MODEL" "$WAV" 2>"$BASE/bench-asr-$i.err")
  rc=$?
  echo "ASR request $i: wall=$(client_ms "$BASE/bench-asr-$i.err") ms rc=$rc transcript=\"$out\""
  i=$((i + 1))
done

echo "=== TTS (cold baseline 3660 ms; warm requests must exclude model load) ==="
i=1
while [ $i -le 3 ]; do
  printf '%s' "$TEXT" | "$BASE/bin/vocom-tts" "$TTS_MODEL" F1 "$BASE/out/bench-tts-$i.wav" 2>"$BASE/bench-tts-$i.err"
  rc=$?
  bytes=$(stat -c %s "$BASE/out/bench-tts-$i.wav" 2>/dev/null || echo 0)
  echo "TTS request $i: wall=$(client_ms "$BASE/bench-tts-$i.err") ms rc=$rc wav_bytes=$bytes"
  i=$((i + 1))
done

echo "=== daemon-side timing (last 6 lines per engine) ==="
grep '\[asr\] seq' "$BASE/asr.log" | tail -3
grep '\[tts\] seq' "$BASE/tts.log" | tail -3
