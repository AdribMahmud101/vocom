#!/system/bin/sh
# On-device launcher. Start only our own daemons; never touches the live
# headless loop, llama-server, or vocom-edge.
set -eu
BASE=/data/local/tmp/warm-daemons
ASR_MODEL=${WARM_ASR_MODEL:-/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8}
TTS_MODEL=${WARM_TTS_MODEL:-/data/local/tmp/vocom-edge-tts}

export LD_LIBRARY_PATH="$BASE/lib:/data/local/tmp/vocom-edge/lib:/data/local/tmp/lib"
export TMPDIR="$BASE"

start_one() {
  name=$1
  bin=$2
  shift 2
  pidfile="$BASE/$name.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name already running (pid $(cat "$pidfile"))"
    return 0
  fi
  nohup "$bin" "$@" >"$BASE/$name.log" 2>&1 </dev/null &
  echo $! > "$pidfile"
  echo "started $name pid $!"
}

mkdir -p "$BASE/bin" "$BASE/lib" "$BASE/out"
start_one asr "$BASE/bin/warm-asr-daemon" "$BASE/asr.sock" "$ASR_MODEL"
start_one tts "$BASE/bin/warm-tts-daemon" "$BASE/tts.sock" "$TTS_MODEL" F1

i=0
while [ $i -lt 100 ]; do
  if [ -S "$BASE/asr.sock" ] && [ -S "$BASE/tts.sock" ]; then break; fi
  sleep 0.1
  i=$((i + 1))
done
echo "asr sock: $(ls -l "$BASE/asr.sock" 2>/dev/null || echo MISSING)"
echo "tts sock: $(ls -l "$BASE/tts.sock" 2>/dev/null || echo MISSING)"
tail -n 3 "$BASE/asr.log" "$BASE/tts.log"
