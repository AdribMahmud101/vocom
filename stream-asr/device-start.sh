#!/system/bin/sh
# On-device launcher for the L1 streaming ASR daemon (stream-asr).
# Starts ONLY this daemon; never touches llama-server, vocom-edge, warm
# daemons, or the Kotlin voice loop. Idempotent via pidfile.
set -eu
BASE=/data/local/tmp/stream-asr
MODEL=${STREAM_ASR_MODEL:-/data/local/tmp/models/stream-gigaam-320}

export LD_LIBRARY_PATH="$BASE/lib:/data/local/tmp/vocom-edge/lib:/data/local/tmp/lib"
export TMPDIR="$BASE"

mkdir -p "$BASE/bin" "$BASE/lib"

pidfile="$BASE/stream-asr-daemon.pid"
if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
  echo "stream-asr-daemon already running (pid $(cat "$pidfile"))"
  exit 0
fi

nohup "$BASE/bin/stream-asr-daemon" "$BASE/stream.sock" "$MODEL" \
  --rule1 999 --rule2 2.0 --rule3 20 \
  >"$BASE/stream-asr-daemon.log" 2>&1 </dev/null &
echo $! > "$pidfile"
echo "started stream-asr-daemon pid $!"

i=0
while [ $i -lt 150 ]; do
  if [ -S "$BASE/stream.sock" ]; then break; fi
  sleep 0.2
  i=$((i + 1))
done
ls -l "$BASE/stream.sock" 2>/dev/null || echo "socket MISSING"
tail -n 5 "$BASE/stream-asr-daemon.log" 2>/dev/null || true
