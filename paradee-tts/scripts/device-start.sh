#!/system/bin/sh
# Start paradee-tts-daemon. Idempotent-ish: kills an existing paradee
# daemon first (only our own cmdline). ORT 1.27.1 is the proven dylib.
set -eu
BASE=/data/local/tmp/paradee-tts
ORT=/data/local/tmp/lib/libonnxruntime.so
SOCK=$BASE/tts.sock

if [ -f $BASE/daemon.pid ]; then
  PID=$(cat $BASE/daemon.pid)
  if [ -d /proc/$PID ] && grep -qa paradee-tts-daemon /proc/$PID/cmdline 2>/dev/null; then
    kill $PID 2>/dev/null || true
    # wait briefly for exit
    i=0
    while [ -d /proc/$PID ] && [ $i -lt 20 ]; do sleep 0.1; i=$((i+1)); done
  fi
fi

# verify dylib
[ -f "$ORT" ] || { echo "ORT dylib missing: $ORT" >&2; exit 1; }

ORT_DYLIB_PATH=$ORT LD_LIBRARY_PATH=/data/local/tmp/lib nohup $BASE/bin/paradee-tts-daemon \
  --model $BASE/paradee_int8.onnx --config $BASE/config.json --g2p $BASE \
  --sock $SOCK --threads 4 >$BASE/daemon.log 2>&1 &
PID=$!
echo $PID > $BASE/daemon.pid
# wait for socket to appear
i=0
while [ ! -S $SOCK ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done
if [ ! -S $SOCK ]; then
  echo "daemon did not create socket; log:" >&2
  cat $BASE/daemon.log >&2
  exit 1
fi
sleep 0.3
echo "[start] paradee-tts-daemon pid=$PID"
cat $BASE/daemon.log
