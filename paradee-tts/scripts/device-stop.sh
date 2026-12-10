#!/system/bin/sh
# Stop paradee-tts-daemon only if it is ours.
set -eu
BASE=/data/local/tmp/paradee-tts
if [ -f $BASE/daemon.pid ]; then
  PID=$(cat $BASE/daemon.pid)
  if [ -d /proc/$PID ] && grep -qa paradee-tts-daemon /proc/$PID/cmdline 2>/dev/null; then
    kill $PID 2>/dev/null || true
    i=0
    while [ -d /proc/$PID ] && [ $i -lt 30 ]; do sleep 0.1; i=$((i+1)); done
    echo "stopped $PID"
  else
    echo "pid $PID not ours or not running"
  fi
fi
rm -f $BASE/tts.sock
