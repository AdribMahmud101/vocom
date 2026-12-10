#!/system/bin/sh
# Stop ONLY the warm daemons recorded in pidfiles. Verifies the pid's cmdline
# before killing so no live voice-loop process can be affected.
set -eu
BASE=/data/local/tmp/warm-daemons
for name in asr tts; do
  pidfile="$BASE/$name.pid"
  [ -f "$pidfile" ] || continue
  pid=$(cat "$pidfile")
  if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "warm-$name-daemon"; then
    kill "$pid" 2>/dev/null || true
    echo "stopped $name pid $pid"
  else
    echo "$name pid $pid no longer a warm daemon"
  fi
  rm -f "$pidfile"
done
