#!/system/bin/sh
# Stop ONLY the stream-asr daemon recorded in its own pidfile. Verifies the
# pid's cmdline before killing so no live voice-loop process can be affected.
set -eu
BASE=/data/local/tmp/stream-asr
pidfile="$BASE/stream-asr-daemon.pid"
[ -f "$pidfile" ] || exit 0
pid=$(cat "$pidfile")
if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "stream-asr-daemon"; then
  kill "$pid" 2>/dev/null || true
  echo "stopped stream-asr-daemon pid $pid"
else
  echo "pid $pid no longer a stream-asr-daemon"
fi
rm -f "$pidfile"
