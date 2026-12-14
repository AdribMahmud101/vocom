#!/system/bin/sh
set -eu
# Install on Android as /data/local/tmp/vocom-edge/kotlin-loop.sh.
DEX="${DEX:-/data/local/tmp/vocom-edge/android-runner.dex}"
GAIN="${VOCOM_GAIN:-1.0}"

export CLASSPATH="$DEX"
export VOCOM_GAIN="$GAIN"

# AudioRecord needs a package attribution. On this device UID 2000 resolves
# to com.android.shell. The device root manager retains the service SELinux domain for IPC
# with the streaming ASR daemon when launched by the boot service.
if [ "$(id -u)" -eq 0 ]; then
    exec su -p 2000 -c 'exec /system/bin/app_process /system/bin com.vocom.LoopRunner loop'
fi
exec app_process /system/bin com.vocom.LoopRunner "$@"
