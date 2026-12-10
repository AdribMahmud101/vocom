#!/bin/bash
# Push paradee-tts to the device. Does NOT touch /data/local/tmp/vocom-edge.
set -euo pipefail
cd "$(dirname "$0")"
ADB="adb -s 192.168.0.104:5555"
BASE=/data/local/tmp/paradee-tts
$ADB shell "su -c 'mkdir -p $BASE/bin $BASE/out && chown shell:shell $BASE && chown shell:shell $BASE/bin 2>/dev/null'"
$ADB push dist/paradee-tts-daemon /data/local/tmp/paradee-tts-daemon.tmp
$ADB push dist/paradee-tts-client /data/local/tmp/paradee-tts-client.tmp
$ADB push assets/paradee_int8.onnx /data/local/tmp/paradee_int8.onnx.tmp
$ADB push assets/config.json /data/local/tmp/paradee-config.json.tmp
$ADB push assets/g2p.onnx /data/local/tmp/paradee-g2p.onnx.tmp
$ADB push assets/g2p.json.gz /data/local/tmp/paradee-g2p.json.gz.tmp
$ADB push shim/vocom-tts /data/local/tmp/paradee-shim.tmp
$ADB push scripts/device-start.sh /data/local/tmp/paradee-start.tmp
$ADB push scripts/device-stop.sh /data/local/tmp/paradee-stop.tmp
$ADB shell "su -c 'mv /data/local/tmp/paradee-tts-daemon.tmp $BASE/bin/paradee-tts-daemon && \
  mv /data/local/tmp/paradee-tts-client.tmp $BASE/bin/paradee-tts-client && \
  mv /data/local/tmp/paradee_int8.onnx.tmp $BASE/paradee_int8.onnx && \
  mv /data/local/tmp/paradee-config.json.tmp $BASE/config.json && \
  mv /data/local/tmp/paradee-g2p.onnx.tmp $BASE/g2p.onnx && \
  mv /data/local/tmp/paradee-g2p.json.gz.tmp $BASE/g2p.json.gz && \
  mv /data/local/tmp/paradee-shim.tmp $BASE/vocom-tts && \
  mv /data/local/tmp/paradee-start.tmp $BASE/device-start.sh && \
  mv /data/local/tmp/paradee-stop.tmp $BASE/device-stop.sh && \
  chmod 755 $BASE/bin/paradee-tts-daemon $BASE/bin/paradee-tts-client $BASE/vocom-tts $BASE/device-start.sh $BASE/device-stop.sh'"
echo "deployed to $BASE"
./scripts/device-start.sh 2>/dev/null || true
