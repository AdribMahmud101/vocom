#!/system/bin/sh
set -eu

# Run in the foreground; supervise this process with the device's service manager.
VOCOM_HOME=${VOCOM_HOME:-/data/local/tmp/vocom-edge}
export VOCOM_ASR_MODEL=${VOCOM_ASR_MODEL:-/data/local/tmp/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8}
export VOCOM_TTS_MODEL=${VOCOM_TTS_MODEL:-/data/local/tmp/vocom-edge-tts}
export VOCOM_LLM_URL=${VOCOM_LLM_URL:-http://127.0.0.1:18081}
export VOCOM_TURN_BIN="$VOCOM_HOME/vocom-turn"
export VOCOM_ASR_BIN="$VOCOM_HOME/vocom-asr"
export VOCOM_LLM_BIN="$VOCOM_HOME/fusion-llm"
export VOCOM_TTS_BIN="$VOCOM_HOME/vocom-tts"
export LD_LIBRARY_PATH="$VOCOM_HOME/lib:/data/local/tmp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$VOCOM_HOME"
export VOCOM_HISTORY_FILE=${VOCOM_HISTORY_FILE:-$VOCOM_HOME/history.json}

for executable in "$VOCOM_TURN_BIN" "$VOCOM_ASR_BIN" "$VOCOM_LLM_BIN" "$VOCOM_TTS_BIN"; do
  if [ ! -x "$executable" ]; then echo "Missing executable: $executable" >&2; exit 1; fi
done
[ -f "$VOCOM_ASR_MODEL/encoder.int8.onnx" ] || { echo "Parakeet model not found" >&2; exit 1; }
[ -f "$VOCOM_TTS_MODEL/config.json" ] || { echo "Supertonic model configuration not found" >&2; exit 1; }
exec "$VOCOM_HOME/vocom-edge" "$@"
