#!/system/bin/sh
# Magisk late_start service. Run in the foreground for manual diagnostics.
set -u
PATH=/system/bin:/system/xbin:$PATH
BASE=/data/local/tmp
V=$BASE/vocom-edge
W=$BASE/warm-daemons
P=$BASE/paradee-tts
A=$BASE/stream-asr
TSE=$BASE/vocom-tse
CLOUD_BIN=/data/adb/vocom-secrets/assemblyai-stream
OWNER_EMB=/data/adb/vocom-secrets/owner.emb
LIB=$BASE/lib
SNAP=/data/local/snap
LLM_MODEL=/data/local/pocket/snap/MNN-Pocket-0.3B-Instruct-Q8_0.gguf

# Keep the lock for the supervisor lifetime without passing it to children.
{
    flock -n 9 || exit 0

    llm=
    asr=
    tts=
    stream=
    tse=
    cloud_asr=
    edge=
    loop=

    stop_children() {
        for pid in $loop $edge $cloud_asr $tse $stream $tts $asr $llm; do
            kill "$pid" 2>/dev/null || true
        done
        wait
    }
    trap 'exit 0' INT TERM
    trap stop_children EXIT

    running() {
        [ -n "$1" ] && kill -0 "$1" 2>/dev/null
    }

    socket_ready() {
        awk -v path="$1" '$4 == "00010000" && $8 == path { found=1 } END { exit !found }' /proc/net/unix
    }

    http_ready() {
        curl -fsS --max-time 1 "http://127.0.0.1:$1/health" >/dev/null 2>&1
    }

    while :; do
        if ! running "$llm"; then
            (
                cd "$SNAP" || exit 1
                export LD_LIBRARY_PATH=.:/vendor/lib64
                exec /data/local/llama-v0.8-bin-backup/llama-server \
                    -m "$LLM_MODEL" -ngl 0 -t 4 --host 127.0.0.1 --port 18081 \
                    -c 4096 --parallel 4 --kv-unified --jinja --alias ling
            ) 9>&- </dev/null >"$BASE/ling_server.log" 2>&1 &
            llm=$!
        fi
        if ! running "$asr"; then
            LD_LIBRARY_PATH="$W/lib:$V/lib:$LIB" "$W/bin/warm-asr-daemon" "$W/asr.sock" \
                "$BASE/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8" \
                9>&- </dev/null >"$W/asr.log" 2>&1 &
            asr=$!
        fi
        if ! running "$tts"; then
            ORT_DYLIB_PATH="$LIB/libonnxruntime.so" LD_LIBRARY_PATH="$LIB" \
                "$P/bin/paradee-tts-daemon" --model "$P/paradee_int8.onnx" --config "$P/config.json" \
                --g2p "$P" --sock "$P/tts.sock" --threads 4 \
                9>&- </dev/null >"$P/daemon.log" 2>&1 &
            tts=$!
        fi
        if ! running "$stream"; then
            LD_LIBRARY_PATH="$A/lib:$V/lib:$LIB" "$A/bin/stream-asr-daemon" \
                "$A/stream.sock" "$BASE/models/stream-gigaam-320" --rule1 999 --rule2 2.0 --rule3 20 \
                9>&- </dev/null >"$A/stream-asr-daemon.log" 2>&1 &
            stream=$!
        fi
        if ! running "$tse" && [ -x "$TSE/vocom-tse" ] &&
            [ -r "$TSE/chunk_int8_full.onnx" ] && [ -r "$OWNER_EMB" ]; then
            ORT_DYLIB_PATH="$LIB/libonnxruntime.so" LD_LIBRARY_PATH="$LIB" \
                "$TSE/vocom-tse" serve --model "$TSE/chunk_int8_full.onnx" \
                --emb "$OWNER_EMB" --sock "$A/tse.sock" --threads 4 \
                9>&- </dev/null >"$A/vocom-tse.log" 2>&1 &
            tse=$!
        fi
        if ! running "$cloud_asr" && [ -x "$CLOUD_BIN" ] &&
            [ -r /data/adb/vocom-secrets/assemblyai.key ]; then
            "$CLOUD_BIN" 9>&- </dev/null >"$A/assemblyai-stream.log" 2>&1 &
            cloud_asr=$!
        fi
        if ! running "$edge" && http_ready 18081 &&
            socket_ready "$W/asr.sock" && socket_ready "$P/tts.sock"; then
            "$V/run-android.sh" --port 18080 9>&- </dev/null >"$BASE/vocom-edge.log" 2>&1 &
            edge=$!
        fi
        if ! running "$loop" && [ ! -e "$V/voice.stop" ] &&
            http_ready 18080 && socket_ready "$A/stream.sock"; then
            VOCOM_GAIN=1.25 "$V/kotlin-loop.sh" loop 9>&- </dev/null >"$V/kotlin-loop.log" 2>&1 &
            loop=$!
        fi
        sleep 5
    done
} 9>/data/adb/vocom-voice.lock
