#!/system/bin/sh
set -eu
CONF=${1:-/data/local/tmp/lfm25_htp0.conf}
. "$CONF"

export LD_LIBRARY_PATH="$LLAMA_DIR/lib:/vendor/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$LLAMA_DIR/lib;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp${ADSP_LIBRARY_PATH:+;$ADSP_LIBRARY_PATH}"
export GGML_HEXAGON_OPPOLL
export GGML_HEXAGON_POWER_MODE

exec taskset "$CPU_MASK" "$LLAMA_DIR/bin/llama-server" \
  -m "$MODEL" \
  -dev "$DEVICE" \
  -ngl "$NGL" \
  -t "$THREADS" \
  -fa "$FLASH_ATTN" \
  --poll "$POLL" \
  -ctk "$KV_TYPE" \
  -ctv "$KV_TYPE" \
  -b "${BATCH_SIZE:-512}" \
  -ub "${UBATCH_SIZE:-512}" \
  -c "$CTX_SIZE" \
  --parallel "${PARALLEL:-1}" \
  --cache-reuse "${CACHE_REUSE:-64}" \
  --jinja \
  ${EXTRA_ARGS:-} \
  --alias "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  > "$LOG_FILE" 2>&1
