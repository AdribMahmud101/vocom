#!/system/bin/sh
# Launch FlashMem stack on OnePlus 11 (SM8550):
#   - emb-dense  (:8082) on CPU big cores (taskset 78 -t 4)
#   - emb-colbert (:8083) on CPU big cores (taskset 78 -t 4)
#   - rushdb     (:8000) on CPU E-cores   (taskset 07)
#   - flash-mem  (:8090) on CPU E-cores   (taskset 07)
set -eu

LLAMA_DIR="/data/local/llama-v1.0.0"
MODELS_DIR="/data/local/tmp/models"
FLASHMEM_DIR="/data/local/tmp/flash_mem"
LOG_DIR="$FLASHMEM_DIR/logs"

mkdir -p "$FLASHMEM_DIR/data" "$LOG_DIR"
export LD_LIBRARY_PATH="$LLAMA_DIR/lib:/vendor/lib64:/system/lib64"

echo "Starting emb-dense (:8082)..."
taskset 78 "$LLAMA_DIR/bin/llama-server" \
  -m "$MODELS_DIR/LFM2.5-Embedding-350M-Q8_0.gguf" \
  --embeddings -ngl 0 -t 4 -c 512 -b 512 -ub 512 \
  --host 127.0.0.1 --port 8082 \
  > "$LOG_DIR/emb-dense.log" 2>&1 &

echo "Starting emb-colbert (:8083)..."
taskset 78 "$LLAMA_DIR/bin/llama-server" \
  -m "$MODELS_DIR/LFM2.5-ColBERT-350M-Q8_0.gguf" \
  --embeddings --pooling none -ngl 0 -t 4 -c 512 -b 512 -ub 512 \
  --host 127.0.0.1 --port 8083 \
  > "$LOG_DIR/emb-colbert.log" 2>&1 &

if [ -x "$FLASHMEM_DIR/rushdb" ]; then
  echo "Starting rushdb (:8000)..."
  taskset 07 "$FLASHMEM_DIR/rushdb" serve \
    --port 8000 --pgwire-port 0 --token local-token \
    --data-dir "$FLASHMEM_DIR/data/rushdb" \
    > "$LOG_DIR/rushdb.log" 2>&1 &
fi

echo "Starting flash-mem (:8090)..."
cd "$FLASHMEM_DIR"
taskset 07 "$FLASHMEM_DIR/flash-mem" "$FLASHMEM_DIR/config.toml" \
  > "$LOG_DIR/flash-mem.log" 2>&1 &

echo "FlashMem stack launched. Logs in $LOG_DIR"
