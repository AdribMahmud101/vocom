# FlashMem Implementation Plan & Progress Tracker

**Spec:** `/home/adrib/Documents/One Fusion Lab/FlashMem/spec.md`  
**Workspace:** `/home/adrib/vocom/flash_mem/`  
**Target Device:** OnePlus 11 (`CPH2447` / SM8550, `aarch64-linux-android`, ADB `192.168.0.100:5555`)  
**Stack:** Pure Rust (edition 2021) + RushDB v3 (`v3.0.19`) + `llama-server` (`LFM2.5-Embedding-350M-Q8_0.gguf`, `LFM2.5-ColBERT-350M-Q8_0.gguf`) + `fusion-llm` (`LFM2.5-1.2B-Instruct-Q4_0.gguf` on HTP0).

---

## Service Topology

| Service | Binary / Model | CPU Pinning | Port | Role |
|---|---|---|---|---|
| `emb-dense` | `llama-server --embeddings` (`LFM2.5-Embedding-350M-Q8_0.gguf`) | Big cores (`taskset 78 -t 4`) | `:8082` | Single-vector dense bi-encoder (`query: ` / `document: `, L2-norm) |
| `emb-colbert` | `llama-server --embeddings --pooling none` (`LFM2.5-ColBERT-350M-Q8_0.gguf`) | Big cores (`taskset 78 -t 4`) | `:8083` | Multi-vector token encoder for MaxSim (`f16` slab) |
| `rushdb` | RushDB v3 (`v3.0.19`) | E-cores (`taskset 07`) | `:8000` | Graph + HNSW Vector + BM25 + Live Schema Catalog |
| `flash-mem` | Rust Axum daemon + `mmap` `f16` ColBERT slab | E-cores (`taskset 07`) | `:8090` | Dual-track recall, NEON MaxSim, Dream Daemon, Tool API |

---

## Phase 0 — Device Staging & Engine Bring-Up
- [x] Push `LFM2.5-Embedding-350M-Q8_0.gguf` and `LFM2.5-ColBERT-350M-Q8_0.gguf` to `/data/local/tmp/models/` on OnePlus 11.
- [x] Smoke-test `emb-dense` (`:8082` → `1024`-dim on `/v1/embeddings`, 67 ms) and `emb-colbert` (`:8083` → `[n_tokens, 128]` on `/embedding` with `--pooling none`, 55 ms) via `/data/local/llama-v1.0.0/bin/llama-server`.
- [x] Stage RushDB `v3.0.19` and verify `/protocol/v1/execute` (`putRecord` create/merge, `linkRecordsById`, `createVector`, `index.create` text, `upsertVectors`, `query.records`/`vector`/`hybrid`, `describe.schemaSummary`).

## Milestone 1 (M1) — Workspace, Storage, Embed Clients & `mmap` `f16` ColBERT Slab
- [x] Create `/home/adrib/vocom/flash_mem/Cargo.toml` and `config.toml`.
- [x] `crates/mem-core/`: Domain structs (`Entity`, `MemoryFact`, `Episode`, `Skill`, `WorldState`), `FlashMemConfig`, L2 norm, utility decay ($u \leftarrow 0.92u + \Delta u$), composite scoring math.
- [x] `crates/mem-rushdb/`: Async RushDB v3 HTTP client (node CRUD, typed edges `ABOUT`/`DERIVED_FROM`/`SUPERSEDES`/`APPLIES_TO`, hybrid HNSW+BM25 search, live schema catalog).
- [x] `crates/mem-embed/`: Async clients for `emb-dense` (`:8082`) and `emb-colbert` (`:8083`) with query/document prefixes, skiplist filtering, and L2 normalization.
- [x] `crates/mem-slab/`: Append-only `colbert_slab.bin` (`JCS1` 16-byte header + `[token_count: u16][f16; token_count * dim]`), `memmap2` read-only view, ARM64 NEON MaxSim kernel, and `bench_maxsim`.
- [x] **M1 Pass Criteria:** 100 mock `MEMORY_FACT`s in RushDB + `colbert_slab.bin`; `bench_maxsim` on OnePlus 11 ARM64 NEON: **0.864 ms p50** on E-cores (`taskset 07`), **0.320 ms p50** on Big cores (`taskset 78`) (< 2 ms target).

## Milestone 2 (M2) — Dual-Track Recall & HTTP Daemon (`:8090`)
- [x] `crates/mem-recall/`:
  - Fast Track (`/v1/recall/fast`, verified **3.78 ms** < 25 ms): `emb-dense` query + parallel `WORLD_STATE` + top 3 active hybrid `MEMORY_FACT`s.
  - Deep Track (`/v1/recall/deep`, verified **3.32 ms** < 60 ms): top 20 active `MEMORY_FACT`s + top 3 `SKILL`s + parallel `emb-colbert` query + cached `f16` MaxSim + 1-hop `ABOUT` spreading activation (+0.15) + composite score + async utility bump (`u = 0.92*u + 0.25`, `access_count += 1`).
- [x] `crates/mem-server/`: Axum HTTP server on `127.0.0.1:8090` (`/health`, `/v1/recall/fast`, `/v1/recall/deep`, `/v1/ingest`, `/v1/world_state`).
- [x] `tests/integration_recall.rs`: Verified Fast Track, Deep Track, spreading activation, and persistent utility updates against live RushDB v3.0.19.

## Milestone 3 (M3) — Thermal-Aware Dream Daemon (`mem-dream`)
- [x] Lock-free `outbox.wal` append for `POST /v1/ingest` returning `202 Accepted` in **< 1 ms**.
- [x] Background 60 s consolidation loop with Android/Linux thermal/battery/idle gates (`Charging` OR (`screen_off` AND `thermal_c < 36.0` AND `llm_idle_secs > 30`)) + manual `/v1/dream/flush` trigger.
- [x] OpenAI-compatible `json_schema` extraction of `entities`, `facts`, and `skill_candidate`.
- [x] Entity resolution (dense cosine > `0.88` → merge & append alias).
- [x] Belief revision (same `subject_id`+`predicate` or dense cosine > `0.82` → classify `contradicts`/`refines`/`duplicate`; supersede old fact with `valid_until` + `SUPERSEDES` edge).
- [x] Dual indexing: dense vector in RushDB + `f16` ColBERT matrix appended to `colbert_slab.bin`.
- [x] **M3 Pass Criteria:** Verified conflicting episodes (`"I use Q4_K_M"` → `"Switched to Q4_0"`) mark the first `superseded` with a `SUPERSEDES` edge and return only `Q4_0` on live recall.

## Milestone 4 (M4) — Schema-Guided Tool API & `fusion-llm` Integration
- [x] Implement `/v1/tools/schema`, `/v1/tools/query`, `/v1/tools/forget` (plus `/v1/tools/definitions`) in `mem-server`.
- [x] Wire `memory_schema`, `memory_query`, `memory_forget` into `/home/adrib/vocom/edge/src/bin/fusion-llm.rs` (4/4 tests passing).
- [x] Cross-compile `flash-mem` & `bench_maxsim` for `aarch64-linux-android`, deploy `start-flash-mem.sh`, verify on OnePlus 11.
- [x] Clean up temporary test services on device, update checkboxes here, and commit/push to `AdribMahmud101/vocom` `main`.
