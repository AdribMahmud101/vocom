use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use mem_core::{
    model::{now_ms, FactStatus, IngestRequest, WorldState},
    FlashMemConfig,
};
use mem_dream::{DreamDaemon, OutboxWal};
use mem_embed::EmbedClient;
use mem_recall::RecallEngine;
use mem_rushdb::{RushDbClient, LABEL_MEMORY_FACT};
use mem_slab::ColbertSlab;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tower_http::cors::CorsLayer;

#[derive(Clone)]
pub struct AppState {
    pub cfg: FlashMemConfig,
    pub rushdb: RushDbClient,
    pub embed: EmbedClient,
    pub slab: Arc<ColbertSlab>,
    pub recall: RecallEngine,
    pub wal: Arc<OutboxWal>,
    pub dream: Arc<DreamDaemon>,
}

impl AppState {
    pub fn from_config(cfg: FlashMemConfig) -> anyhow::Result<Self> {
        let rushdb = RushDbClient::new(&cfg.rushdb)?;
        let embed = EmbedClient::new(cfg.embed.clone())?;
        let slab = Arc::new(ColbertSlab::open(&cfg.slab.path, cfg.slab.dim)?);
        let wal = Arc::new(OutboxWal::open(&cfg.dream.wal_path)?);
        let recall = RecallEngine::new(
            rushdb.clone(),
            embed.clone(),
            slab.clone(),
            cfg.recall.clone(),
        );
        let dream = Arc::new(DreamDaemon::new(
            cfg.dream.clone(),
            wal.clone(),
            rushdb.clone(),
            embed.clone(),
            slab.clone(),
        )?);
        Ok(Self {
            cfg,
            rushdb,
            embed,
            slab,
            recall,
            wal,
            dream,
        })
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/recall/fast", post(recall_fast))
        .route("/v1/recall/deep", post(recall_deep))
        .route("/v1/ingest", post(ingest))
        .route("/v1/world_state", get(get_world_state).post(set_world_state))
        .route("/v1/dream/flush", post(dream_flush))
        .route("/v1/dream/gates", get(dream_gates))
        .route("/v1/tools/definitions", get(tool_definitions))
        .route("/v1/tools/schema", post(tool_schema))
        .route("/v1/tools/query", post(tool_query))
        .route("/v1/tools/forget", post(tool_forget))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    let db_ok = st.rushdb.health().await.unwrap_or(false);
    let gate = st.dream.check_device_gates();
    Json(json!({
        "status": "ok",
        "rushdb_ready": db_ok,
        "slab_dim": st.slab.dim(),
        "dream_gates": gate
    }))
}

#[derive(Deserialize)]
struct RecallRequest {
    query: String,
    #[serde(default)]
    cached_dense_vec: Option<Vec<f32>>,
}

async fn recall_fast(
    State(st): State<AppState>,
    Json(req): Json<RecallRequest>,
) -> impl IntoResponse {
    st.dream.note_llm_activity();
    match st.recall.recall_fast(&req.query).await {
        Ok(resp) => (StatusCode::OK, Json(json!(resp))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn recall_deep(
    State(st): State<AppState>,
    Json(req): Json<RecallRequest>,
) -> impl IntoResponse {
    st.dream.note_llm_activity();
    match st.recall.recall_deep(&req.query, req.cached_dense_vec).await {
        Ok(resp) => (StatusCode::OK, Json(json!(resp))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn ingest(
    State(st): State<AppState>,
    Json(req): Json<IngestRequest>,
) -> impl IntoResponse {
    match st.wal.append(&req) {
        Ok(resp) => (StatusCode::ACCEPTED, Json(json!(resp))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_world_state(State(st): State<AppState>) -> impl IntoResponse {
    match st.rushdb.get_world_state().await {
        Ok(Some((_, ws))) => (StatusCode::OK, Json(json!(ws))).into_response(),
        Ok(None) => (StatusCode::OK, Json(json!(WorldState::default()))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn set_world_state(
    State(st): State<AppState>,
    Json(mut ws): Json<WorldState>,
) -> impl IntoResponse {
    ws.id = "state_current".into();
    ws.updated_at = now_ms();
    match st.rushdb.upsert_world_state(&ws).await {
        Ok(rid) => (StatusCode::OK, Json(json!({ "record_id": rid, "world_state": ws }))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize, Default)]
struct FlushRequest {
    #[serde(default = "default_true")]
    force: bool,
}
fn default_true() -> bool {
    true
}

async fn dream_flush(
    State(st): State<AppState>,
    req: Option<Json<FlushRequest>>,
) -> impl IntoResponse {
    let force = req.map(|r| r.force).unwrap_or(true);
    match st.dream.flush_once(force).await {
        Ok(rep) => (StatusCode::OK, Json(json!(rep))).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn dream_gates(State(st): State<AppState>) -> impl IntoResponse {
    Json(st.dream.check_device_gates())
}

// ---- M4: Schema-Guided Tool Contracts (spec §7) ----

pub fn flashmem_tool_definitions() -> Value {
    json!([
      {
        "type": "function",
        "function": {
          "name": "memory_schema",
          "description": "Inspect exact RushDB node labels, property names, and valid value examples before querying.",
          "parameters": {
            "type": "object",
            "properties": {
              "label": { "type": "string", "enum": ["ENTITY", "MEMORY_FACT", "EPISODE", "SKILL"] }
            },
            "required": ["label"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "memory_query",
          "description": "Execute a read-only structured query against RushDB using exact field names from memory_schema.",
          "parameters": {
            "type": "object",
            "properties": {
              "label": { "type": "string", "enum": ["ENTITY", "MEMORY_FACT", "EPISODE", "SKILL"] },
              "where_json": { "type": "string", "description": "Valid RushDB SearchQuery where predicate as JSON string." },
              "limit": { "type": "integer", "minimum": 1, "maximum": 20 }
            },
            "required": ["label", "where_json"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "memory_forget",
          "description": "Mark a specific MEMORY_FACT as forgotten when explicitly corrected or deleted.",
          "parameters": {
            "type": "object",
            "properties": {
              "fact_id": { "type": "string" },
              "reason": { "type": "string" }
            },
            "required": ["fact_id"]
          }
        }
      }
    ])
}

async fn tool_definitions() -> impl IntoResponse {
    Json(flashmem_tool_definitions())
}

#[derive(Deserialize)]
struct ToolSchemaReq {
    label: Option<String>,
}

async fn tool_schema(
    State(st): State<AppState>,
    Json(req): Json<ToolSchemaReq>,
) -> impl IntoResponse {
    if let Some(ref lbl) = req.label {
        if !matches!(lbl.as_str(), "ENTITY" | "MEMORY_FACT" | "EPISODE" | "SKILL") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("unsupported label '{}'", lbl) })),
            )
                .into_response();
        }
    }
    match st.rushdb.schema_summary(req.label.as_deref()).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ToolQueryReq {
    label: String,
    where_json: String,
    #[serde(default = "default_query_limit")]
    limit: usize,
}
fn default_query_limit() -> usize {
    10
}

async fn tool_query(
    State(st): State<AppState>,
    Json(req): Json<ToolQueryReq>,
) -> impl IntoResponse {
    if !matches!(req.label.as_str(), "ENTITY" | "MEMORY_FACT" | "EPISODE" | "SKILL") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("unsupported label '{}'", req.label) })),
        )
            .into_response();
    }
    let limit = req.limit.clamp(1, 20);
    let predicate: Value = if req.where_json.trim().is_empty() || req.where_json.trim() == "{}" {
        Value::Null
    } else {
        match serde_json::from_str(&req.where_json) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid where_json: {}", e) })),
                )
                    .into_response();
            }
        }
    };
    let pred_opt = if predicate.is_null() { None } else { Some(predicate) };
    match st.rushdb.query_records(&req.label, pred_opt, limit).await {
        Ok(records) => (
            StatusCode::OK,
            Json(json!({ "label": req.label, "count": records.len(), "records": records })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ToolForgetReq {
    fact_id: String,
    #[serde(default)]
    reason: Option<String>,
}

async fn tool_forget(
    State(st): State<AppState>,
    Json(req): Json<ToolForgetReq>,
) -> impl IntoResponse {
    match st.rushdb.find_fact_by_app_id(&req.fact_id).await {
        Ok(Some((rid, _fact))) => {
            let mut props = json!({
                "status": FactStatus::Forgotten.as_str(),
                "valid_until": now_ms(),
            });
            if let Some(reason) = req.reason {
                props["forget_reason"] = json!(reason);
            }
            match st.rushdb.merge_record(&rid, LABEL_MEMORY_FACT, props).await {
                Ok(_) => (
                    StatusCode::OK,
                    Json(json!({ "forgotten": true, "fact_id": req.fact_id })),
                )
                    .into_response(),
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response(),
            }
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("MEMORY_FACT '{}' not found", req.fact_id) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}
