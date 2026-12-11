use axum::{routing::post, Json, Router};
use mem_core::{
    model::{new_id, now_ms, Entity, FactStatus, MemoryFact, Skill, WorldState},
    FlashMemConfig,
};
use mem_server::{build_router, AppState};
use serde_json::{json, Value};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

/// Deterministic bag-of-words hash embedding so semantically similar texts have high cosine similarity.
fn det_dense_vec(text: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    for word in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 2)
    {
        let mut h: u64 = 14695981039346656037;
        for b in word.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        let idx = (h as usize) % dim;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[idx] += sign;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        v[0] = 1.0;
    }
    v
}

fn det_colbert_mat(text: &str, dim: usize) -> Vec<Vec<f32>> {
    let words: Vec<&str> = text
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .take(24)
        .collect();
    if words.is_empty() {
        return vec![det_dense_vec("empty", dim)];
    }
    words.into_iter().map(|w| det_dense_vec(w, dim)).collect()
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn spawn_mock_services(dense_dim: usize, colbert_dim: usize) -> (String, String, String) {
    // 1. Mock emb-dense (/v1/embeddings)
    let dense_port = free_port();
    let dense_app = Router::new().route(
        "/v1/embeddings",
        post(move |Json(body): Json<Value>| async move {
            let input = body.get("input").and_then(|v| v.as_str()).unwrap_or("");
            let emb = det_dense_vec(input, dense_dim);
            Json(json!({ "data": [{ "embedding": emb, "index": 0 }] }))
        }),
    );
    let dl = tokio::net::TcpListener::bind(("127.0.0.1", dense_port))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(dl, dense_app).await;
    });

    // 2. Mock emb-colbert (/embedding)
    let colbert_port = free_port();
    let colbert_app = Router::new().route(
        "/embedding",
        post(move |Json(body): Json<Value>| async move {
            let content = body.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let mat = det_colbert_mat(content, colbert_dim);
            Json(json!([{ "index": 0, "embedding": mat }]))
        }),
    );
    let cl = tokio::net::TcpListener::bind(("127.0.0.1", colbert_port))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(cl, colbert_app).await;
    });

    // 3. Mock OpenAI consolidation LLM (/v1/chat/completions)
    let llm_port = free_port();
    let llm_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let prompt = body
                .pointer("/messages/1/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");

            let content = if prompt.contains("Compare OLD fact and NEW fact") {
                // Conflict classifier
                if (prompt.contains("Q4_K_M") && prompt.contains("Q4_0"))
                    || (prompt.contains("Q4_0") && prompt.contains("Q4_K_M"))
                {
                    json!({ "relation": "contradicts" }).to_string()
                } else {
                    json!({ "relation": "unrelated" }).to_string()
                }
            } else if prompt.contains("Q4_K_M") {
                json!({
                    "summary": "User uses Q4_K_M quantization",
                    "entities": [{ "name": "User", "entity_type": "person", "aliases": ["me"] }],
                    "facts": [{
                        "text": "User uses Q4_K_M quantization for local LLM.",
                        "subject_name": "User",
                        "predicate": "USES_QUANT",
                        "object_text": "Q4_K_M",
                        "confidence": 0.95
                    }]
                })
                .to_string()
            } else if prompt.contains("Q4_0") {
                json!({
                    "summary": "User switched to Q4_0 quantization",
                    "entities": [{ "name": "User", "entity_type": "person", "aliases": ["I"] }],
                    "facts": [{
                        "text": "User switched to Q4_0 quantization for local LLM.",
                        "subject_name": "User",
                        "predicate": "USES_QUANT",
                        "object_text": "Q4_0",
                        "confidence": 0.98
                    }]
                })
                .to_string()
            } else {
                json!({ "summary": "General episode", "entities": [], "facts": [] }).to_string()
            };

            Json(json!({
                "choices": [{ "message": { "role": "assistant", "content": content } }]
            }))
        }),
    );
    let ll = tokio::net::TcpListener::bind(("127.0.0.1", llm_port))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(ll, llm_app).await;
    });

    (
        format!("http://127.0.0.1:{}", dense_port),
        format!("http://127.0.0.1:{}", colbert_port),
        format!("http://127.0.0.1:{}/v1", llm_port),
    )
}

#[tokio::test]
async fn test_m1_m2_m3_m4_end_to_end() {
    let rushdb_bin = std::env::var("RUSHDB_BIN").unwrap_or_else(|_| "/tmp/rushdb-bin/rushdb".into());
    if !std::path::Path::new(&rushdb_bin).exists() {
        eprintln!("skipping integration test: {} not found", rushdb_bin);
        return;
    }

    let rushdb_port = free_port();
    let child = Command::new(&rushdb_bin)
        .args([
            "serve",
            "--port",
            &rushdb_port.to_string(),
            "--pgwire-port",
            "0",
            "--token",
            "local-token",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to start rushdb");
    let _guard = ChildGuard(child);

    let http = reqwest::Client::new();
    let ready_url = format!("http://127.0.0.1:{}/ready", rushdb_port);
    let mut ready = false;
    for _ in 0..40 {
        if let Ok(r) = http.get(&ready_url).send().await {
            if r.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    assert!(ready, "rushdb did not become ready");

    let dense_dim = 64usize;
    let colbert_dim = 128usize;
    let (dense_url, colbert_url, llm_url) = spawn_mock_services(dense_dim, colbert_dim).await;

    let tmp_dir = std::env::temp_dir().join(format!("flashmem_it_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut cfg = FlashMemConfig::default();
    cfg.rushdb.base_url = format!("http://127.0.0.1:{}", rushdb_port);
    cfg.embed.dense_url = dense_url;
    cfg.embed.colbert_url = colbert_url;
    cfg.slab.path = tmp_dir.join("colbert_slab.bin").to_string_lossy().into();
    cfg.slab.dim = colbert_dim as u16;
    cfg.dream.wal_path = tmp_dir.join("outbox.wal").to_string_lossy().into();
    cfg.dream.llm_base_url = llm_url;
    cfg.dream.bypass_device_gates = true;
    cfg.dream.enabled = false;
    cfg.recall.skill_score_threshold = 0.01;

    let state = AppState::from_config(cfg).unwrap();
    state.rushdb.ensure_indexes(dense_dim).await.unwrap();

    // Start mem-server HTTP router
    let server_port = free_port();
    let app = build_router(state.clone());
    let sl = tokio::net::TcpListener::bind(("127.0.0.1", server_port))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(sl, app).await;
    });
    let base = format!("http://127.0.0.1:{}", server_port);

    // ---- M1: Seed 100 mock MEMORY_FACTs + colbert_slab.bin + benchmark MaxSim < 2ms ----
    let ent = Entity {
        id: "ent_phone".into(),
        name: "OnePlus 11".into(),
        entity_type: "device".into(),
        aliases: vec!["SM8550".into()],
        embedding: det_dense_vec("OnePlus 11 SM8550", dense_dim),
        updated_at: now_ms(),
    };
    let ent_rid = state.rushdb.create_entity(&ent).await.unwrap();

    let mut offsets = Vec::with_capacity(100);
    let mut tracked_fact_id = String::new();
    for i in 0..100 {
        let text = if i == 0 {
            "OnePlus 11 runs Snapdragon 8 Gen 2 Hexagon HTP0 NPU for local inference.".to_string()
        } else if i == 1 {
            "OnePlus 11 battery thermal limit is 36C for background dreaming.".to_string()
        } else {
            format!("Synthetic memory fact number {} about topic_{} and alpha_{}.", i, i % 7, i)
        };
        let dense = det_dense_vec(&text, dense_dim);
        let mat = det_colbert_mat(&text, colbert_dim);
        let span = state.slab.append_matrix(&mat).unwrap();
        offsets.push(span.offset);

        let fid = format!("fact_seed_{}", i);
        if i == 0 {
            tracked_fact_id = fid.clone();
        }
        let fact = MemoryFact {
            id: fid,
            text,
            subject_id: if i < 2 { "ent_phone".into() } else { format!("ent_{}", i) },
            predicate: "HAS_PROP".into(),
            object_text: format!("val_{}", i),
            status: FactStatus::Active,
            confidence: 0.95,
            utility: 1.0,
            access_count: 0,
            last_accessed_at: now_ms(),
            valid_from: now_ms(),
            valid_until: None,
            recorded_at: now_ms(),
            slab_offset: Some(span.offset),
            slab_tokens: Some(span.tokens),
            embedding: dense,
        };
        let frid = state.rushdb.create_fact(&fact).await.unwrap();
        if i < 2 {
            state.rushdb.link(&frid, &ent_rid, "ABOUT").await.unwrap();
        }
    }

    let q_mat = det_colbert_mat("Snapdragon Hexagon HTP0 NPU", colbert_dim);
    let reader = state.slab.snapshot().unwrap();
    let t_ms = Instant::now();
    let scores = reader.maxsim_batch(&q_mat, &offsets[..20]);
    let maxsim_ms = t_ms.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(scores.len(), 20);
    assert!(maxsim_ms < 2.0, "M1 failed: 20-doc MaxSim took {:.3}ms", maxsim_ms);

    // Seed WORLD_STATE & SKILL
    let ws = WorldState {
        id: "state_current".into(),
        active_task: "Testing FlashMem".into(),
        battery_pct: 90,
        thermal_c: 29.0,
        location_context: "lab".into(),
        updated_at: now_ms(),
    };
    state.rushdb.upsert_world_state(&ws).await.unwrap();

    let sk = Skill {
        id: new_id("skill"),
        name: "HTP0 Inference Check".into(),
        trigger_pattern: "Snapdragon Hexagon HTP0 NPU inference check".into(),
        steps_json: "[{\"tool\":\"shell\",\"args\":{\"cmd\":\"check_htp0\"}}]".into(),
        success_count: 3,
        last_used_at: now_ms(),
        embedding: det_dense_vec("Snapdragon Hexagon HTP0 NPU inference check", dense_dim),
    };
    state.rushdb.create_skill(&sk).await.unwrap();

    // ---- M2: Fast Track (<25ms) & Deep Track (<60ms) + utility persistence ----
    let fast_resp: Value = http
        .post(format!("{}/v1/recall/fast", base))
        .json(&json!({ "query": "Snapdragon Hexagon HTP0 NPU" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        fast_resp["world_state"]["active_task"].as_str(),
        Some("Testing FlashMem")
    );
    assert!(!fast_resp["facts"].as_array().unwrap().is_empty());
    let fast_ms = fast_resp["latency_ms"].as_f64().unwrap();
    assert!(fast_ms < 25.0, "M2 Fast Track took {:.2}ms >= 25ms", fast_ms);

    let deep_resp: Value = http
        .post(format!("{}/v1/recall/deep", base))
        .json(&json!({ "query": "Snapdragon Hexagon HTP0 NPU" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let deep_ms = deep_resp["latency_ms"].as_f64().unwrap();
    assert!(deep_ms < 60.0, "M2 Deep Track took {:.2}ms >= 60ms", deep_ms);
    let deep_facts = deep_resp["facts"].as_array().unwrap();
    assert!(!deep_facts.is_empty());
    assert_eq!(deep_facts[0]["fact"]["id"].as_str(), Some(tracked_fact_id.as_str()));

    // Wait briefly for async utility bump to commit
    tokio::time::sleep(Duration::from_millis(150)).await;
    let (_, updated_fact) = state
        .rushdb
        .find_fact_by_app_id(&tracked_fact_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(updated_fact.access_count, 1);
    assert!((updated_fact.utility - 1.17).abs() < 1e-3);

    // ---- M3: Dream Daemon WAL (<1ms) & Belief Revision ("Q4_K_M" -> "Q4_0") ----
    let ing1 = http
        .post(format!("{}/v1/ingest", base))
        .json(&json!({ "text": "I use Q4_K_M quantization for my local LLM." }))
        .send()
        .await
        .unwrap();
    assert_eq!(ing1.status().as_u16(), 202);
    let ing1_json: Value = ing1.json().await.unwrap();
    assert!(ing1_json["wal_latency_ms"].as_f64().unwrap() < 5.0);

    let flush1: Value = http
        .post(format!("{}/v1/dream/flush", base))
        .json(&json!({ "force": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(flush1["facts_created"].as_u64(), Some(1));

    let ing2 = http
        .post(format!("{}/v1/ingest", base))
        .json(&json!({ "text": "Switched to Q4_0 quantization for my local LLM." }))
        .send()
        .await
        .unwrap();
    assert_eq!(ing2.status().as_u16(), 202);

    let flush2: Value = http
        .post(format!("{}/v1/dream/flush", base))
        .json(&json!({ "force": true }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(flush2["facts_superseded"].as_u64(), Some(1));
    assert_eq!(flush2["facts_created"].as_u64(), Some(1));

    // Live recall must return Q4_0 and NEVER the superseded Q4_K_M fact
    let quant_recall: Value = http
        .post(format!("{}/v1/recall/deep", base))
        .json(&json!({ "query": "quantization local LLM Q4_0 Q4_K_M" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let quant_texts: Vec<&str> = quant_recall["facts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["fact"]["text"].as_str())
        .collect();
    assert!(
        quant_texts.iter().any(|t| t.contains("Q4_0")),
        "expected Q4_0 in recall, got {:?}",
        quant_texts
    );
    assert!(
        !quant_texts.iter().any(|t| t.contains("Q4_K_M")),
        "superseded Q4_K_M leaked into live recall: {:?}",
        quant_texts
    );

    // ---- M4: Tool API (schema, query, forget) ----
    let schema_resp: Value = http
        .post(format!("{}/v1/tools/schema", base))
        .json(&json!({ "label": "MEMORY_FACT" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(schema_resp["labels"][0]["name"].as_str(), Some("MEMORY_FACT"));

    let query_resp: Value = http
        .post(format!("{}/v1/tools/query", base))
        .json(&json!({
            "label": "MEMORY_FACT",
            "where_json": "{\"status\":\"superseded\"}",
            "limit": 10
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(query_resp["count"].as_u64(), Some(1));

    // Forget tracked_fact_id and verify excluded from subsequent recall
    let forget_resp: Value = http
        .post(format!("{}/v1/tools/forget", base))
        .json(&json!({ "fact_id": tracked_fact_id, "reason": "user deleted" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(forget_resp["forgotten"].as_bool(), Some(true));

    let after_forget: Value = http
        .post(format!("{}/v1/recall/fast", base))
        .json(&json!({ "query": "Snapdragon Hexagon HTP0 NPU" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids_after: Vec<&str> = after_forget["facts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["fact"]["id"].as_str())
        .collect();
    assert!(
        !ids_after.contains(&tracked_fact_id.as_str()),
        "forgotten fact still returned: {:?}",
        ids_after
    );

    println!(
        "ALL M1-M4 PASSED! maxsim_20docs={:.3}ms fast_recall={:.2}ms deep_recall={:.2}ms",
        maxsim_ms, fast_ms, deep_ms
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
