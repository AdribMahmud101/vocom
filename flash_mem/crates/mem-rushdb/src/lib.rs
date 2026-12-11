use anyhow::{bail, Context, Result};
use mem_core::{
    config::RushDbConfig, Entity, Episode, FactStatus, MemoryFact, Skill, WorldState,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

pub const LABEL_ENTITY: &str = "ENTITY";
pub const LABEL_MEMORY_FACT: &str = "MEMORY_FACT";
pub const LABEL_EPISODE: &str = "EPISODE";
pub const LABEL_SKILL: &str = "SKILL";
pub const LABEL_WORLD_STATE: &str = "WORLD_STATE";

pub const REL_ABOUT: &str = "ABOUT";
pub const REL_DERIVED_FROM: &str = "DERIVED_FROM";
pub const REL_SUPERSEDES: &str = "SUPERSEDES";
pub const REL_APPLIES_TO: &str = "APPLIES_TO";

pub const IDX_ENTITY_EMB: &str = "entity_emb";
pub const IDX_FACT_EMB: &str = "fact_emb";
pub const IDX_EPISODE_EMB: &str = "episode_emb";
pub const IDX_SKILL_EMB: &str = "skill_emb";
pub const IDX_FACT_TEXT: &str = "fact_text";
pub const IDX_SKILL_TEXT: &str = "skill_text";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RushRecord {
    /// RushDB internal UUID (used for `linkRecordsById` and `putRecord` merge).
    pub id: String,
    pub label: String,
    pub properties: Value,
    #[serde(default)]
    pub score: Option<f32>,
    #[serde(default, rename = "vectorScore")]
    pub vector_score: Option<f32>,
    #[serde(default, rename = "textScore")]
    pub text_score: Option<f32>,
}

#[derive(Clone)]
pub struct RushDbClient {
    http: reqwest::Client,
    base_url: String,
    token: String,
}

impl RushDbClient {
    pub fn new(cfg: &RushDbConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(cfg.timeout_ms))
            .build()
            .context("failed to build reqwest client for RushDB")?;
        Ok(Self {
            http,
            base_url: cfg.base_url.trim_end_matches('/').to_string(),
            token: cfg.api_token.clone(),
        })
    }

    pub async fn health(&self) -> Result<bool> {
        let url = format!("{}/ready", self.base_url);
        let resp = self.http.get(&url).send().await?;
        Ok(resp.status().is_success())
    }

    /// Execute a raw `/protocol/v1/execute` operation and return the `response` object.
    pub async fn execute(&self, operation: Value) -> Result<Value> {
        let url = format!("{}/protocol/v1/execute", self.base_url);
        let body = json!({
            "protocolVersion": 1,
            "operation": operation,
        });
        let resp = self
            .http
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.token))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {} failed", url))?;

        let status = resp.status();
        let val: Value = resp.json().await.context("invalid RushDB JSON response")?;
        if let Some(err) = val.get("error") {
            bail!("RushDB error ({}): {}", status, err);
        }
        if !status.is_success() {
            bail!("RushDB HTTP {}: {}", status, val);
        }
        Ok(val.get("response").cloned().unwrap_or(Value::Null))
    }

    /// Idempotently create FlashMem's vector and full-text indexes.
    pub async fn ensure_indexes(&self, dense_dim: usize) -> Result<()> {
        let vector_defs = [
            (IDX_ENTITY_EMB, LABEL_ENTITY),
            (IDX_FACT_EMB, LABEL_MEMORY_FACT),
            (IDX_EPISODE_EMB, LABEL_EPISODE),
            (IDX_SKILL_EMB, LABEL_SKILL),
        ];
        for (name, label) in vector_defs {
            let op = json!({
                "kind": "index",
                "index": {
                    "kind": "createVector",
                    "definition": {
                        "name": name,
                        "label": label,
                        "property": "embedding",
                        "dimensions": dense_dim,
                        "similarity": "cosine"
                    }
                }
            });
            if let Err(e) = self.execute(op).await {
                let msg = e.to_string();
                if !msg.contains("already exists") && !msg.contains("conflict") {
                    tracing::warn!("createVector {} returned: {}", name, msg);
                }
            }
        }

        let text_defs = [
            (IDX_FACT_TEXT, LABEL_MEMORY_FACT, "text"),
            (IDX_SKILL_TEXT, LABEL_SKILL, "trigger_pattern"),
        ];
        for (name, label, prop) in text_defs {
            let op = json!({
                "kind": "index",
                "index": {
                    "kind": "create",
                    "definition": {
                        "kind": "text",
                        "name": name,
                        "label": label,
                        "property": prop
                    }
                }
            });
            if let Err(e) = self.execute(op).await {
                let msg = e.to_string();
                if !msg.contains("already exists") && !msg.contains("conflict") {
                    tracing::warn!("create text index {} returned: {}", name, msg);
                }
            }
        }
        Ok(())
    }

    async fn put_record(&self, label: &str, properties: Value) -> Result<RushRecord> {
        let resp = self
            .execute(json!({
                "kind": "mutate",
                "mutation": {
                    "kind": "putRecord",
                    "mode": "create",
                    "label": label,
                    "properties": properties
                }
            }))
            .await?;
        let rec: RushRecord = serde_json::from_value(
            resp.get("record").cloned().context("missing record in putRecord response")?,
        )?;
        Ok(rec)
    }

    pub async fn merge_record(
        &self,
        internal_id: &str,
        label: &str,
        properties: Value,
    ) -> Result<RushRecord> {
        let resp = self
            .execute(json!({
                "kind": "mutate",
                "mutation": {
                    "kind": "putRecord",
                    "mode": "merge",
                    "id": internal_id,
                    "label": label,
                    "properties": properties
                }
            }))
            .await?;
        let rec: RushRecord = serde_json::from_value(
            resp.get("record").cloned().context("missing record in merge response")?,
        )?;
        Ok(rec)
    }

    async fn upsert_vector(
        &self,
        index_name: &str,
        label: &str,
        record_id: &str,
        vector: &[f32],
    ) -> Result<()> {
        if vector.is_empty() {
            return Ok(());
        }
        self.execute(json!({
            "kind": "index",
            "index": {
                "kind": "upsertVectors",
                "name": index_name,
                "label": label,
                "property": "embedding",
                "items": [
                    {
                        "recordId": record_id,
                        "vector": vector
                    }
                ]
            }
        }))
        .await?;
        Ok(())
    }

    pub async fn link(&self, from_rid: &str, to_rid: &str, relation_type: &str) -> Result<()> {
        self.execute(json!({
            "kind": "mutate",
            "mutation": {
                "kind": "linkRecordsById",
                "command": {
                    "sourceIds": [from_rid],
                    "targetIds": [to_rid],
                    "relationType": relation_type
                }
            }
        }))
        .await?;
        Ok(())
    }

    pub async fn query_records(
        &self,
        label: &str,
        predicate: Option<Value>,
        limit: usize,
    ) -> Result<Vec<RushRecord>> {
        let mut q = json!({
            "labels": [label],
            "limit": limit
        });
        if let Some(pred) = predicate {
            q["predicate"] = pred;
        }
        let resp = self
            .execute(json!({
                "kind": "query",
                "query": {
                    "kind": "records",
                    "query": q
                }
            }))
            .await?;
        let recs: Vec<RushRecord> = serde_json::from_value(
            resp.get("records").cloned().unwrap_or_else(|| json!([])),
        )?;
        Ok(recs)
    }

    // ---- WORLD_STATE ----

    pub async fn get_world_state(&self) -> Result<Option<(String, WorldState)>> {
        let recs = self
            .query_records(LABEL_WORLD_STATE, Some(json!({ "id": "state_current" })), 1)
            .await?;
        if let Some(rec) = recs.into_iter().next() {
            let ws: WorldState = serde_json::from_value(rec.properties)?;
            Ok(Some((rec.id, ws)))
        } else {
            Ok(None)
        }
    }

    pub async fn upsert_world_state(&self, ws: &WorldState) -> Result<String> {
        let props = serde_json::to_value(ws)?;
        if let Some((rid, _)) = self.get_world_state().await? {
            let updated = self.merge_record(&rid, LABEL_WORLD_STATE, props).await?;
            Ok(updated.id)
        } else {
            let created = self.put_record(LABEL_WORLD_STATE, props).await?;
            Ok(created.id)
        }
    }

    // ---- ENTITY ----

    pub async fn create_entity(&self, entity: &Entity) -> Result<String> {
        let props = json!({
            "id": entity.id,
            "name": entity.name,
            "entity_type": entity.entity_type,
            "aliases": entity.aliases,
            "updated_at": entity.updated_at,
        });
        let rec = self.put_record(LABEL_ENTITY, props).await?;
        self.upsert_vector(IDX_ENTITY_EMB, LABEL_ENTITY, &rec.id, &entity.embedding)
            .await?;
        Ok(rec.id)
    }

    pub async fn find_entity_by_app_id(&self, app_id: &str) -> Result<Option<(String, Entity)>> {
        let recs = self
            .query_records(LABEL_ENTITY, Some(json!({ "id": app_id })), 1)
            .await?;
        if let Some(rec) = recs.into_iter().next() {
            let ent: Entity = serde_json::from_value(rec.properties)?;
            Ok(Some((rec.id, ent)))
        } else {
            Ok(None)
        }
    }

    pub async fn search_entities_vector(
        &self,
        vector: &[f32],
        limit: usize,
    ) -> Result<Vec<(String, Entity, f32)>> {
        let resp = self
            .execute(json!({
                "kind": "query",
                "query": {
                    "kind": "vector",
                    "query": {
                        "labels": [LABEL_ENTITY],
                        "property": "embedding",
                        "index": IDX_ENTITY_EMB,
                        "vector": vector,
                        "limit": limit
                    }
                }
            }))
            .await?;
        let recs: Vec<RushRecord> = serde_json::from_value(
            resp.get("records").cloned().unwrap_or_else(|| json!([])),
        )?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let score = r.vector_score.or(r.score).unwrap_or(0.0);
            if let Ok(ent) = serde_json::from_value::<Entity>(r.properties) {
                out.push((r.id, ent, score));
            }
        }
        Ok(out)
    }

    // ---- MEMORY_FACT ----

    pub async fn create_fact(&self, fact: &MemoryFact) -> Result<String> {
        let mut props = json!({
            "id": fact.id,
            "text": fact.text,
            "subject_id": fact.subject_id,
            "predicate": fact.predicate,
            "object_text": fact.object_text,
            "status": fact.status.as_str(),
            "confidence": fact.confidence,
            "utility": fact.utility,
            "access_count": fact.access_count,
            "last_accessed_at": fact.last_accessed_at,
            "valid_from": fact.valid_from,
            "recorded_at": fact.recorded_at,
        });
        if let Some(vu) = fact.valid_until {
            props["valid_until"] = json!(vu);
        }
        if let Some(off) = fact.slab_offset {
            props["slab_offset"] = json!(off);
        }
        if let Some(toks) = fact.slab_tokens {
            props["slab_tokens"] = json!(toks);
        }
        let rec = self.put_record(LABEL_MEMORY_FACT, props).await?;
        self.upsert_vector(IDX_FACT_EMB, LABEL_MEMORY_FACT, &rec.id, &fact.embedding)
            .await?;
        Ok(rec.id)
    }

    pub async fn find_fact_by_app_id(&self, app_id: &str) -> Result<Option<(String, MemoryFact)>> {
        let recs = self
            .query_records(LABEL_MEMORY_FACT, Some(json!({ "id": app_id })), 1)
            .await?;
        if let Some(rec) = recs.into_iter().next() {
            let fact = record_to_fact(&rec)?;
            Ok(Some((rec.id, fact)))
        } else {
            Ok(None)
        }
    }

    pub async fn hybrid_search_facts(
        &self,
        query_text: &str,
        query_vec: &[f32],
        limit: usize,
        only_active: bool,
    ) -> Result<Vec<(String, MemoryFact, f32)>> {
        let mut q = json!({
            "labels": [LABEL_MEMORY_FACT],
            "vector": {
                "property": "embedding",
                "index": IDX_FACT_EMB,
                "vector": query_vec
            },
            "text": {
                "index": IDX_FACT_TEXT,
                "property": "text",
                "query": query_text
            },
            "limit": limit
        });
        if only_active {
            q["predicate"] = json!({ "status": FactStatus::Active.as_str() });
        }

        let resp = self
            .execute(json!({
                "kind": "query",
                "query": {
                    "kind": "hybrid",
                    "query": q
                }
            }))
            .await?;
        let recs: Vec<RushRecord> = serde_json::from_value(
            resp.get("records").cloned().unwrap_or_else(|| json!([])),
        )?;

        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let score = r.vector_score.or(r.score).unwrap_or(0.0);
            if let Ok(fact) = record_to_fact(&r) {
                if !only_active || fact.status == FactStatus::Active {
                    out.push((r.id, fact, score));
                }
            }
        }
        Ok(out)
    }

    pub async fn vector_search_facts(
        &self,
        query_vec: &[f32],
        limit: usize,
        only_active: bool,
    ) -> Result<Vec<(String, MemoryFact, f32)>> {
        let mut q = json!({
            "labels": [LABEL_MEMORY_FACT],
            "property": "embedding",
            "index": IDX_FACT_EMB,
            "vector": query_vec,
            "limit": limit
        });
        if only_active {
            q["predicate"] = json!({ "status": FactStatus::Active.as_str() });
        }
        let resp = self
            .execute(json!({
                "kind": "query",
                "query": {
                    "kind": "vector",
                    "query": q
                }
            }))
            .await?;
        let recs: Vec<RushRecord> = serde_json::from_value(
            resp.get("records").cloned().unwrap_or_else(|| json!([])),
        )?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let score = r.vector_score.or(r.score).unwrap_or(0.0);
            if let Ok(fact) = record_to_fact(&r) {
                if !only_active || fact.status == FactStatus::Active {
                    out.push((r.id, fact, score));
                }
            }
        }
        Ok(out)
    }

    /// 1-hop spreading activation: fetch active facts sharing `subject_id` (linked via `ABOUT`).
    pub async fn active_facts_for_subject(
        &self,
        subject_id: &str,
        limit: usize,
    ) -> Result<Vec<(String, MemoryFact)>> {
        let recs = self
            .query_records(
                LABEL_MEMORY_FACT,
                Some(json!({
                    "status": FactStatus::Active.as_str(),
                    "subject_id": subject_id
                })),
                limit,
            )
            .await?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            if let Ok(f) = record_to_fact(&r) {
                out.push((r.id, f));
            }
        }
        Ok(out)
    }

    pub async fn active_facts_by_subject_predicate(
        &self,
        subject_id: &str,
        predicate: &str,
        limit: usize,
    ) -> Result<Vec<(String, MemoryFact)>> {
        let recs = self
            .query_records(
                LABEL_MEMORY_FACT,
                Some(json!({
                    "status": FactStatus::Active.as_str(),
                    "subject_id": subject_id,
                    "predicate": predicate
                })),
                limit,
            )
            .await?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            if let Ok(f) = record_to_fact(&r) {
                out.push((r.id, f));
            }
        }
        Ok(out)
    }

    // ---- EPISODE ----

    pub async fn create_episode(&self, ep: &Episode) -> Result<String> {
        let props = json!({
            "id": ep.id,
            "session_id": ep.session_id,
            "role": ep.role,
            "summary": ep.summary,
            "raw_text": ep.raw_text,
            "consolidated": ep.consolidated,
            "recorded_at": ep.recorded_at,
        });
        let rec = self.put_record(LABEL_EPISODE, props).await?;
        self.upsert_vector(IDX_EPISODE_EMB, LABEL_EPISODE, &rec.id, &ep.embedding)
            .await?;
        Ok(rec.id)
    }

    // ---- SKILL ----

    pub async fn create_skill(&self, skill: &Skill) -> Result<String> {
        let props = json!({
            "id": skill.id,
            "name": skill.name,
            "trigger_pattern": skill.trigger_pattern,
            "steps_json": skill.steps_json,
            "success_count": skill.success_count,
            "last_used_at": skill.last_used_at,
        });
        let rec = self.put_record(LABEL_SKILL, props).await?;
        self.upsert_vector(IDX_SKILL_EMB, LABEL_SKILL, &rec.id, &skill.embedding)
            .await?;
        Ok(rec.id)
    }

    pub async fn hybrid_search_skills(
        &self,
        query_text: &str,
        query_vec: &[f32],
        limit: usize,
    ) -> Result<Vec<(String, Skill, f32)>> {
        let resp = self
            .execute(json!({
                "kind": "query",
                "query": {
                    "kind": "hybrid",
                    "query": {
                        "labels": [LABEL_SKILL],
                        "vector": {
                            "property": "embedding",
                            "index": IDX_SKILL_EMB,
                            "vector": query_vec
                        },
                        "text": {
                            "index": IDX_SKILL_TEXT,
                            "property": "trigger_pattern",
                            "query": query_text
                        },
                        "limit": limit
                    }
                }
            }))
            .await?;
        let recs: Vec<RushRecord> = serde_json::from_value(
            resp.get("records").cloned().unwrap_or_else(|| json!([])),
        )?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let score = r.vector_score.or(r.score).unwrap_or(0.0);
            if let Ok(skill) = serde_json::from_value::<Skill>(r.properties) {
                out.push((r.id, skill, score));
            }
        }
        Ok(out)
    }

    // ---- SCHEMA CATALOG (Tool API) ----

    pub async fn schema_summary(&self, label_filter: Option<&str>) -> Result<Value> {
        let resp = self
            .execute(json!({
                "kind": "describe",
                "describe": {
                    "kind": "schemaSummary"
                }
            }))
            .await?;
        if let Some(lbl) = label_filter {
            if let Some(labels) = resp.get("labels").and_then(|v| v.as_array()) {
                let filtered: Vec<Value> = labels
                    .iter()
                    .filter(|item| item.get("name").and_then(|n| n.as_str()) == Some(lbl))
                    .cloned()
                    .collect();
                return Ok(json!({ "kind": "schemaSummary", "labels": filtered }));
            }
        }
        Ok(resp)
    }
}

fn record_to_fact(rec: &RushRecord) -> Result<MemoryFact> {
    let p = &rec.properties;
    let status = match p.get("status").and_then(|v| v.as_str()).unwrap_or("active") {
        "superseded" => FactStatus::Superseded,
        "forgotten" => FactStatus::Forgotten,
        _ => FactStatus::Active,
    };
    Ok(MemoryFact {
        id: p.get("id").and_then(|v| v.as_str()).unwrap_or(&rec.id).to_string(),
        text: p.get("text").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        subject_id: p.get("subject_id").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        predicate: p.get("predicate").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        object_text: p.get("object_text").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        status,
        confidence: p.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.9) as f32,
        utility: p.get("utility").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        access_count: p.get("access_count").and_then(|v| v.as_i64()).unwrap_or(0),
        last_accessed_at: p.get("last_accessed_at").and_then(|v| v.as_i64()).unwrap_or(0),
        valid_from: p.get("valid_from").and_then(|v| v.as_i64()).unwrap_or(0),
        valid_until: p.get("valid_until").and_then(|v| v.as_i64()),
        recorded_at: p.get("recorded_at").and_then(|v| v.as_i64()).unwrap_or(0),
        slab_offset: p.get("slab_offset").and_then(|v| v.as_u64()),
        slab_tokens: p.get("slab_tokens").and_then(|v| v.as_u64()).map(|n| n as u16),
        embedding: Vec::new(),
    })
}
