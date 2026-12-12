use anyhow::{bail, Context, Result};
use mem_core::{
    config::DreamConfig,
    model::{new_id, now_ms, Entity, Episode, FactStatus, IngestRequest, IngestResponse, MemoryFact, Skill},
    update_utility,
};
use mem_embed::EmbedClient;
use mem_rushdb::{
    RushDbClient, LABEL_ENTITY, LABEL_MEMORY_FACT, REL_ABOUT, REL_APPLIES_TO, REL_DERIVED_FROM,
    REL_SUPERSEDES,
};
use mem_slab::ColbertSlab;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalEntry {
    pub episode_id: String,
    pub session_id: String,
    pub role: String,
    pub raw_text: String,
    pub summary: Option<String>,
    pub tool_trace: Option<serde_json::Value>,
    pub recorded_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceGateStatus {
    pub charging: bool,
    pub screen_off: bool,
    pub thermal_c: f32,
    pub llm_idle_secs: u64,
    pub allowed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamFlushReport {
    pub processed_episodes: usize,
    pub entities_upserted: usize,
    pub facts_created: usize,
    pub facts_superseded: usize,
    pub facts_deduped: usize,
    pub skills_created: usize,
}

/// Append-only WAL outbox for <1 ms live ingestion (`POST /v1/ingest`).
pub struct OutboxWal {
    path: PathBuf,
    lock: Mutex<()>,
}

impl OutboxWal {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self { path, lock: Mutex::new(()) })
    }

    pub fn append(&self, req: &IngestRequest) -> Result<IngestResponse> {
        let t0 = Instant::now();
        let entry = WalEntry {
            episode_id: new_id("ep"),
            session_id: req.session_id.clone(),
            role: req.role.clone(),
            raw_text: req.text.clone(),
            summary: req.summary.clone(),
            tool_trace: req.tool_trace.clone(),
            recorded_at: now_ms(),
        };
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        {
            let _g = self.lock.lock().expect("wal lock poisoned");
            let mut f = OpenOptions::new().create(true).append(true).open(&self.path)?;
            f.write_all(line.as_bytes())?;
        }

        Ok(IngestResponse {
            episode_id: entry.episode_id,
            accepted: true,
            wal_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Pop up to `max_batch` entries from the WAL (rewriting remaining lines atomically).
    pub fn pop_batch(&self, max_batch: usize) -> Result<Vec<WalEntry>> {
        let _g = self.lock.lock().expect("wal lock poisoned");
        let file = File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        let mut remaining = Vec::new();

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if entries.len() < max_batch {
                if let Ok(e) = serde_json::from_str::<WalEntry>(&line) {
                    entries.push(e);
                }
            } else {
                remaining.push(line);
            }
        }

        if entries.is_empty() {
            return Ok(entries);
        }

        let tmp = self.path.with_extension("wal.tmp");
        {
            let mut out = File::create(&tmp)?;
            for line in &remaining {
                out.write_all(line.as_bytes())?;
                out.write_all(b"\n")?;
            }
            out.flush()?;
        }
        std::fs::rename(&tmp, &self.path)?;
        Ok(entries)
    }
}

#[derive(Deserialize)]
struct ExtractionPayload {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    entities: Vec<ExtractedEntity>,
    #[serde(default)]
    facts: Vec<ExtractedFact>,
    #[serde(default)]
    skill_candidate: Option<ExtractedSkill>,
}

#[derive(Deserialize)]
struct ExtractedEntity {
    name: String,
    #[serde(default = "default_ent_type")]
    entity_type: String,
    #[serde(default)]
    aliases: Vec<String>,
}

fn default_ent_type() -> String {
    "concept".into()
}

#[derive(Deserialize)]
struct ExtractedFact {
    text: String,
    subject_name: String,
    predicate: String,
    object_text: String,
    #[serde(default = "default_conf")]
    confidence: f32,
}

fn default_conf() -> f32 {
    0.9
}

#[derive(Deserialize)]
struct ExtractedSkill {
    name: String,
    trigger_pattern: String,
    steps_json: String,
    #[serde(default)]
    entity_name: Option<String>,
}

#[derive(Deserialize)]
struct ConflictDecision {
    relation: String,
}

#[derive(Clone)]
pub struct DreamDaemon {
    cfg: DreamConfig,
    wal: Arc<OutboxWal>,
    rushdb: RushDbClient,
    embed: EmbedClient,
    slab: Arc<ColbertSlab>,
    http: reqwest::Client,
    last_llm_activity: Arc<Mutex<Instant>>,
}

impl DreamDaemon {
    pub fn new(
        cfg: DreamConfig,
        wal: Arc<OutboxWal>,
        rushdb: RushDbClient,
        embed: EmbedClient,
        slab: Arc<ColbertSlab>,
    ) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(45))
            .build()?;
        Ok(Self {
            cfg,
            wal,
            rushdb,
            embed,
            slab,
            http,
            last_llm_activity: Arc::new(Mutex::new(Instant::now() - Duration::from_secs(3600))),
        })
    }

    pub fn note_llm_activity(&self) {
        if let Ok(mut g) = self.last_llm_activity.lock() {
            *g = Instant::now();
        }
    }

    /// Check Android / Linux sysfs device gate conditions (spec §6):
    /// `Charging` OR (`screen_off` AND `thermal_c < max_thermal_c` AND `llm_idle_secs > min_llm_idle_secs`).
    pub fn check_device_gates(&self) -> DeviceGateStatus {
        let llm_idle_secs = self
            .last_llm_activity
            .lock()
            .map(|t| t.elapsed().as_secs())
            .unwrap_or(0);

        if self.cfg.bypass_device_gates {
            return DeviceGateStatus {
                charging: true,
                screen_off: true,
                thermal_c: 28.0,
                llm_idle_secs,
                allowed: true,
            };
        }

        let charging = read_battery_charging().unwrap_or(false);
        let screen_off = read_screen_off().unwrap_or(false);
        let thermal_c = read_thermal_c().unwrap_or(32.0);
        let allowed = charging
            || (screen_off
                && thermal_c < self.cfg.max_thermal_c
                && llm_idle_secs > self.cfg.min_llm_idle_secs);

        DeviceGateStatus {
            charging,
            screen_off,
            thermal_c,
            llm_idle_secs,
            allowed,
        }
    }

    /// Spawn the 60s background Dream Daemon loop.
    pub fn spawn_background(self: Arc<Self>) {
        if !self.cfg.enabled {
            return;
        }
        let interval = Duration::from_secs(self.cfg.poll_interval_secs.max(5));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                let gate = self.check_device_gates();
                if !gate.allowed {
                    tracing::debug!(?gate, "dream daemon gated; skipping cycle");
                    continue;
                }
                match self.flush_once(false).await {
                    Ok(rep) if rep.processed_episodes > 0 => {
                        tracing::info!(?rep, "dream daemon consolidated batch");
                    }
                    Err(e) => tracing::warn!("dream daemon cycle failed: {}", e),
                    _ => {}
                }
            }
        });
    }

    /// Process up to `batch_size` pending WAL episodes.
    /// If `force` is true, bypasses device gates (used by `/v1/dream/flush` & tests).
    pub async fn flush_once(&self, force: bool) -> Result<DreamFlushReport> {
        let mut report = DreamFlushReport {
            processed_episodes: 0,
            entities_upserted: 0,
            facts_created: 0,
            facts_superseded: 0,
            facts_deduped: 0,
            skills_created: 0,
        };

        if !force && !self.check_device_gates().allowed {
            return Ok(report);
        }

        let batch = self.wal.pop_batch(self.cfg.batch_size)?;
        for entry in batch {
            self.process_episode(&entry, &mut report).await?;
            report.processed_episodes += 1;
        }
        Ok(report)
    }

    async fn process_episode(
        &self,
        entry: &WalEntry,
        report: &mut DreamFlushReport,
    ) -> Result<()> {
        let extracted = self.extract_from_episode(entry).await?;

        let ep_summary = if !extracted.summary.is_empty() {
            extracted.summary.clone()
        } else {
            entry.summary.clone().unwrap_or_else(|| entry.raw_text.clone())
        };
        let ep_emb = self.embed.embed_dense_doc(&ep_summary).await?;
        let ep = Episode {
            id: entry.episode_id.clone(),
            session_id: entry.session_id.clone(),
            role: entry.role.clone(),
            summary: ep_summary,
            raw_text: entry.raw_text.clone(),
            consolidated: true,
            recorded_at: entry.recorded_at,
            embedding: ep_emb,
        };
        let ep_rid = self.rushdb.create_episode(&ep).await?;

        // 1. Entity resolution (cosine > 0.88 -> merge & append alias)
        let mut entity_map: std::collections::HashMap<String, (String, String)> =
            std::collections::HashMap::new(); // lowercase name -> (app_id, rushdb_rid)

        for ent in &extracted.entities {
            let (app_id, rid) = self.resolve_or_create_entity(ent).await?;
            entity_map.insert(ent.name.to_lowercase(), (app_id, rid));
            report.entities_upserted += 1;
        }

        // 2. Fact belief revision & dual indexing (dense + f16 ColBERT slab)
        for fact_in in &extracted.facts {
            let (subj_app_id, subj_rid) = if let Some(found) =
                entity_map.get(&fact_in.subject_name.to_lowercase())
            {
                found.clone()
            } else {
                let synth = ExtractedEntity {
                    name: fact_in.subject_name.clone(),
                    entity_type: "entity".into(),
                    aliases: vec![],
                };
                let pair = self.resolve_or_create_entity(&synth).await?;
                entity_map.insert(fact_in.subject_name.to_lowercase(), pair.clone());
                pair
            };

            let fact_dense = self.embed.embed_dense_doc(&fact_in.text).await?;

            // Conflict check: same (subject_id, predicate) OR dense cosine > fact_conflict_cosine
            let mut candidates = self
                .rushdb
                .active_facts_by_subject_predicate(&subj_app_id, &fact_in.predicate, 5)
                .await
                .unwrap_or_default();

            if let Ok(vec_hits) = self.rushdb.vector_search_facts(&fact_dense, 5, true).await {
                for (rid, f, sim) in vec_hits {
                    if sim >= self.cfg.fact_conflict_cosine
                        && !candidates.iter().any(|(_, existing)| existing.id == f.id)
                    {
                        candidates.push((rid, f));
                    }
                }
            }

            let mut superseded_rids: Vec<String> = Vec::new();
            let mut is_duplicate = false;

            for (old_rid, old_fact) in candidates {
                let relation = self.classify_conflict(&old_fact.text, &fact_in.text).await;
                match relation.as_str() {
                    "duplicate" => {
                        let new_u = update_utility(old_fact.utility, 0.92, 0.25);
                        let _ = self
                            .rushdb
                            .merge_record(
                                &old_rid,
                                LABEL_MEMORY_FACT,
                                json!({
                                    "utility": new_u,
                                    "access_count": old_fact.access_count + 1,
                                    "last_accessed_at": now_ms()
                                }),
                            )
                            .await;
                        is_duplicate = true;
                        report.facts_deduped += 1;
                        break;
                    }
                    "contradicts" | "refines" => {
                        let ts = now_ms();
                        let _ = self
                            .rushdb
                            .merge_record(
                                &old_rid,
                                LABEL_MEMORY_FACT,
                                json!({
                                    "status": FactStatus::Superseded.as_str(),
                                    "valid_until": ts
                                }),
                            )
                            .await;
                        superseded_rids.push(old_rid);
                        report.facts_superseded += 1;
                    }
                    _ => {}
                }
            }

            if is_duplicate {
                continue;
            }

            // Append ColBERT f16 matrix to mmap slab
            let (slab_offset, slab_tokens) = match self.embed.embed_colbert_doc(&fact_in.text).await {
                Ok(mat) => match self.slab.append_matrix(&mat) {
                    Ok(span) => (Some(span.offset), Some(span.tokens)),
                    Err(e) => {
                        tracing::warn!("slab append failed: {}", e);
                        (None, None)
                    }
                },
                Err(e) => {
                    tracing::warn!("colbert doc embed failed: {}", e);
                    (None, None)
                }
            };

            let ts = now_ms();
            let new_fact = MemoryFact {
                id: new_id("fact"),
                text: fact_in.text.clone(),
                subject_id: subj_app_id.clone(),
                predicate: fact_in.predicate.clone(),
                object_text: fact_in.object_text.clone(),
                status: FactStatus::Active,
                confidence: fact_in.confidence,
                utility: 1.0,
                access_count: 1,
                last_accessed_at: ts,
                valid_from: ts,
                valid_until: None,
                recorded_at: ts,
                slab_offset,
                slab_tokens,
                embedding: fact_dense,
            };

            let fact_rid = self.rushdb.create_fact(&new_fact).await?;
            let _ = self.rushdb.link(&fact_rid, &subj_rid, REL_ABOUT).await;
            let _ = self.rushdb.link(&fact_rid, &ep_rid, REL_DERIVED_FROM).await;
            for old_rid in superseded_rids {
                let _ = self.rushdb.link(&fact_rid, &old_rid, REL_SUPERSEDES).await;
            }
            report.facts_created += 1;
        }

        // 3. Skill crystallization (if extracted)
        if let Some(sk) = &extracted.skill_candidate {
            let sk_emb = self.embed.embed_dense_doc(&sk.trigger_pattern).await?;
            let skill = Skill {
                id: new_id("skill"),
                name: sk.name.clone(),
                trigger_pattern: sk.trigger_pattern.clone(),
                steps_json: sk.steps_json.clone(),
                success_count: 1,
                last_used_at: now_ms(),
                embedding: sk_emb,
            };
            let sk_rid = self.rushdb.create_skill(&skill).await?;
            if let Some(ent_name) = &sk.entity_name {
                if let Some((_, ent_rid)) = entity_map.get(&ent_name.to_lowercase()) {
                    let _ = self.rushdb.link(&sk_rid, ent_rid, REL_APPLIES_TO).await;
                }
            }
            report.skills_created += 1;
        }

        Ok(())
    }

    async fn resolve_or_create_entity(&self, ent: &ExtractedEntity) -> Result<(String, String)> {
        let emb = self.embed.embed_dense_doc(&ent.name).await?;
        if let Ok(hits) = self.rushdb.search_entities_vector(&emb, 1).await {
            if let Some((rid, mut existing, sim)) = hits.into_iter().next() {
                if sim >= self.cfg.entity_merge_cosine
                    || existing.name.eq_ignore_ascii_case(&ent.name)
                {
                    if !existing.name.eq_ignore_ascii_case(&ent.name)
                        && !existing.aliases.iter().any(|a| a.eq_ignore_ascii_case(&ent.name))
                    {
                        existing.aliases.push(ent.name.clone());
                    }
                    for al in &ent.aliases {
                        if !existing.aliases.iter().any(|a| a.eq_ignore_ascii_case(al)) {
                            existing.aliases.push(al.clone());
                        }
                    }
                    let _ = self
                        .rushdb
                        .merge_record(
                            &rid,
                            LABEL_ENTITY,
                            json!({
                                "aliases": existing.aliases,
                                "updated_at": now_ms()
                            }),
                        )
                        .await;
                    return Ok((existing.id, rid));
                }
            }
        }

        let new_ent = Entity {
            id: new_id("ent"),
            name: ent.name.clone(),
            entity_type: ent.entity_type.clone(),
            aliases: ent.aliases.clone(),
            embedding: emb,
            updated_at: now_ms(),
        };
        let rid = self.rushdb.create_entity(&new_ent).await?;
        Ok((new_ent.id, rid))
    }

    async fn extract_from_episode(&self, entry: &WalEntry) -> Result<ExtractionPayload> {
        let schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "flashmem_extraction",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": { "type": "string" },
                        "entities": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "entity_type": { "type": "string" },
                                    "aliases": { "type": "array", "items": { "type": "string" } }
                                },
                                "required": ["name", "entity_type"]
                            }
                        },
                        "facts": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "text": { "type": "string" },
                                    "subject_name": { "type": "string" },
                                    "predicate": { "type": "string" },
                                    "object_text": { "type": "string" },
                                    "confidence": { "type": "number" }
                                },
                                "required": ["text", "subject_name", "predicate", "object_text"]
                            }
                        }
                    },
                    "required": ["summary", "entities", "facts"]
                }
            }
        });

        let prompt = format!(
            "Extract at most 3 canonical entities and at most 3 atomic factual beliefs from this episode. \
             Keep each fact text concise (<= 15 words). Reuse canonical UPPER_SNAKE_CASE predicates \
             (e.g. USES_QUANT, THERMAL_LIMIT, PREFERS_THEME, USES_DEVICE). Return strictly valid JSON.\n\nEpisode:\n{}",
            entry.raw_text
        );

        let content = self.call_llm_json(&prompt, schema).await?;
        let parsed: ExtractionPayload = serde_json::from_str(&content)
            .with_context(|| format!("failed to parse extraction JSON: {}", content))?;
        Ok(parsed)
    }

    async fn classify_conflict(&self, old_text: &str, new_text: &str) -> String {
        if old_text.trim().eq_ignore_ascii_case(new_text.trim()) {
            return "duplicate".into();
        }
        let schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "conflict_classification",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "relation": {
                            "type": "string",
                            "enum": ["contradicts", "refines", "duplicate", "unrelated"]
                        }
                    },
                    "required": ["relation"]
                }
            }
        });
        let prompt = format!(
            "Compare OLD fact and NEW fact. Classify whether NEW 'contradicts', 'refines', \
             is a 'duplicate' of, or is 'unrelated' to OLD.\nOLD: {}\nNEW: {}",
            old_text, new_text
        );
        match self.call_llm_json(&prompt, schema).await {
            Ok(raw) => serde_json::from_str::<ConflictDecision>(&raw)
                .map(|d| d.relation)
                .unwrap_or_else(|_| "unrelated".into()),
            Err(e) => {
                tracing::warn!("conflict classifier failed: {}", e);
                "unrelated".into()
            }
        }
    }

    async fn call_llm_json(&self, user_prompt: &str, response_format: serde_json::Value) -> Result<String> {
        let url = format!(
            "{}/chat/completions",
            self.cfg.llm_base_url.trim_end_matches('/')
        );
        let body = json!({
            "model": self.cfg.llm_model,
            "temperature": 0.0,
            "max_tokens": 768,
            "response_format": response_format,
            "messages": [
                { "role": "system", "content": "You are a precise memory consolidation extractor. Respond with JSON only." },
                { "role": "user", "content": user_prompt }
            ]
        });

        let resp = self
            .http
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.cfg.llm_api_key))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {} failed", url))?;

        let status = resp.status();
        let val: serde_json::Value = resp.json().await.context("invalid LLM JSON")?;
        if !status.is_success() {
            bail!("consolidation LLM HTTP {}: {}", status, val);
        }
        let content = val
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .context("missing choices[0].message.content")?
            .trim()
            .to_string();
        Ok(content)
    }
}

fn read_battery_charging() -> Option<bool> {
    let status = std::fs::read_to_string("/sys/class/power_supply/battery/status").ok()?;
    let s = status.trim();
    Some(s.eq_ignore_ascii_case("Charging") || s.eq_ignore_ascii_case("Full"))
}

fn read_thermal_c() -> Option<f32> {
    for i in 0..8 {
        let path = format!("/sys/class/thermal/thermal_zone{}/temp", i);
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(val) = raw.trim().parse::<f32>() {
                let c = if val > 1000.0 { val / 1000.0 } else { val };
                if (10.0..110.0).contains(&c) {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn read_screen_off() -> Option<bool> {
    for path in [
        "/sys/class/backlight/panel0-backlight/brightness",
        "/sys/class/leds/lcd-backlight/brightness",
    ] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(b) = raw.trim().parse::<i32>() {
                return Some(b == 0);
            }
        }
    }
    None
}
