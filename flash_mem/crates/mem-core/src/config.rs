use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashMemConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub rushdb: RushDbConfig,
    #[serde(default)]
    pub embed: EmbedConfig,
    #[serde(default)]
    pub slab: SlabConfig,
    #[serde(default)]
    pub recall: RecallConfig,
    #[serde(default)]
    pub dream: DreamConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RushDbConfig {
    #[serde(default = "default_rushdb_url")]
    pub base_url: String,
    #[serde(default = "default_api_token")]
    pub api_token: String,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedConfig {
    #[serde(default = "default_dense_url")]
    pub dense_url: String,
    #[serde(default = "default_colbert_url")]
    pub colbert_url: String,
    #[serde(default = "default_query_prefix")]
    pub dense_query_prefix: String,
    #[serde(default = "default_doc_prefix")]
    pub dense_document_prefix: String,
    #[serde(default = "default_query_prefix")]
    pub colbert_query_prefix: String,
    #[serde(default = "default_doc_prefix")]
    pub colbert_document_prefix: String,
    #[serde(default = "default_colbert_query_len")]
    pub colbert_query_length: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlabConfig {
    #[serde(default = "default_slab_path")]
    pub path: String,
    #[serde(default = "default_slab_dim")]
    pub dim: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallConfig {
    #[serde(default = "default_fast_limit")]
    pub fast_limit: usize,
    #[serde(default = "default_deep_candidates")]
    pub deep_candidates: usize,
    #[serde(default = "default_deep_skill_limit")]
    pub deep_skill_limit: usize,
    #[serde(default = "default_deep_return_facts")]
    pub deep_return_facts: usize,
    #[serde(default = "default_deep_return_skills")]
    pub deep_return_skills: usize,
    #[serde(default = "default_skill_threshold")]
    pub skill_score_threshold: f32,
    #[serde(default = "default_spreading_top_hits")]
    pub spreading_top_hits: usize,
    #[serde(default = "default_spreading_extra")]
    pub spreading_extra_facts: usize,
    #[serde(default = "default_spreading_bonus")]
    pub spreading_bonus: f32,
    #[serde(default = "default_utility_decay")]
    pub utility_decay: f32,
    #[serde(default = "default_utility_delta")]
    pub utility_delta: f32,
    #[serde(default = "default_recency_lambda")]
    pub recency_lambda: f32,
    #[serde(default = "default_w_maxsim")]
    pub weight_maxsim: f32,
    #[serde(default = "default_w_hybrid")]
    pub weight_hybrid: f32,
    #[serde(default = "default_w_utility")]
    pub weight_utility: f32,
    #[serde(default = "default_w_recency")]
    pub weight_recency: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_wal_path")]
    pub wal_path: String,
    #[serde(default = "default_poll_secs")]
    pub poll_interval_secs: u64,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_max_thermal")]
    pub max_thermal_c: f32,
    #[serde(default = "default_min_idle")]
    pub min_llm_idle_secs: u64,
    #[serde(default = "default_entity_cosine")]
    pub entity_merge_cosine: f32,
    #[serde(default = "default_conflict_cosine")]
    pub fact_conflict_cosine: f32,
    #[serde(default = "default_llm_url")]
    pub llm_base_url: String,
    #[serde(default = "default_api_token")]
    pub llm_api_key: String,
    #[serde(default = "default_llm_model")]
    pub llm_model: String,
    #[serde(default)]
    pub bypass_device_gates: bool,
}

fn default_bind_addr() -> String { "127.0.0.1:8090".into() }
fn default_rushdb_url() -> String { "http://127.0.0.1:8000".into() }
fn default_api_token() -> String { "local-token".into() }
fn default_timeout_ms() -> u64 { 5000 }
fn default_dense_url() -> String { "http://127.0.0.1:8082".into() }
fn default_colbert_url() -> String { "http://127.0.0.1:8083".into() }
fn default_query_prefix() -> String { "query: ".into() }
fn default_doc_prefix() -> String { "document: ".into() }
fn default_colbert_query_len() -> usize { 32 }
fn default_slab_path() -> String { "data/colbert_slab.bin".into() }
fn default_slab_dim() -> u16 { 128 }
fn default_fast_limit() -> usize { 3 }
fn default_deep_candidates() -> usize { 20 }
fn default_deep_skill_limit() -> usize { 3 }
fn default_deep_return_facts() -> usize { 5 }
fn default_deep_return_skills() -> usize { 2 }
fn default_skill_threshold() -> f32 { 0.78 }
fn default_spreading_top_hits() -> usize { 3 }
fn default_spreading_extra() -> usize { 3 }
fn default_spreading_bonus() -> f32 { 0.15 }
fn default_utility_decay() -> f32 { 0.92 }
fn default_utility_delta() -> f32 { 0.25 }
fn default_recency_lambda() -> f32 { 0.03 }
fn default_w_maxsim() -> f32 { 0.65 }
fn default_w_hybrid() -> f32 { 0.15 }
fn default_w_utility() -> f32 { 0.12 }
fn default_w_recency() -> f32 { 0.08 }
fn default_true() -> bool { true }
fn default_wal_path() -> String { "data/outbox.wal".into() }
fn default_poll_secs() -> u64 { 60 }
fn default_batch_size() -> usize { 5 }
fn default_max_thermal() -> f32 { 36.0 }
fn default_min_idle() -> u64 { 30 }
fn default_entity_cosine() -> f32 { 0.88 }
fn default_conflict_cosine() -> f32 { 0.82 }
fn default_llm_url() -> String { "http://127.0.0.1:8080/v1".into() }
fn default_llm_model() -> String { "LFM2.5-1.2B-Instruct-Q4_0".into() }

impl Default for ServerConfig {
    fn default() -> Self {
        Self { bind_addr: default_bind_addr() }
    }
}

impl Default for RushDbConfig {
    fn default() -> Self {
        Self {
            base_url: default_rushdb_url(),
            api_token: default_api_token(),
            timeout_ms: default_timeout_ms(),
        }
    }
}

impl Default for EmbedConfig {
    fn default() -> Self {
        Self {
            dense_url: default_dense_url(),
            colbert_url: default_colbert_url(),
            dense_query_prefix: default_query_prefix(),
            dense_document_prefix: default_doc_prefix(),
            colbert_query_prefix: default_query_prefix(),
            colbert_document_prefix: default_doc_prefix(),
            colbert_query_length: default_colbert_query_len(),
            timeout_ms: default_timeout_ms(),
        }
    }
}

impl Default for SlabConfig {
    fn default() -> Self {
        Self { path: default_slab_path(), dim: default_slab_dim() }
    }
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            fast_limit: default_fast_limit(),
            deep_candidates: default_deep_candidates(),
            deep_skill_limit: default_deep_skill_limit(),
            deep_return_facts: default_deep_return_facts(),
            deep_return_skills: default_deep_return_skills(),
            skill_score_threshold: default_skill_threshold(),
            spreading_top_hits: default_spreading_top_hits(),
            spreading_extra_facts: default_spreading_extra(),
            spreading_bonus: default_spreading_bonus(),
            utility_decay: default_utility_decay(),
            utility_delta: default_utility_delta(),
            recency_lambda: default_recency_lambda(),
            weight_maxsim: default_w_maxsim(),
            weight_hybrid: default_w_hybrid(),
            weight_utility: default_w_utility(),
            weight_recency: default_w_recency(),
        }
    }
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            wal_path: default_wal_path(),
            poll_interval_secs: default_poll_secs(),
            batch_size: default_batch_size(),
            max_thermal_c: default_max_thermal(),
            min_llm_idle_secs: default_min_idle(),
            entity_merge_cosine: default_entity_cosine(),
            fact_conflict_cosine: default_conflict_cosine(),
            llm_base_url: default_llm_url(),
            llm_api_key: default_api_token(),
            llm_model: default_llm_model(),
            bypass_device_gates: false,
        }
    }
}

impl Default for FlashMemConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            rushdb: RushDbConfig::default(),
            embed: EmbedConfig::default(),
            slab: SlabConfig::default(),
            recall: RecallConfig::default(),
            dream: DreamConfig::default(),
        }
    }
}

impl FlashMemConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read config file {}", p.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config {}", p.display()))?;
        Ok(cfg)
    }
}
