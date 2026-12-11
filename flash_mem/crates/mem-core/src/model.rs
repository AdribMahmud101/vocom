use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub fn now_ms() -> i64 {
    Utc::now().timestamp_millis()
}

pub fn new_id(prefix: &str) -> String {
    let raw = Uuid::new_v4().simple().to_string();
    format!("{}_{}", prefix, &raw[..12])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FactStatus {
    Active,
    Superseded,
    Forgotten,
}

impl FactStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            FactStatus::Active => "active",
            FactStatus::Superseded => "superseded",
            FactStatus::Forgotten => "forgotten",
        }
    }
}

impl Default for FactStatus {
    fn default() -> Self {
        Self::Active
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    pub name: String,
    pub entity_type: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding: Vec<f32>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryFact {
    pub id: String,
    pub text: String,
    pub subject_id: String,
    pub predicate: String,
    pub object_text: String,
    #[serde(default)]
    pub status: FactStatus,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default = "default_utility")]
    pub utility: f32,
    #[serde(default)]
    pub access_count: i64,
    pub last_accessed_at: i64,
    pub valid_from: i64,
    #[serde(default)]
    pub valid_until: Option<i64>,
    pub recorded_at: i64,
    #[serde(default)]
    pub slab_offset: Option<u64>,
    #[serde(default)]
    pub slab_tokens: Option<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding: Vec<f32>,
}

fn default_confidence() -> f32 {
    0.9
}
fn default_utility() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: String,
    pub session_id: String,
    pub role: String,
    pub summary: String,
    pub raw_text: String,
    #[serde(default)]
    pub consolidated: bool,
    pub recorded_at: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub trigger_pattern: String,
    pub steps_json: String,
    #[serde(default)]
    pub success_count: i64,
    pub last_used_at: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldState {
    pub id: String,
    pub active_task: String,
    pub battery_pct: i32,
    pub thermal_c: f32,
    pub location_context: String,
    pub updated_at: i64,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            id: "state_current".to_string(),
            active_task: "idle".to_string(),
            battery_pct: 100,
            thermal_c: 30.0,
            location_context: "unknown".to_string(),
            updated_at: now_ms(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredFact {
    pub fact: MemoryFact,
    pub score: f32,
    #[serde(default)]
    pub maxsim: Option<f32>,
    #[serde(default)]
    pub hybrid_score: f32,
    #[serde(default)]
    pub spread: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredSkill {
    pub skill: Skill,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastRecallResponse {
    pub world_state: Option<WorldState>,
    pub facts: Vec<ScoredFact>,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepRecallResponse {
    pub world_state: Option<WorldState>,
    pub facts: Vec<ScoredFact>,
    pub skills: Vec<ScoredSkill>,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRequest {
    #[serde(default = "default_session")]
    pub session_id: String,
    #[serde(default = "default_role")]
    pub role: String,
    pub text: String,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub tool_trace: Option<serde_json::Value>,
}

fn default_session() -> String {
    "default".to_string()
}
fn default_role() -> String {
    "interaction".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestResponse {
    pub episode_id: String,
    pub accepted: bool,
    pub wal_latency_ms: f64,
}
