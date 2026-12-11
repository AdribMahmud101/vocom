use anyhow::Result;
use mem_core::{
    composite_score,
    config::RecallConfig,
    model::{now_ms, DeepRecallResponse, FastRecallResponse, MemoryFact, ScoredFact, ScoredSkill},
    update_utility,
};
use mem_embed::EmbedClient;
use mem_rushdb::{RushDbClient, LABEL_MEMORY_FACT};
use mem_slab::ColbertSlab;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
pub struct RecallEngine {
    rushdb: RushDbClient,
    embed: EmbedClient,
    slab: Arc<ColbertSlab>,
    cfg: RecallConfig,
}

impl RecallEngine {
    pub fn new(
        rushdb: RushDbClient,
        embed: EmbedClient,
        slab: Arc<ColbertSlab>,
        cfg: RecallConfig,
    ) -> Self {
        Self { rushdb, embed, slab, cfg }
    }

    /// Fast Track (`/v1/recall/fast`, target < 25 ms):
    /// 1. Embed query via `emb-dense` ("query: " + query).
    /// 2. In parallel, fetch `WORLD_STATE` and top `fast_limit` (3) active RushDB hybrid hits.
    /// 3. Return compact `FastRecallResponse`.
    pub async fn recall_fast(&self, query: &str) -> Result<FastRecallResponse> {
        let t0 = Instant::now();
        let q_vec = self.embed.embed_dense_query(query).await?;
        let (ws_res, facts_res) = tokio::join!(
            self.rushdb.get_world_state(),
            self.rushdb
                .hybrid_search_facts(query, &q_vec, self.cfg.fast_limit, true)
        );
        let world_state = ws_res.ok().flatten().map(|(_, ws)| ws);
        let hits = facts_res?;
        let facts = hits
            .into_iter()
            .map(|(_, fact, score)| ScoredFact {
                fact,
                score,
                maxsim: None,
                hybrid_score: score,
                spread: false,
            })
            .collect();
        Ok(FastRecallResponse {
            world_state,
            facts,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Deep Track (`/v1/recall/deep`, target < 60 ms):
    /// 1. In parallel: dense embed + ColBERT query embed + WORLD_STATE fetch.
    /// 2. In parallel: RushDB hybrid top K=20 active MEMORY_FACTs + top 3 SKILLs.
    /// 3. Cached `f16` ColBERT MaxSim reranking over candidates with `slab_offset`.
    /// 4. 1-hop spreading activation on top 3 MaxSim hits (`subject_id` -> up to 3 extra active facts, +0.15).
    /// 5. Composite scoring (0.65 MaxSim + 0.15 Hybrid + 0.12 sigmoid(u) + 0.08 exp(-lambda*dt) + spread).
    /// 6. Return top 5 facts + top 1-2 skills (>0.78) + WORLD_STATE, and asynchronously bump utility/access_count.
    pub async fn recall_deep(
        &self,
        query: &str,
        cached_dense_vec: Option<Vec<f32>>,
    ) -> Result<DeepRecallResponse> {
        let t0 = Instant::now();

        let dense_fut = async {
            if let Some(v) = cached_dense_vec {
                Ok(v)
            } else {
                self.embed.embed_dense_query(query).await
            }
        };
        let colbert_fut = self.embed.embed_colbert_query(query);
        let ws_fut = self.rushdb.get_world_state();

        let (dense_res, colbert_res, ws_res) = tokio::join!(dense_fut, colbert_fut, ws_fut);
        let q_dense = dense_res?;
        let q_colbert = colbert_res.ok(); // graceful fallback if colbert server is unavailable
        let world_state = ws_res.ok().flatten().map(|(_, ws)| ws);

        let (facts_res, skills_res) = tokio::join!(
            self.rushdb
                .hybrid_search_facts(query, &q_dense, self.cfg.deep_candidates, true),
            self.rushdb
                .hybrid_search_skills(query, &q_dense, self.cfg.deep_skill_limit)
        );
        let candidates = facts_res?;
        let skill_hits = skills_res.unwrap_or_default();

        // Compute MaxSim over slab-backed candidates
        let slab_reader = self.slab.snapshot();
        struct CandEntry {
            rid: String,
            fact: MemoryFact,
            hybrid_raw: f32,
            maxsim_raw: Option<f32>,
            spread: bool,
        }

        let mut entries: Vec<CandEntry> = Vec::with_capacity(candidates.len());
        let mut seen_ids: HashSet<String> = HashSet::with_capacity(candidates.len() * 2);

        for (rid, fact, hybrid_raw) in candidates {
            let maxsim_raw = match (&q_colbert, &slab_reader, fact.slab_offset) {
                (Some(q_mat), Some(reader), Some(offset)) => reader.maxsim_at(q_mat, offset).ok(),
                _ => None,
            };
            seen_ids.insert(fact.id.clone());
            entries.push(CandEntry {
                rid,
                fact,
                hybrid_raw,
                maxsim_raw,
                spread: false,
            });
        }

        // Identify top N MaxSim hits for 1-hop spreading activation
        let mut maxsim_order: Vec<usize> = (0..entries.len()).collect();
        maxsim_order.sort_by(|&a, &b| {
            let sa = entries[a].maxsim_raw.unwrap_or(entries[a].hybrid_raw);
            let sb = entries[b].maxsim_raw.unwrap_or(entries[b].hybrid_raw);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut top_subjects: Vec<String> = Vec::new();
        for &idx in maxsim_order.iter().take(self.cfg.spreading_top_hits) {
            let sid = &entries[idx].fact.subject_id;
            if !sid.is_empty() && !top_subjects.contains(sid) {
                top_subjects.push(sid.clone());
            }
        }

        // Fetch up to `spreading_extra_facts` active facts linked to those entities
        let mut spread_added = 0usize;
        'spread: for sid in &top_subjects {
            if let Ok(linked) = self
                .rushdb
                .active_facts_for_subject(sid, self.cfg.spreading_extra_facts + 3)
                .await
            {
                for (rid, fact) in linked {
                    if seen_ids.contains(&fact.id) {
                        continue;
                    }
                    let maxsim_raw = match (&q_colbert, &slab_reader, fact.slab_offset) {
                        (Some(q_mat), Some(reader), Some(offset)) => {
                            reader.maxsim_at(q_mat, offset).ok()
                        }
                        _ => None,
                    };
                    seen_ids.insert(fact.id.clone());
                    entries.push(CandEntry {
                        rid,
                        fact,
                        hybrid_raw: 0.0,
                        maxsim_raw,
                        spread: true,
                    });
                    spread_added += 1;
                    if spread_added >= self.cfg.spreading_extra_facts {
                        break 'spread;
                    }
                }
            }
        }

        // Normalize MaxSim and Hybrid scores to [0, 1] across candidate pool
        let max_hybrid = entries
            .iter()
            .map(|e| e.hybrid_raw)
            .fold(0.0_f32, f32::max)
            .max(1e-6);
        let max_maxsim = entries
            .iter()
            .filter_map(|e| e.maxsim_raw)
            .fold(0.0_f32, f32::max)
            .max(1e-6);

        let now = now_ms();
        let mut scored: Vec<(String, ScoredFact)> = entries
            .into_iter()
            .map(|e| {
                let hybrid_norm = (e.hybrid_raw / max_hybrid).clamp(0.0, 1.0);
                let maxsim_norm = match e.maxsim_raw {
                    Some(ms) => (ms / max_maxsim).clamp(0.0, 1.0),
                    None => hybrid_norm,
                };
                let delta_ms = (now - e.fact.last_accessed_at).max(0) as f32;
                let delta_days = delta_ms / 86_400_000.0;
                let spread_bonus = if e.spread { self.cfg.spreading_bonus } else { 0.0 };
                let score = composite_score(
                    maxsim_norm,
                    hybrid_norm,
                    e.fact.utility,
                    delta_days,
                    spread_bonus,
                    &self.cfg,
                );
                (
                    e.rid,
                    ScoredFact {
                        fact: e.fact,
                        score,
                        maxsim: e.maxsim_raw,
                        hybrid_score: e.hybrid_raw,
                        spread: e.spread,
                    },
                )
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.score
                .partial_cmp(&a.1.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(self.cfg.deep_return_facts);

        // Async utility & access_count persistence (spec §5.3 step 7)
        let mut updates: HashMap<String, (f32, i64)> = HashMap::new();
        for (rid, sf) in &scored {
            let new_u = update_utility(sf.fact.utility, self.cfg.utility_decay, self.cfg.utility_delta);
            let new_cnt = sf.fact.access_count + 1;
            updates.insert(rid.clone(), (new_u, new_cnt));
        }
        let rushdb_bg = self.rushdb.clone();
        tokio::spawn(async move {
            let ts = now_ms();
            for (rid, (new_u, new_cnt)) in updates {
                let _ = rushdb_bg
                    .merge_record(
                        &rid,
                        LABEL_MEMORY_FACT,
                        json!({
                            "utility": new_u,
                            "access_count": new_cnt,
                            "last_accessed_at": ts
                        }),
                    )
                    .await;
            }
        });

        let facts: Vec<ScoredFact> = scored.into_iter().map(|(_, sf)| sf).collect();

        // Filter skills above threshold (spec §5.3: score > 0.78, top 1-2)
        let mut skills: Vec<ScoredSkill> = skill_hits
            .into_iter()
            .filter(|(_, _, s)| *s >= self.cfg.skill_score_threshold)
            .map(|(_, skill, score)| ScoredSkill { skill, score })
            .collect();
        skills.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        skills.truncate(self.cfg.deep_return_skills);

        Ok(DeepRecallResponse {
            world_state,
            facts,
            skills,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
