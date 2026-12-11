use anyhow::{bail, Context, Result};
use mem_core::{config::EmbedConfig, l2_normalize_in_place};
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;

/// Default English punctuation / stop-token skiplist for ColBERT document tokens.
const DEFAULT_SKIPLIST: &[&str] = &[
    ".", ",", "!", "?", ";", ":", "-", "_", "(", ")", "[", "]", "{", "}", "\"", "'", "/", "\\",
];

#[derive(Clone)]
pub struct EmbedClient {
    http: reqwest::Client,
    cfg: EmbedConfig,
}

#[derive(Deserialize)]
struct OaiEmbedResponse {
    data: Vec<OaiEmbedItem>,
}

#[derive(Deserialize)]
struct OaiEmbedItem {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct LlamaNativeEmbedItem {
    embedding: serde_json::Value,
}

impl EmbedClient {
    pub fn new(cfg: EmbedConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(cfg.timeout_ms))
            .build()
            .context("failed to build reqwest client for mem-embed")?;
        Ok(Self { http, cfg })
    }

    pub fn config(&self) -> &EmbedConfig {
        &self.cfg
    }

    /// Dense embedding for a user query (prepends `dense_query_prefix`, L2-normalized).
    pub async fn embed_dense_query(&self, text: &str) -> Result<Vec<f32>> {
        let input = format!("{}{}", self.cfg.dense_query_prefix, text.trim());
        self.embed_dense_raw(&input).await
    }

    /// Dense embedding for a stored document/fact (prepends `dense_document_prefix`, L2-normalized).
    pub async fn embed_dense_doc(&self, text: &str) -> Result<Vec<f32>> {
        let input = format!("{}{}", self.cfg.dense_document_prefix, text.trim());
        self.embed_dense_raw(&input).await
    }

    async fn embed_dense_raw(&self, input: &str) -> Result<Vec<f32>> {
        let url = format!("{}/v1/embeddings", self.cfg.dense_url.trim_end_matches('/'));
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "input": input }))
            .send()
            .await
            .with_context(|| format!("POST {} failed", url))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("emb-dense returned {}: {}", status, body);
        }

        let parsed: OaiEmbedResponse = resp.json().await.context("invalid emb-dense JSON")?;
        let mut vec = parsed
            .data
            .into_iter()
            .next()
            .context("emb-dense returned empty data[]")?
            .embedding;
        l2_normalize_in_place(&mut vec);
        Ok(vec)
    }

    /// ColBERT multi-vector embedding for a query (`POST /embedding` on llama-server `--pooling none`).
    /// Each returned token vector is L2-normalized.
    pub async fn embed_colbert_query(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        let input = format!("{}{}", self.cfg.colbert_query_prefix, text.trim());
        let mut mat = self.embed_colbert_raw(&input).await?;
        if mat.len() > self.cfg.colbert_query_length && self.cfg.colbert_query_length > 0 {
            mat.truncate(self.cfg.colbert_query_length);
        }
        Ok(mat)
    }

    /// ColBERT multi-vector embedding for a document/fact.
    /// Strips skiplist punctuation from input words before encoding and L2-normalizes every token vector.
    pub async fn embed_colbert_doc(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        let cleaned = strip_skiplist_tokens(text);
        let input = format!("{}{}", self.cfg.colbert_document_prefix, cleaned);
        self.embed_colbert_raw(&input).await
    }

    async fn embed_colbert_raw(&self, content: &str) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/embedding", self.cfg.colbert_url.trim_end_matches('/'));
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "content": content }))
            .send()
            .await
            .with_context(|| format!("POST {} failed", url))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("emb-colbert returned {}: {}", status, body);
        }

        let val: serde_json::Value = resp.json().await.context("invalid emb-colbert JSON")?;
        let emb_val = if let Some(arr) = val.as_array() {
            let first: LlamaNativeEmbedItem =
                serde_json::from_value(arr.first().cloned().context("empty colbert array")?)?;
            first.embedding
        } else if let Some(e) = val.get("embedding") {
            e.clone()
        } else {
            bail!("unexpected emb-colbert JSON shape: {}", val);
        };

        let mut matrix: Vec<Vec<f32>> = if emb_val
            .as_array()
            .and_then(|a| a.first())
            .map(|v| v.is_array())
            .unwrap_or(false)
        {
            serde_json::from_value(emb_val).context("failed to parse 2D ColBERT matrix")?
        } else {
            let single: Vec<f32> =
                serde_json::from_value(emb_val).context("failed to parse 1D embedding")?;
            vec![single]
        };

        // L2-normalize every token vector and drop zero-norm tokens.
        matrix.retain_mut(|tok| l2_normalize_in_place(tok));
        if matrix.is_empty() {
            bail!("emb-colbert produced zero valid token vectors");
        }
        Ok(matrix)
    }
}

pub fn strip_skiplist_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        let trimmed = word.trim_matches(|c: char| DEFAULT_SKIPLIST.contains(&c.to_string().as_str()));
        if !trimmed.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(trimmed);
        }
    }
    if out.is_empty() {
        text.trim().to_string()
    } else {
        out
    }
}
