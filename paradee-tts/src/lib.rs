//! paradee-tts: on-device English G2P (misaki-rs + Paradee data) and synthesis helpers.
//!
//! Parity target: paradee 1.3.1 Python (`paradee/g2p.py` `_EnglishFallback`
//! + `paradee/tts.py` `_chunks`/`_run`) driven by misaki 0.9.4. The lexicon
//! lookup order, digit-run handling, punctuation strip set and CTC decode
//! here are byte-for-byte equivalents of the Python originals where the
//! format is pinned.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Mutex;

use flate2::read::GzDecoder;
use misaki_rs::fallback::FallbackError;
use misaki_rs::{Fallback, G2P, Language};
use ort::{
    session::Session,
    value::Tensor,
};
use serde_json::Value as Json;

/// Load `data/g2p.json.gz` from the Paradee package: input/output token
/// maps and the English lexicon (and hi/fr/es tables, unused by EN).
pub struct ParadeeData {
    pub in_vocab: HashMap<String, u32>,
    pub out_vocab: Vec<String>,
    pub en_us: HashMap<String, String>,
    pub en_gb: HashMap<String, String>,
}

fn str_map_str(v: &Json) -> HashMap<String, String> {
    v.as_object()
        .map(|m| {
            m.iter()
                .filter_map(|(k, x)| x.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

impl ParadeeData {
    pub fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut dec = GzDecoder::new(&raw[..]);
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)
            .map_err(|e| format!("gunzip {path}: {e}"))?;
        let root: Json = serde_json::from_slice(&buf).map_err(|e| format!("parse {path}: {e}"))?;
        let vocab = root.get("vocab").ok_or("missing vocab")?;
        let in_list = vocab.get("in").ok_or("missing vocab.in")?.as_array().ok_or("vocab.in not array")?;
        let in_vocab: HashMap<String, u32> = in_list
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.as_str().map(|s| (s.to_string(), i as u32)))
            .collect();
        let out_list = vocab.get("out").ok_or("missing vocab.out")?.as_array().ok_or("vocab.out not array")?;
        let out_vocab: Vec<String> = out_list
            .iter()
            .map(|t| t.as_str().map(|s| s.to_string()).unwrap_or_default())
            .collect();
        let lex = root.get("lexicon").ok_or("missing lexicon")?;
        let en_us = lex
            .get("en-us")
            .and_then(|l| l.get("w"))
            .map(str_map_str)
            .unwrap_or_default();
        let en_gb = lex
            .get("en-gb")
            .and_then(|l| l.get("w"))
            .map(str_map_str)
            .unwrap_or_default();
        Ok(Self {
            in_vocab,
            out_vocab,
            en_us,
            en_gb,
        })
    }
}

/// Housekeeping state shared by the fallback: tokenizer vocab, CTC output
/// vocab, lexicon, the G2P model session, and the digit-run G2P. Owned by
/// the daemon; the fallback holds a shared reference to the data.
pub struct G2pModel {
    pub in_vocab: HashMap<String, u32>,
    pub out_vocab: Vec<String>,
    pub lexicon: HashMap<String, String>,
    pub lang: String, // "en-us" | "en-gb"
    pub session: Mutex<Session>,
}

impl G2pModel {
    pub fn new(
        env: &ort::environment::Environment,
        model_path: &str,
        data: &ParadeeData,
        british: bool,
        threads: usize,
    ) -> Result<Self, String> {
        let session = Session::builder(env)
            .map_err(|e| format!("builder: {e}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("intra: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("inter: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("load {model_path}: {e}"))?;
        let lexicon = if british {
            data.en_gb.clone()
        } else {
            data.en_us.clone()
        };
        Ok(Self {
            in_vocab: data.in_vocab.clone(),
            out_vocab: data.out_vocab.clone(),
            lexicon,
            lang: if british { "en-gb" } else { "en-us" }.to_string(),
            session: Mutex::new(session),
        })
    }

    /// Batch G2P model inference + CTC decode. `items` are
    /// (ctx_before, word, ctx_after) with ctx '#' for empty, matching
    /// `G2P.model` in the Python package.
    pub fn model(&self, items: &[(&str, &str, &str)]) -> Result<Vec<String>, String> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let ix = |tok: &str| -> i64 {
            self.in_vocab.get(tok).copied().unwrap_or(0) as i64
        };
        let unk = ix("<unk>");
        let s1 = ix("<s1>");
        let s2 = ix("<s2>");
        let lang_tok = ix(&format!("<{}>", self.lang));
        // Build rows: [lang, ctx_before, <s1>, word chars..., <s2>, ctx_after]
        let mut rows: Vec<Vec<i64>> = Vec::with_capacity(items.len());
        let mut max_len = 0usize;
        for (a, w, b) in items {
            let mut row = vec![lang_tok, ix(a), s1];
            for c in w.to_lowercase().chars().take(60) {
                row.push(self.in_vocab.get(&c.to_string()).copied().unwrap_or(unk as u32) as i64);
            }
            row.push(s2);
            row.push(ix(b));
            max_len = max_len.max(row.len());
            rows.push(row);
        }
        let n = rows.len();
        let t = max_len;
        let mut chars_flat = vec![0i64; n * t];
        let mut pad_flat = vec![true; n * t];
        for (r, row) in rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                chars_flat[r * t + c] = v;
                pad_flat[r * t + c] = false;
            }
        }
        let t_chars = Tensor::<i64>::from_array((vec![n as i64, t as i64], chars_flat))
            .map_err(|e| format!("tensor chars: {e}"))?;
        let pad = Tensor::<bool>::from_array((vec![n as i64, t as i64], pad_flat))
            .map_err(|e| format!("tensor pad: {e}"))?;
        let mut guard = self
            .session
            .lock()
            .map_err(|_| "g2p session poisoned".to_string())?;
        let outs = guard
            .run(ort::inputs!["chars" => t_chars, "pad" => pad])
            .map_err(|e| format!("g2p run: {e}"))?;
        let got = outs.get("best").ok_or("no 'best' output")?;
        let (shape, vals) = got
            .try_extract_tensor::<i64>()
            .map_err(|e| format!("extract best: {e}"))?;
        let oddims: &[i64] = shape;
        let t3 = *oddims.get(1).unwrap_or(&0) as usize;
        let mut result = Vec::with_capacity(n);
        for r in 0..n {
            let row = &vals[r * t3..(r + 1) * t3];
            let limit = (3 * rows[r].len()).min(row.len());
            let mut prev = 0i64;
            let mut s = String::new();
            for &k in &row[..limit] {
                if k != prev && k != 0 {
                    if let Some(tok) = self.out_vocab.get(k as usize) {
                        s.push_str(tok);
                    }
                }
                prev = k;
            }
            result.push(s);
        }
        Ok(result)
    }

    /// Lexicon hit, then model fallback, for one hyphen-stripped word.
    pub fn word_phonemes(&self, word: &str) -> Result<String, String> {
        if let Some(ph) = self.lexicon.get(word) {
            return Ok(ph.clone());
        }
        Ok(self
            .model(&[("#", word, "#")])?
            .into_iter()
            .next()
            .unwrap_or_default())
    }
}

/// `_strip` in paradee/g2p.py: trim chars whose Unicode category is
/// P/S/Z or in {\u200b, \u200c, \u200d, \ufeff}. Rust Std has no direct
/// Unicode category query; approximate with "not alphanumeric and not
/// whitespace" (covers ASCII punctuation, currency/math symbols and
/// quote/separator marks; slight over-trim for combining marks, which
/// do not appear in LLM replies).
fn punct(c: char) -> bool {
    !c.is_alphanumeric() && !c.is_whitespace()
}

fn strip_piece(piece: &str) -> &str {
    piece.trim_matches(|c: char| {
        matches!(c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}') || punct(c)
    })
}

fn take_runs(core: &str) -> Vec<(bool, &str)> {
    // re.findall(r"\d+|\D+", core): numeric runs flip is_digit.
    let mut out = Vec::new();
    let mut chars = core.char_indices();
    let mut start: Option<usize> = None;
    let mut cur_digit: Option<bool> = None;
    for (i, c) in chars.by_ref() {
        let d = c.is_numeric() || c.is_ascii_digit();
        match cur_digit {
            None => {
                start = Some(i);
                cur_digit = Some(d);
            }
            Some(prev) if prev != d => {
                let s = start.unwrap();
                out.push((prev, &core[s..i]));
                start = Some(i);
                cur_digit = Some(d);
            }
            _ => {}
        }
    }
    if let (Some(s), Some(d)) = (start, cur_digit) {
        out.push((d, &core[s..]));
    }
    out
}

/// Port of `_EnglishFallback.__call__` (single-token path; misaki-rs calls
/// the fallback with the token's raw text, which may itself be a merged
/// subtoken group — whitespace-split exactly like Python).
pub struct ParadeeFallback {
    model: std::sync::Arc<G2pModel>,
    /// Digit-run G2P: misaki with fallback=None, unk=''.
    plain: G2P,
}

impl ParadeeFallback {
    pub fn new(model: std::sync::Arc<G2pModel>, british: bool) -> Self {
        let mut plain = G2P::new(if british {
            Language::EnglishGB
        } else {
            Language::EnglishUS
        });
        plain.unk = String::new();
        Self { model, plain }
    }

    fn phonemize_piece(&self, piece: &str) -> Result<Option<String>, String> {
        let core = strip_piece(piece);
        if core.is_empty() || !core.chars().any(|c| c.is_alphanumeric()) {
            return Ok(None);
        }
        let lead_len = piece.len() - piece.trim_start_matches(|c: char| {
            matches!(c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}') || punct(c)
        }).len();
        let mut said: Vec<String> = Vec::new();
        for (digit, run) in take_runs(core) {
            if digit {
                let (ph, _) = self
                    .plain
                    .g2p(run)
                    .map_err(|e| format!("digit g2p {run:?}: {e}"))?;
                said.push(ph);
            } else {
                let part = run.trim_matches(|c| matches!(c, '-' | '.' | ',' | '/' | ':' | '\''));
                if part.chars().any(|c| c.is_alphanumeric()) {
                    said.push(self.model.word_phonemes(part)?);
                }
            }
        }
        let pre = &piece[..lead_len];
        let core_start = lead_len;
        let core_end = core_start + core.len();
        let post = if core_end <= piece.len() {
            &piece[core_end..]
        } else {
            ""
        };
        Ok(Some(format!("{pre}{post_mid}{post}", post_mid = said.join(" "))))
    }
}

impl Fallback for ParadeeFallback {
    fn phonemize(&self, word: &str) -> Result<String, FallbackError> {
        let mut out: Vec<String> = Vec::new();
        for piece in word.split_whitespace() {
            let said = self
                .phonemize_piece(piece)
                .map_err(|_| FallbackError::NoPhonemes {
                    word: word.to_string(),
                })?
                .unwrap_or_default();
            out.push(said);
        }
        Ok(out.join(" "))
    }
}

/// Full English G2P for a sentence: misaki lexicon/currency/numbers plus
/// the Paradee fallback on OOV tokens. Returns phoneme string.
pub fn phonemize(model: std::sync::Arc<G2pModel>, british: bool, text: &str) -> Result<String, String> {
    let g = EnglishG2p::new(model, british);
    g.phonemize(text)
}

/// Resident English G2P engine: the misaki lexicon+rules and the Paradee
/// fallback are built ONCE (constructing G2P parses the 90k-entry lexicon,
/// costs hundreds of ms on-device) and reused for every sentence.
pub struct EnglishG2p {
    g2p: G2P,
}

impl EnglishG2p {
    pub fn new(model: std::sync::Arc<G2pModel>, british: bool) -> Self {
        let fb = ParadeeFallback::new(model, british);
        let mut g2p = G2P::with_fallback(
            if british {
                Language::EnglishGB
            } else {
                Language::EnglishUS
            },
            Some(Box::new(fb)),
        );
        g2p.unk = String::new();
        Self { g2p }
    }

    pub fn phonemize(&self, text: &str) -> Result<String, String> {
        let (ph, _) = self.g2p.g2p(text).map_err(|e| format!("phonemize: {e}"))?;
        Ok(ph)
    }
}

/// Load `config.json` and return the spark char->id vocabulary.
pub fn load_vocab(config_path: &str) -> Result<HashMap<char, i64>, String> {
    let raw = std::fs::read_to_string(config_path).map_err(|e| format!("read {config_path}: {e}"))?;
    let cfg: Json = serde_json::from_str(&raw).map_err(|e| format!("parse {config_path}: {e}"))?;
    let vocab = cfg.get("vocab").ok_or("no vocab in config")?;
    let mut map = HashMap::new();
    if let Some(obj) = vocab.as_object() {
        for (k, v) in obj {
            let id = v.as_i64().ok_or("vocab id not int")?;
            let mut it = k.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => { map.insert(c, id); }
                _ => return Err(format!("vocab key not single char: {k:?}")),
            }
        }
    }
    Ok(map)
}

/// `Paradee._chunks`: sentence split + MAX_PHONEMES(510) char-window cut.
pub fn chunk_phonemes(text: &str, phoneme: impl Fn(&str) -> Result<String, String>) -> Result<Vec<String>, String> {
    let mut chunks = Vec::new();
    for sent in split_sentences(text) {
        let ps = phoneme(&sent)?;
        if ps.is_empty() {
            continue;
        }
        let mut ps = ps;
        loop {
            let chars: Vec<char> = ps.chars().collect();
            if chars.len() <= 510 {
                break;
            }
            let cut_char = chars[..510].iter().rposition(|&c| c == ' ').unwrap_or(510);
            chunks.push(chars[..cut_char].iter().collect::<String>());
            let rest: String = chars[cut_char..].iter().collect();
            ps = rest.trim_start().to_string();
        }
        if !ps.is_empty() {
            chunks.push(ps);
        }
    }
    Ok(chunks)
}

/// Sentence split equivalent to `(?<=[.!?\u2026])\s+|(?<=[\u0964\u0965])\s*|\n+`
/// on text.strip(), keeping pieces whose Python .strip() is truthy.
pub fn split_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = trimmed.as_bytes();
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let (bi, c) = chars[i];
        let boundary: Option<usize> = if c == '\n' {
            Some(0)
        } else if matches!(c, '.' | '!' | '?' | '\u{2026}') {
            let next = chars.get(i + 1).map(|x| x.1);
            if next.is_some_and(|n| n.is_whitespace()) {
                Some(1)
            } else {
                None
            }
        } else if matches!(c, '\u{964}' | '\u{965}') {
            Some(0)
        } else {
            None
        };
        if let Some(_rule) = boundary {
            // end of sentence = end of char i (index bi + len(c)).
            let end = bi + c.len_utf8();
            let piece = &trimmed[start..end];
            if !piece.trim().is_empty() {
                out.push(piece.to_string());
            }
            // skip the whitespace run (Python regex \s+ consumed after [.!?]);
            // for Darga rules the ws is consumed by \s* too.
            let mut j = i + 1;
            while j < chars.len() && (chars[j].1.is_whitespace()) {
                j += 1;
            }
            if j < chars.len() {
                start = chars[j].0;
                i = j;
                continue;
            } else {
                start = trimmed.len();
                i = chars.len();
                continue;
            }
        }
        i += 1;
    }
    if start < trimmed.len() {
        let piece = &trimmed[start..];
        if !piece.trim().is_empty() {
            out.push(piece.to_string());
        }
    }
    let _ = bytes;
    out
}

/// Build input ids for one chunk: [0] + map each known char (cap 510) + [0].
pub fn chunk_ids(ps: &str, vocab: &HashMap<char, i64>) -> Vec<i64> {
    let mut ids = vec![0i64];
    for c in ps.chars() {
        if ids.len() - 1 >= 510 {
            break;
        }
        if let Some(&id) = vocab.get(&c) {
            ids.push(id);
        }
    }
    ids.push(0);
    ids
}
