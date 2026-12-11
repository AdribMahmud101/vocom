use anyhow::{bail, Context, Result};
use half::f16;
use memmap2::Mmap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub const SLAB_MAGIC: &[u8; 4] = b"JCS1";
pub const SLAB_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 16;

/// Location of a cached token matrix inside `colbert_slab.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabSpan {
    pub offset: u64,
    pub tokens: u16,
}

/// Append-only memory-mapped binary slab storing pre-L2-normalized `f16` ColBERT token matrices.
///
/// Layout (spec §4.2):
/// - `[0..16]`: Magic `"JCS1"` (4B), Version `u16` (2B), Dim `u16` (2B), Reserved (8B)
/// - `@offset`: `token_count: u16` (2B LE), payload `[f16; token_count * dim]` (LE)
pub struct ColbertSlab {
    path: PathBuf,
    dim: u16,
    mmap: RwLock<Option<Arc<Mmap>>>,
    write_lock: std::sync::Mutex<()>,
}

impl ColbertSlab {
    /// Open or create `colbert_slab.bin` with the given per-token embedding dimension.
    pub fn open(path: impl AsRef<Path>, dim: u16) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create slab dir {}", parent.display()))?;
            }
        }

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)
            .with_context(|| format!("failed to open slab file {}", path.display()))?;

        let len = file.metadata()?.len();
        let effective_dim = if len == 0 {
            let mut header = [0u8; HEADER_SIZE];
            header[0..4].copy_from_slice(SLAB_MAGIC);
            header[4..6].copy_from_slice(&SLAB_VERSION.to_le_bytes());
            header[6..8].copy_from_slice(&dim.to_le_bytes());
            file.write_all(&header)?;
            file.flush()?;
            dim
        } else {
            if len < HEADER_SIZE as u64 {
                bail!("corrupt slab file {}: size {} < {}", path.display(), len, HEADER_SIZE);
            }
            let mut header = [0u8; HEADER_SIZE];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut header)?;
            if &header[0..4] != SLAB_MAGIC {
                bail!("invalid slab magic in {}", path.display());
            }
            let ver = u16::from_le_bytes([header[4], header[5]]);
            if ver != SLAB_VERSION {
                bail!("unsupported slab version {} in {}", ver, path.display());
            }
            let file_dim = u16::from_le_bytes([header[6], header[7]]);
            if dim != 0 && file_dim != dim {
                bail!(
                    "slab dimension mismatch in {}: file has {}, config requested {}",
                    path.display(),
                    file_dim,
                    dim
                );
            }
            file_dim
        };

        let mmap = Self::map_file(&path)?;
        Ok(Self {
            path,
            dim: effective_dim,
            mmap: RwLock::new(mmap),
            write_lock: std::sync::Mutex::new(()),
        })
    }

    pub fn dim(&self) -> u16 {
        self.dim
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn map_file(path: &Path) -> Result<Option<Arc<Mmap>>> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        if len == 0 {
            return Ok(None);
        }
        // SAFETY: file is only ever appended to; readers check offset+len bounds against mmap.len().
        let m = unsafe { Mmap::map(&f)? };
        Ok(Some(Arc::new(m)))
    }

    /// Append a token matrix (`tokens[t]` of length `dim`, pre-L2-normalized `f32`),
    /// quantized to `f16` in little-endian, and refresh the read-only `mmap`.
    pub fn append_matrix(&self, tokens: &[Vec<f32>]) -> Result<SlabSpan> {
        let dim = self.dim as usize;
        if tokens.is_empty() {
            bail!("cannot append empty ColBERT token matrix");
        }
        if tokens.len() > u16::MAX as usize {
            bail!("token matrix too large: {} tokens", tokens.len());
        }
        for (i, tok) in tokens.iter().enumerate() {
            if tok.len() != dim {
                bail!("token {} dim mismatch: expected {}, got {}", i, dim, tok.len());
            }
        }

        let _guard = self.write_lock.lock().expect("slab write_lock poisoned");
        let mut file = OpenOptions::new().read(true).append(true).open(&self.path)?;
        let offset = file.seek(SeekFrom::End(0))?;

        let token_count = tokens.len() as u16;
        let payload_bytes = 2 + (tokens.len() * dim * 2);
        let mut buf = Vec::with_capacity(payload_bytes);
        buf.extend_from_slice(&token_count.to_le_bytes());
        for tok in tokens {
            for &val in tok {
                let h = f16::from_f32(val);
                buf.extend_from_slice(&h.to_le_bytes());
            }
        }

        file.write_all(&buf)?;
        file.flush()?;

        // Remap read-only view so concurrent readers immediately see the appended span.
        let new_map = Self::map_file(&self.path)?;
        if let Ok(mut w) = self.mmap.write() {
            *w = new_map;
        }

        Ok(SlabSpan { offset, tokens: token_count })
    }

    /// Snapshot current read-only mmap handle for zero-copy scoring across a batch of candidates.
    pub fn snapshot(&self) -> Option<SlabReader> {
        let guard = self.mmap.read().ok()?;
        let mmap = guard.as_ref()?.clone();
        Some(SlabReader { mmap, dim: self.dim as usize })
    }

    /// Convenience helper to score a single document span against query matrix `Q`.
    pub fn maxsim_at(&self, query: &[Vec<f32>], offset: u64) -> Result<f32> {
        let reader = self.snapshot().context("slab mmap not initialized")?;
        reader.maxsim_at(query, offset)
    }
}

/// Zero-copy read handle over a consistent `mmap` snapshot of `colbert_slab.bin`.
pub struct SlabReader {
    mmap: Arc<Mmap>,
    dim: usize,
}

impl SlabReader {
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return raw `f16` slice bytes and token count at `offset`.
    #[inline]
    fn record_bytes(&self, offset: u64) -> Result<(usize, &[u8])> {
        let off = offset as usize;
        if off < HEADER_SIZE || off + 2 > self.mmap.len() {
            bail!("slab offset {} out of bounds (len={})", off, self.mmap.len());
        }
        let n_tokens = u16::from_le_bytes([self.mmap[off], self.mmap[off + 1]]) as usize;
        let data_start = off + 2;
        let data_len = n_tokens * self.dim * 2;
        let data_end = data_start + data_len;
        if data_end > self.mmap.len() {
            bail!(
                "slab record at {} truncated (need {}, len={})",
                off,
                data_end,
                self.mmap.len()
            );
        }
        Ok((n_tokens, &self.mmap[data_start..data_end]))
    }

    /// Compute ColBERT MaxSim:
    /// $\text{MaxSim}(Q, D) = \frac{1}{|Q|} \sum_{j=1}^{|Q|} \max_{k=1}^{|D|} (Q_j \cdot D_k)$
    ///
    /// Uses ARM64 NEON when compiled for `aarch64` and a tight auto-vectorizable scalar loop elsewhere.
    pub fn maxsim_at(&self, query: &[Vec<f32>], offset: u64) -> Result<f32> {
        if query.is_empty() {
            return Ok(0.0);
        }
        let (n_doc, bytes) = self.record_bytes(offset)?;
        if n_doc == 0 {
            return Ok(0.0);
        }
        let dim = self.dim;
        // Safety: bytes has length n_doc * dim * 2. Convert to &[u16] unaligned-safe.
        let mut total = 0.0_f32;
        let stride_bytes = dim * 2;

        // Decode doc f16 matrix once into stack/reused f32 buffer for cache-friendly multi-query dot products.
        // For typical doc length (16..96 tokens) and dim=128, this is only 8..48 KB (fits in L1/L2 cache!).
        let mut doc_f32 = vec![0.0_f32; n_doc * dim];
        decode_f16_le_to_f32(bytes, &mut doc_f32);

        for q in query {
            if q.len() != dim {
                bail!("query token dim {} != slab dim {}", q.len(), dim);
            }
            let mut best = f32::NEG_INFINITY;
            for k in 0..n_doc {
                let d_slice = &doc_f32[k * dim..(k + 1) * dim];
                let dot = dot_f32(q, d_slice);
                if dot > best {
                    best = dot;
                }
            }
            if best.is_finite() {
                total += best;
            }
        }
        let _ = stride_bytes;
        Ok(total / (query.len() as f32))
    }

    /// Score a batch of candidate offsets against the same query matrix `Q`.
    pub fn maxsim_batch(&self, query: &[Vec<f32>], offsets: &[u64]) -> Vec<Result<f32>> {
        offsets.iter().map(|&off| self.maxsim_at(query, off)).collect()
    }
}

#[inline]
fn decode_f16_le_to_f32(src_bytes: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src_bytes.len(), dst.len() * 2);
    for (chunk, out) in src_bytes.chunks_exact(2).zip(dst.iter_mut()) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        *out = f16::from_bits(bits).to_f32();
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let len = a.len();
    let mut i = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        while i + 8 <= len {
            let va0 = vld1q_f32(a.as_ptr().add(i));
            let vb0 = vld1q_f32(b.as_ptr().add(i));
            let va1 = vld1q_f32(a.as_ptr().add(i + 4));
            let vb1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        let mut acc = vaddq_f32(acc0, acc1);
        while i + 4 <= len {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            acc = vfmaq_f32(acc, va, vb);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < len {
            sum += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0_f32;
    let mut sum1 = 0.0_f32;
    let mut sum2 = 0.0_f32;
    let mut sum3 = 0.0_f32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        sum0 += ca[0] * cb[0];
        sum1 += ca[1] * cb[1];
        sum2 += ca[2] * cb[2];
        sum3 += ca[3] * cb[3];
    }
    let mut total = (sum0 + sum1) + (sum2 + sum3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total += x * y;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn unit_vec(dim: usize, seed: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim)
            .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 48.0)
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        v
    }

    #[test]
    fn test_slab_roundtrip_and_maxsim_speed() {
        let path = std::env::temp_dir().join(format!("flashmem_slab_test_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let dim = 128usize;
        let slab = ColbertSlab::open(&path, dim as u16).unwrap();

        let mut offsets = Vec::new();
        for doc_idx in 0..20 {
            let doc: Vec<Vec<f32>> = (0..24).map(|t| unit_vec(dim, doc_idx * 100 + t)).collect();
            let span = slab.append_matrix(&doc).unwrap();
            assert_eq!(span.tokens, 24);
            offsets.push(span.offset);
        }

        // Exact self-match should be ~1.0
        let q_exact: Vec<Vec<f32>> = (0..16).map(|t| unit_vec(dim, t)).collect();
        let reader = slab.snapshot().unwrap();
        let s0 = reader.maxsim_at(&q_exact, offsets[0]).unwrap();
        assert!((s0 - 1.0).abs() < 1e-2, "expected ~1.0, got {}", s0);

        let t0 = Instant::now();
        let scores = reader.maxsim_batch(&q_exact, &offsets);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(scores.len(), 20);
        assert!(scores.iter().all(|r| r.is_ok()));
        println!("20-doc f16 MaxSim elapsed: {:.3} ms", elapsed_ms);

        let _ = std::fs::remove_file(&path);
    }
}
