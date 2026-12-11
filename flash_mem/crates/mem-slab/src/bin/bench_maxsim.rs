use anyhow::Result;
use mem_slab::ColbertSlab;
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

fn main() -> Result<()> {
    let dim = 128usize;
    let n_docs = 100usize;
    let n_score = 20usize;
    let doc_tokens = 24usize;
    let query_tokens = 16usize;
    let iters = 50usize;

    let path = std::env::temp_dir().join(format!("flashmem_bench_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&path);

    let slab = ColbertSlab::open(&path, dim as u16)?;
    let mut offsets = Vec::with_capacity(n_docs);
    for d in 0..n_docs {
        let mat: Vec<Vec<f32>> = (0..doc_tokens)
            .map(|t| unit_vec(dim, d * 100 + t))
            .collect();
        let span = slab.append_matrix(&mat)?;
        offsets.push(span.offset);
    }

    let query: Vec<Vec<f32>> = (0..query_tokens).map(|t| unit_vec(dim, t)).collect();
    let reader = slab.snapshot().expect("mmap snapshot");
    let target_offsets = &offsets[..n_score];

    // Warmup
    let _ = reader.maxsim_batch(&query, target_offsets);

    let mut times_ms = Vec::with_capacity(iters);
    let mut top_score = 0.0_f32;
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = reader.maxsim_batch(&query, target_offsets);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        top_score = res[0].as_ref().copied().unwrap_or(0.0);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = times_ms[iters / 2];
    let p95 = times_ms[(iters * 95) / 100];
    let min = times_ms[0];

    println!(
        "bench_maxsim (arch={}, docs={}, scored={}, q_toks={}, d_toks={}, dim={}): min={:.3}ms p50={:.3}ms p95={:.3}ms top_score={:.4}",
        std::env::consts::ARCH,
        n_docs,
        n_score,
        query_tokens,
        doc_tokens,
        dim,
        min,
        p50,
        p95,
        top_score
    );

    let _ = std::fs::remove_file(&path);
    assert!(p50 < 2.0, "M1 pass criterion failed: p50={:.3}ms >= 2.0ms", p50);
    Ok(())
}
