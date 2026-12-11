use crate::config::RecallConfig;

/// L2-normalize a slice in place. Returns false if norm is zero.
pub fn l2_normalize_in_place(v: &mut [f32]) -> bool {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq <= 1e-12 {
        return false;
    }
    let inv = norm_sq.sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Return a newly allocated L2-normalized copy.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize_in_place(&mut out);
    out
}

/// Cosine similarity between two vectors (safe for non-normalized inputs too).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Logistic sigmoid $\sigma(x) = 1 / (1 + e^{-x})$.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exponential recency decay $e^{-\lambda \Delta t}$ where `delta_days` >= 0.
#[inline]
pub fn recency_decay(delta_days: f32, lambda: f32) -> f32 {
    (-lambda * delta_days.max(0.0)).exp()
}

/// Utility decay update: $u \leftarrow \gamma u + \Delta u$ (spec: `0.92 * u + 0.25`).
#[inline]
pub fn update_utility(current: f32, decay: f32, delta: f32) -> f32 {
    decay * current + delta
}

/// Final composite Deep Track score (spec §5.3):
/// Score(i) = 0.65 * MaxSim_norm(i) + 0.15 * Hybrid_norm(i) + 0.12 * sigmoid(utility_i)
///            + 0.08 * exp(-lambda * delta_days) + spreading_bonus
#[inline]
pub fn composite_score(
    maxsim_norm: f32,
    hybrid_norm: f32,
    utility: f32,
    delta_days: f32,
    spreading_bonus: f32,
    cfg: &RecallConfig,
) -> f32 {
    cfg.weight_maxsim * maxsim_norm
        + cfg.weight_hybrid * hybrid_norm
        + cfg.weight_utility * sigmoid(utility)
        + cfg.weight_recency * recency_decay(delta_days, cfg.recency_lambda)
        + spreading_bonus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_and_cosine() {
        let a = l2_normalize(&[3.0, 4.0]);
        assert!((a[0] - 0.6).abs() < 1e-6);
        assert!((a[1] - 0.8).abs() < 1e-6);
        assert!((cosine_similarity(&a, &[6.0, 8.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_utility_and_composite() {
        let u1 = update_utility(1.0, 0.92, 0.25);
        assert!((u1 - 1.17).abs() < 1e-6);
        let cfg = RecallConfig::default();
        let s = composite_score(1.0, 1.0, 0.0, 0.0, 0.15, &cfg);
        // 0.65 + 0.15 + 0.12*0.5 + 0.08*1.0 + 0.15 = 1.09
        assert!((s - 1.09).abs() < 1e-5);
    }
}
