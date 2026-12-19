//! Training-free Stage-3 corpus reranking primitives:
//! 1. **Cross-Edition Multi-Book Consensus** (default Stage 3, zero query drift)
//! 2. **$\alpha$-Weighted Query Expansion ($\alpha$-QE)** (Radenović et al., TPAMI 2019; opt-in)
//! 3. **$k$-Reciprocal Encoding & Generalized Jaccard Reranking** (Zhong et al., CVPR 2017; opt-in)
//!
//! Operates directly on the Top-$M$ (`M <= 300`) reranked candidate pool with zero model weights
//! or corpus supervision.

use crate::topo::{dot_f32, l2_normalize_in_place};
use std::collections::HashMap;

/// Default weight for Stage 3 Cross-Edition Multi-Book Consensus log-diminishing boost.
pub const DEFAULT_CONSENSUS_WEIGHT: f32 = 0.055;
/// Default Empirical-Bayes reference book count `k_ref` for frequency-fair multi-book consensus.
pub const DEFAULT_CONSENSUS_K_REF: f32 = 8.0;
/// Default top-`k` neighbors averaged in $\alpha$-QE.
pub const DEFAULT_QE_K: usize = 5;
/// Default power exponent $\alpha$ in $\alpha$-QE.
pub const DEFAULT_QE_ALPHA: f32 = 3.0;
/// Default reciprocal neighborhood size $k_1$ in $k$-reciprocal reranking.
pub const DEFAULT_KREC_K1: usize = 16;
/// Default local query expansion size $k_2$ in $k$-reciprocal reranking.
pub const DEFAULT_KREC_K2: usize = 5;
/// Default Gaussian kernel temperature $\tau$ for reciprocal weights.
pub const DEFAULT_KREC_TEMP: f32 = 0.15;

/// Perform $\alpha$-Weighted Query Expansion ($\alpha$-QE) over a pool of `M` unit-L2 candidate
/// vectors stored contiguously in `cand_vecs` (`M * dim` floats).
///
/// Forms:
/// $$q' = \mathrm{normalize}\!\left(q + \sum_{i \in \mathrm{Top}\text{-}k_{\mathrm{qe}}} \max(0, s_i)^\alpha \, g_i\right)$$
/// and returns `(q', s_qe)` where `s_qe[i] = dot(q', g_i)` for every `i in 0..M`.
pub fn alpha_qe_rerank(
    query_vec: &[f32],
    cand_vecs: &[f32],
    dim: usize,
    coarse_sims: &[f32],
    k_qe: usize,
    alpha: f32,
) -> (Vec<f32>, Vec<f32>) {
    let m = coarse_sims.len();
    if m == 0 || dim == 0 || query_vec.len() != dim || cand_vecs.len() != m * dim {
        return (query_vec.to_vec(), vec![0.0; m]);
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| coarse_sims[b].total_cmp(&coarse_sims[a]).then_with(|| a.cmp(&b)));

    let mut q_exp = query_vec.to_vec();
    let k_eff = k_qe.min(m);
    for &idx in &order[..k_eff] {
        let s = coarse_sims[idx].max(0.0);
        if s <= 0.0 {
            continue;
        }
        let w = s.powf(alpha);
        let g = &cand_vecs[idx * dim..(idx + 1) * dim];
        for (qd, &gd) in q_exp.iter_mut().zip(g.iter()) {
            *qd += w * gd;
        }
    }
    l2_normalize_in_place(&mut q_exp);

    let mut s_qe = Vec::with_capacity(m);
    for i in 0..m {
        let g = &cand_vecs[i * dim..(i + 1) * dim];
        s_qe.push(dot_f32(&q_exp, g).clamp(-1.0, 1.0));
    }
    (q_exp, s_qe)
}

/// Compute $k$-Reciprocal Generalized Jaccard similarities $S_J(q, g_i) \in [0, 1]$
/// (Zhong et al., CVPR 2017) over `{q_vec} ∪ cand_vecs` where `cand_vecs` holds `M` unit-L2
/// vectors stored contiguously (`M * dim` floats).
///
/// Steps:
/// 1. Build the `(M + 1) × (M + 1)` pairwise cosine similarity matrix (`node 0 = query`).
/// 2. Compute $k_1$-reciprocal sets $R(p, k_1)$ and expand with $R(r, \mathrm{round}(k_1/2))$
///    whenever $|R(p, k_1) \cap R(r, k_1/2)| \ge \tfrac{2}{3} |R(r, k_1/2)|$.
/// 3. Encode each node $p$ with Gaussian kernel weights $V(p, j) = \exp(-(1 - \mathrm{sim}(p, j)) / \text{temp})$
///    on $R^*(p)$, apply local query expansion averaging over top-$k_2$ neighbors, and compute
///    the generalized Jaccard similarity $S_J(0, i)$ for every candidate $i \in \{1..M\}$.
pub fn k_reciprocal_jaccard_scores(
    q_vec: &[f32],
    cand_vecs: &[f32],
    dim: usize,
    k1: usize,
    k2: usize,
    temp: f32,
) -> Vec<f32> {
    if dim == 0 || q_vec.len() != dim || cand_vecs.len() % dim != 0 {
        return Vec::new();
    }
    let m = cand_vecs.len() / dim;
    if m == 0 {
        return Vec::new();
    }
    let n = m + 1;
    let temp = temp.max(1e-3);

    // Pack all N = M + 1 vectors into one contiguous slice (node 0 = query)
    let mut all_vecs = Vec::with_capacity(n * dim);
    all_vecs.extend_from_slice(q_vec);
    all_vecs.extend_from_slice(cand_vecs);

    // 1. Symmetric (M+1) x (M+1) pairwise cosine similarity matrix
    let mut sim = vec![0.0f32; n * n];
    for i in 0..n {
        sim[i * n + i] = 1.0;
        let vi = &all_vecs[i * dim..(i + 1) * dim];
        for j in (i + 1)..n {
            let vj = &all_vecs[j * dim..(j + 1) * dim];
            let s = dot_f32(vi, vj).clamp(-1.0, 1.0);
            sim[i * n + j] = s;
            sim[j * n + i] = s;
        }
    }

    // 2. Per-node ranked neighbor lists and O(1) top-k membership bit tables
    let k1_eff = (k1 + 1).min(n);
    let k1_half = (((k1 as f32) * 0.5).round() as usize).max(2);
    let k1_half_eff = (k1_half + 1).min(n);
    let k2_eff = k2.clamp(1, n);

    let mut ranked: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut in_k1 = vec![0u8; n * n];
    let mut in_k1_half = vec![0u8; n * n];

    for p in 0..n {
        let mut order: Vec<usize> = (0..n).collect();
        let row = &sim[p * n..(p + 1) * n];
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        for &nb in &order[..k1_eff] {
            in_k1[p * n + nb] = 1;
        }
        for &nb in &order[..k1_half_eff] {
            in_k1_half[p * n + nb] = 1;
        }
        ranked.push(order);
    }

    // Compute R(p, k1) and R(p, k1/2)
    let mut recip_k1: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut recip_half: Vec<Vec<usize>> = Vec::with_capacity(n);
    for p in 0..n {
        let mut r1 = Vec::with_capacity(k1_eff);
        for &nb in &ranked[p][..k1_eff] {
            if in_k1[nb * n + p] != 0 {
                r1.push(nb);
            }
        }
        recip_k1.push(r1);

        let mut rh = Vec::with_capacity(k1_half_eff);
        for &nb in &ranked[p][..k1_half_eff] {
            if in_k1_half[nb * n + p] != 0 {
                rh.push(nb);
            }
        }
        recip_half.push(rh);
    }

    // 3. Expand R(p, k1) -> R*(p) and populate dense Gaussian kernel weight matrix V (N x N)
    let mut v_mat = vec![0.0f32; n * n];
    let mut in_base = vec![0u8; n];
    let mut in_star = vec![0u8; n];
    let mut star_list: Vec<usize> = Vec::with_capacity(k1_eff * 2);

    for p in 0..n {
        for &x in &recip_k1[p] {
            in_base[x] = 1;
            in_star[x] = 1;
            star_list.push(x);
        }

        for &r in &recip_k1[p] {
            let rh = &recip_half[r];
            if rh.is_empty() {
                continue;
            }
            let mut overlap = 0usize;
            for &x in rh {
                if in_base[x] != 0 {
                    overlap += 1;
                }
            }
            if overlap * 3 >= 2 * rh.len() {
                for &x in rh {
                    if in_star[x] == 0 {
                        in_star[x] = 1;
                        star_list.push(x);
                    }
                }
            }
        }

        let sim_row = &sim[p * n..(p + 1) * n];
        let v_row = &mut v_mat[p * n..(p + 1) * n];
        for &j in &star_list {
            let dist = (1.0 - sim_row[j]).max(0.0);
            v_row[j] = (-dist / temp).exp();
        }

        // Clear scratch marks
        for &x in &recip_k1[p] {
            in_base[x] = 0;
        }
        for &x in &star_list {
            in_star[x] = 0;
        }
        star_list.clear();
    }

    // 4. Local Query Expansion (LQE) over top-k2 neighbors
    let inv_k2 = 1.0 / k2_eff as f32;
    let mut v_qe = vec![0.0f32; n * n];
    for p in 0..n {
        let dst = &mut v_qe[p * n..(p + 1) * n];
        for &nb in &ranked[p][..k2_eff] {
            let src = &v_mat[nb * n..(nb + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
        for d in dst.iter_mut() {
            *d *= inv_k2;
        }
    }

    // 5. Generalized Jaccard similarity S_J(0, i) for i in 1..=M
    let q_row = &v_qe[0..n];
    let mut jaccard = Vec::with_capacity(m);
    for i in 1..n {
        let g_row = &v_qe[i * n..(i + 1) * n];
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (&qv, &gv) in q_row.iter().zip(g_row.iter()) {
            num += qv.min(gv);
            den += qv.max(gv);
        }
        let s = if den > 1e-12 {
            (num / den).clamp(0.0, 1.0)
        } else {
            0.0
        };
        jaccard.push(s);
    }

    jaccard
}

/// Apply Stage 3 **Cross-Edition Multi-Book Consensus** over a Top-`M` Stage-2 reranked pool.
///
/// 1. Computes pool mean $\mu$ and standard deviation $\sigma = \max(\mathrm{std}, 0.02)$ of
///    `stage2_scores`.
/// 2. Groups candidates by `(codepoint, book_id)` taking the **maximum** `s_stage2` per distinct
///    pair so duplicate scans inside the same book never double-count.
/// 3. For each candidate `i` with `(codepoint = u, book_id = b*)`, sums corroborating z-excess
///    strictly from **other distinct books** `b != b*`:
///    `excess = sum_{b != b*} ((s_{u,b} - mu) / sigma - 0.5).max(0.0)`.
/// 4. Returns `(final_scores, boosts)` where:
///    `boost[i] = consensus_weight * (1.0 + excess).ln()`,
///    `final_scores[i] = stage2_scores[i] + boost[i]`.
pub fn apply_multibook_consensus(
    codepoints: &[u32],
    book_ids: &[u16],
    stage2_scores: &[f32],
    consensus_weight: f32,
) -> (Vec<f32>, Vec<f32>) {
    let m = stage2_scores.len();
    if m == 0
        || codepoints.len() != m
        || book_ids.len() != m
        || !consensus_weight.is_finite()
        || consensus_weight <= 0.0
    {
        return (stage2_scores.to_vec(), vec![0.0f32; m]);
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &s in stage2_scores {
        let sf = s as f64;
        sum += sf;
        sum_sq += sf * sf;
    }
    let nf = m as f64;
    let mu_f64 = sum / nf;
    let var = (sum_sq / nf - mu_f64 * mu_f64).max(0.0);
    let mu = mu_f64 as f32;
    let sigma = (var.sqrt() as f32).max(0.02);

    // Take maximum s_stage2 per distinct (codepoint, book_id) pair
    let mut max_per_cp_book: HashMap<(u32, u16), f32> = HashMap::with_capacity(m);
    for i in 0..m {
        let key = (codepoints[i], book_ids[i]);
        let s = stage2_scores[i];
        max_per_cp_book
            .entry(key)
            .and_modify(|prev| {
                if s > *prev {
                    *prev = s;
                }
            })
            .or_insert(s);
    }

    // Group per-book positive z-excess by codepoint
    let mut by_cp: HashMap<u32, Vec<(u16, f32)>> = HashMap::with_capacity(max_per_cp_book.len());
    for ((cp, bid), s_max) in max_per_cp_book {
        let z_ex = ((s_max - mu) / sigma - 0.5).max(0.0);
        if z_ex > 0.0 {
            by_cp.entry(cp).or_default().push((bid, z_ex));
        }
    }

    let mut final_scores = Vec::with_capacity(m);
    let mut boosts = Vec::with_capacity(m);
    for i in 0..m {
        let cp = codepoints[i];
        let b_star = book_ids[i];
        let mut excess = 0.0f32;
        if let Some(book_entries) = by_cp.get(&cp) {
            for &(b, z_ex) in book_entries {
                if b != b_star {
                    excess += z_ex;
                }
            }
        }
        let boost = if excess > 0.0 {
            consensus_weight * (1.0 + excess).ln()
        } else {
            0.0
        };
        boosts.push(boost);
        final_scores.push(stage2_scores[i] + boost);
    }

    (final_scores, boosts)
}

/// Apply Stage 3 **Frequency-Fair Empirical-Bayes Multi-Book Consensus** over a Top-`M` Stage-2
/// reranked pool.
///
/// Unlike raw [`apply_multibook_consensus`], which sums corroborating z-excess across all other
/// books without normalizing for corpus headword frequency (giving 30–39-book common characters a
/// structural advantage over rare 2–3-book characters), this Empirical-Bayes estimator scales raw
/// corroborating excess `E` by:
///
/// `eb_scale = sqrt(k_ref / (k_ref + n_other_total))`
///
/// where `n_other_total = total_books_by_cp[cp].saturating_sub(1)`, and adds a calibrated
/// support-rate bonus `0.5 * support_rate * eb_scale * min(mean_z, 2.5)` when a low-frequency
/// headword achieves strong corroboration coverage across its attested editions.
///
/// Invariants preserved:
/// - 1-book headwords and isolated distractors (`excess == 0`) still receive **zero** boost.
/// - Same-book duplicate scans never self-corroborate (still receive **zero** boost).
/// - Common headwords with broad cross-edition consensus still receive a healthy positive boost,
///   while rare 2–3-book headwords with 100% corroboration are no longer starved.
pub fn apply_multibook_consensus_fair(
    codepoints: &[u32],
    book_ids: &[u16],
    stage2_scores: &[f32],
    total_books_by_cp: &HashMap<u32, usize>,
    consensus_weight: f32,
    k_ref: f32,
) -> (Vec<f32>, Vec<f32>) {
    let m = stage2_scores.len();
    if m == 0
        || codepoints.len() != m
        || book_ids.len() != m
        || !consensus_weight.is_finite()
        || consensus_weight <= 0.0
    {
        return (stage2_scores.to_vec(), vec![0.0f32; m]);
    }
    let k_ref = if k_ref.is_finite() && k_ref > 0.0 {
        k_ref
    } else {
        DEFAULT_CONSENSUS_K_REF
    };

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &s in stage2_scores {
        let sf = s as f64;
        sum += sf;
        sum_sq += sf * sf;
    }
    let nf = m as f64;
    let mu_f64 = sum / nf;
    let var = (sum_sq / nf - mu_f64 * mu_f64).max(0.0);
    let mu = mu_f64 as f32;
    let sigma = (var.sqrt() as f32).max(0.02);

    // Take maximum s_stage2 per distinct (codepoint, book_id) pair
    let mut max_per_cp_book: HashMap<(u32, u16), f32> = HashMap::with_capacity(m);
    for i in 0..m {
        let key = (codepoints[i], book_ids[i]);
        let s = stage2_scores[i];
        max_per_cp_book
            .entry(key)
            .and_modify(|prev| {
                if s > *prev {
                    *prev = s;
                }
            })
            .or_insert(s);
    }

    // Group per-book positive z-excess by codepoint
    let mut by_cp: HashMap<u32, Vec<(u16, f32)>> = HashMap::with_capacity(max_per_cp_book.len());
    for ((cp, bid), s_max) in max_per_cp_book {
        let z_ex = ((s_max - mu) / sigma - 0.5).max(0.0);
        if z_ex > 0.0 {
            by_cp.entry(cp).or_default().push((bid, z_ex));
        }
    }

    let mut final_scores = Vec::with_capacity(m);
    let mut boosts = Vec::with_capacity(m);
    for i in 0..m {
        let cp = codepoints[i];
        let b_star = book_ids[i];
        let mut excess = 0.0f32;
        let mut n_corrob = 0usize;
        if let Some(book_entries) = by_cp.get(&cp) {
            for &(b, z_ex) in book_entries {
                if b != b_star {
                    excess += z_ex;
                    n_corrob += 1;
                }
            }
        }
        let boost = if excess > 0.0 && n_corrob > 0 {
            let total_books = total_books_by_cp
                .get(&cp)
                .copied()
                .unwrap_or(n_corrob + 1)
                .max(n_corrob + 1);
            let n_other_total = total_books.saturating_sub(1);
            let eb_scale = (k_ref / (k_ref + n_other_total as f32)).sqrt();
            let scaled_excess = excess * eb_scale;
            let support_bonus = if n_other_total > 0 {
                let support_rate = (n_corrob as f32 / n_other_total as f32).clamp(0.0, 1.0);
                let mean_z = (excess / n_corrob as f32).min(2.5);
                0.5 * support_rate * eb_scale * mean_z
            } else {
                0.0
            };
            consensus_weight * (1.0 + scaled_excess + support_bonus).ln()
        } else {
            0.0
        };
        boosts.push(boost);
        final_scores.push(stage2_scores[i] + boost);
    }

    (final_scores, boosts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(v: &[f32]) -> Vec<f32> {
        let mut out = v.to_vec();
        l2_normalize_in_place(&mut out);
        out
    }

    #[test]
    fn test_k_reciprocal_lifts_mutual_clique_above_isolated_higher_cosine_distractor() {
        // 32-d embedding space:
        // - Dim 0: true semantic axis for a 4-member mutual clique
        // - Dim 1: distractor's private axis (unrelated to the clique)
        // - Dim 2..32: orthogonal background noise axes for unrelated corpus items
        let dim = 32;

        // Noisy query has cosine ~0.83 with isolated distractor and ~0.77 with clique members
        let mut q = vec![0.0f32; dim];
        q[0] = 0.78;
        q[1] = 0.62;
        q = unit_vec(&q);

        // Candidate 0: isolated distractor with HIGHER raw cosine (~0.83) to q,
        // but low cosine (~0.25) with the clique and near-zero with background!
        let mut distractor = vec![0.0f32; dim];
        distractor[0] = 0.30;
        distractor[1] = 0.95;
        distractor = unit_vec(&distractor);

        // Candidates 1..=4: 4-member tight mutual clique along dim 0 (with tiny distinct perturbations)
        let mut cands: Vec<Vec<f32>> = Vec::new();
        cands.push(distractor);
        for m in 0..4 {
            let mut v = vec![0.0f32; dim];
            v[0] = 0.98;
            v[2 + m] = 0.18;
            cands.push(unit_vec(&v));
        }
        // Candidates 5..25: unrelated background corpus items along orthogonal axes
        for b in 0..20 {
            let mut v = vec![0.0f32; dim];
            v[6 + (b % 26)] = 1.0;
            v[2 + (b % 4)] = 0.05;
            cands.push(unit_vec(&v));
        }

        let raw_sims: Vec<f32> = cands.iter().map(|c| dot_f32(&q, c)).collect();
        // Verify raw cosine setup: distractor beats every clique member
        for ci in 1..=4 {
            assert!(
                raw_sims[0] > raw_sims[ci] + 0.03,
                "expected distractor ({:.4}) > clique member {ci} ({:.4})",
                raw_sims[0],
                raw_sims[ci]
            );
        }

        let mut flat = Vec::with_capacity(cands.len() * dim);
        for c in &cands {
            flat.extend_from_slice(c);
        }

        // Apply alpha-QE + k-Reciprocal Jaccard
        let (q_exp, s_qe) = alpha_qe_rerank(&q, &flat, dim, &raw_sims, 5, 3.0);
        let jacc = k_reciprocal_jaccard_scores(&q_exp, &flat, dim, 6, 4, 0.15);

        // All 4 clique members must score decisively higher than the isolated distractor!
        for ci in 1..=4 {
            assert!(
                jacc[ci] > jacc[0] + 0.15,
                "k-reciprocal Jaccard must lift clique member {ci} ({:.4}) above isolated distractor ({:.4})",
                jacc[ci],
                jacc[0]
            );
            assert!(
                s_qe[ci] > s_qe[0],
                "alpha-QE must lift clique member {ci} ({:.4}) above isolated distractor ({:.4})",
                s_qe[ci],
                s_qe[0]
            );
        }
    }

    #[test]
    fn test_rerank_handles_tiny_pools_without_panicking() {
        let q = unit_vec(&[1.0, 0.0, 0.0, 0.0]);
        let flat = unit_vec(&[0.9, 0.4, 0.0, 0.0]);
        let (q_exp, s_qe) = alpha_qe_rerank(&q, &flat, 4, &[0.9], 5, 3.0);
        assert_eq!(s_qe.len(), 1);
        let j = k_reciprocal_jaccard_scores(&q_exp, &flat, 4, 16, 5, 0.15);
        assert_eq!(j.len(), 1);
        assert!(j[0].is_finite() && (0.0..=1.0).contains(&j[0]));
    }

    #[test]
    fn test_multibook_consensus_lifts_cross_edition_and_ignores_same_book_duplicates() {
        // Pool:
        // - Candidate 0: accidental 1-book distractor (U+4E00 in book 10, s_stage2 = 0.85)
        // - Candidates 1..=3: true character U+7530 corroborated across 3 distinct books (1, 2, 3)
        //   with slightly lower s_stage2 = 0.81, 0.80, 0.79
        // - Candidates 4..=6: duplicate scans of character U+5DE5 appearing 3 times inside the
        //   SAME book (book 20) with s_stage2 = 0.83, 0.82, 0.81 -> MUST get ZERO boost!
        // - Candidates 7..27: background pool around 0.55..0.63
        let mut cps = vec![0x4E00u32, 0x7530, 0x7530, 0x7530, 0x5DE5, 0x5DE5, 0x5DE5];
        let mut books = vec![10u16, 1, 2, 3, 20, 20, 20];
        let mut scores = vec![0.85f32, 0.81, 0.80, 0.79, 0.83, 0.82, 0.81];
        for k in 0..20u32 {
            cps.push(0x6000 + k);
            books.push((30 + k) as u16);
            scores.push(0.55 + (k % 5) as f32 * 0.02);
        }

        let (final_scores, boosts) =
            apply_multibook_consensus(&cps, &books, &scores, DEFAULT_CONSENSUS_WEIGHT);

        // (a) 1-book distractor gets ZERO boost
        assert_eq!(boosts[0], 0.0, "1-book distractor must get zero boost");

        // (a) 3-book corroborated character U+7530 receives positive boost and overtakes distractor
        for (i, &b) in boosts.iter().enumerate().take(4).skip(1) {
            assert!(
                b > 0.05,
                "3-book corroborated candidate {i} should get meaningful boost, got {b:.4}"
            );
        }
        assert!(
            final_scores[1] > final_scores[0],
            "3-book corroborated U+7530 ({:.4}) must rise above 1-book distractor ({:.4})",
            final_scores[1],
            final_scores[0]
        );

        // (b) 3 duplicates inside the SAME book MUST get ZERO boost
        for i in 4..=6 {
            assert_eq!(
                boosts[i], 0.0,
                "same-book duplicate {i} must get ZERO consensus boost, got {:.6}",
                boosts[i]
            );
            assert_eq!(final_scores[i], scores[i]);
        }
    }

    #[test]
    fn test_multibook_consensus_fair_rewards_rare_full_support_and_dampens_common_headwords() {
        // Setup:
        // - Candidate 0: 1-book distractor (U+4E00, total_books = 1, s2 = 0.84) -> ZERO boost
        // - Candidates 1..=2: RARE 2-book headword U+9955 (total_books = 2), 100% corroborated (books 1, 2)
        //   at s2 = 0.82, 0.81
        // - Candidates 3..=4: COMMON 36-book headword U+6C34 (total_books = 36), only 1 other book
        //   corroborates (books 3, 4) with IDENTICAL stage2 scores 0.82, 0.81
        // - Candidates 5..=6: same-book duplicates of U+5DE5 (book 20) -> ZERO boost
        // - Background pool of 20 items at 0.55..0.63
        let mut cps = vec![0x4E00u32, 0x9955, 0x9955, 0x6C34, 0x6C34, 0x5DE5, 0x5DE5];
        let mut books = vec![10u16, 1, 2, 3, 4, 20, 20];
        let mut scores = vec![0.84f32, 0.82, 0.81, 0.82, 0.81, 0.83, 0.82];
        let mut total_books_by_cp: HashMap<u32, usize> = HashMap::new();
        total_books_by_cp.insert(0x4E00, 1);
        total_books_by_cp.insert(0x9955, 2);
        total_books_by_cp.insert(0x6C34, 36);
        total_books_by_cp.insert(0x5DE5, 5);
        for k in 0..20u32 {
            let cp = 0x6000 + k;
            cps.push(cp);
            books.push((30 + k) as u16);
            scores.push(0.55 + (k % 5) as f32 * 0.02);
            total_books_by_cp.insert(cp, 10);
        }

        let (final_scores, boosts) = apply_multibook_consensus_fair(
            &cps,
            &books,
            &scores,
            &total_books_by_cp,
            0.02,
            DEFAULT_CONSENSUS_K_REF,
        );

        // 1-book distractor and same-book duplicates MUST get zero boost
        assert_eq!(boosts[0], 0.0);
        assert_eq!(boosts[5], 0.0);
        assert_eq!(boosts[6], 0.0);

        // Rare 2-book headword with 100% corroboration MUST receive strictly higher boost than
        // 36-book headword with identical raw corroborating excess (1/35 books)
        assert!(
            boosts[1] > boosts[3] * 1.6,
            "rare 100%-corroborated headword boost ({:.4}) should strongly exceed 36-book 1/35 boost ({:.4})",
            boosts[1],
            boosts[3]
        );
        assert!(
            final_scores[1] > final_scores[3],
            "rare headword ({:.4}) must outrank common headword ({:.4}) at equal stage2",
            final_scores[1],
            final_scores[3]
        );
    }
}
