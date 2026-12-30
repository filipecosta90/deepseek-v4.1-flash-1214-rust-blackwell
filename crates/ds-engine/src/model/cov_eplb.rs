//! `Cov-EPLB`: Weight-Space Co-Activation Graph Coloring Expert Placement (inspired by
//! `arXiv:2611.11402`).
//!
//! Replaces naive modulo sharding (`ranked_pos % ep_size == ep_rank`) with tier-by-tier balanced
//! graph coloring over the router weight positive-cosine affinity graph:
//!
//! 1. Rank experts in descending hotness order using the extreme-value top-6 quantile score from
//!    `bf16` router weight norms plus router biases (overridden by cached live-traffic `seed_hits`
//!    when present), breaking ties deterministically by ascending expert ID.
//! 2. Compute the symmetric `n_exp × n_exp` weight-space co-activation affinity matrix
//!    `aff(i, j) = max(0, dot(u_i, u_j))^2` over unit-normalized router weight rows `u_i`.
//! 3. Process `ranked_ids` in hotness tiers of `ep_size` experts and match each tier's experts
//!    bijectively to ranks `0..tier.len()` minimizing total intra-rank co-activation affinity
//!    `sum_{u in assigned[r]} aff(e, u)`:
//!    - Exact globally optimal minimum-weight matching via bitmask DP for `tier.len() <= 8`
//!      (covering `ep_size = 2..=8`, including 4-GPU GB300 and non-power-of-2 sizes `3, 5, 6, 7`).
//!    - Hotness-ordered greedy minimum-cost matching with deterministic rank tie-breaking for
//!      `tier.len() > 8` (`ep_size = 9..=16`).
//!
//! Guarantees every EP rank receives the exact same hotness-tier distribution, the exact same
//! per-rank expert count as `pos % ep_size == ep_rank` (even when `n_exp % ep_size != 0`), and
//! descending hotness order within each rank so `HBM` / `UVA` hot-cold slicing stays optimal.
//!
//! Set `SAGE_COV_EPLB=0` to fall back to `pos % ep_size == ep_rank` for A/B benchmarking.

use std::cmp::Ordering;

use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::nums::{size_f64, wide_f64};

/// Placement entry for one locally resident expert on an EP rank (Wave 23C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalExpertPlacement {
    /// Original global expert ID in `0..n_exp`.
    pub(crate) orig_e: usize,
    /// Total number of EP ranks holding this expert (`1` = sole owner, `2..=16` = replicated).
    pub(crate) replica_cnt: u8,
    /// This rank's deterministic ownership shard in `0..replica_cnt` (`0` = primary Cov-EPLB owner).
    pub(crate) replica_idx: u8,
}

/// Maximum tier width solved via exact minimum-weight bipartite bitmask DP (`2^8 = 256` states).
/// Wider tiers (`ep_size > 8`) use hotness-ordered greedy minimum-cost assignment.
const EXACT_DP_MAX_TIER: usize = 8;

/// Floating-point tie tolerance for deterministic matching tie-breaks.
const COST_TIE_EPS: f64 = 1e-12;

/// Summary statistics of intra-GPU router weight co-activation affinity for an expert partition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CoactivationImbalanceStats {
    /// Sum of unordered pair affinities `aff(i, j)` (`i < j`) whose experts share an EP rank.
    /// Lower values indicate fewer same-GPU co-activation collisions.
    pub(crate) total_intra_rank_affinity: f64,
    /// Maximum intra-rank unordered pair affinity sum on any single EP rank.
    pub(crate) max_rank_affinity: f64,
    /// Mean intra-rank unordered pair affinity sum across all EP ranks.
    pub(crate) mean_rank_affinity: f64,
    /// Total unordered pair affinity across all `n_exp * (n_exp - 1) / 2` expert pairs.
    pub(crate) total_global_affinity: f64,
    /// Fraction of global co-activation affinity landing on the same EP rank
    /// (`total_intra_rank_affinity / total_global_affinity`, or `0.0` when global affinity is `0.0`).
    pub(crate) intra_rank_fraction: f64,
    /// Number of EP ranks represented in the partition.
    pub(crate) ep_size: usize,
}

/// Converts a raw `bf16` bit pattern (`u16`) to `f32`.
#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Strict total descending comparator for hotness scores (`NaN` sinks to the bottom,
/// `-0.0` and `+0.0` tie cleanly so expert ID breaks the tie).
#[inline]
fn cmp_score_desc(score_a: f32, score_b: f32) -> Ordering {
    let norm_a = if score_a.is_nan() {
        f32::NEG_INFINITY
    } else if score_a == 0.0 {
        0.0
    } else {
        score_a
    };
    let norm_b = if score_b.is_nan() {
        f32::NEG_INFINITY
    } else if score_b == 0.0 {
        0.0
    } else {
        score_b
    };
    norm_b.total_cmp(&norm_a)
}

/// Parses the `SAGE_COV_EPLB` environment variable value; defaults to enabled (`true`).
#[inline]
fn parse_cov_eplb_flag(raw: Option<&str>) -> bool {
    match raw {
        Some(val) => !matches!(val.trim(), "0" | "false" | "FALSE" | "off" | "OFF"),
        None => true,
    }
}

/// Returns whether `Cov-EPLB` graph coloring is enabled (`SAGE_COV_EPLB != 0`).
#[inline]
fn cov_eplb_enabled() -> bool {
    let val = std::env::var("SAGE_COV_EPLB").ok();
    parse_cov_eplb_flag(val.as_deref())
}

/// Computes the extreme-value top-6 quantile hotness score for each expert from `bf16` router
/// weight norms and biases (matching the existing placement heuristic in `model/mod.rs`).
fn compute_hotness_scores(
    w_u16: &[u16],
    biases: &[f32],
    n_exp: usize,
    hidden_dim: usize,
) -> Vec<f32> {
    (0..n_exp)
        .into_par_iter()
        .map(|exp_idx| {
            let start = exp_idx.saturating_mul(hidden_dim);
            let end = start.saturating_add(hidden_dim);
            let mut norm_sq = 0.0f32;
            if let Some(row) = w_u16.get(start..end) {
                for &bits in row {
                    let val = bf16_bits_to_f32(bits);
                    norm_sq += val * val;
                }
            }
            let z_val = 2.15f32 * norm_sq.sqrt();
            let softplus = if z_val > 20.0 {
                z_val
            } else {
                z_val.exp().ln_1p()
            };
            let bias = biases.get(exp_idx).copied().unwrap_or(0.0);
            softplus.sqrt() + bias
        })
        .collect()
}

/// Ranks `0..n_exp` in descending hotness order, prioritizing `seed_hits` when present and
/// breaking all ties deterministically by ascending expert ID.
fn rank_experts_descending(
    w_u16: &[u16],
    biases: &[f32],
    seed_hits: Option<&[u64]>,
    n_exp: usize,
    hidden_dim: usize,
) -> Vec<usize> {
    let scores = compute_hotness_scores(w_u16, biases, n_exp, hidden_dim);
    let mut ranked_ids: Vec<usize> = (0..n_exp).collect();
    if let Some(hits) = seed_hits {
        ranked_ids.sort_by(|&exp_a, &exp_b| {
            let hits_a = hits.get(exp_a).copied().unwrap_or(0);
            let hits_b = hits.get(exp_b).copied().unwrap_or(0);
            hits_b
                .cmp(&hits_a)
                .then_with(|| cmp_score_desc(scores[exp_a], scores[exp_b]))
                .then_with(|| exp_a.cmp(&exp_b))
        });
    } else {
        ranked_ids.sort_by(|&exp_a, &exp_b| {
            cmp_score_desc(scores[exp_a], scores[exp_b]).then_with(|| exp_a.cmp(&exp_b))
        });
    }
    ranked_ids
}

/// 4-way unrolled `f32` dot product for auto-vectorization on Grace NEON and x86 SIMD.
#[inline]
fn dot_f32(row_a: &[f32], row_b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (chunks_a, rem_a) = row_a.as_chunks::<4>();
    let (chunks_b, rem_b) = row_b.as_chunks::<4>();
    for (chunk_a, chunk_b) in chunks_a.iter().zip(chunks_b.iter()) {
        acc0 += chunk_a[0] * chunk_b[0];
        acc1 += chunk_a[1] * chunk_b[1];
        acc2 += chunk_a[2] * chunk_b[2];
        acc3 += chunk_a[3] * chunk_b[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&val_a, &val_b) in rem_a.iter().zip(rem_b.iter()) {
        sum += val_a * val_b;
    }
    sum
}

/// Computes the symmetric `n_exp × n_exp` positive-cosine co-activation affinity matrix
/// `aff(i, j) = max(0, dot(u_i, u_j))^2` (zero on the diagonal) in parallel.
fn compute_affinity_matrix(w_u16: &[u16], n_exp: usize, hidden_dim: usize) -> Vec<f32> {
    if n_exp == 0 || hidden_dim == 0 {
        return vec![0.0f32; n_exp.saturating_mul(n_exp)];
    }

    let mut unit_rows = vec![0.0f32; n_exp * hidden_dim];
    unit_rows
        .par_chunks_exact_mut(hidden_dim)
        .enumerate()
        .for_each(|(exp_idx, dst_row)| {
            let start = exp_idx * hidden_dim;
            let Some(src_row) = w_u16.get(start..start + hidden_dim) else {
                return;
            };
            let mut norm_sq = 0.0f32;
            for (&bits, slot) in src_row.iter().zip(dst_row.iter_mut()) {
                let val = bf16_bits_to_f32(bits);
                *slot = val;
                norm_sq += val * val;
            }
            if norm_sq > 0.0 && norm_sq.is_finite() {
                let inv_norm = norm_sq.sqrt().recip();
                for slot in dst_row.iter_mut() {
                    *slot *= inv_norm;
                }
            } else {
                dst_row.fill(0.0);
            }
        });

    let upper_rows: Vec<Vec<f32>> = (0..n_exp)
        .into_par_iter()
        .map(|row_i| {
            let vec_i = &unit_rows[row_i * hidden_dim..(row_i + 1) * hidden_dim];
            let mut row_vals = Vec::with_capacity(n_exp.saturating_sub(row_i + 1));
            for row_j in (row_i + 1)..n_exp {
                let vec_j = &unit_rows[row_j * hidden_dim..(row_j + 1) * hidden_dim];
                let cos = dot_f32(vec_i, vec_j);
                let aff = if cos.is_finite() && cos > 0.0 {
                    let clamped = cos.min(1.0);
                    clamped * clamped
                } else {
                    0.0
                };
                row_vals.push(aff);
            }
            row_vals
        })
        .collect();

    let mut aff = vec![0.0f32; n_exp * n_exp];
    for (row_i, row_vals) in upper_rows.into_iter().enumerate() {
        for (offset, val) in row_vals.into_iter().enumerate() {
            let row_j = row_i + 1 + offset;
            aff[row_i * n_exp + row_j] = val;
            aff[row_j * n_exp + row_i] = val;
        }
    }
    aff
}

/// Solves a tier's `width × width` linear assignment problem exactly using bitmask DP
/// (`width <= EXACT_DP_MAX_TIER`). Returns `rank_for_slot[slot]` for `slot in 0..width`.
///
/// Visiting masks in ascending integer order with strict `<` improvement guarantees that ties
/// (including Tier 0 where all costs are `0.0`) deterministically select the identity mapping
/// `[0, 1, ..., width - 1]`.
fn solve_tier_exact_dp(cost: &[f64], width: usize) -> Vec<usize> {
    let states = 1usize << width;
    let mut dp = vec![f64::INFINITY; states];
    let mut chosen_rank = vec![0usize; states];
    dp[0] = 0.0;

    for mask in 0..states {
        let base_cost = dp[mask];
        if !base_cost.is_finite() {
            continue;
        }
        let slot = usize::try_from(mask.count_ones()).unwrap_or(0);
        if slot >= width {
            continue;
        }
        let row = &cost[slot * width..(slot + 1) * width];
        for (rank, &edge_cost) in row.iter().enumerate() {
            let bit = 1usize << rank;
            if (mask & bit) != 0 {
                continue;
            }
            let next_mask = mask | bit;
            let cand = base_cost + edge_cost;
            if cand + COST_TIE_EPS < dp[next_mask] {
                dp[next_mask] = cand;
                chosen_rank[next_mask] = rank;
            }
        }
    }

    let mut rank_for_slot = vec![0usize; width];
    let mut mask = states - 1;
    for slot in (0..width).rev() {
        let rank = chosen_rank[mask];
        rank_for_slot[slot] = rank;
        mask &= !(1usize << rank);
    }
    rank_for_slot
}

/// Hotness-ordered greedy minimum-cost assignment for tiers wider than [`EXACT_DP_MAX_TIER`].
/// Ties break deterministically in favor of the smallest unused rank.
fn solve_tier_greedy(cost: &[f64], width: usize) -> Vec<usize> {
    let mut used = vec![false; width];
    let mut rank_for_slot = vec![0usize; width];
    for (slot, dst_rank) in rank_for_slot.iter_mut().enumerate() {
        let row = &cost[slot * width..(slot + 1) * width];
        let mut best_rank = 0usize;
        let mut best_cost = f64::INFINITY;
        for (rank, &edge_cost) in row.iter().enumerate() {
            if used[rank] {
                continue;
            }
            if edge_cost + COST_TIE_EPS < best_cost {
                best_cost = edge_cost;
                best_rank = rank;
            }
        }
        used[best_rank] = true;
        *dst_rank = best_rank;
    }
    rank_for_slot
}

/// Partitions `ranked_ids` across `ep_size` ranks using either `Cov-EPLB` tier-by-tier balanced
/// graph coloring or the baseline `pos % ep_size == rank` modulo schedule.
fn partition_all_ranks_inner(
    ranked_ids: &[usize],
    w_u16: &[u16],
    n_exp: usize,
    hidden_dim: usize,
    ep_size: usize,
    use_cov_eplb: bool,
) -> Vec<Vec<usize>> {
    if ep_size <= 1 {
        return vec![ranked_ids.to_vec()];
    }

    let cap_per_rank = ranked_ids.len().div_ceil(ep_size);
    let mut assigned: Vec<Vec<usize>> = (0..ep_size)
        .map(|_| Vec::with_capacity(cap_per_rank))
        .collect();

    if !use_cov_eplb {
        for (pos, &exp_id) in ranked_ids.iter().enumerate() {
            assigned[pos % ep_size].push(exp_id);
        }
        return assigned;
    }

    let aff = compute_affinity_matrix(w_u16, n_exp, hidden_dim);
    let mut tier_cost = Vec::with_capacity(ep_size * ep_size);

    for tier in ranked_ids.chunks(ep_size) {
        let width = tier.len();
        // Match the tier's `width` experts bijectively onto ranks `0..width`.
        // For full tiers `width == ep_size`; for a final remainder tier (`n_exp % ep_size != 0`)
        // restricting to `0..width` preserves the exact per-rank count of `pos % ep_size`.
        tier_cost.clear();
        tier_cost.resize(width * width, 0.0f64);
        for (slot, &exp_id) in tier.iter().enumerate() {
            let aff_row_base = exp_id * n_exp;
            for (rank, rank_experts) in assigned.iter().take(width).enumerate() {
                let mut sum = 0.0f64;
                for &placed_id in rank_experts {
                    sum += f64::from(aff[aff_row_base + placed_id]);
                }
                tier_cost[slot * width + rank] = sum;
            }
        }

        let rank_for_slot = if width <= EXACT_DP_MAX_TIER {
            solve_tier_exact_dp(&tier_cost, width)
        } else {
            solve_tier_greedy(&tier_cost, width)
        };

        for (&exp_id, &rank) in tier.iter().zip(rank_for_slot.iter()) {
            assigned[rank].push(exp_id);
        }
    }

    assigned
}

/// Ranks routed experts by hotness and returns the expert IDs assigned to `ep_rank` in descending
/// hotness order using `Cov-EPLB` weight-space co-activation graph coloring.
///
/// Supports arbitrary `ep_size` (including non-power-of-2 sizes such as `3, 7, 9`) and arbitrary
/// `n_exp` (`384` main backbone experts, `128` `DSpark` experts, etc.). When `ep_size <= 1`,
/// returns all experts in descending hotness order. Set `SAGE_COV_EPLB=0` to fall back to
/// `pos % ep_size == ep_rank` for A/B benchmarking.
pub(crate) fn rank_and_partition_experts(
    w_u16: &[u16],
    biases: &[f32],
    seed_hits: Option<&[u64]>,
    n_exp: usize,
    hidden_dim: usize,
    ep_size: usize,
    ep_rank: usize,
) -> Vec<usize> {
    if n_exp == 0 {
        return Vec::new();
    }
    let ranked_ids = rank_experts_descending(w_u16, biases, seed_hits, n_exp, hidden_dim);
    if ep_size <= 1 {
        return ranked_ids;
    }
    if ep_rank >= ep_size {
        return Vec::new();
    }

    let enabled = cov_eplb_enabled();
    let mut all_ranks = partition_all_ranks_inner(
        &ranked_ids,
        w_u16,
        n_exp,
        hidden_dim,
        ep_size,
        enabled,
    );
    if ep_rank == 0 && tracing::enabled!(tracing::Level::DEBUG) {
        let stats = coactivation_imbalance_stats(w_u16, n_exp, hidden_dim, &all_ranks);
        tracing::debug!(
            cov_eplb = enabled,
            n_exp,
            ep_size = stats.ep_size,
            total_intra = stats.total_intra_rank_affinity,
            max_rank = stats.max_rank_affinity,
            mean_rank = stats.mean_rank_affinity,
            total_global = stats.total_global_affinity,
            intra_frac = stats.intra_rank_fraction,
            "COV_EPLB_PARTITION_STATS"
        );
    }
    all_ranks.swap_remove(ep_rank)
}

/// Wave 23C: `Cov-EPLB` + D'Hondt skew-weighted hot-expert replication across `ep_size` GPUs.
///
/// Places primary experts with exact `Cov-EPLB` graph coloring, then allocates
/// `replicas_per_layer` additional hot-expert replicas (evenly `replicas_per_layer / ep_size`
/// per GPU) via D'Hondt (`freq[e] / owners[e].len()`) onto the least-loaded eligible rank not
/// already holding `e` (tie-broken by minimum intra-rank co-activation affinity).
/// Primary experts come first in descending hotness order, followed by secondary replicas.
#[expect(
    clippy::too_many_arguments,
    reason = "extends rank_and_partition_experts with the cluster-wide replicas_per_layer budget"
)]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained D'Hondt allocator with deterministic tie-breaking"
)]
pub(crate) fn rank_and_partition_experts_with_replicas(
    w_u16: &[u16],
    biases: &[f32],
    seed_hits: Option<&[u64]>,
    n_exp: usize,
    hidden_dim: usize,
    ep_size: usize,
    ep_rank: usize,
    replicas_per_layer: usize,
) -> Vec<LocalExpertPlacement> {
    if n_exp == 0 {
        return Vec::new();
    }
    if ep_size <= 1 || replicas_per_layer < ep_size {
        return rank_and_partition_experts(
            w_u16, biases, seed_hits, n_exp, hidden_dim, ep_size, ep_rank,
        )
        .into_iter()
        .map(|orig_e| LocalExpertPlacement {
            orig_e,
            replica_cnt: 1,
            replica_idx: 0,
        })
        .collect();
    }
    if ep_rank >= ep_size {
        return Vec::new();
    }

    let scores = compute_hotness_scores(w_u16, biases, n_exp, hidden_dim);
    let ranked_ids = rank_experts_descending(w_u16, biases, seed_hits, n_exp, hidden_dim);
    let enabled = cov_eplb_enabled();
    let base_ranks = partition_all_ranks_inner(
        &ranked_ids,
        w_u16,
        n_exp,
        hidden_dim,
        ep_size,
        enabled,
    );
    let aff = compute_affinity_matrix(w_u16, n_exp, hidden_dim);

    // Build positive hotness frequency vector `freq[e]`.
    let has_live_hits = seed_hits.is_some_and(|h| h.iter().any(|&v| v > 0));
    let mut freq = vec![1.0f64; n_exp];
    if has_live_hits && let Some(hits) = seed_hits {
        for (e, f) in freq.iter_mut().enumerate() {
            *f = wide_f64(hits.get(e).copied().unwrap_or(0)).max(1.0);
        }
    } else {
        let s_max = scores
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        for (e, f) in freq.iter_mut().enumerate() {
            let s = scores.get(e).copied().unwrap_or(0.0);
            let shifted = if s.is_finite() && s_max.is_finite() {
                f64::from(s - s_max)
            } else {
                -10.0
            };
            *f = (2.0 * shifted).exp().max(1e-6);
        }
    }

    let mut owners: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    let mut rank_experts: Vec<Vec<usize>> = base_ranks;
    let mut rank_load = vec![0.0f64; ep_size];
    for (r, exps) in rank_experts.iter().enumerate() {
        for &e in exps {
            owners[e].push(r);
            rank_load[r] += freq[e];
        }
    }

    let per_gpu_extra = replicas_per_layer / ep_size;
    let total_extra = per_gpu_extra * ep_size;
    let mut rank_extra_cap = vec![per_gpu_extra; ep_size];

    for _ in 0..total_extra {
        let mut best_e: Option<usize> = None;
        let mut best_q = -1.0f64;
        for e in 0..n_exp {
            let oc = owners[e].len();
            if oc == 0 || oc >= ep_size {
                continue;
            }
            let has_target = (0..ep_size)
                .any(|r| rank_extra_cap[r] > 0 && !owners[e].contains(&r));
            if !has_target {
                continue;
            }
            let q = freq[e] / size_f64(oc);
            let better = match best_e {
                None => true,
                Some(prev) => {
                    q > best_q + COST_TIE_EPS
                        || ((q - best_q).abs() <= COST_TIE_EPS
                            && (freq[e] > freq[prev] + COST_TIE_EPS
                                || ((freq[e] - freq[prev]).abs() <= COST_TIE_EPS && e < prev)))
                }
            };
            if better {
                best_e = Some(e);
                best_q = q;
            }
        }
        let Some(e_star) = best_e else {
            break;
        };

        let aff_row = e_star * n_exp;
        let mut best_r: Option<usize> = None;
        let mut best_load = f64::INFINITY;
        let mut best_aff = f64::INFINITY;
        for r in 0..ep_size {
            if rank_extra_cap[r] == 0 || owners[e_star].contains(&r) {
                continue;
            }
            let mut aff_sum = 0.0f64;
            for &u in &rank_experts[r] {
                aff_sum += f64::from(aff[aff_row + u]);
            }
            let ld = rank_load[r];
            let better = match best_r {
                None => true,
                Some(prev_r) => {
                    ld + COST_TIE_EPS < best_load
                        || ((ld - best_load).abs() <= COST_TIE_EPS
                            && (aff_sum + COST_TIE_EPS < best_aff
                                || ((aff_sum - best_aff).abs() <= COST_TIE_EPS && r < prev_r)))
                }
            };
            if better {
                best_r = Some(r);
                best_load = ld;
                best_aff = aff_sum;
            }
        }
        let Some(r_star) = best_r else {
            break;
        };

        let c_old = size_f64(owners[e_star].len());
        let c_new = c_old + 1.0;
        let delta_drop = freq[e_star] * (1.0 / c_old - 1.0 / c_new);
        for &prev_owner in &owners[e_star] {
            rank_load[prev_owner] = (rank_load[prev_owner] - delta_drop).max(0.0);
        }
        rank_load[r_star] += freq[e_star] / c_new;
        owners[e_star].push(r_star);
        rank_experts[r_star].push(e_star);
        rank_extra_cap[r_star] -= 1;
    }

    rank_experts[ep_rank]
        .iter()
        .map(|&orig_e| {
            let ow = &owners[orig_e];
            let rcnt = u8::try_from(ow.len()).unwrap_or(1);
            let ridx = ow
                .iter()
                .position(|&r| r == ep_rank)
                .and_then(|i| u8::try_from(i).ok())
                .unwrap_or(0);
            LocalExpertPlacement {
                orig_e,
                replica_cnt: rcnt,
                replica_idx: ridx,
            }
        })
        .collect()
}

/// Computes intra-rank co-activation affinity statistics for a full partition
/// `rank_assignments[ep_rank]` against the `bf16` router weight matrix `w_u16` (`[n_exp, hidden_dim]`).
pub(crate) fn coactivation_imbalance_stats(
    w_u16: &[u16],
    n_exp: usize,
    hidden_dim: usize,
    rank_assignments: &[Vec<usize>],
) -> CoactivationImbalanceStats {
    let ep_size = rank_assignments.len();
    if n_exp == 0 || ep_size == 0 {
        return CoactivationImbalanceStats {
            total_intra_rank_affinity: 0.0,
            max_rank_affinity: 0.0,
            mean_rank_affinity: 0.0,
            total_global_affinity: 0.0,
            intra_rank_fraction: 0.0,
            ep_size,
        };
    }

    let aff = compute_affinity_matrix(w_u16, n_exp, hidden_dim);

    let mut total_global_affinity = 0.0f64;
    for row_i in 0..n_exp {
        let base = row_i * n_exp;
        for row_j in (row_i + 1)..n_exp {
            total_global_affinity += f64::from(aff[base + row_j]);
        }
    }

    let mut total_intra_rank_affinity = 0.0f64;
    let mut max_rank_affinity = 0.0f64;
    for experts in rank_assignments {
        let mut rank_affinity = 0.0f64;
        for (idx_a, &exp_a) in experts.iter().enumerate() {
            if exp_a >= n_exp {
                continue;
            }
            let base = exp_a * n_exp;
            for &exp_b in &experts[(idx_a + 1)..] {
                if exp_b >= n_exp {
                    continue;
                }
                rank_affinity += f64::from(aff[base + exp_b]);
            }
        }
        total_intra_rank_affinity += rank_affinity;
        if rank_affinity > max_rank_affinity {
            max_rank_affinity = rank_affinity;
        }
    }

    let mean_rank_affinity = total_intra_rank_affinity / size_f64(ep_size);
    let intra_rank_fraction = if total_global_affinity > 0.0 {
        total_intra_rank_affinity / total_global_affinity
    } else {
        0.0
    };

    CoactivationImbalanceStats {
        total_intra_rank_affinity,
        max_rank_affinity,
        mean_rank_affinity,
        total_global_affinity,
        intra_rank_fraction,
        ep_size,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        coactivation_imbalance_stats, parse_cov_eplb_flag, partition_all_ranks_inner,
        rank_and_partition_experts, rank_experts_descending, solve_tier_exact_dp,
        solve_tier_greedy,
    };
    use crate::nums::size_f32;

    /// Truncates an `f32` to its `bf16` upper 16-bit representation.
    fn f32_to_bf16_bits(val: f32) -> u16 {
        u16::try_from(val.to_bits() >> 16).unwrap_or(0)
    }

    /// Deterministic xorshift64* PRNG for reproducible synthetic router weight tests.
    fn next_unit_signed(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        let prod = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Map top 16 bits into [-1.0, 1.0].
        let bucket = u32::try_from(prod >> 48).unwrap_or(0);
        let centered = f32::from_bits(0x3f80_0000); // 1.0
        let scaled = size_f32(usize::try_from(bucket).unwrap_or(0)) / 32767.5;
        scaled - centered
    }

    /// Generates synthetic router weights with `n_clusters` orthogonal-ish semantic clusters.
    /// Experts assigned to the same cluster share a dominant basis direction plus tiny noise,
    /// simulating strongly co-activated `MoE` experts.
    fn make_clustered_weights(
        n_exp: usize,
        hidden_dim: usize,
        n_clusters: usize,
        cluster_of: impl Fn(usize) -> usize,
        seed: u64,
    ) -> (Vec<u16>, Vec<f32>) {
        let mut rng = seed;
        let mut centroids = vec![0.0f32; n_clusters * hidden_dim];
        for cluster in 0..n_clusters {
            let base = cluster * hidden_dim;
            // Assign each cluster a disjoint dominant block so distinct clusters have ~0 cosine.
            let block_width = (hidden_dim / n_clusters).max(1);
            let start = (cluster * block_width) % hidden_dim;
            for offset in 0..block_width {
                let col = (start + offset) % hidden_dim;
                centroids[base + col] = 1.0 + 0.1 * next_unit_signed(&mut rng);
            }
        }

        let mut w_u16 = vec![0u16; n_exp * hidden_dim];
        let mut biases = vec![0.0f32; n_exp];
        for (exp_id, bias_slot) in biases.iter_mut().enumerate() {
            let cluster = cluster_of(exp_id) % n_clusters;
            let c_base = cluster * hidden_dim;
            let w_base = exp_id * hidden_dim;
            // Mild scale variation + tiny isotropic noise within the cluster.
            let scale = 1.0 + 0.05 * next_unit_signed(&mut rng);
            for col in 0..hidden_dim {
                let val = scale * centroids[c_base + col] + 0.03 * next_unit_signed(&mut rng);
                w_u16[w_base + col] = f32_to_bf16_bits(val);
            }
            // Monotonically decreasing bias so hotness order is cleanly controlled by expert ID.
            *bias_slot = size_f32(n_exp - exp_id) * 0.01;
        }
        (w_u16, biases)
    }

    #[test]
    fn exact_disjoint_partition_all_ep_sizes_and_expert_counts() {
        let ep_sizes = [1usize, 2, 3, 4, 7, 8, 9];
        let expert_counts = [384usize, 128];
        let hidden_dim = 64usize;

        for &n_exp in &expert_counts {
            let (w_u16, biases) =
                make_clustered_weights(n_exp, hidden_dim, 16, |e| e % 16, 0xA11C_E551);

            for &ep_size in &ep_sizes {
                let mut seen = vec![0usize; n_exp];
                let mut total_assigned = 0usize;

                for ep_rank in 0..ep_size {
                    let local = rank_and_partition_experts(
                        &w_u16, &biases, None, n_exp, hidden_dim, ep_size, ep_rank,
                    );
                    let expected_len = if ep_size > 1 {
                        (0..n_exp).filter(|&pos| pos % ep_size == ep_rank).count()
                    } else {
                        n_exp
                    };
                    assert_eq!(
                        local.len(),
                        expected_len,
                        "rank {ep_rank}/{ep_size} count mismatch for n_exp={n_exp}"
                    );
                    total_assigned += local.len();
                    for &exp_id in &local {
                        assert!(
                            exp_id < n_exp,
                            "expert ID {exp_id} out of range for n_exp={n_exp}"
                        );
                        seen[exp_id] += 1;
                    }
                }

                assert_eq!(
                    total_assigned, n_exp,
                    "total assigned experts mismatch for n_exp={n_exp}, ep_size={ep_size}"
                );
                for (exp_id, &count) in seen.iter().enumerate() {
                    assert_eq!(
                        count, 1,
                        "expert {exp_id} assigned {count} times for n_exp={n_exp}, ep_size={ep_size}"
                    );
                }
            }
        }
    }

    #[test]
    fn deterministic_across_repeated_calls_and_seed_hits() {
        let n_exp = 384usize;
        let hidden_dim = 64usize;
        let (w_u16, biases) =
            make_clustered_weights(n_exp, hidden_dim, 32, |e| e / 12, 0xDEAD_BEEF);
        let seed_hits: Vec<u64> = (0..n_exp)
            .map(|e| u64::try_from((e * 37) % n_exp).unwrap_or(0))
            .collect();

        for ep_size in [3usize, 4, 8, 9] {
            for ep_rank in 0..ep_size {
                let first = rank_and_partition_experts(
                    &w_u16,
                    &biases,
                    Some(&seed_hits),
                    n_exp,
                    hidden_dim,
                    ep_size,
                    ep_rank,
                );
                let second = rank_and_partition_experts(
                    &w_u16,
                    &biases,
                    Some(&seed_hits),
                    n_exp,
                    hidden_dim,
                    ep_size,
                    ep_rank,
                );
                assert_eq!(
                    first, second,
                    "partition must be deterministic for ep_size={ep_size}, ep_rank={ep_rank}"
                );

                // Verify each rank's output preserves descending seed_hits order.
                for pair in first.windows(2) {
                    assert!(
                        seed_hits[pair[0]] >= seed_hits[pair[1]],
                        "per-rank experts must stay in descending hotness order"
                    );
                }
            }
        }
    }

    #[test]
    fn cov_eplb_reduces_intra_rank_coactivation_by_over_50_percent() {
        // Test both 384 main experts and 128 DSpark experts across exact DP (ep_size = 4, 8)
        // and greedy (ep_size = 9).
        let cases = [
            (384usize, 4usize, 96usize),
            (128usize, 4usize, 32usize),
            (384usize, 8usize, 48usize),
            (384usize, 9usize, 42usize),
        ];
        let hidden_dim = 128usize;

        for (n_exp, ep_size, n_clusters) in cases {
            // Assign clusters so that `pos % ep_size` repeatedly co-locates cluster-mates on
            // the same GPU (cluster = (pos % ep_size) + ep_size * ((pos / (ep_size * 4)) % ...)).
            let (w_u16, biases) = make_clustered_weights(
                n_exp,
                hidden_dim,
                n_clusters,
                |exp_id| {
                    let rank_mod = exp_id % ep_size;
                    let group = exp_id / (ep_size * ep_size);
                    (group * ep_size + rank_mod) % n_clusters
                },
                0xC07E_91B0_u64.wrapping_add(u64::try_from(n_exp + ep_size).unwrap_or(0)),
            );

            let ranked_ids = rank_experts_descending(&w_u16, &biases, None, n_exp, hidden_dim);
            let modulo_parts =
                partition_all_ranks_inner(&ranked_ids, &w_u16, n_exp, hidden_dim, ep_size, false);
            let cov_parts =
                partition_all_ranks_inner(&ranked_ids, &w_u16, n_exp, hidden_dim, ep_size, true);

            let modulo_stats =
                coactivation_imbalance_stats(&w_u16, n_exp, hidden_dim, &modulo_parts);
            let cov_stats = coactivation_imbalance_stats(&w_u16, n_exp, hidden_dim, &cov_parts);

            assert!(
                modulo_stats.total_intra_rank_affinity > 0.0,
                "baseline modulo affinity must be positive for n_exp={n_exp}, ep_size={ep_size}"
            );
            let reduction = 1.0
                - (cov_stats.total_intra_rank_affinity / modulo_stats.total_intra_rank_affinity);
            assert!(
                reduction > 0.50,
                "expected >50% intra-rank affinity reduction for n_exp={n_exp}, ep_size={ep_size}, \
                 got {:.1}% (modulo={:.3}, cov={:.3})",
                reduction * 100.0,
                modulo_stats.total_intra_rank_affinity,
                cov_stats.total_intra_rank_affinity
            );
        }
    }

    #[test]
    fn cov_eplb_beats_modulo_on_randomly_interleaved_clusters() {
        // Even when clusters are randomly interleaved across hotness positions (no adversarial
        // stride alignment), Cov-EPLB eliminates almost all same-GPU cluster collisions.
        let n_exp = 384usize;
        let ep_size = 4usize;
        let n_clusters = 96usize; // 4 experts per cluster -> 0 collisions achievable!
        let hidden_dim = 128usize;

        // Deterministic permutation of cluster assignments via coprime stride.
        let (w_u16, biases) = make_clustered_weights(
            n_exp,
            hidden_dim,
            n_clusters,
            |exp_id| ((exp_id * 29 + 7) % n_exp) / ep_size,
            0x5A6E_C07E,
        );

        let ranked_ids = rank_experts_descending(&w_u16, &biases, None, n_exp, hidden_dim);
        let modulo_parts =
            partition_all_ranks_inner(&ranked_ids, &w_u16, n_exp, hidden_dim, ep_size, false);
        let cov_parts =
            partition_all_ranks_inner(&ranked_ids, &w_u16, n_exp, hidden_dim, ep_size, true);

        let modulo_stats = coactivation_imbalance_stats(&w_u16, n_exp, hidden_dim, &modulo_parts);
        let cov_stats = coactivation_imbalance_stats(&w_u16, n_exp, hidden_dim, &cov_parts);

        let reduction = 1.0
            - (cov_stats.total_intra_rank_affinity / modulo_stats.total_intra_rank_affinity);
        assert!(
            reduction > 0.50,
            "expected >50% reduction on interleaved clusters, got {:.1}% (modulo={:.3}, cov={:.3})",
            reduction * 100.0,
            modulo_stats.total_intra_rank_affinity,
            cov_stats.total_intra_rank_affinity
        );
    }

    #[test]
    fn env_flag_parser_and_edge_cases() {
        assert!(parse_cov_eplb_flag(None), "unset should enable Cov-EPLB");
        assert!(parse_cov_eplb_flag(Some("1")), "1 should enable Cov-EPLB");
        assert!(
            parse_cov_eplb_flag(Some("true")),
            "true should enable Cov-EPLB"
        );
        assert!(!parse_cov_eplb_flag(Some("0")), "0 should disable Cov-EPLB");
        assert!(
            !parse_cov_eplb_flag(Some(" 0 ")),
            "trimmed 0 should disable Cov-EPLB"
        );
        assert!(
            !parse_cov_eplb_flag(Some("false")),
            "false should disable Cov-EPLB"
        );
        assert!(
            !parse_cov_eplb_flag(Some("OFF")),
            "OFF should disable Cov-EPLB"
        );

        let empty = rank_and_partition_experts(&[], &[], None, 0, 64, 4, 0);
        assert!(empty.is_empty(), "n_exp=0 must return empty vec");

        let out_of_range = rank_and_partition_experts(&[0; 16], &[0.0; 4], None, 4, 4, 2, 2);
        assert!(
            out_of_range.is_empty(),
            "ep_rank >= ep_size must return empty vec"
        );
    }

    #[test]
    fn exact_dp_avoids_greedy_trap_and_preserves_zero_cost_identity() {
        // Greedy picks slot 0 -> rank 0 (cost 0.1), forcing slot 1 -> rank 1 (cost 10.0) = 10.1.
        // Exact DP assigns slot 0 -> rank 1 (0.2) and slot 1 -> rank 0 (0.1) = 0.3.
        let trap_cost = [0.1, 0.2, 0.1, 10.0];
        let greedy = solve_tier_greedy(&trap_cost, 2);
        let exact = solve_tier_exact_dp(&trap_cost, 2);
        assert_eq!(greedy, vec![0, 1], "greedy must pick local minimum for slot 0");
        assert_eq!(exact, vec![1, 0], "exact DP must find global minimum assignment");

        // All-zero cost matrix (e.g., Tier 0) must deterministically yield identity [0..width].
        for width in 1..=8 {
            let zeros = vec![0.0f64; width * width];
            let assign = solve_tier_exact_dp(&zeros, width);
            let expected: Vec<usize> = (0..width).collect();
            assert_eq!(
                assign, expected,
                "zero-cost tier of width {width} must break ties to identity"
            );
        }
    }

    #[test]
    fn tie_breaking_by_expert_id_and_orthogonal_weights_match_modulo() {
        // Zero weights + equal biases -> identical scores, must tie-break ascending 0..n_exp.
        let n_exp = 16usize;
        let hidden_dim = 8usize;
        let w_zero = vec![0u16; n_exp * hidden_dim];
        let biases = vec![0.5f32; n_exp];

        let ranked = rank_experts_descending(&w_zero, &biases, None, n_exp, hidden_dim);
        let expected: Vec<usize> = (0..n_exp).collect();
        assert_eq!(
            ranked, expected,
            "equal scores must tie-break deterministically by ascending expert ID"
        );

        // Zero affinity -> Cov-EPLB matches pos % ep_size == ep_rank identically.
        let ep_size = 4usize;
        let cov_parts =
            partition_all_ranks_inner(&ranked, &w_zero, n_exp, hidden_dim, ep_size, true);
        let mod_parts =
            partition_all_ranks_inner(&ranked, &w_zero, n_exp, hidden_dim, ep_size, false);
        assert_eq!(
            cov_parts, mod_parts,
            "zero-affinity weights must reduce Cov-EPLB to deterministic modulo order"
        );
    }

    #[test]
    fn dhondt_replica_partition_is_exact_and_balanced() {
        let n_exp = 32usize;
        let hidden_dim = 8usize;
        let ep_size = 4usize;
        let replicas_per_layer = 12usize; // 3 extra per GPU
        let w_zero = vec![0u16; n_exp * hidden_dim];
        let biases = vec![0.0f32; n_exp];
        // Heavily skewed traffic: expert 0 is 100x hotter, expert 1 is 50x hotter.
        let mut hits = vec![10u64; n_exp];
        hits[0] = 1_000;
        hits[1] = 500;
        hits[2] = 250;

        let mut seen: Vec<Vec<(usize, u8, u8)>> = vec![Vec::new(); n_exp];
        for r in 0..ep_size {
            let entries = super::rank_and_partition_experts_with_replicas(
                &w_zero,
                &biases,
                Some(&hits),
                n_exp,
                hidden_dim,
                ep_size,
                r,
                replicas_per_layer,
            );
            assert_eq!(
                entries.len(),
                n_exp / ep_size + replicas_per_layer / ep_size,
                "each rank must receive exact primary + replica count"
            );
            for e in entries {
                seen[e.orig_e].push((r, e.replica_cnt, e.replica_idx));
            }
        }
        // Every global expert must have exact unique shard coverage 0..replica_cnt.
        for (e, entries) in seen.iter().enumerate() {
            assert!(!entries.is_empty(), "expert {e} missing from all ranks");
            let rcnt = entries[0].1;
            assert_eq!(
                usize::from(rcnt),
                entries.len(),
                "expert {e} replica_cnt must match number of owning ranks"
            );
            let mut idxs: Vec<u8> = entries.iter().map(|&(_, c, i)| {
                assert_eq!(c, rcnt, "all owners of expert {e} must agree on replica_cnt");
                i
            }).collect();
            idxs.sort_unstable();
            let expected: Vec<u8> = (0..rcnt).collect();
            assert_eq!(idxs, expected, "expert {e} replica_idx must partition 0..rcnt");
        }
        // Hottest expert 0 must be replicated across all 4 GPUs!
        assert_eq!(seen[0].len(), 4, "hottest expert must get full 4x replication");
        assert!(seen[1].len() >= 3, "second hottest expert must get >= 3x replication");
    }
}
