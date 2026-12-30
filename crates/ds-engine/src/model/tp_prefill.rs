//! Wave 36A: `TP=2 / TP=4` Head-Parallel & Token-Split-Indexer Cold Prefill (`C = 1..3`).
//!
//! Under DP-Attention on 100% GDDR7-resident `EP=2` / `EP=4` meshes (`loaded_uva_experts == 0`),
//! single-stream and low-concurrency (`C = 1..3`) cold prefill previously ran all 64 attention
//! heads and all 8 Lightning Indexer layers on a single owner GPU while peer GPUs idled in
//! `dp_prefill_large_moe_helper`.
//!
//! This module executes `forward_tp_prefill_large_body` in lockstep across all `ep_size` GPUs:
//! - Replicated hidden states (`h_hc`, `h_norm`) across all ranks -> ZERO `h_norm` broadcast
//!   before MoE or `lm_head`!
//! - Replicated KV compression into `kv_slot = dp_local_slot` on `owner_rank` and the reserved
//!   tail slot `kv_slot = scratch.max_batch - 1` on non-owner ranks (released on `is_final` with
//!   logical page `0` re-reserved for Wave 34C bucket-padded decode graphs).
//! - Wave 27A Dead-L20 Skip on non-terminal encoder-only chunks (`break` right after KV write).
//! - Token-split `TP=N` Lightning Indexer with in-place `ds_p2p_allgather_var_bytes` of
//!   `[sub_m, 640]` `i32` (`2560 B/row`) + trailing `dec_k` `cand_blocks` on Layer 20.
//! - Head-parallel `TP=N` Attention (`my_h_count = 64 / ep_size`, `my_g_count = 8 / ep_size`)
//!   with sliced `wq_b`, `ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged`, sliced `wo_a`,
//!   K-sliced `wo_b` (via `ds_extract_fp8_kslice_and_swizzle` into dead upper `prefill.q`), and
//!   `ds_p2p_allreduce_bf16` overlapped with `hc_attn_mixes` on `aux_stream`.
//! - Sliced Shared Expert (slicing `shared_w13`/`shared_w2` on-the-fly when `dp_shared_full`)
//!   + `EP=N` Routed MoE + single `ds_p2p_allreduce_add_f32_to_bf16` -> `ds_hc_post_bf16`.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_cuda::{WIN_KV_BYTES, check_cuda, ffi};

use crate::nums::{addr_ptr, count_i32, ptr_usize, size_f32};

use super::{
    ENC_SWA_LAYERS, Gb300ModelRunner, KV_PAGE_MASK, KV_PAGE_SHIFT, MAX_MTP_BOUNCE_SLOTS,
    MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, PREFILL_DSPARK_TAIL_M, PREFILL_WIN_RING,
    PREFIX_WIN_BLOCK, PendingWinBlock, WINDOW_RING_CAP, prefill_chunk_needs_dspark_seed,
    prefill_completed_window_blocks, prefill_indexer_compact_plan, prefill_yoco_decoder_window,
};

/// Returns `true` unless `SAGE_C1_TP_PREFILL` is explicitly disabled (`"0"` or `"false"`).
#[inline]
pub(crate) fn tp_prefill_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_C1_TP_PREFILL")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Carves 256-byte-aligned `(w_dst, s_sw_dst)` staging slices from the dead tail of `prefill.q`,
/// verifying zero overlap with the currently live arena buffer (`o_lora` or `ffn_gate`).
#[inline]
fn carve_q_tail_fp8_slice(
    q_base: *mut u8,
    q_bytes: usize,
    live_ptr: *const u8,
    live_bytes: usize,
    w_bytes: usize,
    sf_bytes: usize,
    label: &str,
) -> Result<(*mut u8, *mut u8)> {
    let w_aligned = w_bytes.next_multiple_of(256);
    let sf_aligned = sf_bytes.next_multiple_of(256);
    let need = w_aligned
        .checked_add(sf_aligned)
        .ok_or_else(|| anyhow::anyhow!("{label}: FP8 slice byte size overflow"))?;
    ensure!(
        need <= q_bytes,
        "{label}: temporary FP8 slice ({need} B) exceeds prefill.q ({q_bytes} B)"
    );
    let q_lo = ptr_usize(q_base);
    let dst_lo = q_lo + (q_bytes - need);
    let dst_hi = q_lo + q_bytes;
    if live_bytes > 0 && !live_ptr.is_null() {
        let live_lo = ptr_usize(live_ptr);
        let live_hi = live_lo + live_bytes;
        ensure!(
            dst_hi <= live_lo || dst_lo >= live_hi,
            "{label}: temporary FP8 slice [{dst_lo:#x}..{dst_hi:#x}) overlaps live buffer [{live_lo:#x}..{live_hi:#x})"
        );
    }
    // SAFETY: `need <= q_bytes` and both offsets are multiples of 256 inside `prefill.q`.
    let w_dst = unsafe { q_base.add(q_bytes - need) };
    // SAFETY: `sf_aligned <= q_bytes` and 256-byte aligned inside `prefill.q`.
    let sf_dst = unsafe { q_base.add(q_bytes - sf_aligned) };
    Ok((w_dst, sf_dst))
}

impl Gb300ModelRunner {
    /// Returns `true` iff `(global_slot, start_pos)` is eligible for Wave 36A `TP=2 / TP=4`
    /// head-parallel & token-split-indexer cold prefill across all ranks.
    #[inline]
    #[must_use]
    pub(crate) fn can_use_tp_prefill(&self, global_slot: usize, start_pos: usize) -> bool {
        self.dp_attn_enabled
            && (self.ep_size == 2 || self.ep_size == 4)
            && self.loaded_uva_experts == 0
            && self.prefill_scratch.is_some()
            && self.scratch.max_batch > 1
            && !self.layers.is_empty()
            && tp_prefill_env_enabled()
            && (start_pos == 0 || self.tp_replica_state == Some((global_slot, start_pos)))
    }

    /// Releases the non-owner TP prefill KV replica in `tp_slot = scratch.max_batch - 1` across
    /// all 4 `paged_kv` sources and re-reserves logical page `0` so Wave 34C bucket-padded decode
    /// graphs (`pos = 0`) never touch an unmapped page.
    ///
    /// # Errors
    ///
    /// Returns an error if logical page `0` of `tp_slot` cannot be re-reserved after eviction.
    pub(crate) fn release_tp_prefill_replica(&mut self) -> Result<()> {
        if let Some((global_slot, _)) = self.tp_replica_state.take() {
            let (owner_rank, _) = self.dp_slot_owner(global_slot);
            if self.ep_rank != owner_rank && !self.scratch.paged_kv.is_empty() {
                let tp_slot = self.scratch.max_batch - 1;
                for src in 0..self.scratch.paged_kv.len() {
                    self.scratch.paged_kv[src].release_slot(tp_slot);
                    while !self.scratch.paged_kv[src]
                        .ensure_writable_page(tp_slot, 0, 0, &self.stream)
                    {
                        if !self.evict_one_prefix_snapshot() {
                            bail!(
                                "release_tp_prefill_replica: failed to re-reserve dummy page 0 on rank={} src={src} tp_slot={tp_slot}",
                                self.ep_rank
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures writable physical KV pages exist locally for `kv_slot` over `[start_pos..end_pos)`.
    fn ensure_local_tp_kv_pages_writable_range(
        &mut self,
        kv_slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<()> {
        if self.scratch.paged_kv.is_empty() || start_pos >= end_pos {
            return Ok(());
        }
        for src in 0..self.scratch.paged_kv.len() {
            let ratio = if src < 3 { 2 } else { 1 };
            let max_clen = self.scratch.compress_max_lens[src];
            let comp_start = (start_pos / ratio).min(max_clen);
            let comp_end = (end_pos / ratio).min(max_clen);
            if comp_start >= comp_end {
                continue;
            }
            let first_lp = comp_start >> KV_PAGE_SHIFT;
            let last_lp = (comp_end - 1) >> KV_PAGE_SHIFT;
            for lp in first_lp..=last_lp {
                let copy_entries = if lp == first_lp {
                    comp_start & KV_PAGE_MASK
                } else {
                    0
                };
                while !self.scratch.paged_kv[src].ensure_writable_page(
                    kv_slot,
                    lp,
                    copy_entries,
                    &self.stream,
                ) {
                    if !self.evict_one_prefix_snapshot() {
                        bail!(
                            "tp_prefill paged KV pool exhausted on rank={} src={src} slot={kv_slot} logical_page={lp}",
                            self.ep_rank
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Pre-warms every TP-sliced cuBLASLt `(M, N, K)` GEMM heuristic used inside
    /// [`Self::forward_tp_prefill_large_body`] for all distinct strip sizes derived from
    /// `(k, dec_k)` on this rank, then synchronizes all `ep_size` threads on `ep_barrier` so no
    /// rank can ever trigger `cuLibraryLoadData()` while a sibling GPU is spinning in P2P Ring.
    ///
    /// # Errors
    ///
    /// Propagates any stream sync error after completing the cross-rank `ep_barrier`.
    pub(crate) fn warm_tp_prefill_cublaslt_and_sync(&mut self, k: usize, dec_k: usize) -> Result<()> {
        if self.ep_size <= 1 || self.layers.is_empty() {
            return Ok(());
        }
        let Some(ps) = self.prefill_scratch.as_ref() else {
            return Ok(());
        };
        let strip_cap = ps.strip_m;
        let mut shapes = [0usize; 4];
        let mut n_shapes = 0usize;
        for raw in [k, dec_k] {
            if raw == 0 {
                continue;
            }
            for cand in [raw.min(strip_cap), raw % strip_cap] {
                if cand > 0 && !shapes[..n_shapes].contains(&cand) {
                    shapes[n_shapes] = cand;
                    n_shapes += 1;
                }
            }
        }

        let ep_n = self.ep_size;
        let rank = self.ep_rank;
        let my_h_count = ds41::NUM_ATTENTION_HEADS / ep_n;
        let my_g_count = ds41::O_GROUPS / ep_n;
        let my_h_start = rank * my_h_count;
        let my_g_start = rank * my_g_count;
        let wq_b_n_start = my_h_start * ds41::HEAD_DIM;
        let wq_b_n_len = my_h_count * ds41::HEAD_DIM;
        let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
        let wq_b_w_off = wq_b_n_start * ds41::Q_LORA_RANK;
        let wq_b_sf_off = (wq_b_n_start >> 7) * (pad_k_q >> 2) * 512;

        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
        let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
        let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
        let wo_a_sf_off = ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
        let wo_b_k_start = my_g_start * ds41::O_LORA_RANK;
        let wo_b_k_len = my_g_count * ds41::O_LORA_RANK;

        let q_base = ps.q.as_ptr().cast_mut().cast::<u8>();
        let q_bytes = ps.q.len() * std::mem::size_of::<u16>();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let d = count_i32(ds41::HIDDEN_SIZE);
        let s = self.stream.raw();
        let mut any_warmed = false;

        for &wm in &shapes[..n_shapes] {
            if self.warmed_tp_prefill_m.contains(&wm) {
                continue;
            }
            any_warmed = true;
            let sm = count_i32(wm);
            let l0 = &self.layers[0];

            // 1. wq_a_kv (replicated) + sliced wq_b
            let _ = unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                    l0.wq_a_kv.weight.as_ptr(),
                    l0.wq_a_kv.scale_swizzled.as_ptr(),
                    ps.qr.as_ptr().cast_mut(),
                    sm,
                    count_i32(l0.wq_a_kv.n),
                    count_i32(l0.wq_a_kv.k),
                    s,
                )
            };
            let _ = unsafe {
                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                    ps.qr.as_ptr(),
                    qr_kv_stride,
                    l0.q_norm.as_ptr(),
                    l0.wq_b.weight.as_ptr().add(wq_b_w_off),
                    l0.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                    ps.q_bf16_ptr(),
                    sm,
                    count_i32(wq_b_n_len),
                    count_i32(ds41::Q_LORA_RANK),
                    ds41::RMS_NORM_EPS,
                    s,
                )
            };

            // 2. Sliced grouped wo_a + K-sliced wo_b
            let _ = unsafe {
                ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                    l0.wo_a.weight.as_ptr().add(wo_a_w_off),
                    l0.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                    ps.o_lora.as_ptr().cast_mut(),
                    sm,
                    count_i32(my_g_count),
                    count_i32(ds41::O_LORA_RANK),
                    count_i32(group_in_dim),
                    s,
                )
            };
            let wo_b_sf_bytes = unsafe {
                ffi::ds_fp8_swizzled_scale_bytes(count_i32(l0.wo_b.n), count_i32(wo_b_k_len))
            };
            if let Ok((w_tmp, sf_tmp)) = carve_q_tail_fp8_slice(
                q_base,
                q_bytes,
                ps.o_lora.as_ptr().cast(),
                ps.o_lora.len() * std::mem::size_of::<u16>(),
                l0.wo_b.n * wo_b_k_len,
                wo_b_sf_bytes,
                "warm_tp_wo_b",
            ) {
                let _ = unsafe {
                    ffi::ds_extract_fp8_kslice_and_swizzle(
                        l0.wo_b.weight.as_ptr().cast(),
                        l0.wo_b.scale.as_ptr().cast(),
                        w_tmp.cast(),
                        sf_tmp.cast(),
                        count_i32(l0.wo_b.n),
                        count_i32(l0.wo_b.k),
                        count_i32(wo_b_k_start),
                        count_i32(wo_b_k_len),
                        s,
                    )
                };
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        ps.o_lora.as_ptr(),
                        w_tmp,
                        sf_tmp,
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.wo_b.n),
                        count_i32(wo_b_k_len),
                        s,
                    )
                };
            }

            // 3. Sliced shared expert (extracting on-the-fly when dp_shared_full)
            if self.dp_shared_full {
                let inter_full = l0.shared_w2.k;
                let inter_len = inter_full / ep_n;
                let inter_start = rank * inter_len;
                let n13 = inter_len * 2;
                let sf13_bytes = unsafe {
                    ffi::ds_fp8_swizzled_scale_bytes(count_i32(n13), count_i32(l0.shared_w13.k))
                };
                if let Ok((w13_tmp, sf13_tmp)) = carve_q_tail_fp8_slice(
                    q_base,
                    q_bytes,
                    ps.ffn_gate.as_ptr().cast(),
                    ps.ffn_gate.len() * std::mem::size_of::<u16>(),
                    n13 * l0.shared_w13.k,
                    sf13_bytes,
                    "warm_tp_shared_w13",
                ) {
                    let _ = unsafe {
                        ffi::ds_extract_fp8_w13_slice_and_swizzle(
                            l0.shared_w13.weight.as_ptr().cast(),
                            l0.shared_w13.scale.as_ptr().cast(),
                            w13_tmp.cast(),
                            sf13_tmp.cast(),
                            count_i32(inter_full),
                            count_i32(l0.shared_w13.k),
                            count_i32(inter_start),
                            count_i32(inter_len),
                            s,
                        )
                    };
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            w13_tmp,
                            sf13_tmp,
                            ps.ffn_gate.as_ptr().cast_mut(),
                            sm,
                            count_i32(n13),
                            count_i32(l0.shared_w13.k),
                            s,
                        )
                    };
                }
                let sf2_bytes = unsafe {
                    ffi::ds_fp8_swizzled_scale_bytes(
                        count_i32(l0.shared_w2.n),
                        count_i32(inter_len),
                    )
                };
                if let Ok((w2_tmp, sf2_tmp)) = carve_q_tail_fp8_slice(
                    q_base,
                    q_bytes,
                    ps.ffn_gate.as_ptr().cast(),
                    ps.ffn_gate.len() * std::mem::size_of::<u16>(),
                    l0.shared_w2.n * inter_len,
                    sf2_bytes,
                    "warm_tp_shared_w2",
                ) {
                    let _ = unsafe {
                        ffi::ds_extract_fp8_kslice_and_swizzle(
                            l0.shared_w2.weight.as_ptr().cast(),
                            l0.shared_w2.scale.as_ptr().cast(),
                            w2_tmp.cast(),
                            sf2_tmp.cast(),
                            count_i32(l0.shared_w2.n),
                            count_i32(inter_full),
                            count_i32(inter_start),
                            count_i32(inter_len),
                            s,
                        )
                    };
                    let _ = unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            w2_tmp,
                            sf2_tmp,
                            ps.sub_out.as_ptr().cast_mut(),
                            sm,
                            count_i32(l0.shared_w2.n),
                            count_i32(inter_len),
                            s,
                        )
                    };
                }
            } else {
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        l0.shared_w13.weight.as_ptr(),
                        l0.shared_w13.scale_swizzled.as_ptr(),
                        ps.ffn_gate.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w13.n),
                        count_i32(l0.shared_w13.k),
                        s,
                    )
                };
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        l0.shared_w2.weight.as_ptr(),
                        l0.shared_w2.scale_swizzled.as_ptr(),
                        ps.sub_out.as_ptr().cast_mut(),
                        sm,
                        count_i32(l0.shared_w2.n),
                        count_i32(l0.shared_w2.k),
                        s,
                    )
                };
            }

            // 4. Router gate + Engram + Compressor + Token-split Indexer GEMMs
            let _ = unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    ps.h_norm.as_ptr(),
                    l0.gate_weight.as_ptr(),
                    ps.gate_logits.as_ptr().cast_mut(),
                    sm,
                    count_i32(ds41::N_ROUTED_EXPERTS),
                    d,
                    s,
                )
            };
            if let Some(eng) = self.layers.iter().find_map(|l| l.engram.as_ref()) {
                let _ = unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        ps.h_hc.as_ptr(),
                        eng.wkv.weight.as_ptr(),
                        eng.wkv.scale_swizzled.as_ptr(),
                        ps.engram_kv_proj.as_ptr().cast_mut(),
                        sm,
                        count_i32(eng.wkv.n),
                        count_i32(eng.wkv.k),
                        s,
                    )
                };
            }
            if let Some((comp, idx)) = self
                .layers
                .iter()
                .find_map(|l| l.compressor.as_ref().zip(l.indexer.as_ref()))
            {
                let _ = unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        ps.h_norm.as_ptr(),
                        comp.wkv.as_ptr(),
                        ps.comp_kv_f32.as_ptr().cast_mut(),
                        sm,
                        count_i32(ds41::HEAD_DIM),
                        d,
                        s,
                    )
                };
                if let Some(ref wk) = idx.wk {
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.comp_latent.as_ptr(),
                            wk.as_ptr(),
                            ps.idx_k_raw_f32.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::INDEX_HEAD_DIM),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    };
                }
                let my_t_cnt = ((wm * (rank + 1)) / ep_n) - ((wm * rank) / ep_n);
                if my_t_cnt > 0 {
                    let tm = count_i32(my_t_cnt);
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            ps.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            ps.idx_w_f32.as_ptr().cast_mut(),
                            tm,
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            s,
                        )
                    };
                    let _ = unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            ps.qr.as_ptr(),
                            qr_kv_stride,
                            l0.q_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            ps.idx_q_bf16.as_ptr().cast_mut(),
                            tm,
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    };
                }
            }
            self.warmed_tp_prefill_m.insert(wm);
        }

        let sync_res = if any_warmed {
            self.stream.sync()
        } else {
            Ok(())
        };
        // Always synchronize all `ep_size` threads before returning (even on CUDA error) so no
        // sibling rank can ever deadlock on `ep_barrier`.
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        sync_res?;
        Ok(())
    }

    /// Lockstep `TP=2 / TP=4` cold prefill executor run identically on ALL ranks `0..ep_size`
    /// (whether `owner_rank == 0` OR `owner_rank > 0`).
    ///
    /// Returns `Ok(Some(in_bank_idx))` indicating which [`super::PrefillInputBank`] was consumed.
    ///
    /// # Errors
    ///
    /// Propagates any KV allocation, bounds, CUDA kernel, or stream synchronization error.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors EpCommand::DpTpPrefillLarge and forward_real_prefill_large parameters"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "linear stream-ordered CUDA sequence keeping cross-rank P2P lockstep explicit"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "single terminal-chunk flag mirroring forward_real_prefill_large"
    )]
    pub(crate) fn forward_tp_prefill_large_body(
        &mut self,
        owner_rank: usize,
        global_slot: usize,
        dp_local_slot: usize,
        start_pos: usize,
        tokens: &[u32],
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        engram_ptrs: [usize; 2],
        engram_ready_ptr: usize,
        enc_min_win_pos: usize,
        dec_min_win_pos: usize,
        encoded_images: &[crate::vision::EncodedImage],
        preset_in_bank_idx: Option<usize>,
    ) -> Result<Option<usize>> {
        let k = tokens.len();
        ensure!(k > 0, "forward_tp_prefill_large_body requires k > 0");
        ensure!(
            self.ep_size == 2 || self.ep_size == 4,
            "forward_tp_prefill_large_body requires ep_size in {{2, 4}} (got {})",
            self.ep_size
        );
        ensure!(
            self.scratch.max_batch > 1,
            "forward_tp_prefill_large_body requires reserved tail tp_slot (max_batch={})",
            self.scratch.max_batch
        );

        let ep_n = self.ep_size;
        let rank = self.ep_rank;
        let is_owner = rank == owner_rank;
        let kv_slot = if is_owner {
            dp_local_slot
        } else {
            self.scratch.max_batch - 1
        };
        let kv_slot_i32 = count_i32(kv_slot);

        // Capture any pre-barrier errors without returning early so every rank reaches
        // `warm_tp_prefill_cublaslt_and_sync`'s `ep_barrier` cleanly with zero deadlock.
        let mut pre_err: Result<()> = self.flush_pending_dspark_seed();
        if start_pos == 0
            && let Err(e) = self.release_tp_prefill_replica()
            && pre_err.is_ok()
        {
            pre_err = Err(e);
        }
        if !is_owner && pre_err.is_ok() {
            if let Err(e) = self.ensure_local_tp_kv_pages_writable_range(kv_slot, start_pos, start_pos + k) {
                pre_err = Err(e);
            }
        }
        if pre_err.is_ok() {
            self.tp_replica_state = Some((global_slot, start_pos + k));
        }

        let n_layers = self.layers.len();
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let win_blk_bytes = enc_layers * blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * blk_bytes;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .context("prefill_scratch required for forward_tp_prefill_large_body")?
            .strip_m;
        let yoco = prefill_yoco_decoder_window(
            start_pos,
            k,
            prompt_len,
            is_final,
            shared_target,
            n_layers,
        );
        let encoder_only_chunk = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
        let need_dspark_seed = is_owner
            && self.dspark.is_some()
            && !encoder_only_chunk
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
        let dspark_tail_m = dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;

        // Owner-only incremental 128-token WindowBlock capture plan (layers 0..=20 + MTP tail).
        let (block_ids, block_mtp_slots, wb_bank_idx) = if is_owner
            && !self.is_probe_mode
            && !self.in_warmup
        {
            let existing_blocks = self.slot_total_win_blocks(dp_local_slot);
            let bids = prefill_completed_window_blocks(
                existing_blocks,
                start_pos,
                k,
                prompt_len,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
            );
            debug_assert!(
                bids.len() <= MAX_WIN_BOUNCE_SLOTS,
                "win_bounce staging capacity must hold completed window blocks"
            );
            let mut mtp_slots = Vec::with_capacity(bids.len());
            let mut next_mtp_slot = 0usize;
            for &b_idx in &bids {
                let blk_start = b_idx * PREFIX_WIN_BLOCK;
                if need_dspark_seed
                    && blk_start >= start_pos + dspark_tail_off
                    && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
                {
                    mtp_slots.push(Some(next_mtp_slot));
                    next_mtp_slot += 1;
                } else {
                    mtp_slots.push(None);
                }
            }
            let bi = if bids.is_empty() {
                None
            } else if let Some(ref mut pool) = self.win_bounce {
                let b_idx = pool.next_bank;
                if let Err(e) = pool.drain_bank(b_idx, &mut self.slot_win_blocks)
                    && pre_err.is_ok()
                {
                    pre_err = Err(e);
                }
                pool.next_bank = b_idx ^ 1;
                Some(b_idx)
            } else {
                None
            };
            (bids, mtp_slots, bi)
        } else {
            (Vec::new(), Vec::new(), None)
        };

        // Prepare ping-pong PrefillInputBank with exact per-rank `kv_slot`.
        let in_bank_idx = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            if k > prefill.max_m && pre_err.is_ok() {
                pre_err = Err(anyhow::anyhow!(
                    "tp_prefill k={k} exceeds PrefillScratch max_m={}",
                    prefill.max_m
                ));
            }
            let idx = match preset_in_bank_idx {
                Some(preset) => {
                    if pre_err.is_ok() {
                        // Rank 0 already wrote token_ids & pos_ids; ensure seq_slots matches `kv_slot`
                        // (important when Rank 0 is NOT the owner and uses `tp_slot = max_batch - 1`!).
                        prefill.input_banks[preset].d_seq_slots.as_mut_slice()[..k]
                            .fill(kv_slot_i32);
                    }
                    preset
                }
                None => {
                    let i = prefill.input_bank_idx;
                    prefill.input_bank_idx = i ^ 1;
                    let bank = &mut prefill.input_banks[i];
                    if bank.in_flight {
                        if let Err(e) = bank.done_ev.sync()
                            && pre_err.is_ok()
                        {
                            pre_err = Err(e);
                        }
                        bank.in_flight = false;
                    }
                    if pre_err.is_ok() {
                        bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(tokens);
                        let pos_sl = bank.d_pos_ids.as_mut_slice();
                        let slot_sl = bank.d_seq_slots.as_mut_slice();
                        for j in 0..k {
                            pos_sl[j] = count_i32(start_pos + j);
                            slot_sl[j] = kv_slot_i32;
                        }
                    }
                    i
                }
            };
            idx
        };
        std::sync::atomic::fence(Ordering::Release);

        // Pre-warm every TP GEMM shape & synchronize all ranks on `ep_barrier` BEFORE checking `pre_err`.
        let warm_res = self.warm_tp_prefill_cublaslt_and_sync(k, yoco.dec_k);
        pre_err?;
        warm_res?;

        let wait_engram = |eng_idx: usize| {
            if engram_ready_ptr != 0 {
                // SAFETY: `engram_ready_ptr` points to Rank 0's live `[AtomicBool; 2]` until `wait_all()` finishes.
                let flags: &[AtomicBool; 2] =
                    unsafe { &*addr_ptr::<[AtomicBool; 2]>(engram_ready_ptr) };
                while !flags[eng_idx].load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
        };

        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let win_bounce_win_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce
                    .as_ref()
                    .map(|p| p.banks[bi].window_kv.as_ptr().cast_mut())
            })
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce
                    .as_ref()
                    .map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut())
            })
            .unwrap_or(std::ptr::null_mut());

        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let q_base_u8 = prefill.q.as_ptr().cast_mut().cast::<u8>();
        let q_total_bytes = prefill.q.len() * std::mem::size_of::<u16>();

        // Precomputed TP=N attention head/group slice offsets (ep_size in {2, 4}).
        let my_h_count = ds41::NUM_ATTENTION_HEADS / ep_n;
        let my_g_count = ds41::O_GROUPS / ep_n;
        let my_h_start = rank * my_h_count;
        let my_g_start = rank * my_g_count;
        let wq_b_n_start = my_h_start * ds41::HEAD_DIM;
        let wq_b_n_len = my_h_count * ds41::HEAD_DIM;
        let pad_k_q = ((ds41::Q_LORA_RANK >> 5) + 3) / 4 * 4;
        let wq_b_w_off = wq_b_n_start * ds41::Q_LORA_RANK;
        let wq_b_sf_off = (wq_b_n_start >> 7) * (pad_k_q >> 2) * 512;

        let group_in_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS;
        let pad_k_woa = ((group_in_dim >> 5) + 3) / 4 * 4;
        let wo_a_w_off = my_g_start * ds41::O_LORA_RANK * group_in_dim;
        let wo_a_sf_off = ((my_g_start * ds41::O_LORA_RANK) >> 7) * (pad_k_woa >> 2) * 512;
        let wo_b_k_start = my_g_start * ds41::O_LORA_RANK;
        let wo_b_k_len = my_g_count * ds41::O_LORA_RANK;

        // Owner always commits trailing 256-tok window_kv (for decode/next chunk); non-owner only
        // needs window_kv committed when `!is_final` (so multi-chunk cold prefill has exact SWA KV).
        let need_win_commit = is_owner || !is_final;

        for lid in 0..yoco.active_layers {
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            let is_dec = lid >= ENC_SWA_LAYERS;
            let l_off = if is_dec { yoco.dec_off } else { 0 };
            let l_k = if is_dec { yoco.dec_k } else { k };
            let l_m = count_i32(l_k);
            let l_start_pos = start_pos + l_off;
            let l_min_win_pos = if is_dec {
                if yoco.dec_off > 0 {
                    l_start_pos.max(dec_min_win_pos)
                } else {
                    dec_min_win_pos
                }
            } else {
                enc_min_win_pos
            };
            // SAFETY: `l_off <= k <= prefill.max_m` keeps every offset strictly inside allocated slabs.
            let h_a_l = unsafe { h_a.add(l_off * hc_u * d_u) };
            let h_alt_l = unsafe { h_b.add(l_off * hc_u * d_u) };
            let pm_a_l = unsafe { pm_a.add(l_off * hc_u) };
            let pm_alt_l = unsafe { pm_b.add(l_off * hc_u) };
            let pos_l = unsafe { in_bank.d_pos_ids.as_ptr().add(l_off) };
            let slot_l = unsafe { in_bank.d_seq_slots.as_ptr().add(l_off) };
            let cand_l = unsafe {
                prefill
                    .cand_blocks
                    .as_ptr()
                    .cast_mut()
                    .add(l_off * ds41::CANDIDATE_TOPK_BLOCKS)
            };
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            // Layer 0: replicated embed + vision image injection + h_hc init across all ranks.
            if lid == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            s,
                        )
                    },
                    "tp_prefill_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "tp_prefill_embed_expand_hc",
                    )?;
                }
                if !encoded_images.is_empty()
                    && let Some(ref vis) = self.vision
                {
                    unsafe {
                        vis.inject_into_chunk(encoded_images, start_pos, k, h_a, &self.stream)?;
                    }
                }
            }

            // Replicated Engram at Layers 1 & 14 reading Rank 0's portable pinned staging.
            if let Some(ref eng) = layer.engram {
                wait_engram(eng.layer_hash_idx);
                let eng_base = addr_ptr::<u16>(engram_ptrs[eng.layer_hash_idx]);
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                eng_base.add(so * eng_row),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                prefill.engram_kv_proj.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        },
                        "tp_prefill_engram_wkv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_engram_gate_bf16(
                                h_a.add(so * hc_u * d_u),
                                prefill.engram_kv_proj.as_ptr(),
                                eng.q_weight.as_ptr(),
                                eng.k_weight.as_ptr(),
                                count_i32(sub_m),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_engram_gate",
                    )?;
                    so += sub_m;
                }
            }

            // Owner-only DSpark hidden extraction on L37..=L39 (`dspark_main_hidden` aliases dead `cand_blocks`).
            if need_dspark_seed && (37..=39).contains(&lid) {
                debug_assert!(layer.indexer.is_none(), "L37..L39 must not read cand_blocks");
                let dsp_rel_off = l_k - dspark_tail_m;
                check_cuda(
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a_l.add(dsp_rel_off * hc_u * d_u),
                            prefill.dspark_main_hidden_ptr(),
                            count_i32(lid - 37),
                            3,
                            count_i32(dspark_tail_m),
                            d,
                            hc,
                            s,
                        )
                    },
                    "tp_prefill_dspark_extract_hc_mean",
                )?;
            }

            // Stage prior valid sliding window from `window_kv[lid][kv_slot]` into rolling `prefill_win_kv`.
            let win_slot_off = (lid * max_b + kv_slot) * win_ring_bytes;
            let win_slot_ptr =
                unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
            let copy_prev = l_start_pos
                .saturating_sub(l_min_win_pos)
                .min(ds41::SLIDING_WINDOW);
            if copy_prev > 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            win_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(l_start_pos),
                            count_i32(copy_prev),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "tp_prefill_win_kv_prepare",
                )?;
            }

            // Wave 27A Dead-L20 Skip: on non-terminal encoder-only chunks, Layer 20 ONLY needs
            // `window_kv[20]` + `paged_kv[3]` (+ owner WindowBlock D2H), then `break` immediately!
            let is_dead_l20 = encoder_only_chunk && lid == ENC_SWA_LAYERS - 1;
            let is_dead_l39 = is_last && !is_final && layer.compressor.is_none();
            if is_dead_l20 || is_dead_l39 {
                let mut so = 0usize;
                while so < l_k {
                    let sub_m = (l_k - so).min(strip_m);
                    let sm = count_i32(sub_m);
                    let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                    let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                    let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                    let pos_strip = unsafe { pos_l.add(so) };
                    let slot_s = unsafe { slot_l.add(so) };

                    check_cuda(
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a_s,
                                pm_a_s,
                                layer.attn_norm.as_ptr(),
                                h_norm_s,
                                sm,
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_tail_pre_attn_norm",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        },
                        "tp_prefill_tail_wq_a_kv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                pos_strip,
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_tail_kv_scatter",
                    )?;
                    if let (Some(idx), Some(comp)) =
                        (layer.indexer.as_ref(), layer.compressor.as_ref())
                    {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    comp.wkv.as_ptr(),
                                    prefill.comp_kv_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "tp_prefill_tail_comp_wkv",
                        )?;
                        let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                            check_cuda(
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        wg.as_ptr(),
                                        prefill.comp_sc_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "tp_prefill_tail_comp_wgate",
                            )?;
                            (
                                prefill.comp_sc_f32.as_ptr(),
                                self.scratch.comp_kv_state[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                                self.scratch.comp_sc_state[comp.kv_src_idx]
                                    .as_ptr()
                                    .cast_mut(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        check_cuda(
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    prefill.comp_kv_f32.as_ptr(),
                                    sc_ptr,
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    pos_strip,
                                    slot_s,
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "tp_prefill_tail_comp_pool_norm",
                        )?;
                        let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                        let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    prefill.comp_latent.as_ptr(),
                                    wk.as_ptr(),
                                    prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::HEAD_DIM),
                                    s,
                                )
                            },
                            "tp_prefill_tail_indexer_wk",
                        )?;
                        check_cuda(
                            unsafe {
                                let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                    prefill.idx_k_raw_f32.as_ptr(),
                                    kn.as_ptr(),
                                    prefill.comp_latent.as_ptr(),
                                    rope_ptr,
                                    pos_strip,
                                    slot_s,
                                    pkv.index_k_pool.as_ptr().cast_mut(),
                                    pkv.compress_kv_pool.as_ptr().cast_mut(),
                                    pkv.page_table.as_ptr(),
                                    pkv.max_pages_i32(),
                                    count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                    sm,
                                    count_i32(comp.ratio),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "tp_prefill_tail_indexer_append_k",
                        )?;
                    }
                    // Owner-only WindowBlock D2H capture for Layer 20 (`lid < enc_layers`).
                    if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                        let strip_start = l_start_pos + so;
                        let strip_end = strip_start + sub_m;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > strip_start && b_end <= strip_end {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                                let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
                                check_cuda(
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_bytes,
                                            s,
                                        )
                                    },
                                    "tp_prefill_tail_blk_save_win_kv",
                                )?;
                            }
                        }
                    }
                    so += sub_m;
                }
                if need_win_commit {
                    check_cuda(
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_mxfp8(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(l_start_pos),
                                l_m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                s,
                            )
                        },
                        "tp_prefill_tail_win_kv_commit",
                    )?;
                }
                break;
            }

            // Active KV source pointers for Sparse MLA (bound to `kv_slot` on every rank).
            let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let pkv = &self.scratch.paged_kv[src];
                    (
                        pkv.compress_kv_pool.as_ptr(),
                        pkv.slot_page_table_ptr(kv_slot),
                        pkv.max_pages_i32(),
                        count_i32(clen),
                        count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                    )
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0,
                        count_i32(ds41::SLIDING_WINDOW),
                    )
                };

            let mut aux_d2h_pending = false;
            let mut so = 0usize;
            while so < l_k {
                let sub_m = (l_k - so).min(strip_m);
                let sm = count_i32(sub_m);
                let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                let h_b_strip = unsafe { h_alt_l.add(so * hc_u * d_u) };
                let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                let sub_out_s = unsafe { prefill.sub_out.as_ptr().cast_mut().add(so * d_u) };
                if aux_d2h_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    aux_d2h_pending = false;
                }
                let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                let pm_b_strip = unsafe { pm_alt_l.add(so * hc_u) };
                let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                let comb_s = unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                let pos_strip = unsafe { pos_l.add(so) };
                let slot_s = unsafe { slot_l.add(so) };
                let topk_s = unsafe {
                    prefill
                        .d_active_topk_idxs
                        .as_ptr()
                        .cast_mut()
                        .add((l_off + so) * topk_row)
                };
                let cand_s = unsafe { cand_l.add(so * ds41::CANDIDATE_TOPK_BLOCKS) };

                // 1. Pre-attn norm + wq_a_kv + kv_scatter + compressor + indexer_append_k (into `kv_slot`).
                check_cuda(
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a_s,
                            pm_a_s,
                            layer.attn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_hc_pre_attn_norm",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            prefill.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "tp_prefill_wq_a_kv",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                            prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            pos_strip,
                            prefill.d_zero_slots.as_ptr(),
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(PREFILL_WIN_RING),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_kv_scatter",
                )?;
                if let (Some(idx), Some(comp)) =
                    (layer.indexer.as_ref(), layer.compressor.as_ref())
                {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                comp.wkv.as_ptr(),
                                prefill.comp_kv_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                d,
                                s,
                            )
                        },
                        "tp_prefill_comp_wkv",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    wg.as_ptr(),
                                    prefill.comp_sc_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "tp_prefill_comp_wgate",
                        )?;
                        (
                            prefill.comp_sc_f32.as_ptr(),
                            self.scratch.comp_kv_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut(),
                            self.scratch.comp_sc_state[comp.kv_src_idx]
                                .as_ptr()
                                .cast_mut(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    check_cuda(
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                prefill.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                pos_strip,
                                slot_s,
                                prefill.comp_latent.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::HEAD_DIM),
                                count_i32(comp.ratio),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_comp_pool_norm",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                prefill.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "tp_prefill_indexer_wk",
                    )?;
                    check_cuda(
                        unsafe {
                            let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                            ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                prefill.idx_k_raw_f32.as_ptr(),
                                kn.as_ptr(),
                                prefill.comp_latent.as_ptr(),
                                rope_ptr,
                                pos_strip,
                                slot_s,
                                pkv.index_k_pool.as_ptr().cast_mut(),
                                pkv.compress_kv_pool.as_ptr().cast_mut(),
                                pkv.page_table.as_ptr(),
                                pkv.max_pages_i32(),
                                count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                sm,
                                count_i32(comp.ratio),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_indexer_append_k",
                    )?;
                }

                // 2. Token-Split TP=N Lightning Indexer on indexer layers (2, 8, 14, 20, 24, 28, 32, 36).
                if let Some(ref idx) = layer.indexer {
                    let mut rank_tok_counts = [0i32; 16];
                    for r in 0..ep_n {
                        let r0 = (sub_m * r) / ep_n;
                        let r1 = (sub_m * (r + 1)) / ep_n;
                        rank_tok_counts[r] = count_i32(r1 - r0);
                    }
                    let my_t_start = (sub_m * rank) / ep_n;
                    let my_t_end = (sub_m * (rank + 1)) / ep_n;
                    let my_t_cnt = my_t_end - my_t_start;

                    if my_t_cnt > 0 {
                        let tm = count_i32(my_t_cnt);
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s.add(my_t_start * d_u),
                                    idx.weights_proj.as_ptr(),
                                    prefill.idx_w_f32.as_ptr().cast_mut(),
                                    tm,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    d,
                                    s,
                                )
                            },
                            "tp_prefill_indexer_weights_proj",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                    prefill.qr.as_ptr().add(my_t_start * (ds41::Q_LORA_RANK + ds41::HEAD_DIM)),
                                    qr_kv_stride,
                                    layer.q_norm.as_ptr(),
                                    idx.wq_b.weight.as_ptr(),
                                    idx.wq_b.scale_swizzled.as_ptr(),
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    tm,
                                    count_i32(idx.wq_b.n),
                                    count_i32(idx.wq_b.k),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "tp_prefill_indexer_wq_b",
                        )?;
                        check_cuda(
                            unsafe {
                                ffi::ds_rope_bf16(
                                    prefill.idx_q_bf16.as_ptr().cast_mut(),
                                    rope_ptr,
                                    pos_strip.add(my_t_start),
                                    tm,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    0,
                                    s,
                                )
                            },
                            "tp_prefill_indexer_rope_q",
                        )?;
                        let cand_mode = match lid {
                            ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                            layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                            _ => 0,
                        };
                        let max_cand_blocks = self
                            .scratch
                            .max_seq_len
                            .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                        let max_pos_in_slice = l_start_pos + so + my_t_end.saturating_sub(1);
                        let (score_stride, cand_block_stride, idx_batch) =
                            prefill_indexer_compact_plan(
                                max_pos_in_slice,
                                my_t_cnt,
                                idx.ratio,
                                self.scratch.compress_max_lens[idx.kv_src_idx],
                                cand_mode,
                                prefill.idx_score_scratch.len(),
                                prefill.cand_block_scores.len(),
                            );
                        let mut off = 0usize;
                        while off < my_t_cnt {
                            let sub = (my_t_cnt - off).min(idx_batch);
                            check_cuda(
                                unsafe {
                                    let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                    ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                        prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                        prefill.idx_w_f32.as_ptr().add(off * ds41::INDEX_N_HEADS),
                                        pkv.index_k_pool.as_ptr(),
                                        pkv.page_table.as_ptr(),
                                        pkv.max_pages_i32(),
                                        pos_strip.add(my_t_start + off),
                                        slot_s.add(my_t_start + off),
                                        prefill.idx_score_scratch.as_ptr().cast_mut(),
                                        prefill.cand_block_scores.as_ptr().cast_mut(),
                                        cand_s.add((my_t_start + off) * ds41::CANDIDATE_TOPK_BLOCKS),
                                        topk_s.add((my_t_start + off) * topk_row),
                                        count_i32(sub),
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(PREFILL_WIN_RING),
                                        count_i32(ds41::INDEX_TOPK),
                                        count_i32(idx.ratio),
                                        count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                        count_i32(score_stride),
                                        count_i32(max_cand_blocks),
                                        count_i32(cand_block_stride),
                                        count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                        count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                        cand_mode,
                                        count_i32(ds41::INDEX_N_HEADS),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        s,
                                    )
                                },
                                "tp_prefill_indexer_score_topk",
                            )?;
                            off += sub;
                        }
                    }

                    // In-place P2P All-Gather of `[sub_m, 640]` `i32` (`2560 B/row`) across all ranks.
                    check_cuda(
                        unsafe {
                            ffi::ds_p2p_allgather_var_bytes(
                                count_i32(rank),
                                if my_t_cnt > 0 {
                                    topk_s.add(my_t_start * topk_row).cast()
                                } else {
                                    std::ptr::null()
                                },
                                topk_s.cast(),
                                rank_tok_counts.as_ptr(),
                                count_i32(topk_row * std::mem::size_of::<i32>()),
                                s,
                            )
                        },
                        "tp_prefill_allgather_topk",
                    )?;

                    // On Layer 20 when decoder layers run (`!encoder_only_chunk`), gather only the
                    // trailing `[yoco.dec_off .. yoco.dec_off + yoco.dec_k)` rows of `cand_blocks`
                    // (chunked to <= 2048 rows/call so per-rank payload stays <= 8 MiB even at EP=2).
                    if lid == ds41::CANDIDATE_SOURCE_LAYER_ID && !encoder_only_chunk && yoco.dec_k > 0
                    {
                        let need_s = yoco.dec_off.saturating_sub(so).min(sub_m);
                        let need_e = (yoco.dec_off + yoco.dec_k).saturating_sub(so).min(sub_m);
                        let mut c_pos = need_s;
                        while c_pos < need_e {
                            let c_end = (c_pos + 2048).min(need_e);
                            let mut cand_rc = [0i32; 16];
                            let mut my_ov_s = 0usize;
                            let mut my_ov_cnt = 0usize;
                            for r in 0..ep_n {
                                let rs = (sub_m * r) / ep_n;
                                let re = (sub_m * (r + 1)) / ep_n;
                                let os = rs.max(c_pos);
                                let oe = re.min(c_end);
                                let oc = oe.saturating_sub(os);
                                cand_rc[r] = count_i32(oc);
                                if r == rank {
                                    my_ov_s = os;
                                    my_ov_cnt = oc;
                                }
                            }
                            check_cuda(
                                unsafe {
                                    ffi::ds_p2p_allgather_var_bytes(
                                        count_i32(rank),
                                        if my_ov_cnt > 0 {
                                            cand_s
                                                .add(my_ov_s * ds41::CANDIDATE_TOPK_BLOCKS)
                                                .cast()
                                        } else {
                                            std::ptr::null()
                                        },
                                        cand_s.add(c_pos * ds41::CANDIDATE_TOPK_BLOCKS).cast(),
                                        cand_rc.as_ptr(),
                                        count_i32(
                                            ds41::CANDIDATE_TOPK_BLOCKS
                                                * std::mem::size_of::<i32>(),
                                        ),
                                        s,
                                    )
                                },
                                "tp_prefill_allgather_cand_blocks",
                            )?;
                            c_pos = c_end;
                        }
                    }
                } else if layer.compress_ratio == 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_build_window_topk_idxs_ring(
                                pos_strip,
                                topk_s,
                                sm,
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(PREFILL_WIN_RING),
                                s,
                            )
                        },
                        "tp_prefill_build_window_topk_idxs",
                    )?;
                }

                // 3. Head-Parallel TP=N Attention: sliced `wq_b` -> MLA -> sliced `wo_a` -> K-sliced `wo_b`.
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            prefill.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr().add(wq_b_w_off),
                            layer.wq_b.scale_swizzled.as_ptr().add(wq_b_sf_off),
                            prefill.q_bf16_ptr(),
                            sm,
                            count_i32(wq_b_n_len),
                            count_i32(ds41::Q_LORA_RANK),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_q_norm_wq_b_slice",
                )?;
                if l_min_win_pos > 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_mask_window_topk_before_pos(
                                pos_strip,
                                topk_s,
                                sm,
                                count_i32(topk_row),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        },
                        "tp_prefill_mask_window_topk_bounded",
                    )?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
                            prefill.q_bf16_ptr(),
                            prefill.prefill_win_kv.as_ptr(),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
                            prefill.d_zero_slots.as_ptr(),
                            layer.attn_sink.as_ptr().add(my_h_start),
                            topk_s,
                            rope_ptr,
                            pos_strip,
                            sm,
                            count_i32(my_h_count),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(my_g_count),
                            count_i32(PREFILL_WIN_RING),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            count_i32(l_min_win_pos),
                            s,
                        )
                    },
                    "tp_prefill_sparse_mla_attn_slice",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr().add(wo_a_w_off),
                            layer.wo_a.scale_swizzled.as_ptr().add(wo_a_sf_off),
                            prefill.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(my_g_count),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(group_in_dim),
                            s,
                        )
                    },
                    "tp_prefill_grouped_wo_a_slice",
                )?;

                let wo_b_sf_bytes = unsafe {
                    ffi::ds_fp8_swizzled_scale_bytes(
                        count_i32(layer.wo_b.n),
                        count_i32(wo_b_k_len),
                    )
                };
                let (wo_b_w_tmp, wo_b_sf_tmp) = carve_q_tail_fp8_slice(
                    q_base_u8,
                    q_total_bytes,
                    prefill.o_lora.as_ptr().cast(),
                    prefill.o_lora.len() * std::mem::size_of::<u16>(),
                    layer.wo_b.n * wo_b_k_len,
                    wo_b_sf_bytes,
                    "tp_prefill_wo_b_kslice",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_extract_fp8_kslice_and_swizzle(
                            layer.wo_b.weight.as_ptr().cast(),
                            layer.wo_b.scale.as_ptr().cast(),
                            wo_b_w_tmp.cast(),
                            wo_b_sf_tmp.cast(),
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            count_i32(wo_b_k_start),
                            count_i32(wo_b_k_len),
                            s,
                        )
                    },
                    "tp_prefill_extract_wo_b_kslice",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.o_lora.as_ptr(),
                            wo_b_w_tmp,
                            wo_b_sf_tmp,
                            sub_out_s,
                            sm,
                            count_i32(layer.wo_b.n),
                            count_i32(wo_b_k_len),
                            s,
                        )
                    },
                    "tp_prefill_wo_b_slice",
                )?;

                // Overlap `hc_attn_mixes` on `aux_stream` behind `ds_p2p_allreduce_bf16` on `stream`!
                self.ev_fork_attn.record(&self.stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a_s,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b_strip,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            aux,
                        )
                    },
                    "tp_prefill_hc_attn_mixes_aux",
                )?;
                self.ev_join_attn.record(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16(
                            count_i32(rank),
                            sub_out_s,
                            sub_out_s,
                            count_i32(sub_m * d_u),
                            s,
                        )
                    },
                    "tp_prefill_attn_allreduce_bf16",
                )?;
                self.ev_join_attn.wait_on(&self.stream)?;

                // 4. Fused `hc_post_attn` + `pre_ffn_norm` + MXFP8 aux prequant (`out_extra = 4`).
                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            sub_out_s,
                            std::ptr::null_mut(),
                            h_a_s,
                            post_s,
                            comb_s,
                            h_b_strip,
                            pm_b_strip,
                            layer.ffn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            0,
                            0,
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_hc_post_attn_pre_ffn_norm",
                )?;

                // 5. Sliced Shared Expert (1/N per rank -> folded into final FFN AllReduce!).
                if self.dp_shared_full {
                    let inter_full = layer.shared_w2.k;
                    let inter_len = inter_full / ep_n;
                    let inter_start = rank * inter_len;
                    let n13 = inter_len * 2;
                    let sf13_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(n13),
                            count_i32(layer.shared_w13.k),
                        )
                    };
                    let (w13_tmp, sf13_tmp) = carve_q_tail_fp8_slice(
                        q_base_u8,
                        q_total_bytes,
                        prefill.ffn_gate.as_ptr().cast(),
                        prefill.ffn_gate.len() * std::mem::size_of::<u16>(),
                        n13 * layer.shared_w13.k,
                        sf13_bytes,
                        "tp_prefill_shared_w13_slice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_fp8_w13_slice_and_swizzle(
                                layer.shared_w13.weight.as_ptr().cast(),
                                layer.shared_w13.scale.as_ptr().cast(),
                                w13_tmp.cast(),
                                sf13_tmp.cast(),
                                count_i32(inter_full),
                                count_i32(layer.shared_w13.k),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_extract_shared_w13",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w13_tmp,
                                sf13_tmp,
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(n13),
                                count_i32(layer.shared_w13.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w13",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                prefill.ffn_gate.as_ptr(),
                                sm,
                                count_i32(inter_len),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "tp_prefill_shared_swiglu",
                    )?;
                    let sf2_bytes = unsafe {
                        ffi::ds_fp8_swizzled_scale_bytes(
                            count_i32(layer.shared_w2.n),
                            count_i32(inter_len),
                        )
                    };
                    let (w2_tmp, sf2_tmp) = carve_q_tail_fp8_slice(
                        q_base_u8,
                        q_total_bytes,
                        prefill.ffn_gate.as_ptr().cast(),
                        prefill.ffn_gate.len() * std::mem::size_of::<u16>(),
                        layer.shared_w2.n * inter_len,
                        sf2_bytes,
                        "tp_prefill_shared_w2_slice",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_extract_fp8_kslice_and_swizzle(
                                layer.shared_w2.weight.as_ptr().cast(),
                                layer.shared_w2.scale.as_ptr().cast(),
                                w2_tmp.cast(),
                                sf2_tmp.cast(),
                                count_i32(layer.shared_w2.n),
                                count_i32(inter_full),
                                count_i32(inter_start),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_extract_shared_w2",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                w2_tmp,
                                sf2_tmp,
                                sub_out_s,
                                sm,
                                count_i32(layer.shared_w2.n),
                                count_i32(inter_len),
                                s,
                            )
                        },
                        "tp_prefill_shared_w2",
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w13.weight.as_ptr(),
                                layer.shared_w13.scale_swizzled.as_ptr(),
                                prefill.ffn_gate.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.shared_w13.n),
                                count_i32(layer.shared_w13.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w13_sharded",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_swiglu_stacked_mxfp8_aux(
                                prefill.ffn_gate.as_ptr(),
                                sm,
                                count_i32(layer.shared_w2.k),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "tp_prefill_shared_swiglu_sharded",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                layer.shared_w2.weight.as_ptr(),
                                layer.shared_w2.scale_swizzled.as_ptr(),
                                sub_out_s,
                                sm,
                                count_i32(layer.shared_w2.n),
                                count_i32(layer.shared_w2.k),
                                s,
                            )
                        },
                        "tp_prefill_shared_w2_sharded",
                    )?;
                }

                // Owner-only async 128-token WindowBlock D2H capture on `aux_stream`.
                if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                    let strip_start = l_start_pos + so;
                    let strip_end = strip_start + sub_m;
                    let mut launched_any = false;
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                        if b_end > strip_start && b_end <= strip_end {
                            if !launched_any {
                                self.ev_fork_attn.record(&self.stream)?;
                                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                launched_any = true;
                            }
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_win_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_bytes,
                                        aux,
                                    )
                                },
                                "tp_prefill_blk_save_win_kv",
                            )?;
                        }
                    }
                    if launched_any {
                        self.ev_join_kv.record(&self.aux_stream)?;
                        aux_d2h_pending = true;
                    }
                }

                check_cuda(
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b_strip,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a_s,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "tp_prefill_hc_ffn_mixes",
                )?;

                so += sub_m;
            }

            // Overlap trailing 256-token `window_kv` commit on `aux_stream` behind full-chunk MoE.
            if need_win_commit {
                self.ev_fork_attn.record(&self.stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_mxfp8(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            count_i32(l_start_pos),
                            l_m,
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            aux,
                        )
                    },
                    "tp_prefill_win_kv_commit_aux",
                )?;
                self.ev_join_kv.record(&self.aux_stream)?;
            }

            // 6. Full `l_k`-token EP=N Routed MoE + Single `ds_p2p_allreduce_add_f32_to_bf16`
            //    (ZERO `dp_prefill_broadcast_h_norm` since `prefill.h_norm` is already bit-identical!).
            let mut g_so = 0usize;
            while g_so < l_k {
                let sub_m = (l_k - g_so).min(strip_m);
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr().add(g_so * d_u),
                            layer.gate_weight.as_ptr(),
                            prefill.gate_logits.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "tp_prefill_moe_gate_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            prefill.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            prefill
                                .moe_weights
                                .as_ptr()
                                .cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            prefill
                                .moe_indices
                                .as_ptr()
                                .cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "tp_prefill_moe_gate_topk",
                )?;
                g_so += sub_m;
            }

            let partials = prefill.q_or_shared.as_ptr().cast_mut();
            let topk_e = count_i32(ds41::NUM_EXPERTS_PER_TOK);
            check_cuda(
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_forward(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        std::ptr::null_mut(),
                        prefill.moe_act_f16_ptr(),
                        partials,
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        l_m,
                        topk_e,
                        count_i32(layer.n_routed_experts),
                        d,
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "tp_prefill_ep_moe_forward",
            )?;

            if need_win_commit || aux_d2h_pending {
                self.ev_join_kv.wait_on(&self.stream)?;
            }

            // Fold 1/N shared BF16 (`prefill.sub_out`) + 1/N routed F32 (`partials`) across all ranks.
            check_cuda(
                unsafe {
                    ffi::ds_p2p_allreduce_add_f32_to_bf16(
                        count_i32(rank),
                        prefill.sub_out.as_ptr(),
                        partials,
                        prefill.sub_out.as_ptr().cast_mut(),
                        count_i32(l_k * d_u),
                        s,
                    )
                },
                "tp_prefill_ffn_allreduce",
            )?;

            if is_last {
                if is_final {
                    let last = l_k - 1;
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                prefill.sub_out.as_ptr().add(last * d_u),
                                std::ptr::null_mut(),
                                h_alt_l.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a_l.add(last * hc_u * d_u),
                                pm_a_l.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut(),
                                1,
                                0,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_hc_post_ffn_final_norm_last",
                    )?;
                }
            } else {
                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_bf16(
                            prefill.sub_out.as_ptr(),
                            h_alt_l,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a_l,
                            l_m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "tp_prefill_hc_post_ffn",
                )?;
            }
        }

        // Final-token sharded `lm_head` + P2P gather onto Rank 0 (ZERO `h_norm` broadcast!).
        if is_final
            && let Some(ref head) = self.head_weight
            && let Some(ref local_logits) = self.head_local_logits
        {
            check_cuda(
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        prefill.h_norm.as_ptr(),
                        head.as_ptr(),
                        local_logits.as_ptr().cast_mut(),
                        1,
                        count_i32(self.head_local_vocab),
                        d,
                        s,
                    )
                },
                "tp_prefill_lm_head_sharded",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_p2p_gather_vocab_f32(
                        count_i32(rank),
                        0,
                        local_logits.as_ptr(),
                        1,
                        count_i32(self.head_vocab_offset),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "tp_prefill_lm_head_p2p_gather",
            )?;
            if rank == 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_argmax_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.out_ids.as_ptr().cast_mut(),
                            1,
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "tp_prefill_argmax_last_tok",
                )?;
            }
        }

        // Owner-only tail DSpark-5 MTP KV seeding + MTP WindowBlock D2H capture.
        if need_dspark_seed
            && let Some(ref dsp) = self.dspark
        {
            let mut so = 0usize;
            while so < dspark_tail_m {
                let sub_m = (dspark_tail_m - so).min(strip_m);
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                            count_i32(sub_m),
                            count_i32(dsp.main_proj.n),
                            count_i32(dsp.main_proj.k),
                            s,
                        )
                    },
                    "tp_prefill_dspark_main_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            prefill.sub_out.as_ptr().add(so * d_u),
                            dsp.main_norm.as_ptr(),
                            prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                            count_i32(sub_m),
                            d,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "tp_prefill_dspark_main_norm",
                )?;
                so += sub_m;
            }
            for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                let mtp_slot_off = (m_lid * max_b + dp_local_slot) * win_ring_bytes;
                let mtp_slot_ptr =
                    unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            mtp_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "tp_prefill_dspark_win_prepare",
                )?;
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.h_norm.as_ptr().add(so * d_u),
                                dlayer.wkv.weight.as_ptr(),
                                dlayer.wkv.scale_swizzled.as_ptr(),
                                prefill.comp_latent.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(dlayer.wkv.n),
                                count_i32(dlayer.wkv.k),
                                s,
                            )
                        },
                        "tp_prefill_dspark_seed_wkv",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.comp_latent.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                in_bank.d_pos_ids.as_ptr().add(dspark_tail_off + so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "tp_prefill_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_mxfp8(
                            prefill.prefill_win_kv.as_ptr(),
                            mtp_slot_ptr,
                            count_i32(start_pos + dspark_tail_off),
                            count_i32(dspark_tail_m),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "tp_prefill_dspark_win_commit",
                )?;
                if !win_bounce_mtp_ptr.is_null() {
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        if let Some(ms) = block_mtp_slots[bounce_slot] {
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = ms * mtp_blk_bytes + m_lid * blk_bytes;
                            check_cuda(
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_mtp_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_bytes,
                                        s,
                                    )
                                },
                                "tp_prefill_blk_save_mtp_win_kv",
                            )?;
                        }
                    }
                }
            }
        }

        // Record completion events, update owner bounded-replay / WindowBlock state, and sync.
        in_bank.done_ev.record(&self.stream)?;
        if is_owner {
            let chunk_end = start_pos + k;
            if let Some(p) = self.slot_enc_min_win_pos.get_mut(dp_local_slot)
                && *p > 0
                && chunk_end >= *p + ds41::SLIDING_WINDOW
            {
                *p = 0;
            }
            if !encoder_only_chunk
                && let Some(p) = self.slot_dec_min_win_pos.get_mut(dp_local_slot)
                && *p > 0
                && chunk_end >= *p + ds41::SLIDING_WINDOW
            {
                *p = 0;
            }
            if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
                let bank = &mut pool.banks[bi];
                bank.ready_ev.record(&self.stream)?;
                bank.dma_in_flight = true;
                for (bounce_slot, &block_idx) in block_ids.iter().enumerate() {
                    bank.pending.push(PendingWinBlock {
                        seq_slot: dp_local_slot,
                        block_idx,
                        bounce_slot,
                        mtp_bounce_slot: block_mtp_slots[bounce_slot],
                    });
                }
            }
        }

        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = false;
        }
        if is_final {
            if is_owner {
                self.flush_pending_win_blocks()?;
            }
            self.release_tp_prefill_replica()?;
        }
        if rank > 0 {
            self.step_arena.reset();
        }
        Ok(Some(in_bank_idx))
    }
}
