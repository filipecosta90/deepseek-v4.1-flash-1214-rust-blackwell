use crate::nums::{count_i32, id_usize, size_f32};

use super::{
    Context, CudaGraphExec, CudaStream, DSPARK_MAX_BATCH_STREAMS, DsparkBatchItem, DsparkState,
    Gb300ModelRunner, Result, WIN_KV_BYTES, WINDOW_RING_CAP, bail, check_cuda, ds41, ensure, ffi,
    next_uniform_f32,
};


/// Per-stream draft tokens (`[u32; DSPARK_MAX_K]`) and raw confidence rates (`[f32; DSPARK_MAX_K]`)
/// returned by `dspark_draft_batch`.
pub(super) type DsparkBatchDraftOutput = (
    Vec<[u32; crate::dspark_control::DSPARK_MAX_K]>,
    Vec<[f32; crate::dspark_control::DSPARK_MAX_K]>,
);

/// Maps a requested `DSpark` draft depth (`1..=11`) onto its compact graphed block size
/// (`5`, `7`, `9`, or `11`).
#[inline]
pub(super) const fn dspark_block_for_k(draft_k: usize) -> usize {
    if draft_k > 9 {
        11
    } else if draft_k > 7 {
        9
    } else if draft_k > 5 {
        7
    } else {
        ds41::DSPARK_BLOCK_SIZE
    }
}

/// Encodes a `DSpark` block size (`5`, `7`, `9`, or `11`) into bits `4..=5` of the `u8` DP graph
/// tag (`0x00`, `0x10`, `0x20`, `0x30`), keeping `(k_steps in 0..=15, block, has_top_p, is_prob)`
/// collision-free.
#[inline]
const fn dspark_block_tag_bits(block: usize) -> u8 {
    if block <= ds41::DSPARK_BLOCK_SIZE {
        0x00
    } else if block <= 7 {
        0x10
    } else if block <= 9 {
        0x20
    } else {
        0x30
    }
}

/// Whether Wave 32C Top-256 fused DSpark Markov argmax is enabled (`SAGE_DSPARK_TOPK_MARKOV`, default ON).
#[inline]
fn dspark_use_topk_markov() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SAGE_DSPARK_TOPK_MARKOV").map_or(true, |v| v != "0" && v != "false")
    })
}

/// Which Markov sampling kernel the recorded DSpark-5 draft graph launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsparkDraftMath {
    /// Greody argmax over the Markov-augmented draft logits.
    Greedy,
    /// Exact probabilistic sampling from the Markov-augmented draft logits.
    Probabilistic,
}

impl DsparkDraftMath {
    /// Reports whether the draft graph samples instead of taking the argmax.
    #[inline]
    fn samples(self) -> bool {
        matches!(self, Self::Probabilistic)
    }
}

impl DsparkState {}

impl Gb300ModelRunner {
    /// Borrows the loaded DSpark-5 state.
    ///
    /// Every caller returns early (or reports a load failure) when `self.dspark` is `None`, so this
    /// is the one place the option is unwrapped instead of 17 separate call sites.
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark(&self) -> &DsparkState {
        self.dspark.as_ref().unwrap()
    }

    /// Borrows the loaded DSpark-5 state mutably (same contract as `dspark`).
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark_mut(&mut self) -> &mut DsparkState {
        self.dspark.as_mut().unwrap()
    }

    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error of the seeding graph (or of the capture on first use).
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        // Drain any prior async `dspark_seed_kv` launch before overwriting UVA `d_seed_{pos,slots}`.
        self.flush_pending_dspark_seed()?;
        let seq_slot = if self.dp_attn_enabled && self.ep_rank == 0 {
            let slot_u = usize::try_from(seq_slot).unwrap_or(0);
            let (owner, local_slot) = self.dp_slot_owner(slot_u);
            if owner > 0 {
                if let Some(ref mut pool) = self.ep_pool {
                    pool.run_one_sync(
                        owner - 1,
                        super::ep_mesh::EpCommand::DsparkSeedKv {
                            seq_slot: count_i32(local_slot),
                            start_pos,
                            n_tokens,
                        },
                    )?;
                }
                return Ok(());
            }
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if let Ok(slot_u) = usize::try_from(seq_slot) {
            self.wait_pending_prefix_save_for_slot(slot_u)?;
        }
        {
            let dsp = self.dspark_mut();
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + count_i32(i);
                slot_sl[i] = seq_slot;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if !self.dp_attn_enabled
            && let Some(ref mut pool) = self.ep_pool
        {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkSeedKv {
                seq_slot,
                start_pos,
                n_tokens,
            });
        }
        let has_graph = self.dspark().seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark().seed_graphs[&n_tokens].launch(&self.stream)?;
            self.dspark_seed_state = super::AsyncDsparkSeedState::InFlight;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_seed(n_tokens, st)
            })?;
            self.dspark_mut().seed_graphs.insert(n_tokens, graph);
        }
        if !self.dp_attn_enabled
            && let Some(ref pool) = self.ep_pool
        {
            pool.wait_all()?;
        }
        Ok(())
    }

    /// Record the complete B=draft_k (`5` or `7`) DSpark draft graph (3 MTP layers + LM head + `k_steps` Markov steps).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole draft: 3 MTP layers, LM head and the Markov steps in launch order"
    )]
    fn record_dspark_draft(
        &self,
        math: DsparkDraftMath,
        draft_k: usize,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.record_dspark_draft_inner(None, math, draft_k, k_steps, stream)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared B=5/B=7 DSpark draft graph supporting both DP=1 and DP=N single-owner attention"
    )]
    fn record_dspark_draft_inner(
        &self,
        dp_owner: Option<usize>,
        math: DsparkDraftMath,
        draft_k: usize,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let b = draft_k.clamp(1, crate::dspark_control::DSPARK_MAX_K);
        let d = count_i32(ds41::HIDDEN_SIZE);
        let is_owner = dp_owner.is_none_or(|o| self.ep_rank == o);
        let mut dp_rc = [0i32; 16];
        if let Some(o) = dp_owner {
            dp_rc[o] = count_i32(b);
        }
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        if is_owner {
        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    self.scratch.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `ds_embed_expand_hc_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `ds_build_dspark_topk_idxs` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    s,
                )
            },
            "dspark_topk_idxs",
        )?;

        // Initial hc_pre + attn_norm + MXFP8 quant for mtp.0 (layers 1 & 2 are cross-layer fused!)
        check_cuda(
            // SAFETY: `ds_hc_pre_rmsnorm_mxfp8_bf16` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_l0_pre_attn_norm",
        )?;
        }

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            if is_owner {
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `qr` holds `[b, Q_LORA_RANK + HEAD_DIM]` rows, so the `Q_LORA_RANK` offset
            // stays inside the buffer for every draft row.
            let qr_kv_ptr = unsafe { self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            // SAFETY: `self_kv` is this layer's live `[5, 288]` FP4-E4M3 scratch, written only by the
            // kernel below on the step stream.
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `ds_kv_norm_rope_write_strided_fp4` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_fp4(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        self_kv_ptr,
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_b.n),
                        count_i32(layer.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` walks the `[3, max_batch, 256, 512]` window KVs of the drafted rows,
            // so the offset stays inside this layer's allocation.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: `ds_sparse_mla_attn_rope_dual_qkv_mxfp8` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        self.scratch.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly!
                        count_i32(ds41::SLIDING_WINDOW + b),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_mla",
            )?;
            check_cuda(
                // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_attn_aux",
            )?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_grouped_wo_a_mxfp8_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "dspark_wo_a",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                },
                "dspark_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_attn_pre_ffn",
            )?;
            }
            if let Some(owner) = dp_owner {
                let dp = self.dp_scratch.as_ref().context("dp_scratch for dspark")?;
                if is_owner {
                    self.ev_fork_shared.record(stream)?;
                    self.ev_fork_shared.wait_on(&self.aux_stream)?;
                    check_cuda(
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                self.scratch.post_mix.as_ptr().cast_mut(),
                                self.scratch.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "dp_dspark_hc_ffn_aux",
                    )?;
                    self.ev_join_ffn.record(&self.aux_stream)?;
                    self.ev_join_ffn.wait_on(stream)?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            dp_rc.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_ag_h_norm",
                )?;
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dp.h_norm_global.as_ptr(),
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_shared_w13_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b),
                            count_i32(layer.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_shared_swiglu_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_shared_w2_aux",
                )?;
                self.ev_join_ffn.record(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_bf16_gate_coop_f32(
                            dp.h_norm_global.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_gate_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            dp.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dp_dspark_gate_topk",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            dp.h_norm_global.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            dp.moe_weights.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            std::ptr::null_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            count_i32(self.expert_layout.local_inter),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "dp_dspark_moe_forward",
                )?;
                self.ev_join_ffn.wait_on(stream)?;
                let _ = owner;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            dp.sub_out.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            dp_rc.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_rs_ffn",
                )?;
            } else {
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (sliced 1/N per GPU!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_swiglu_stacked_mxfp8_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w2_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_ffn_aux",
            )?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            let use_router_mega = b == ds41::DSPARK_BLOCK_SIZE || b == 7;
            if use_router_mega {
                check_cuda(
                    // SAFETY: `ds_dspark_router_megakernel` supports `m in {5, 7}` and runs on the
                    // step stream over live buffers owned by this runner.
                    unsafe {
                        ffi::ds_dspark_router_megakernel(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(b),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dspark_router_megakernel",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `b in {9, 11} <= scratch.max_batch`; runs standard BF16 gate + top-3 router.
                    unsafe {
                        ffi::ds_bf16_gate_coop_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "dspark_gate_proj",
                )?;
                check_cuda(
                    // SAFETY: live gate/MoE routing scratch sized for `b <= scratch.max_batch`.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dspark_gate_topk",
                )?;
            }
            check_cuda(
                // SAFETY: `ds_moe_grouped_mxfp4_forward` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        std::ptr::null(), // moe_f16 already written!
                        layer.expert_ptr_table.as_ptr(),
                        if use_router_mega {
                            std::ptr::null() // group_ws already built by dspark_router_megakernel!
                        } else {
                            self.scratch.moe_indices.as_ptr()
                        },
                        self.scratch.moe_weights.as_ptr(),
                        self.scratch.moe_act.as_ptr().cast_mut(),
                        if self.ep_size > 1 {
                            self.scratch.sub_out_f32.as_ptr().cast_mut()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;
            if self.ep_size > 1 {
                check_cuda(
                    // SAFETY: direct PCIe P2P AllReduce across all `ep_size` GPUs (each folds 1/N shared + local routed).
                    unsafe {
                        ffi::ds_p2p_allreduce_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.sub_out.as_ptr(),
                            self.scratch.sub_out_f32.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "dspark_ep_p2p_allreduce",
                )?;
            }
            }

            if is_owner {
            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        if self.ep_size > 1 {
                            std::ptr::null_mut()
                        } else {
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut()
                        },
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        if self.ep_size > 1 { 0 } else { 2 },
                        if self.ep_size > 1 {
                            0
                        } else {
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK)
                        },
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_ffn_pre_next",
            )?;
            }
        }

        if let Some(ref head) = self.head_weight {
            let lm_in_ptr = if dp_owner.is_some() {
                let dp = self.dp_scratch.as_ref().context("dp_scratch for dspark lm_head")?;
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            self.scratch.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            dp_rc.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_ag_final_norm",
                )?;
                dp.h_norm_global.as_ptr()
            } else {
                self.scratch.h_norm.as_ptr()
            };
            let logits_dst = if math.samples() {
                dsp.draft_logits.as_ptr().cast_mut()
            } else {
                self.scratch.logits.as_ptr().cast_mut()
            };
            let n_steps = k_steps.min(b);
            if self.ep_size > 1
                && let Some(ref local_logits) = self.head_local_logits
            {
                if !math.samples()
                    && b <= 16
                    && self.head_local_vocab.is_multiple_of(32)
                    && ds41::HIDDEN_SIZE.is_multiple_of(128)
                    && let (Some(w_mxfp4), Some(w_sf)) =
                        (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
                {
                    check_cuda(
                        // SAFETY: greedy-only MXFP4 draft `lm_head` shard (`m <= 16, n % 32 == 0, k % 128 == 0`);
                        // backbone verification guarantees 100% lossless exactness.
                        unsafe {
                            ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                                lm_in_ptr,
                                w_mxfp4.as_ptr(),
                                w_sf.as_ptr(),
                                local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dspark_lm_head_sharded_mxfp4",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: sharded DSpark LM head across all `ep_size` GPUs (BF16 exact for stochastic).
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                lm_in_ptr,
                                head.as_ptr(),
                                local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dspark_lm_head_sharded",
                    )?;
                }
                if !math.samples() {
                    // Sharded Markov + 8-byte/step P2P argmax across ALL ranks in lockstep:
                    // Wave 32C Top-256 extracts the top-256 local logits ONCE across all `n_steps` rows,
                    // then runs 1-CTA/stream fused Markov + BAR1 P2P reduce over ONLY 256 candidates!
                    let markov_sharded = i32::from(dsp.markov_head_sharded);
                    if dspark_use_topk_markov()
                        && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs
                    {
                        const MARKOV_TOPK: usize = super::DSPARK_MARKOV_TOPK;
                        check_cuda(
                            // SAFETY: `local_logits` holds `[>= n_steps, head_local_vocab]` and
                            // `topk_pairs` holds `[DSPARK_MAX_BATCH_TOKENS >= n_steps, MARKOV_TOPK]`.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_extract_topk_f32(
                                    local_logits.as_ptr(),
                                    topk_pairs.as_ptr().cast_mut(),
                                    count_i32(n_steps),
                                    count_i32(self.head_local_vocab),
                                    count_i32(self.head_local_vocab),
                                    count_i32(MARKOV_TOPK),
                                    s,
                                )
                            },
                            "dspark_markov_extract_topk",
                        )?;
                        for i in 0..n_steps {
                            // SAFETY: `i < n_steps <= 5`, so `i * MARKOV_TOPK` is within `topk_pairs`.
                            let pairs_row = unsafe { topk_pairs.as_ptr().add(i * MARKOV_TOPK) };
                            // SAFETY: `d_out_ids` is `[6]` and `i < 5`.
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                            // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                            let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                            check_cuda(
                                // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_step_topk_argmax_f32(
                                        count_i32(self.ep_rank),
                                        pairs_row,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        out_id,
                                        out_id_next,
                                        1,
                                        count_i32(MARKOV_TOPK),
                                        1,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::VOCAB_SIZE),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        count_i32(MARKOV_TOPK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dspark_markov_step_topk_argmax",
                            )?;
                        }
                    } else {
                        for i in 0..n_steps {
                            // SAFETY: `i < n_steps <= b = 5`, so `i * head_local_vocab` stays inside
                            // `local_logits` (`[>= 40, head_local_vocab]`).
                            let logits_row =
                                unsafe { local_logits.as_ptr().add(i * self.head_local_vocab) };
                            // SAFETY: `d_out_ids` is `[6]` and `i < 5`.
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                            // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                            let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                            check_cuda(
                                // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                                unsafe {
                                    ffi::ds_p2p_dspark_markov_sharded_argmax_ex_f32(
                                        count_i32(self.ep_rank),
                                        logits_row,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        out_id,
                                        out_id_next,
                                        1,
                                        count_i32(self.head_local_vocab),
                                        1,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::VOCAB_SIZE),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dspark_markov_sharded_step",
                            )?;
                        }
                    }
                    if let Some(ref conf_w) = dsp.confidence_weight {
                        if let Some(owner) = dp_owner
                            && owner != 0
                        {
                            // Owner rank holds valid `(h_a, pm_a)` and all ranks hold `d_out_ids`:
                            // score locally on `owner`, then gather `n_steps` floats (`<= 20 B`) to Rank 0.
                            let dp = self
                                .dp_scratch
                                .as_ref()
                                .context("dp_scratch for dspark confidence")?;
                            if is_owner {
                                check_cuda(
                                    // SAFETY: owner rank holds live `(h_a, pm_a, d_out_ids)` and
                                    // `dp.sub_out_f32` (`>= b * 5120 >= n_steps` floats).
                                    unsafe {
                                        ffi::ds_dspark_confidence_hc_f32(
                                            h_a,
                                            pm_a,
                                            dsp.markov_embed.as_ptr(),
                                            dsp.d_out_ids.as_ptr(),
                                            conf_w.as_ptr(),
                                            dp.sub_out_f32.as_ptr().cast_mut(),
                                            count_i32(n_steps),
                                            d,
                                            hc,
                                            count_i32(ds41::DSPARK_MARKOV_RANK),
                                            count_i32(ds41::VOCAB_SIZE),
                                            1.0,
                                            s,
                                        )
                                    },
                                    "dspark_confidence_hc_owner",
                                )?;
                            }
                            let mut conf_rc = [0i32; 16];
                            conf_rc[owner] = count_i32(n_steps);
                            let conf_dst = if self.ep_rank == 0 {
                                dsp.d_confidence.as_ptr().cast_mut()
                            } else {
                                std::ptr::null_mut()
                            };
                            check_cuda(
                                // SAFETY: all ranks call in lockstep; gathers `n_steps` floats
                                // (`<= 20 B`) from `owner` into Rank 0's `dsp.d_confidence`.
                                unsafe {
                                    ffi::ds_p2p_allgather_small_f32(
                                        count_i32(self.ep_rank),
                                        dp.sub_out_f32.as_ptr(),
                                        conf_dst,
                                        conf_rc.as_ptr(),
                                        s,
                                    )
                                },
                                "dspark_confidence_p2p_gather",
                            )?;
                        } else if self.ep_rank == 0 {
                            check_cuda(
                                // SAFETY: Rank 0 is the owner (`dp_owner` is `None` or `Some(0)`),
                                // so `(h_a, pm_a, d_out_ids, d_confidence)` are all live locally.
                                unsafe {
                                    ffi::ds_dspark_confidence_hc_f32(
                                        h_a,
                                        pm_a,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.d_out_ids.as_ptr(),
                                        conf_w.as_ptr(),
                                        dsp.d_confidence.as_ptr().cast_mut(),
                                        count_i32(n_steps),
                                        d,
                                        hc,
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        count_i32(ds41::VOCAB_SIZE),
                                        1.0,
                                        s,
                                    )
                                },
                                "dspark_confidence_hc",
                            )?;
                        }
                    }
                    return Ok(());
                }
                check_cuda(
                    // SAFETY: gathers `[b, local_vocab]` directly into Rank 0's registered
                    // `dsp.draft_logits` (slot 1) for probabilistic rejection sampling.
                    unsafe {
                        ffi::ds_p2p_gather_vocab_f32(
                            count_i32(self.ep_rank),
                            1,
                            local_logits.as_ptr(),
                            count_i32(b),
                            count_i32(self.head_vocab_offset),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "dspark_lm_head_p2p_gather",
                )?;
            } else if !math.samples()
                && b <= 16
                && ds41::VOCAB_SIZE.is_multiple_of(32)
                && ds41::HIDDEN_SIZE.is_multiple_of(128)
                && let (Some(w_mxfp4), Some(w_sf)) =
                    (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
            {
                check_cuda(
                    // SAFETY: single-GPU greedy MXFP4 draft `lm_head` (`m <= 16, n % 32 == 0, k % 128 == 0`).
                    unsafe {
                        ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            w_mxfp4.as_ptr(),
                            w_sf.as_ptr(),
                            logits_dst,
                            count_i32(b),
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "dspark_lm_head_mxfp4",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `ds_cublaslt_bf16_gemm_f32` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            head.as_ptr(),
                            logits_dst,
                            count_i32(b),
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "dspark_lm_head",
                )?;
            }
            if self.ep_rank == 0 {
            let markov_head_full = dsp.markov_head_full_ptr();
            for i in 0..n_steps {
                // SAFETY: `i < min(k_steps, b) <= 5`, so the `i * VOCAB_SIZE` row offset stays inside
                // the draft logits slab `[5, VOCAB_SIZE]`.
                let logits_row = unsafe { logits_dst.add(i * ds41::VOCAB_SIZE) };
                // SAFETY: `d_out_ids` is `[6]` and `i < 5`, so token slot `i` reads in bounds and the
                // written draft slot `i + 1 <= 5` does too.
                let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                // SAFETY: `d_prob_rng_u` is `[5]` and `i < 5`.
                let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(i) };
                if math.samples() {
                    check_cuda(
                        // SAFETY: `ds_dspark_markov_add_sample_save_meta_f32` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                logits_row,
                                dsp.markov_embed.as_ptr(),
                                markov_head_full,
                                out_id,
                                dsp.d_prob_temp.as_ptr(),
                                dsp.d_prob_top_p.as_ptr(),
                                rng_u,
                                out_id_next,
                                count_i32(ds41::VOCAB_SIZE),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(12 + i),
                                s,
                            )
                        },
                        "dspark_markov_prob_step",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: `ds_dspark_markov_add_argmax_f32` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_dspark_markov_add_argmax_f32(
                                logits_row,
                                dsp.markov_embed.as_ptr(),
                                markov_head_full,
                                out_id,
                                out_id_next,
                                count_i32(ds41::VOCAB_SIZE),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                s,
                            )
                        },
                        "dspark_markov_step",
                    )?;
                }
            }
            if let Some(ref conf_w) = dsp.confidence_weight {
                let n_conf = k_steps.min(b);
                check_cuda(
                    // SAFETY: `h_a`, `pm_a`, `markov_embed`, `d_out_ids`, `conf_w`, and `d_confidence`
                    // are live device/UVA slabs owned by this runner for the whole draft graph.
                    unsafe {
                        ffi::ds_dspark_confidence_hc_f32(
                            h_a,
                            pm_a,
                            dsp.markov_embed.as_ptr(),
                            dsp.d_out_ids.as_ptr(),
                            conf_w.as_ptr(),
                            dsp.d_confidence.as_ptr().cast_mut(),
                            count_i32(n_conf),
                            d,
                            hc,
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            count_i32(ds41::VOCAB_SIZE),
                            1.0,
                            s,
                        )
                    },
                    "dspark_confidence_hc",
                )?;
            }
            }
        }
        Ok(())
    }

    /// Returns the last `DSPARK_MAX_K` (`11`) per-draft-token confidence rates emitted by the `DSpark`
    /// Confidence Head (all `1.0` when the checkpoint has no confidence head).
    #[inline]
    pub(super) fn dspark_last_confidences(&self) -> [f32; crate::dspark_control::DSPARK_MAX_K] {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if let Some(ref dsp) = self.dspark {
            let sl = dsp.d_confidence.as_slice();
            let mut out = [1.0f32; MAX_K];
            out.copy_from_slice(&sl[..MAX_K]);
            out
        } else {
            [1.0; MAX_K]
        }
    }

    /// On-GPU exact FP32 temperature + nucleus top-p categorical sampling into `out_tokens`.
    /// Replaces `B * 129,280 * 4 B` D2H logits transfer + CPU `sort_by` (~30 ms/step at B=8 -> ~40 us).
    pub(super) fn sample_logits_on_gpu(
        &mut self,
        b: usize,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
        let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
        let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
        for i in 0..b {
            temps_uva[i] = temperatures[i];
            top_ps_uva[i] = top_ps[i];
            rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: `ds_sample_top_p_f32` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    count_i32(b),
                    count_i32(ds41::VOCAB_SIZE),
                    self.stream.raw(),
                )
            },
            "ds_sample_top_p_f32",
        )?;
        self.stream.sync()?;
        out_tokens[..b].copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
        Ok(())
    }

    /// Fail explicitly with non-finite logit diagnostics if any GPU-emitted token ID is invalid.
    /// Zero overhead on healthy steps (only copies `self.scratch.logits` on error).
    pub(super) fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| id_usize(t) < vocab) {
            return Ok(());
        }
        let mut host_logits = vec![0.0f32; out_ids.len() * vocab];
        let logits_ok = self
            .scratch
            .logits
            .copy_prefix_to_host(&mut host_logits, &self.stream)
            .is_ok();
        let mut details = Vec::new();
        for (i, &tok) in out_ids.iter().enumerate() {
            if id_usize(tok) >= vocab {
                if logits_ok {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let nan = row.iter().filter(|v| v.is_nan()).count();
                    let inf = row.iter().filter(|v| v.is_infinite()).count();
                    details.push(format!(
                        "row={i} tok={tok:#x} (non_finite={}/{vocab}, nan={nan}, inf={inf})",
                        nan + inf
                    ));
                } else {
                    details.push(format!("row={i} tok={tok:#x} (logits unavailable)"));
                }
            }
        }
        bail!(
            "invalid output token in {stage} (vocab={vocab}): {}",
            details.join("; ")
        );
    }

    /// Generate `draft_k` (`1..=11`, graphed as `B in {5, 7, 9, 11}`) greedy draft tokens in ONE parallel DSpark CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_k(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        draft_k: usize,
    ) -> Result<[u32; crate::dspark_control::DSPARK_MAX_K]> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_k first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        let b = dspark_block_for_k(draft_k);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if !self.dp_attn_enabled || dp_owner == 0 {
            if let Ok(slot_u) = usize::try_from(eff_slot) {
                self.wait_pending_prefix_save_for_slot(slot_u)?;
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftSingle {
                seq_slot,
                start_pos,
                first_tok,
                is_prob: false,
                k_steps: b,
            });
        }
        if self.dp_attn_enabled {
            let gkey = (dp_owner, b);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_graphs.contains_key(&gkey));
            if has_graph {
                self.dp_scratch.as_ref().expect("dp_scratch").draft_graphs[&gkey]
                    .launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft_inner(Some(dp_owner), DsparkDraftMath::Greedy, b, b, &self.stream)?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(Some(dp_owner), DsparkDraftMath::Greedy, b, b, st)
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_graphs.insert(gkey, g);
                }
            }
        } else {
            let has_graph = self.dspark().draft_graphs.contains_key(&b);
            if has_graph {
                self.dspark().draft_graphs[&b].launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(DsparkDraftMath::Greedy, b, b, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Greedy, b, b, st)
                })?;
                self.dspark_mut().draft_graphs.insert(b, graph);
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        let mut draft = [0u32; MAX_K];
        {
            let out = self.dspark().d_out_ids.as_slice();
            draft[..b].copy_from_slice(&out[1..=b]);
        }
        self.validate_output_tokens("dspark_draft_k", &draft[..b])?;
        Ok(draft)
    }

    /// Generate 5 draft tokens in ONE parallel B=5 DSpark-5 CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        let full = self.dspark_draft_k(seq_slot, start_pos, first_tok, 5)?;
        let mut out = [0u32; 5];
        out.copy_from_slice(&full[..5]);
        Ok(out)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
    ///
    /// # Errors
    ///
    /// Returns the drafter's `# Errors` (launch, sync, or emitted-token validation).
    pub fn dspark_draft_5_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; 5]> {
        let full = self.dspark_draft_k_prob(
            seq_slot,
            start_pos,
            first_tok,
            temperature,
            top_p,
            rng_state,
            5,
            None,
        )?;
        let mut out = [0u32; 5];
        out.copy_from_slice(&full[..5]);
        Ok(out)
    }

    /// Generate `k_steps` (`1..=7`) probabilistic drafts, optionally stashing the draft logits for a batched verify.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error, a missing recorded graph, and the emitted-token
    /// validation error.
    #[expect(
        clippy::too_many_arguments,
        reason = "the drafter's ABI is the request's sampling state (slot, position, token, temp, top-p, RNG, k, stash)"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one launch of the recorded k-step graph plus its optional draft-logits stash"
    )]
    pub fn dspark_draft_k_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<[u32; crate::dspark_control::DSPARK_MAX_K]> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_k_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        let ks = match k_steps {
            1 => 1,
            2 => 2,
            3 => 3,
            6 | 7 => 7,
            8 | 9 => 9,
            k if k >= 10 => MAX_K,
            _ => ds41::DSPARK_BLOCK_SIZE,
        };
        let b = dspark_block_for_k(ks);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        if !self.dp_attn_enabled || dp_owner == 0 {
            if let Ok(slot_u) = usize::try_from(eff_slot) {
                self.wait_pending_prefix_save_for_slot(slot_u)?;
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            for slot in dsp.d_prob_rng_u.as_mut_slice().iter_mut().take(b) {
                *slot = next_uniform_f32(rng_state);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftSingle {
                seq_slot,
                start_pos,
                first_tok,
                is_prob: true,
                k_steps: ks,
            });
        }
        let ran_graph = if self.dp_attn_enabled {
            let pkey = (dp_owner, ks);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_prob_graphs.contains_key(&pkey));
            if has_graph {
                self.dp_scratch.as_ref().expect("dp_scratch").draft_prob_graphs[&pkey]
                    .launch(&self.stream)?;
                true
            } else {
                self.record_dspark_draft_inner(Some(dp_owner), DsparkDraftMath::Probabilistic, b, ks, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(Some(dp_owner), DsparkDraftMath::Probabilistic, b, ks, st)
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_prob_graphs.insert(pkey, graph);
                }
                false
            }
        } else {
            let has_graph = self.dspark().draft_prob_graphs.contains_key(&ks);
            if has_graph {
                self.dspark().draft_prob_graphs[&ks].launch(&self.stream)?;
                true
            } else {
                self.record_dspark_draft(DsparkDraftMath::Probabilistic, b, ks, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Probabilistic, b, ks, st)
                })?;
                self.dspark_mut().draft_prob_graphs.insert(ks, graph);
                false
            }
        };
        if let Some(s_idx) = stash_batch_idx {
            let dsp = self.dspark();
            let vocab = ds41::VOCAB_SIZE;
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
            // residency this runner holds for the whole step.
            let dst = unsafe {
                dsp.draft_logits_batch
                    .as_ptr()
                    .cast_mut()
                    .add(s_idx * MAX_K * vocab)
            };
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        dst.cast(),
                        dsp.draft_logits.as_ptr().cast(),
                        ks * vocab * std::mem::size_of::<f32>(),
                        self.stream.raw(),
                    )
                },
                "dspark_batch_save_draft_logits",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_dspark_stash_draft_meta(
                        count_i32(super::DSPARK_BATCH_META_BASE + s_idx * MAX_K),
                        count_i32(ks),
                        self.stream.raw(),
                    )
                },
                "dspark_stash_draft_meta",
            )?;
            self.stream.sync()?;
        } else if ran_graph {
            self.stream.sync()?;
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }
        let mut draft = [0u32; MAX_K];
        {
            let out = self.dspark().d_out_ids.as_slice();
            draft[..ks].copy_from_slice(&out[1..=ks]);
        }
        self.validate_output_tokens("dspark_draft_k_prob", &draft[..k_steps.min(ks)])?;
        Ok(draft)
    }

    /// Record the complete batched `nb x 5` `DSpark`-5 draft graph (3 MTP layers + LM head +
    /// `k_steps` batched Markov steps + batched confidence head), reading MTP weights and
    /// `lm_head` ONCE across all `nb` concurrent streams (`2..=8`).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole batched nb x 5 draft: 3 MTP layers, LM head, batched Markov steps and confidence head in launch order"
    )]
    fn record_dspark_draft_batch(
        &self,
        nb: usize,
        math: DsparkDraftMath,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let block = if math.samples() {
            crate::dspark_control::DSPARK_MAX_K
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = nb * block;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let bs = &dsp.batch_scratch;
        let h_a = bs.h_hc.as_ptr().cast_mut();
        let h_b = bs.h_hc_alt.as_ptr().cast_mut();
        let pm_a = bs.pre_mix.as_ptr().cast_mut();
        let pm_b = bs.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let use_small_b = b <= 16;

        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over `DsparkBatchScratch` buffers
            // sized for `DSPARK_MAX_BATCH_TOKENS = 40 >= b`, owned by this runner.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    bs.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_batch_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `d_batch_draft_tids` (`[40]`), `embed`, and `h_a` (`[40, 4, 5120]`) are
                // live buffers owned by this runner for the entire graph execution.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_batch_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_batch_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `d_batch_start_pos` (`[8]`) and `d_topk_idxs` (`[40, 133]`) are sized for
            // `nb <= 8` streams and owned by this runner.
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    dsp.d_batch_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(block),
                    count_i32(nb),
                    s,
                )
            },
            "dspark_batch_topk_idxs",
        )?;

        check_cuda(
            // SAFETY: `h_a`, `pm_a`, `attn_norm`, and `bs.h_norm` are live `[>=b, ...]` slabs.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    bs.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_batch_l0_pre_attn_norm",
        )?;

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            check_cuda(
                // SAFETY: `wq_a_kv` and `bs.qr` (`[40, 1280]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        bs.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_batch_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `bs.qr` holds `[40, Q_LORA_RANK + HEAD_DIM]` rows, so `add(Q_LORA_RANK)` is in bounds.
            let qr_kv_ptr = unsafe { bs.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `dsp.self_kv` (`[40, 288]`) and `d_batch_draft_pos` (`[40]`) hold `b <= 40` rows.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_fp4(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        self_kv_ptr,
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.qr` and `bs.q` (`[40, 32768]`) are sized for `b <= 40`.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        bs.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        bs.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_b.n),
                        count_i32(layer.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` indexes layer `m_lid` inside `[3, max_batch, WINDOW_RING_CAP, WIN_KV_BYTES]`.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: each token `s * 5 + j` attends only to `window_kv[slot_s]` and its own
                // `self_kv[s * 5 .. s * 5 + 5]` via `d_topk_idxs` with `max_comp_len = 0`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        bs.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_batch_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly, indexed per-stream via topk_idxs!
                        count_i32(ds41::SLIDING_WINDOW + block),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_batch_mla",
            )?;
            let hc_attn_rc = if use_small_b {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_attn_rc, "dspark_batch_hc_attn_aux")?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `wo_a` and `bs.o_lora` (`[40, 8192]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        bs.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "dspark_batch_wo_a",
            )?;
            check_cuda(
                // SAFETY: `bs.o_lora`, `wo_b`, and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        bs.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                },
                "dspark_batch_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                // SAFETY: all `bs.*` buffers are sized for `b <= 40`; `moe_a_f16` holds `64 * 6 * 5120`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_attn_pre_ffn",
            )?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (sliced 1/N per GPU!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `shared_w13` and `bs.ffn_gate` (`[40, 4608]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        bs.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `bs.ffn_gate` holds `b <= 40` rows; `act_fp8_aux` is sized for `M <= 8192`.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        bs.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `shared_w2` and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w2_aux",
            )?;
            let hc_ffn_rc = if use_small_b {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_ffn_rc, "dspark_batch_hc_ffn_aux")?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.h_norm` (`[40, 5120]`), `gate_weight` (`[128, 5120]`), and
                // `bs.gate_logits` (`[40, 128]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        bs.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        bs.gate_logits.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                "dspark_batch_gate_proj",
            )?;
            check_cuda(
                // SAFETY: `bs.gate_logits`, `gate_bias`, `bs.moe_weights`, `bs.moe_indices` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_moe_gate_topk(
                        bs.gate_logits.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        bs.moe_weights.as_ptr().cast_mut(),
                        bs.moe_indices.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dspark_batch_gate_topk",
            )?;
            check_cuda(
                // SAFETY: `moe_a_f16` was pre-populated by `ds_hc_post_pre_rmsnorm_5120_bf16(..., out_extra=3)`.
                // For `b <= 16` and single-GPU, writes deterministic direct partials to `self.scratch.moe_w2_partial_f32`;
                // for `b > 16` or `ep_size > 1`, writes `bs.sub_out_f32` (`[40, 5120]`).
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        if use_small_b {
                            std::ptr::null()
                        } else {
                            bs.h_norm.as_ptr()
                        },
                        layer.expert_ptr_table.as_ptr(),
                        bs.moe_indices.as_ptr(),
                        bs.moe_weights.as_ptr(),
                        bs.moe_act.as_ptr().cast_mut(),
                        if use_small_b && self.ep_size <= 1 {
                            std::ptr::null_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(self.expert_layout.local_inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_batch_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;
            if self.ep_size > 1 {
                check_cuda(
                    // SAFETY: direct PCIe P2P AllReduce across all `ep_size` GPUs (each folds 1/N shared + local routed).
                    unsafe {
                        ffi::ds_p2p_allreduce_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            bs.sub_out.as_ptr(),
                            bs.sub_out_f32.as_ptr(),
                            bs.sub_out.as_ptr().cast_mut(),
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "dspark_batch_ep_p2p_allreduce",
                )?;
            }

            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                // SAFETY: `bs.sub_out`, `moe_out_f32`, `h_b`, `bs.post_mix`, `bs.comb_mix`, `h_a`, `pm_a`,
                // and `bs.h_norm` are all live buffers sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        if self.ep_size > 1 {
                            std::ptr::null_mut()
                        } else if use_small_b {
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        h_b,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        if self.ep_size > 1 {
                            0
                        } else if use_small_b {
                            2
                        } else {
                            1
                        },
                        if self.ep_size > 1 || !use_small_b {
                            0
                        } else {
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK)
                        },
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_ffn_pre_next",
            )?;
        }

        if let Some(ref head) = self.head_weight {
            let vocab = ds41::VOCAB_SIZE;
            let logits_dst = dsp.draft_logits_batch.as_ptr().cast_mut();
            if self.ep_size > 1
                && let Some(ref local_logits) = self.head_local_logits
            {
                if !math.samples()
                    && b <= 16
                    && self.head_local_vocab.is_multiple_of(32)
                    && ds41::HIDDEN_SIZE.is_multiple_of(128)
                    && let (Some(w_mxfp4), Some(w_sf)) =
                        (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
                {
                    check_cuda(
                        // SAFETY: greedy-only MXFP4 batched draft `lm_head` shard (`b <= 16`).
                        unsafe {
                            ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                                bs.h_norm.as_ptr(),
                                w_mxfp4.as_ptr(),
                                w_sf.as_ptr(),
                                local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dspark_batch_lm_head_sharded_mxfp4",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: sharded batched DSpark LM head across all `ep_size` GPUs.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                bs.h_norm.as_ptr(),
                                head.as_ptr(),
                                local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dspark_batch_lm_head_sharded",
                    )?;
                }
                check_cuda(
                    // SAFETY: slot 2 is Rank 0's registered `dsp.draft_logits_batch`.
                    unsafe {
                        ffi::ds_p2p_gather_vocab_f32(
                            count_i32(self.ep_rank),
                            2,
                            local_logits.as_ptr(),
                            count_i32(b),
                            count_i32(self.head_vocab_offset),
                            count_i32(self.head_local_vocab),
                            count_i32(vocab),
                            s,
                        )
                    },
                    "dspark_batch_lm_head_p2p_gather",
                )?;
            } else if !math.samples()
                && b <= 16
                && vocab.is_multiple_of(32)
                && ds41::HIDDEN_SIZE.is_multiple_of(128)
                && let (Some(w_mxfp4), Some(w_sf)) =
                    (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
            {
                check_cuda(
                    // SAFETY: single-GPU greedy MXFP4 batched draft `lm_head` (`b <= 16`).
                    unsafe {
                        ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                            bs.h_norm.as_ptr(),
                            w_mxfp4.as_ptr(),
                            w_sf.as_ptr(),
                            logits_dst,
                            count_i32(b),
                            count_i32(vocab),
                            d,
                            s,
                        )
                    },
                    "dspark_batch_lm_head_mxfp4",
                )?;
            } else {
                check_cuda(
                    // SAFETY: `bs.h_norm` (`[40, 5120]`), `head` (`[vocab, 5120]`), and
                    // `dsp.draft_logits_batch` (`[40, vocab]`) are live buffers owned by this runner.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            bs.h_norm.as_ptr(),
                            head.as_ptr(),
                            logits_dst,
                            count_i32(b),
                            count_i32(vocab),
                            d,
                            s,
                        )
                    },
                    "dspark_batch_lm_head",
                )?;
            }
            if self.ep_rank == 0 {
            let markov_head_full = dsp.markov_head_full_ptr();
            let row_stride = count_i32(block * vocab);
            let tok_stride = count_i32(block + 1);
            let rng_stride = count_i32(block);
            let n_steps = k_steps.min(block);
            for step in 0..n_steps {
                // SAFETY: `step < 5` and stream `s < nb <= 8` accesses `step + s * 5 < 40`.
                let logits_step = unsafe { logits_dst.add(step * vocab) };
                // SAFETY: `d_batch_out_ids` is `[8 * 6]`; stream `s` reads `s * 6 + step` and writes `s * 6 + step + 1`.
                let prev_toks = unsafe { dsp.d_batch_out_ids.as_ptr().add(step) };
                // SAFETY: `step + 1 <= 5`, so `s * 6 + step + 1 < 48`.
                let out_toks = unsafe { dsp.d_batch_out_ids.as_ptr().cast_mut().add(step + 1) };
                // SAFETY: `d_batch_prob_rng_u` is `[8 * 5]`; stream `s` reads `s * 5 + step < 40`.
                let rng_step = unsafe { dsp.d_batch_prob_rng_u.as_ptr().add(step) };
                if math.samples() {
                    check_cuda(
                        // SAFETY: saves `DsDistMeta` directly into `g_mb_ws->meta[24 + s * block + step]`
                        // (`<= 111 < MB_MAX_ROWS = 128`), matching `ds_dspark_reject_sample_k_reuse_f32`.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_batch_f32(
                                logits_step,
                                dsp.markov_embed.as_ptr(),
                                markov_head_full,
                                prev_toks,
                                dsp.d_batch_prob_temp.as_ptr(),
                                dsp.d_batch_prob_top_p.as_ptr(),
                                rng_step,
                                out_toks,
                                count_i32(nb),
                                row_stride,
                                tok_stride,
                                rng_stride,
                                count_i32(vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(super::DSPARK_BATCH_META_BASE + step),
                                count_i32(block),
                                s,
                            )
                        },
                        "dspark_batch_markov_prob_step",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: batched greedy Markov add + argmax over `nb <= 8` strided streams.
                        unsafe {
                            ffi::ds_dspark_markov_add_argmax_batch_f32(
                                logits_step,
                                dsp.markov_embed.as_ptr(),
                                markov_head_full,
                                prev_toks,
                                out_toks,
                                count_i32(nb),
                                row_stride,
                                tok_stride,
                                count_i32(vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                s,
                            )
                        },
                        "dspark_batch_markov_step",
                    )?;
                }
            }
            if let Some(ref conf_w) = dsp.confidence_weight {
                check_cuda(
                    // SAFETY: `h_a` (`[40, 4, 5120]`), `pm_a` (`[40, 4]`), `d_batch_out_ids` (`[8 * 6]`),
                    // `conf_w`, and `d_batch_confidence` (`[40]`) are live buffers owned by this runner.
                    unsafe {
                        ffi::ds_dspark_confidence_hc_batch_f32(
                            h_a,
                            pm_a,
                            dsp.markov_embed.as_ptr(),
                            dsp.d_batch_out_ids.as_ptr(),
                            conf_w.as_ptr(),
                            dsp.d_batch_confidence.as_ptr().cast_mut(),
                            count_i32(nb),
                            count_i32(n_steps),
                            count_i32(block),
                            tok_stride,
                            d,
                            hc,
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            count_i32(vocab),
                            1.0,
                            s,
                        )
                    },
                    "dspark_batch_confidence_hc",
                )?;
            }
            }
        }
        Ok(())
    }

    /// Generate `nb` concurrent streams' draft tokens and confidences in ONE batched `nb x 5`
    /// `DSpark`-5 CUDA graph launch, reading the 3-layer MTP weights and `lm_head` once per round.
    ///
    /// Supports all-greedy, all-stochastic, and mixed greedy/stochastic batches with exact
    /// per-stream sampling and direct `DsDistMeta` population for `ds_dspark_reject_sample_k_reuse_f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if `items.len()` is outside `2..=8`, any token is out of vocab bounds,
    /// `DSpark` is not loaded, or CUDA capture/launch/sync fails.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear UVA staging -> graph launch/capture -> draft & confidence readback sequence"
    )]
    pub fn dspark_draft_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
    ) -> Result<DsparkBatchDraftOutput> {
        self.dspark_draft_batch_k(items, max_extra, ds41::DSPARK_BLOCK_SIZE)
    }

    /// Generate `nb` concurrent streams' draft tokens up to `draft_k` (`1..=7`) and confidences.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear UVA staging -> graph launch/capture -> draft & confidence readback sequence"
    )]
    pub fn dspark_draft_batch_k(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
        draft_k: usize,
    ) -> Result<DsparkBatchDraftOutput> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if self.dp_attn_enabled {
            return self.dspark_draft_batch_dp(items, max_extra, draft_k);
        }
        let nb = items.len();
        ensure!(
            (2..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark_draft_batch nb ({nb}) must be in 2..={DSPARK_MAX_BATCH_STREAMS}"
        );
        ensure!(max_extra.len() == nb, "max_extra length mismatch");
        for (s_idx, it) in items.iter().enumerate() {
            ensure!(
                id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                "dspark_draft_batch items[{s_idx}].tok_cur ({:#x}) out of vocab bounds [0, {})",
                it.tok_cur,
                ds41::VOCAB_SIZE
            );
        }
        self.flush_pending_dspark_seed()?;
        let batch_slots: Vec<i32> = items.iter().map(|it| it.seq_slot).collect();
        self.wait_pending_prefix_save_for_slots(&batch_slots)?;
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let math = if any_stochastic {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        let ks = if any_stochastic {
            let max_cap = max_extra.iter().copied().max().unwrap_or(draft_k).min(draft_k);
            self.dspark_controller.choose_batch_draft_k(max_cap)
        } else {
            draft_k.clamp(1, MAX_K)
        };
        let block = if any_stochastic {
            MAX_K
        } else {
            dspark_block_for_k(ks)
        };
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            let pos = dsp.d_batch_draft_pos.as_mut_slice();
            let slots = dsp.d_batch_draft_slots.as_mut_slice();
            let start_pos = dsp.d_batch_start_pos.as_mut_slice();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            let temps = dsp.d_batch_prob_temp.as_mut_slice();
            let top_ps = dsp.d_batch_prob_top_p.as_mut_slice();
            let rng_u = dsp.d_batch_prob_rng_u.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                let sp = count_i32(it.pos - 1);
                let base = s_idx * block;
                tids[base] = it.tok_cur;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = sp + 1 + count_i32(j);
                    slots[base + j] = it.seq_slot;
                }
                start_pos[s_idx] = sp;
                out_ids[s_idx * (block + 1)] = it.tok_cur;
                if any_stochastic {
                    temps[s_idx] = it.temperature;
                    top_ps[s_idx] = it.top_p;
                    for j in 0..block {
                        rng_u[base + j] = if it.temperature > 1e-4 {
                            next_uniform_f32(&mut it.rng_state)
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        if self.ep_pool.is_some() {
            let b = nb * block;
            let (tids_v, pos_v, slots_v, sp_v) = {
                let dsp = self.dspark();
                (
                    dsp.d_batch_draft_tids.as_slice()[..b].to_vec(),
                    dsp.d_batch_draft_pos.as_slice()[..b].to_vec(),
                    dsp.d_batch_draft_slots.as_slice()[..b].to_vec(),
                    dsp.d_batch_start_pos.as_slice()[..nb].to_vec(),
                )
            };
            if let Some(ref mut pool) = self.ep_pool {
                pool.dispatch(|_| super::ep_mesh::EpCommand::DsparkDraftBatch {
                    nb,
                    k_steps: ks,
                    is_prob: any_stochastic,
                    tids: tids_v.clone(),
                    pos: pos_v.clone(),
                    slots: slots_v.clone(),
                    start_pos: sp_v.clone(),
                });
            }
        }

        match math {
            DsparkDraftMath::Greedy => {
                let gkey = nb * 16 + block;
                let has_graph = self.dspark().draft_batch_greedy_graphs.contains_key(&gkey);
                if has_graph {
                    self.dspark().draft_batch_greedy_graphs[&gkey].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut().draft_batch_greedy_graphs.insert(gkey, graph);
                }
            }
            DsparkDraftMath::Probabilistic => {
                let key = (nb, ks);
                let has_graph = self.dspark().draft_batch_prob_graphs.contains_key(&key);
                if has_graph {
                    self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut().draft_batch_prob_graphs.insert(key, graph);
                }
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }

        let mut all_drafts = Vec::with_capacity(nb);
        let mut raw_confs = Vec::with_capacity(nb);
        let has_conf = self.dspark().confidence_weight.is_some();
        {
            let dsp = self.dspark_mut();
            let out = dsp.d_batch_out_ids.as_slice();
            let conf_sl = dsp.d_batch_confidence.as_slice();
            let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
            for s_idx in 0..nb {
                let o_base = s_idx * (block + 1) + 1;
                let mut d = [0u32; MAX_K];
                d[..ks].copy_from_slice(&out[o_base..o_base + ks]);
                b_ids[s_idx * MAX_K..s_idx * MAX_K + ks].copy_from_slice(&d[..ks]);
                all_drafts.push(d);

                let mut rc = [0.0f32; MAX_K];
                if has_conf {
                    let c_base = s_idx * block;
                    rc[..ks].copy_from_slice(&conf_sl[c_base..c_base + ks]);
                } else {
                    rc[..ks].fill(1.0);
                }
                raw_confs.push(rc);
            }
        }
        for d in &all_drafts {
            self.validate_output_tokens("dspark_draft_batch", &d[..ks])?;
        }
        Ok((all_drafts, raw_confs))
    }

    /// Worker-rank execution of single-stream B=5/B=7 DSpark draft (runs MTP layers 0..2,
    /// sharded `lm_head`, and sharded greedy Markov argmax in P2P lockstep with Rank 0).
    pub(super) fn worker_dspark_draft_single(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        is_prob: bool,
        k_steps: usize,
    ) -> Result<()> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        if self.dspark.is_none() {
            return Ok(());
        }
        self.flush_pending_dspark_seed()?;
        let ks = if is_prob {
            match k_steps {
                1 => 1,
                2 => 2,
                3 => 3,
                6 | 7 => 7,
                8 | 9 => 9,
                k if k >= 10 => MAX_K,
                _ => ds41::DSPARK_BLOCK_SIZE,
            }
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = dspark_block_for_k(ks);
        let (dp_owner, local_slot) = self.dp_slot_owner(usize::try_from(seq_slot).unwrap_or(0));
        let eff_slot = if self.dp_attn_enabled {
            count_i32(local_slot)
        } else {
            seq_slot
        };
        {
            let dsp = self.dspark_mut();
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(b).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..b {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = eff_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let math = if is_prob {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        if !is_prob {
            if self.dp_attn_enabled {
                let gkey = (dp_owner, b);
                let has_graph = self
                    .dp_scratch
                    .as_ref()
                    .is_some_and(|d| d.draft_graphs.contains_key(&gkey));
                if has_graph {
                    self.dp_scratch.as_ref().expect("dp_scratch").draft_graphs[&gkey]
                        .launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_inner(Some(dp_owner), math, b, b, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_inner(Some(dp_owner), math, b, b, st)
                    })?;
                    if let Some(ref mut dp) = self.dp_scratch {
                        dp.draft_graphs.insert(gkey, g);
                    }
                }
            } else if self.dspark().draft_graphs.contains_key(&b) {
                self.dspark().draft_graphs[&b].launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(math, b, b, &self.stream)?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(math, b, b, st)
                })?;
                self.dspark_mut().draft_graphs.insert(b, g);
            }
        } else if self.dp_attn_enabled {
            let pkey = (dp_owner, ks);
            let has_graph = self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_prob_graphs.contains_key(&pkey));
            if has_graph {
                self.dp_scratch.as_ref().expect("dp_scratch").draft_prob_graphs[&pkey]
                    .launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft_inner(Some(dp_owner), math, b, ks, &self.stream)?;
                self.stream.sync()?;
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_inner(Some(dp_owner), math, b, ks, st)
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_prob_graphs.insert(pkey, g);
                }
            }
        } else if self.dspark().draft_prob_graphs.contains_key(&ks) {
            self.dspark().draft_prob_graphs[&ks].launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(math, b, ks, &self.stream)?;
            self.stream.sync()?;
            let g = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_draft(math, b, ks, st)
            })?;
            self.dspark_mut().draft_prob_graphs.insert(ks, g);
        }
        Ok(())
    }

    /// Worker-rank execution of batched `nb x block` DSpark draft in P2P lockstep with Rank 0.
    #[expect(clippy::too_many_arguments, reason = "mirrors DsparkDraftBatch command fields")]
    pub(super) fn worker_dspark_draft_batch(
        &mut self,
        nb: usize,
        k_steps: usize,
        is_prob: bool,
        tids: &[u32],
        pos: &[i32],
        slots: &[i32],
        start_pos: &[i32],
    ) -> Result<()> {
        if self.dspark.is_none() {
            return Ok(());
        }
        self.flush_pending_dspark_seed()?;
        let block = if is_prob {
            crate::dspark_control::DSPARK_MAX_K
        } else {
            dspark_block_for_k(k_steps)
        };
        let b = nb * block;
        {
            let dsp = self.dspark_mut();
            dsp.d_batch_draft_tids.as_mut_slice()[..b].copy_from_slice(&tids[..b]);
            dsp.d_batch_draft_pos.as_mut_slice()[..b].copy_from_slice(&pos[..b]);
            dsp.d_batch_draft_slots.as_mut_slice()[..b].copy_from_slice(&slots[..b]);
            dsp.d_batch_start_pos.as_mut_slice()[..nb].copy_from_slice(&start_pos[..nb]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let math = if is_prob {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        match math {
            DsparkDraftMath::Greedy => {
                let gkey = nb * 16 + block;
                if self.dspark().draft_batch_greedy_graphs.contains_key(&gkey) {
                    self.dspark().draft_batch_greedy_graphs[&gkey].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, k_steps, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, k_steps, st)
                    })?;
                    self.dspark_mut().draft_batch_greedy_graphs.insert(gkey, g);
                }
            }
            DsparkDraftMath::Probabilistic => {
                let key = (nb, k_steps);
                if self.dspark().draft_batch_prob_graphs.contains_key(&key) {
                    self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, k_steps, &self.stream)?;
                    self.stream.sync()?;
                    let g = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, k_steps, st)
                    })?;
                    self.dspark_mut().draft_batch_prob_graphs.insert(key, g);
                }
            }
        }
        Ok(())
    }

    /// Records the arbitrary-N DP-Attention multi-stream `nb_global x 5` greedy DSpark-5 draft graph.
    ///
    /// Each GPU runs Attention & local HC updates ONLY on its own `local_nb * 5` rows, then participates
    /// in zero-contention PCIe Gen 5 Ring All-Gather / EP=N MoE + sliced shared / Ring Reduce-Scatter
    /// across all `nb_global * 5` rows, followed by vocab-sharded LM head + Rank 0 Markov & confidence.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "one complete CUDA-graph-capturable DP-Attention multi-stream DSpark-5 draft pass"
    )]
    fn record_dspark_draft_batch_dp(
        &self,
        local_nb: usize,
        nb_global: usize,
        rank_counts: &[i32; 16],
        block: usize,
        k_steps: usize,
        is_prob: bool,
        has_top_p: bool,
        draft_stream_off: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let dp = self
            .dp_scratch
            .as_ref()
            .context("dp_scratch not allocated for DP DSpark batch draft")?;
        let local_b = local_nb * block;
        let b_global = nb_global * block;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let bs = &dsp.batch_scratch;
        let h_a = bs.h_hc.as_ptr().cast_mut();
        let h_b = bs.h_hc_alt.as_ptr().cast_mut();
        let pm_a = bs.pre_mix.as_ptr().cast_mut();
        let pm_b = bs.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let use_small_local = local_b <= 16;

        if local_b > 0 {
            check_cuda(
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        bs.d_init_pre.as_ptr().cast(),
                        local_b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "dp_dspark_batch_init_pre_mix",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            dsp.d_batch_draft_tids.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            count_i32(local_b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "dp_dspark_batch_embed_expand",
                )?;
            }
            check_cuda(
                unsafe {
                    ffi::ds_build_dspark_topk_idxs_batch(
                        dsp.d_batch_start_pos.as_ptr(),
                        dsp.d_topk_idxs.as_ptr().cast_mut(),
                        count_i32(ds41::SLIDING_WINDOW),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(block),
                        count_i32(local_nb),
                        s,
                    )
                },
                "dp_dspark_batch_topk_idxs",
            )?;
            check_cuda(
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a,
                        pm_a,
                        dsp.layers[0].attn_norm.as_ptr(),
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(local_b),
                        d,
                        hc,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dp_dspark_batch_l0_pre_attn_norm",
            )?;
        }

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            if local_b > 0 {
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            bs.qr.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "dp_dspark_batch_wq_a_kv",
                )?;
                self.ev_fork_attn.record(stream)?;
                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                let qr_kv_ptr = unsafe { bs.qr.as_ptr().add(ds41::Q_LORA_RANK) };
                check_cuda(
                    unsafe {
                        ffi::ds_kv_norm_rope_write_strided_fp4(
                            qr_kv_ptr,
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            dsp.d_batch_draft_pos.as_ptr(),
                            dsp.self_kv.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_self_kv_aux",
                )?;
                self.ev_join_kv.record(&self.aux_stream)?;

                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            bs.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale_swizzled.as_ptr(),
                            bs.q.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dp_dspark_batch_q_norm_wq_b",
                )?;

                self.ev_join_kv.wait_on(stream)?;
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
                check_cuda(
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                            bs.q.as_ptr(),
                            window_kv_ptr,
                            dsp.self_kv.as_ptr(),
                            dsp.d_batch_draft_slots.as_ptr(),
                            layer.attn_sink.as_ptr(),
                            dsp.d_topk_idxs.as_ptr(),
                            rope_ptr,
                            dsp.d_batch_draft_pos.as_ptr(),
                            count_i32(local_b),
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            count_i32(WINDOW_RING_CAP),
                            0,
                            count_i32(ds41::SLIDING_WINDOW + block),
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    },
                    "dp_dspark_batch_mla",
                )?;
                let hc_attn_rc = if use_small_local {
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            h_a,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b,
                            bs.post_mix.as_ptr().cast_mut(),
                            bs.comb_mix.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(local_b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            self.aux_stream.raw(),
                        )
                    }
                } else {
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b,
                            bs.post_mix.as_ptr().cast_mut(),
                            bs.comb_mix.as_ptr().cast_mut(),
                            count_i32(local_b),
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            self.aux_stream.raw(),
                        )
                    }
                };
                check_cuda(hc_attn_rc, "dp_dspark_batch_hc_attn_aux")?;
                self.ev_join_attn.record(&self.aux_stream)?;

                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            bs.o_lora.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            s,
                        )
                    },
                    "dp_dspark_batch_wo_a",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            bs.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale_swizzled.as_ptr(),
                            bs.sub_out.as_ptr().cast_mut(),
                            count_i32(local_b),
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            s,
                        )
                    },
                    "dp_dspark_batch_wo_b",
                )?;
                self.ev_join_attn.wait_on(stream)?;

                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            bs.sub_out.as_ptr(),
                            std::ptr::null_mut(),
                            h_a,
                            bs.post_mix.as_ptr(),
                            bs.comb_mix.as_ptr(),
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            bs.h_norm.as_ptr().cast_mut(),
                            count_i32(local_b),
                            0,
                            0,
                            0,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dp_dspark_batch_hc_post_attn_pre_ffn",
                )?;
            }

            let use_packed_mxfp8 = b_global >= 16
                && ds41::HIDDEN_SIZE == 5120
                && self.ep_size > 1;
            let mut rs_overlapped = false;
            if use_packed_mxfp8 {
                // High-concurrency DSpark-5 DP=N path (B_global >= 16):
                // Local router (N x less compute) + 1.93x smaller MXFP8 packed Ring All-Gather
                // (`5,312 B/tok` vs `10,240 B/tok`) + pre-quantized `shared_w13` & `moe_prefill_mxfp4`!
                const PACKED_ROW_BYTES: usize = ((ds41::HIDDEN_SIZE
                    + (ds41::HIDDEN_SIZE >> 5)
                    + ds41::DSPARK_NUM_EXPERTS_PER_TOK * 8)
                    + 15)
                    & !15;
                let mut my_tok_off = 0usize;
                for r in 0..self.ep_rank {
                    my_tok_off += crate::nums::idx_usize(rank_counts[r]);
                }
                if local_b > 0 {
                    check_cuda(
                        unsafe {
                            if local_b <= 8 {
                                ffi::ds_bf16_gate_coop_f32(
                                    bs.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    bs.gate_logits.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            } else {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    bs.h_norm.as_ptr(),
                                    layer.gate_weight.as_ptr(),
                                    bs.gate_logits.as_ptr().cast_mut(),
                                    count_i32(local_b),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    d,
                                    s,
                                )
                            }
                        },
                        "dp_dspark_batch_local_gate_proj",
                    )?;
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_gate_topk(
                                bs.gate_logits.as_ptr(),
                                layer.gate_bias.as_ptr(),
                                bs.moe_weights.as_ptr().cast_mut(),
                                bs.moe_indices.as_ptr().cast_mut(),
                                count_i32(local_b),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                ds41::ROUTED_SCALING_FACTOR,
                                s,
                            )
                        },
                        "dp_dspark_batch_local_gate_topk",
                    )?;
                    check_cuda(
                        unsafe {
                            let dst_u8 = dp
                                .h_norm_global
                                .as_ptr()
                                .cast::<u8>()
                                .cast_mut()
                                .add(my_tok_off * PACKED_ROW_BYTES);
                            ffi::ds_moe_pack_bf16_to_mxfp8_routes(
                                bs.h_norm.as_ptr(),
                                bs.moe_indices.as_ptr(),
                                bs.moe_weights.as_ptr(),
                                dst_u8,
                                count_i32(local_b),
                                d,
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                s,
                            )
                        },
                        "dp_dspark_batch_pack_mxfp8_routes",
                    )?;
                }
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bytes(
                            count_i32(self.ep_rank),
                            std::ptr::null(),
                            dp.h_norm_global.as_ptr().cast::<u8>().cast_mut(),
                            rank_counts.as_ptr(),
                            count_i32(PACKED_ROW_BYTES),
                            s,
                        )
                    },
                    "dp_dspark_batch_allgather_mxfp8_routes",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_unpack_mxfp8_routes(
                            dp.h_norm_global.as_ptr().cast::<u8>(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            count_i32(b_global),
                            d,
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            s,
                        )
                    },
                    "dp_dspark_batch_unpack_mxfp8_routes",
                )?;

                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_w13_prequant_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_swiglu_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_w2_aux",
                )?;
                if local_b > 0 {
                    let hc_ffn_rc = if use_small_local {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(local_b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    } else {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                count_i32(local_b),
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    };
                    check_cuda(hc_ffn_rc, "dp_dspark_batch_hc_ffn_aux")?;
                }
                self.ev_join_ffn.record(&self.aux_stream)?;

                if b_global >= 128 && ds41::HIDDEN_SIZE == 5120 {
                    // 2-slice column-split W2 + Q8-RS overlap on `swap_stream` (hides 75% of RS at C=64..128!)
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_w13_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "dp_dspark_batch_moe_w13_prequant",
                    )?;
                    self.ev_join_ffn.wait_on(stream)?;
                    let slice_blks: [(i32, i32); 2] = if b_global >= 256 {
                        [(0, 30), (30, 10)]
                    } else {
                        [(0, 20), (20, 20)]
                    };
                    for (sl, &(blk_off, n_blks)) in slice_blks.iter().enumerate() {
                        let col_off = blk_off * 128;
                        let cols_slice = n_blks * 128;
                        check_cuda(
                            unsafe {
                                ffi::ds_moe_prefill_mxfp4_w2_colslice_prequant(
                                    layer.expert_ptr_table.as_ptr(),
                                    dp.moe_act.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b_global),
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                    d,
                                    count_i32(self.expert_layout.local_inter),
                                    blk_off,
                                    n_blks,
                                    s,
                                )
                            },
                            "dp_dspark_batch_moe_w2_slice",
                        )?;
                        dp.ev_w2_slice[sl].record(stream)?;
                        dp.ev_w2_slice[sl].wait_on(&self.swap_stream)?;
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_reducescatter_var_colslice_add_f32_to_bf16(
                                    count_i32(self.ep_rank),
                                    dp.sub_out.as_ptr().cast_mut(),
                                    dp.sub_out_f32.as_ptr(),
                                    bs.sub_out.as_ptr().cast_mut(),
                                    rank_counts.as_ptr(),
                                    d,
                                    col_off,
                                    cols_slice,
                                    self.swap_stream.raw(),
                                )
                            },
                            "dp_dspark_batch_reducescatter_slice",
                        )?;
                    }
                    dp.ev_rs_done.record(&self.swap_stream)?;
                    dp.ev_rs_done.wait_on(stream)?;
                    rs_overlapped = true;
                } else {
                    check_cuda(
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_forward_prequant(
                                layer.expert_ptr_table.as_ptr(),
                                dp.moe_indices.as_ptr(),
                                dp.moe_weights.as_ptr(),
                                dp.moe_act.as_ptr().cast_mut(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(b_global),
                                count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                                d,
                                count_i32(self.expert_layout.local_inter),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "dp_dspark_batch_moe_prefill_prequant",
                    )?;
                    self.ev_join_ffn.wait_on(stream)?;
                }
            } else {
                // Ring All-Gather local [local_b, 5120] -> dp.h_norm_global[b_global, 5120]
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_var_bf16(
                            count_i32(self.ep_rank),
                            bs.h_norm.as_ptr(),
                            dp.h_norm_global.as_ptr().cast_mut(),
                            rank_counts.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_batch_allgather_ffn",
                )?;

                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dp.h_norm_global.as_ptr(),
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            dp.ffn_gate.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_w13_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            dp.ffn_gate.as_ptr(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.k),
                            ds41::SWIGLU_LIMIT,
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_swiglu_aux",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            dp.sub_out.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            self.aux_stream.raw(),
                        )
                    },
                    "dp_dspark_batch_shared_w2_aux",
                )?;
                if local_b > 0 {
                    let hc_ffn_rc = if use_small_local {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                mega_lid,
                                count_i32(local_b),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    } else {
                        unsafe {
                            ffi::ds_hc_mixes_sinkhorn_bf16(
                                h_b,
                                layer.hc_ffn_fn.as_ptr(),
                                layer.hc_ffn_scale.as_ptr(),
                                layer.hc_ffn_base.as_ptr(),
                                pm_a,
                                bs.post_mix.as_ptr().cast_mut(),
                                bs.comb_mix.as_ptr().cast_mut(),
                                count_i32(local_b),
                                d,
                                hc,
                                count_i32(ds41::HC_SINKHORN_ITERS),
                                ds41::RMS_NORM_EPS,
                                ds41::HC_EPS,
                                self.aux_stream.raw(),
                            )
                        }
                    };
                    check_cuda(hc_ffn_rc, "dp_dspark_batch_hc_ffn_aux")?;
                }
                self.ev_join_ffn.record(&self.aux_stream)?;

                check_cuda(
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            dp.h_norm_global.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            dp.gate_logits.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_batch_gate_proj",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            dp.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            dp.moe_weights.as_ptr().cast_mut(),
                            dp.moe_indices.as_ptr().cast_mut(),
                            count_i32(b_global),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dp_dspark_batch_gate_topk",
                )?;
                check_cuda(
                    unsafe {
                        ffi::ds_moe_grouped_mxfp4_forward(
                            dp.h_norm_global.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            dp.moe_indices.as_ptr(),
                            dp.moe_weights.as_ptr(),
                            dp.moe_act.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr().cast_mut(),
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            std::ptr::null_mut(),
                            count_i32(b_global),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            count_i32(self.expert_layout.local_inter),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "dp_dspark_batch_moe_forward",
                )?;
                self.ev_join_ffn.wait_on(stream)?;
            }

            if !rs_overlapped {
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_reducescatter_var_add_f32_to_bf16(
                            count_i32(self.ep_rank),
                            dp.sub_out.as_ptr().cast_mut(),
                            dp.sub_out_f32.as_ptr(),
                            bs.sub_out.as_ptr().cast_mut(),
                            rank_counts.as_ptr(),
                            d,
                            s,
                        )
                    },
                    "dp_dspark_batch_reducescatter_ffn",
                )?;
            }

            if local_b > 0 {
                let is_last = m_lid + 1 == dsp.layers.len();
                let norm_w = if is_last {
                    dsp.final_norm.as_ptr()
                } else {
                    dsp.layers[m_lid + 1].attn_norm.as_ptr()
                };
                let out_extra = if is_last { 0 } else { 2 };
                check_cuda(
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            bs.sub_out.as_ptr(),
                            std::ptr::null_mut(),
                            h_b,
                            bs.post_mix.as_ptr(),
                            bs.comb_mix.as_ptr(),
                            h_a,
                            pm_a,
                            norm_w,
                            bs.h_norm.as_ptr().cast_mut(),
                            count_i32(local_b),
                            0,
                            0,
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dp_dspark_batch_hc_post_ffn_pre_next",
                )?;
            }
        }

        if let Some(ref head) = self.head_weight {
            let vocab = ds41::VOCAB_SIZE;
            check_cuda(
                unsafe {
                    ffi::ds_p2p_allgather_var_bf16(
                        count_i32(self.ep_rank),
                        bs.h_norm.as_ptr(),
                        dp.h_norm_global.as_ptr().cast_mut(),
                        rank_counts.as_ptr(),
                        d,
                        s,
                    )
                },
                "dp_dspark_batch_allgather_final_norm",
            )?;

            // Chunked sharded LM head + Markov + BAR1 P2P reduce across ALL ranks!
            // - Greedy (`!is_prob`): Top-256 fused Markov or TC GEMM + 8-byte/stream P2P argmax.
            // - Stochastic/Mixed (`is_prob`): Wave 34.5 exact BF16 `lm_head` -> `dp_prob_draft_local_logits`
            //   + in-place Markov + exact Gumbel-Max (`ds_p2p_sharded_markov_sample_gumbel_f32`, 24 B/stream P2P!).
            const CHUNK_STREAMS: usize = 64; // 64 * 5 = 320 <= DP_LM_HEAD_CHUNK and <= P2P_MARKOV_MAX_STREAMS (64)
            const MARKOV_TOPK: usize = super::DSPARK_MARKOV_TOPK;
            let row_stride = count_i32(block * self.head_local_vocab);
            let tok_stride = count_i32(block + 1);
            let n_steps = k_steps.min(block);
            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
            let markov_sharded = i32::from(dsp.markov_head_sharded);
            let use_topk_markov = !is_prob && dspark_use_topk_markov();
            let prob_draft_buf = if is_prob {
                Some(
                    dsp.dp_prob_draft_local_logits
                        .as_ref()
                        .context("dp_prob_draft_local_logits not allocated for sharded prob draft")?,
                )
            } else {
                None
            };
            let mut s_off = 0usize;
            while s_off < nb_global {
                let cur_s = (nb_global - s_off).min(CHUNK_STREAMS);
                let cur_rows = cur_s * block;
                // SAFETY: `(s_off + cur_s) * block <= nb_global * block <= dp.max_global_b`.
                let h_chunk_ptr =
                    unsafe { dp.h_norm_global.as_ptr().add(s_off * block * ds41::HIDDEN_SIZE) };
                let chunk_logits_ptr = if let Some(prob_buf) = prob_draft_buf {
                    // SAFETY: `(draft_stream_off + s_off + cur_s) * block <= dp_prob_max_streams * block`.
                    unsafe {
                        prob_buf
                            .as_ptr()
                            .cast_mut()
                            .add((draft_stream_off + s_off) * block * self.head_local_vocab)
                    }
                } else {
                    dp.local_logits.as_ptr().cast_mut()
                };
                if !is_prob
                    && cur_rows <= 16
                    && self.head_local_vocab.is_multiple_of(32)
                    && ds41::HIDDEN_SIZE.is_multiple_of(128)
                    && let (Some(w_mxfp4), Some(w_sf)) =
                        (&dsp.dspark_lm_head_mxfp4, &dsp.dspark_lm_head_sf)
                {
                    check_cuda(
                        // SAFETY: greedy-only MXFP4 small-M draft `lm_head` shard (`cur_rows <= 16`).
                        unsafe {
                            ffi::ds_sm120_mxfp4_smallm_gemm_f32(
                                h_chunk_ptr,
                                w_mxfp4.as_ptr(),
                                w_sf.as_ptr(),
                                chunk_logits_ptr,
                                count_i32(cur_rows),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_batch_lm_head_sharded_mxfp4",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: exact BF16->FP32 sharded `lm_head` into `chunk_logits_ptr` (`cur_rows * head_local_vocab`).
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_chunk_ptr,
                                head.as_ptr(),
                                chunk_logits_ptr,
                                count_i32(cur_rows),
                                count_i32(self.head_local_vocab),
                                d,
                                s,
                            )
                        },
                        "dp_dspark_batch_lm_head_sharded",
                    )?;
                }
                let run_topk_chunk = use_topk_markov
                    && dsp
                        .dspark_markov_topk_pairs
                        .as_ref()
                        .is_some_and(|p| p.len() >= cur_rows * MARKOV_TOPK);
                if run_topk_chunk
                    && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs
                {
                    check_cuda(
                        // SAFETY: extracts Top-256 local logits ONCE for all `cur_rows <= 320` rows.
                        unsafe {
                            ffi::ds_p2p_dspark_markov_extract_topk_f32(
                                chunk_logits_ptr.cast_const(),
                                topk_pairs.as_ptr().cast_mut(),
                                count_i32(cur_rows),
                                count_i32(self.head_local_vocab),
                                count_i32(self.head_local_vocab),
                                count_i32(MARKOV_TOPK),
                                s,
                            )
                        },
                        "dp_dspark_batch_markov_extract_topk",
                    )?;
                }
                for step in 0..n_steps {
                    // SAFETY: `step < block`, so `step * head_local_vocab` lies within row 0's block.
                    let logits_step = unsafe { chunk_logits_ptr.add(step * self.head_local_vocab) };
                    // SAFETY: `(s_off + cur_s) * (block + 1)` fits inside `d_batch_out_ids`.
                    let prev_toks =
                        unsafe { dsp.d_batch_out_ids.as_ptr().add(s_off * (block + 1) + step) };
                    // SAFETY: `step + 1 <= block`, fits inside `d_batch_out_ids`.
                    let out_toks = unsafe {
                        dsp.d_batch_out_ids
                            .as_ptr()
                            .cast_mut()
                            .add(s_off * (block + 1) + step + 1)
                    };
                    if is_prob {
                        // SAFETY: `s_off + cur_s <= nb_global <= DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                        let temps_ptr = unsafe { dsp.d_dp_prob_temps.as_ptr().add(s_off) };
                        let seed_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + s_off;
                        // SAFETY: `seed_off + cur_s <= DSPARK_MAX_K * DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                        let seeds_ptr = unsafe { dsp.d_dp_prob_seeds.as_ptr().add(seed_off) };
                        let q_probs_ptr = if self.ep_rank == 0 {
                            // SAFETY: `seed_off + cur_s <= DSPARK_MAX_K * DSPARK_MAX_DP_PROB_BATCH_STREAMS`.
                            unsafe { dsp.d_dp_prob_step_q.as_ptr().cast_mut().add(seed_off) }
                        } else {
                            std::ptr::null_mut()
                        };
                        let top_ps_ptr = if has_top_p {
                            unsafe { dsp.d_dp_prob_top_ps.as_ptr().add(s_off) }
                        } else {
                            std::ptr::null()
                        };
                        let q_meta_ptr = if has_top_p && self.ep_rank == 0 {
                            unsafe {
                                dsp.d_dp_prob_step_q_meta
                                    .as_ptr()
                                    .cast_mut()
                                    .add(seed_off * 3)
                            }
                        } else {
                            std::ptr::null_mut()
                        };
                        if cur_s >= 8 {
                            check_cuda(
                                // SAFETY: gathers `cur_s <= 64` Markov embeddings into `markov_emb_tmp`.
                                unsafe {
                                    ffi::ds_dspark_gather_markov_embed_bf16(
                                        dsp.markov_embed.as_ptr(),
                                        prev_toks,
                                        dsp.markov_emb_tmp.as_ptr().cast_mut(),
                                        count_i32(cur_s),
                                        tok_stride,
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_gather_emb",
                            )?;
                            check_cuda(
                                // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`) into `logits_step`.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                        dsp.markov_emb_tmp.as_ptr(),
                                        m_head_shard,
                                        logits_step,
                                        count_i32(cur_s),
                                        count_i32(self.head_local_vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        row_stride,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_tc_gemm_add",
                            )?;
                            if has_top_p {
                                check_cuda(
                                    // SAFETY: Wave 36B zero-gather sharded nucleus (`top_p < 1.0`) sampler
                                    // (`m_embed/m_head/prev_toks = null` since Markov was already added in-place!).
                                    unsafe {
                                        ffi::ds_p2p_sharded_markov_sample_top_p_f32(
                                            count_i32(self.ep_rank),
                                            logits_step,
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            temps_ptr,
                                            top_ps_ptr,
                                            seeds_ptr,
                                            out_toks,
                                            q_probs_ptr,
                                            q_meta_ptr,
                                            3,
                                            count_i32(cur_s),
                                            row_stride,
                                            tok_stride,
                                            count_i32(self.head_vocab_offset),
                                            count_i32(self.head_local_vocab),
                                            count_i32(vocab),
                                            0,
                                            markov_sharded,
                                            s,
                                        )
                                    },
                                    "dp_dspark_batch_prob_sharded_top_p",
                                )?;
                            } else {
                                check_cuda(
                                    // SAFETY: zero-gather 24 B/stream BAR1 P2P exact Gumbel-Max / greedy sampler
                                    // (`m_embed/m_head/prev_toks = null` since Markov was already added in-place!).
                                    unsafe {
                                        ffi::ds_p2p_sharded_markov_sample_gumbel_f32(
                                            count_i32(self.ep_rank),
                                            logits_step,
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            temps_ptr,
                                            seeds_ptr,
                                            out_toks,
                                            q_probs_ptr,
                                            count_i32(cur_s),
                                            row_stride,
                                            tok_stride,
                                            count_i32(self.head_vocab_offset),
                                            count_i32(self.head_local_vocab),
                                            count_i32(vocab),
                                            0,
                                            markov_sharded,
                                            s,
                                        )
                                    },
                                    "dp_dspark_batch_prob_sharded_gumbel",
                                )?;
                            }
                        } else if has_top_p {
                            check_cuda(
                                // SAFETY: Wave 36B fused in-place Markov + exact nucleus (`top_p < 1.0`) P2P sampler.
                                unsafe {
                                    ffi::ds_p2p_sharded_markov_sample_top_p_f32(
                                        count_i32(self.ep_rank),
                                        logits_step,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        prev_toks,
                                        temps_ptr,
                                        top_ps_ptr,
                                        seeds_ptr,
                                        out_toks,
                                        q_probs_ptr,
                                        q_meta_ptr,
                                        3,
                                        count_i32(cur_s),
                                        row_stride,
                                        tok_stride,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_sharded_top_p",
                            )?;
                        } else {
                            check_cuda(
                                // SAFETY: fused in-place Markov + exact Gumbel-Max / greedy + 24 B/stream P2P reduce.
                                unsafe {
                                    ffi::ds_p2p_sharded_markov_sample_gumbel_f32(
                                        count_i32(self.ep_rank),
                                        logits_step,
                                        dsp.markov_embed.as_ptr(),
                                        dsp.markov_head.as_ptr(),
                                        prev_toks,
                                        temps_ptr,
                                        seeds_ptr,
                                        out_toks,
                                        q_probs_ptr,
                                        count_i32(cur_s),
                                        row_stride,
                                        tok_stride,
                                        count_i32(self.head_vocab_offset),
                                        count_i32(self.head_local_vocab),
                                        count_i32(vocab),
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        markov_sharded,
                                        s,
                                    )
                                },
                                "dp_dspark_batch_prob_markov_sharded_gumbel",
                            )?;
                        }
                    } else if run_topk_chunk
                        && let Some(ref topk_pairs) = dsp.dspark_markov_topk_pairs
                    {
                        // Wave 34C: Top-256 fused Markov for ALL `cur_s` (`1..=64 <= P2P_MAX_ARGMAX_M = 8192`),
                        // eliminating 5x full 32,320-vocab BF16 Markov GEMMs at `C = 8..1024`!
                        // SAFETY: stream `r` row `step` sits at `topk_pairs + (r * block + step) * MARKOV_TOPK`.
                        let pairs_step = unsafe { topk_pairs.as_ptr().add(step * MARKOV_TOPK) };
                        let pair_row_stride = count_i32(block * MARKOV_TOPK);
                        check_cuda(
                            // SAFETY: live device/UVA slabs; all `ep_size` ranks invoke in lockstep.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_step_topk_argmax_f32(
                                    count_i32(self.ep_rank),
                                    pairs_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    out_toks,
                                    count_i32(cur_s),
                                    pair_row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(MARKOV_TOPK),
                                    markov_sharded,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_step_topk",
                        )?;
                    } else if cur_s >= 8 {
                        check_cuda(
                            // SAFETY: gathers `cur_s <= 64` Markov embeddings into `markov_emb_tmp`.
                            unsafe {
                                ffi::ds_dspark_gather_markov_embed_bf16(
                                    dsp.markov_embed.as_ptr(),
                                    prev_toks,
                                    dsp.markov_emb_tmp.as_ptr().cast_mut(),
                                    count_i32(cur_s),
                                    tok_stride,
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_gather_emb",
                        )?;
                        check_cuda(
                            // SAFETY: Tensor-Core BF16->FP32 in-place Markov add (`beta=1.0`).
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                    dsp.markov_emb_tmp.as_ptr(),
                                    m_head_shard,
                                    logits_step,
                                    count_i32(cur_s),
                                    count_i32(self.head_local_vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    row_stride,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_tc_gemm_add",
                        )?;
                        check_cuda(
                            // SAFETY: strided 8-byte/stream P2P argmax across all ranks.
                            unsafe {
                                ffi::ds_p2p_sharded_argmax_strided_f32(
                                    count_i32(self.ep_rank),
                                    logits_step,
                                    out_toks,
                                    count_i32(cur_s),
                                    row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_sharded_argmax",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: fused small-batch Markov + 8-byte/stream P2P argmax.
                            unsafe {
                                ffi::ds_p2p_dspark_markov_sharded_argmax_ex_f32(
                                    count_i32(self.ep_rank),
                                    logits_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    out_toks,
                                    count_i32(cur_s),
                                    row_stride,
                                    tok_stride,
                                    count_i32(self.head_vocab_offset),
                                    count_i32(self.head_local_vocab),
                                    count_i32(vocab),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    markov_sharded,
                                    s,
                                )
                            },
                            "dp_dspark_batch_markov_sharded_step",
                        )?;
                    }
                }
                s_off += cur_s;
            }

            // Zero-AG Local Confidence Scoring:
            // Every rank scores its own `local_nb` streams directly on `(h_a, pm_a)` (`hc_mult = 4`,
            // no `ds_hc_pre_bf16` and no 6.55 MB BF16 Ring AG!), then gathers ONLY `4 B/token`
            // (`<= 640 B`/GPU at C=128 = 2,560x less PCIe traffic!) into Rank 0's `d_batch_confidence`.
            if let Some(ref conf_w) = dsp.confidence_weight {
                let mut my_tok_off = 0usize;
                for r in 0..self.ep_rank {
                    my_tok_off += crate::nums::idx_usize(rank_counts[r]);
                }
                let my_stream_off = my_tok_off / block;
                if local_nb > 0 {
                    check_cuda(
                        unsafe {
                            ffi::ds_dspark_confidence_hc_batch_f32(
                                h_a,
                                pm_a,
                                dsp.markov_embed.as_ptr(),
                                dsp.d_batch_out_ids.as_ptr().add(my_stream_off * (block + 1)),
                                conf_w.as_ptr(),
                                dp.sub_out_f32.as_ptr().cast_mut(),
                                count_i32(local_nb),
                                count_i32(n_steps),
                                count_i32(block),
                                tok_stride,
                                d,
                                hc,
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(vocab),
                                1.0,
                                s,
                            )
                        },
                        "dp_dspark_batch_confidence_hc_local",
                    )?;
                }
                let conf_dst = if self.ep_rank == 0 {
                    dsp.d_batch_confidence.as_ptr().cast_mut()
                } else {
                    std::ptr::null_mut()
                };
                check_cuda(
                    unsafe {
                        ffi::ds_p2p_allgather_small_f32(
                            count_i32(self.ep_rank),
                            dp.sub_out_f32.as_ptr(),
                            conf_dst,
                            rank_counts.as_ptr(),
                            s,
                        )
                    },
                    "dp_dspark_batch_allgather_conf_f32",
                )?;
            }
        }
        Ok(())
    }

    /// Coordinator-side DP-Attention multi-stream `DSpark` draft (`nb in 1..=1024` greedy when
    /// `dp_attn_enabled && ep_size > 1`, `1..=256` zero-gather sharded stochastic/mixed with
    /// `top_p <= 1.0`, `draft_k in 1..=7`).
    #[expect(
        clippy::too_many_lines,
        reason = "routes legacy full-vocab fallback vs chunked DP-Attention greedy/sharded-stochastic draft in one linear path"
    )]
    fn dspark_draft_batch_dp(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
        draft_k: usize,
    ) -> Result<DsparkBatchDraftOutput> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        let nb = items.len();
        let min_nb = if self.dp_attn_enabled && self.ep_size > 1 {
            1
        } else {
            2
        };
        ensure!(
            (min_nb..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark_draft_batch_dp nb ({nb}) must be in {min_nb}..={DSPARK_MAX_BATCH_STREAMS}"
        );
        ensure!(max_extra.len() == nb, "max_extra length mismatch");
        for (s_idx, it) in items.iter().enumerate() {
            ensure!(
                id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                "dspark_draft_batch_dp items[{s_idx}].tok_cur ({:#x}) out of vocab bounds",
                it.tok_cur
            );
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.dp_prob_last_valid = false;
        }
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let has_top_p = any_stochastic
            && items
                .iter()
                .any(|it| it.temperature > 1e-4 && it.top_p < 0.9999);
        // Wave 36B: Zero-gather sharded stochastic drafting now handles BOTH `top_p == 1.0` AND `top_p < 1.0`!
        let use_dp_sharded_prob = any_stochastic && self.dp_prob_dspark_max_streams() >= nb;
        // Wave 42: `C = 1` (`nb == 1`) unlocks full `DSPARK_MAX_K = 11` (`block in {5, 7, 9, 11}`),
        // while `C >= 2` batched DP stays capped at `DSPARK_MAX_DP_BATCH_K = 7` so
        // `dp_prob_draft_local_logits` (`256 * 7`) and `DsparkBatchScratch` (`64 * 7`) stay lean.
        let dp_max_k = if nb >= 2 {
            crate::dspark_control::DSPARK_MAX_DP_BATCH_K
        } else {
            MAX_K
        };
        let ks = draft_k.clamp(1, dp_max_k);
        let block = dspark_block_for_k(ks);
        if any_stochastic && !use_dp_sharded_prob {
            ensure!(
                nb <= super::DSPARK_MAX_PROB_BATCH_STREAMS,
                "dspark_draft_batch_dp stochastic nb ({nb}) must be <= {}",
                super::DSPARK_MAX_PROB_BATCH_STREAMS
            );
            let max_cap = max_extra.iter().copied().max().unwrap_or(ks).min(ks);
            let k_eff = self.dspark_controller.choose_batch_draft_k(max_cap);
            let mut all_drafts = vec![[0u32; MAX_K]; nb];
            let mut raw_confs = vec![[1.0f32; MAX_K]; nb];
            for s_idx in 0..nb {
                let it = &mut items[s_idx];
                let d = if it.temperature > 1e-4 {
                    self.dspark_draft_k_prob(
                        it.seq_slot,
                        count_i32(it.pos - 1),
                        it.tok_cur,
                        it.temperature,
                        it.top_p,
                        &mut it.rng_state,
                        k_eff,
                        Some(s_idx),
                    )?
                } else {
                    self.dspark_draft_k(it.seq_slot, count_i32(it.pos - 1), it.tok_cur, k_eff)?
                };
                all_drafts[s_idx] = d;
                raw_confs[s_idx] = self.dspark_last_confidences();
            }
            {
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let dst = dsp.d_batch_draft_ids.as_mut_slice();
                for (s_idx, d) in all_drafts.iter().enumerate() {
                    let base = s_idx * MAX_K;
                    dst[base..base + MAX_K].copy_from_slice(d);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            return Ok((all_drafts, raw_confs));
        }
        self.flush_pending_dspark_seed()?;

        let ep_n = self.ep_size;
        let mut per_rank_streams: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
        for (s_idx, it) in items.iter().enumerate() {
            let gslot = usize::try_from(it.seq_slot).unwrap_or(0);
            let (owner, _) = self.dp_slot_owner(gslot);
            per_rank_streams[owner].push(s_idx);
        }
        // Wave 34C + 34.5 + 36B: Support up to `DSPARK_MAX_BATCH_STREAMS = 1024` (greedy) and
        // `dp_prob_max_streams = 256` (zero-gather sharded stochastic/mixed with `top_p <= 1.0`)
        // in lockstep chunks of `<= max_local_streams` per rank.
        let max_local_streams = (self.dspark().batch_scratch.max_tokens / block).max(1);
        let dp_max_streams = self
            .dp_scratch
            .as_ref()
            .map_or(max_local_streams, |d| (d.max_global_b / block).max(1));
        let mut all_drafts = vec![[0u32; MAX_K]; nb];
        let mut raw_confs = vec![[1.0f32; MAX_K]; nb];
        let mut draft_slots = if use_dp_sharded_prob {
            vec![0usize; nb]
        } else {
            Vec::new()
        };
        let mut q_probs = if use_dp_sharded_prob {
            vec![[1.0f32; MAX_K]; nb]
        } else {
            Vec::new()
        };
        let mut q_meta = if use_dp_sharded_prob && has_top_p {
            vec![[[0.0f32; 3]; MAX_K]; nb]
        } else {
            Vec::new()
        };
        let mut draft_stream_off = 0usize;
        let mut rank_cursors = vec![0usize; ep_n];
        loop {
            let mut chunk_per_rank: Vec<Vec<usize>> = (0..ep_n).map(|_| Vec::new()).collect();
            let mut chunk_total = 0usize;
            for r in 0..ep_n {
                let avail = per_rank_streams[r].len().saturating_sub(rank_cursors[r]);
                if avail == 0 {
                    continue;
                }
                let rem_global = dp_max_streams.saturating_sub(chunk_total);
                if rem_global == 0 {
                    break;
                }
                let take = avail.min(max_local_streams).min(rem_global);
                let start = rank_cursors[r];
                chunk_per_rank[r].extend_from_slice(&per_rank_streams[r][start..start + take]);
                rank_cursors[r] += take;
                chunk_total += take;
            }
            if chunk_total == 0 {
                break;
            }
            self.dspark_draft_batch_dp_chunk(
                items,
                &chunk_per_rank,
                chunk_total,
                block,
                ks,
                use_dp_sharded_prob,
                has_top_p,
                draft_stream_off,
                &mut all_drafts,
                &mut raw_confs,
                &mut draft_slots,
                &mut q_probs,
                &mut q_meta,
            )?;
            draft_stream_off += chunk_total;
        }
        if use_dp_sharded_prob
            && let Some(ref mut dsp) = self.dspark
        {
            dsp.dp_prob_last_draft_slots = draft_slots;
            dsp.dp_prob_last_q_probs = q_probs;
            dsp.dp_prob_last_q_meta = q_meta;
            dsp.dp_prob_last_block = block;
            dsp.dp_prob_last_has_top_p = has_top_p;
            dsp.dp_prob_last_valid = true;
        }
        for d in &all_drafts {
            self.validate_output_tokens("dspark_draft_batch_dp", &d[..ks])?;
        }
        Ok((all_drafts, raw_confs))
    }

    /// Executes one lockstep DP-Attention DSpark draft chunk (`chunk_nb <= 256` on 4 GPUs,
    /// `per_rank[r].len() * block <= batch_scratch.max_tokens`), writing drafts & confidences into
    /// `all_drafts[orig_s]` and `raw_confs[orig_s]` (and exact `q_probs`, `q_meta`, `draft_slots` when `is_prob`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "packs per-rank chunk inputs, dispatches workers, runs/captures graph, and unpacks outputs in one linear step"
    )]
    fn dspark_draft_batch_dp_chunk(
        &mut self,
        items: &mut [DsparkBatchItem],
        per_rank_streams: &[Vec<usize>],
        nb: usize,
        block: usize,
        ks: usize,
        is_prob: bool,
        has_top_p: bool,
        draft_stream_off: usize,
        all_drafts: &mut [[u32; crate::dspark_control::DSPARK_MAX_K]],
        raw_confs: &mut [[f32; crate::dspark_control::DSPARK_MAX_K]],
        draft_slots: &mut [usize],
        q_probs: &mut [[f32; crate::dspark_control::DSPARK_MAX_K]],
        q_meta: &mut [[[f32; 3]; crate::dspark_control::DSPARK_MAX_K]],
    ) -> Result<()> {
        const MAX_K: usize = crate::dspark_control::DSPARK_MAX_K;
        let ep_n = self.ep_size;
        let max_pos_i32 = count_i32(self.scratch.max_seq_len.saturating_sub(1));
        let mut rank_counts = [0i32; 16];
        let mut packed_orig_stream = Vec::with_capacity(nb);
        for r in 0..ep_n {
            rank_counts[r] = count_i32(per_rank_streams[r].len() * block);
            for &orig_s in &per_rank_streams[r] {
                packed_orig_stream.push(orig_s);
            }
        }

        // Wait pending prefix saves for Rank 0's owned local slots.
        let r0_local_slots: Vec<i32> = per_rank_streams[0]
            .iter()
            .map(|&orig_s| {
                let gslot = usize::try_from(items[orig_s].seq_slot).unwrap_or(0);
                count_i32(gslot / ep_n)
            })
            .collect();
        if !r0_local_slots.is_empty() {
            self.wait_pending_prefix_save_for_slots(&r0_local_slots)?;
        }

        let local_nb0 = per_rank_streams[0].len();
        let mut out_ids_init = Vec::with_capacity(nb);
        let mut chunk_temps = if is_prob {
            vec![0.0f32; nb]
        } else {
            Vec::new()
        };
        let mut chunk_top_ps = if is_prob && has_top_p {
            vec![1.0f32; nb]
        } else {
            Vec::new()
        };
        let mut chunk_seeds = if is_prob {
            vec![0u64; ks * nb]
        } else {
            Vec::new()
        };
        if is_prob {
            for (packed_s, &orig_s) in packed_orig_stream.iter().enumerate() {
                let t = items[orig_s].temperature;
                if t > 1e-4 {
                    chunk_temps[packed_s] = t;
                    if has_top_p {
                        chunk_top_ps[packed_s] = items[orig_s].top_p;
                    }
                    for step in 0..ks {
                        chunk_seeds[step * nb + packed_s] =
                            super::dp_attn::dp_splitmix64_next(&mut items[orig_s].rng_state);
                    }
                }
            }
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            let pos = dsp.d_batch_draft_pos.as_mut_slice();
            let slots = dsp.d_batch_draft_slots.as_mut_slice();
            let start_pos = dsp.d_batch_start_pos.as_mut_slice();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            for (li, &orig_s) in per_rank_streams[0].iter().enumerate() {
                let it = &items[orig_s];
                let sp = count_i32(it.pos - 1);
                let lslot = count_i32(usize::try_from(it.seq_slot).unwrap_or(0) / ep_n);
                let base = li * block;
                tids[base] = it.tok_cur;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = (sp + 1 + count_i32(j)).min(max_pos_i32);
                    slots[base + j] = lslot;
                }
                start_pos[li] = sp;
            }
            for (packed_s, &orig_s) in packed_orig_stream.iter().enumerate() {
                let tok = items[orig_s].tok_cur;
                out_ids[packed_s * (block + 1)] = tok;
                out_ids_init.push(tok);
            }
            if is_prob {
                dsp.d_dp_prob_temps.as_mut_slice()[..nb].copy_from_slice(&chunk_temps);
                if has_top_p {
                    dsp.d_dp_prob_top_ps.as_mut_slice()[..nb].copy_from_slice(&chunk_top_ps);
                }
                let seed_dst = dsp.d_dp_prob_seeds.as_mut_slice();
                for step in 0..ks {
                    let dst_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS;
                    seed_dst[dst_off..dst_off + nb]
                        .copy_from_slice(&chunk_seeds[step * nb..(step + 1) * nb]);
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        if let Some(ref mut pool) = self.ep_pool {
            pool.dispatch(|wi| {
                let r = wi + 1;
                let lnb = per_rank_streams[r].len();
                let mut wtids = vec![0u32; lnb * block];
                let mut wpos = vec![0i32; lnb * block];
                let mut wslots = vec![0i32; lnb * block];
                let mut wsp = vec![0i32; lnb];
                for (li, &orig_s) in per_rank_streams[r].iter().enumerate() {
                    let it = &items[orig_s];
                    let sp = count_i32(it.pos - 1);
                    let lslot = count_i32(usize::try_from(it.seq_slot).unwrap_or(0) / ep_n);
                    let base = li * block;
                    wtids[base] = it.tok_cur;
                    for j in 1..block {
                        wtids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                    }
                    for j in 0..block {
                        wpos[base + j] = (sp + 1 + count_i32(j)).min(max_pos_i32);
                        wslots[base + j] = lslot;
                    }
                    wsp[li] = sp;
                }
                super::ep_mesh::EpCommand::DpDsparkDraftBatch(
                    super::dp_attn::DpDsparkDraftBatchCmd {
                        nb_global: nb,
                        local_nb: lnb,
                        block_size: block,
                        k_steps: ks,
                        rank_counts,
                        tids: wtids,
                        pos: wpos,
                        slots: wslots,
                        start_pos: wsp,
                        out_ids_init: out_ids_init.clone(),
                        is_prob,
                        has_top_p,
                        draft_stream_off,
                        temperatures: chunk_temps.clone(),
                        top_ps: chunk_top_ps.clone(),
                        rng_seeds: chunk_seeds.clone(),
                    },
                )
            });
        }

        let gkey_tag = u8::try_from(ks & 0x0F).unwrap_or(5)
            | dspark_block_tag_bits(block)
            | if has_top_p { 0x40 } else { 0 }
            | if is_prob { 0x80 } else { 0 };
        let gkey = super::dp_attn::dp_graph_key(&rank_counts, ep_n, gkey_tag);
        let allow_graph = !is_prob || draft_stream_off == 0;
        let graph_hit = allow_graph
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_batch_graphs.contains_key(&gkey));
        if graph_hit {
            self.dp_scratch
                .as_ref()
                .expect("checked Some")
                .draft_batch_graphs[&gkey]
                .launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.warm_dp_cublaslt_plans(local_nb0 * block, nb * block)?;
            // Warm both sharded lm_head AND Tensor-Core Markov head (`beta=1.0`, `ldc=row_stride`)
            // on idle GPU before `ep_barrier` so no rank can trigger lazy cuBLASLt heuristic/CUBIN
            // loading mid-P2P step (zero AB-BA deadlock!).
            if let Some(ref head) = self.head_weight {
                let dp = self.dp_scratch.as_ref().expect("dp_scratch");
                let dsp = self.dspark.as_ref().expect("dspark");
                let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
                let row_stride = count_i32(block * self.head_local_vocab);
                let mut s_off = 0usize;
                while s_off < nb {
                    let cur_s = (nb - s_off).min(64);
                    let cur_rows = cur_s * block;
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            dp.h_norm_global.as_ptr(),
                            head.as_ptr(),
                            dp.local_logits.as_ptr().cast_mut(),
                            count_i32(cur_rows),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::HIDDEN_SIZE),
                            self.stream.raw(),
                        )
                    };
                    if cur_s >= 8 {
                        let _ = unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                                dsp.markov_emb_tmp.as_ptr(),
                                m_head_shard,
                                dp.local_logits.as_ptr().cast_mut(),
                                count_i32(cur_s),
                                count_i32(self.head_local_vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                row_stride,
                                self.stream.raw(),
                            )
                        };
                    }
                    s_off += cur_s;
                }
                self.stream.sync()?;
            }
            if let Some(ref bar) = self.ep_barrier {
                bar.wait();
            }
            self.record_dspark_draft_batch_dp(
                local_nb0,
                nb,
                &rank_counts,
                block,
                ks,
                is_prob,
                has_top_p,
                draft_stream_off,
                &self.stream,
            )?;
            self.stream.sync()?;
            let should_capture = if allow_graph
                && let Some(ref mut dp) = self.dp_scratch
            {
                let hits = dp.draft_batch_hits.entry(gkey).or_insert(0);
                *hits = hits.saturating_add(1);
                dp.draft_batch_graphs.len() < 48
                    && (*hits >= 2 || super::dp_attn::is_symmetric_counts(&rank_counts, ep_n))
            } else {
                false
            };
            if should_capture {
                let g = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft_batch_dp(
                        local_nb0,
                        nb,
                        &rank_counts,
                        block,
                        ks,
                        is_prob,
                        has_top_p,
                        draft_stream_off,
                        st,
                    )
                })?;
                if let Some(ref mut dp) = self.dp_scratch {
                    dp.draft_batch_graphs.insert(gkey, g);
                }
            }
        }
        if let Some(ref pool) = self.ep_pool {
            pool.wait_all()?;
        }

        let has_conf = self.dspark().confidence_weight.is_some();
        {
            let dsp = self.dspark_mut();
            let out = dsp.d_batch_out_ids.as_slice();
            let conf_sl = dsp.d_batch_confidence.as_slice();
            let step_q_sl = dsp.d_dp_prob_step_q.as_slice();
            let step_meta_sl = dsp.d_dp_prob_step_q_meta.as_slice();
            for (packed_s, &orig_s) in packed_orig_stream.iter().enumerate() {
                let o_base = packed_s * (block + 1) + 1;
                let mut d = [0u32; MAX_K];
                d[..ks].copy_from_slice(&out[o_base..o_base + ks]);
                all_drafts[orig_s] = d;
                if has_conf {
                    let c_base = packed_s * block;
                    let mut rc = [0.0f32; MAX_K];
                    rc[..ks].copy_from_slice(&conf_sl[c_base..c_base + ks]);
                    raw_confs[orig_s] = rc;
                }
                if is_prob {
                    draft_slots[orig_s] = draft_stream_off + packed_s;
                    let mut qp = [1.0f32; MAX_K];
                    for (step, slot) in qp.iter_mut().enumerate().take(ks) {
                        *slot = step_q_sl[step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + packed_s];
                    }
                    q_probs[orig_s] = qp;
                    if has_top_p {
                        let mut qm = [[0.0f32; 3]; MAX_K];
                        for (step, slot) in qm.iter_mut().enumerate().take(ks) {
                            let mo =
                                (step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS + packed_s) * 3;
                            *slot = [
                                step_meta_sl[mo],
                                step_meta_sl[mo + 1],
                                step_meta_sl[mo + 2],
                            ];
                        }
                        q_meta[orig_s] = qm;
                    }
                }
            }
        }
        Ok(())
    }

    /// Worker-side DP-Attention multi-stream DSpark draft (`ranks 1..ep_size`, greedy or sharded stochastic).
    #[expect(
        clippy::too_many_lines,
        reason = "stages worker UVA inputs, warms cuBLASLt plans, runs eager or cached draft CUDA Graph in one linear step"
    )]
    pub(super) fn worker_dp_dspark_draft_batch(
        &mut self,
        cmd: &super::dp_attn::DpDsparkDraftBatchCmd,
    ) -> Result<()> {
        self.flush_pending_dspark_seed()?;
        let block = cmd.block_size.max(1);
        let local_b = cmd.local_nb * block;
        if cmd.local_nb > 0 {
            let local_slots: Vec<i32> = (0..cmd.local_nb).map(|li| cmd.slots[li * block]).collect();
            self.wait_pending_prefix_save_for_slots(&local_slots)?;
            let dsp = self.dspark_mut();
            dsp.d_batch_draft_tids.as_mut_slice()[..local_b].copy_from_slice(&cmd.tids[..local_b]);
            dsp.d_batch_draft_pos.as_mut_slice()[..local_b].copy_from_slice(&cmd.pos[..local_b]);
            dsp.d_batch_draft_slots.as_mut_slice()[..local_b]
                .copy_from_slice(&cmd.slots[..local_b]);
            dsp.d_batch_start_pos.as_mut_slice()[..cmd.local_nb]
                .copy_from_slice(&cmd.start_pos[..cmd.local_nb]);
        }
        {
            let dsp = self.dspark_mut();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            for (packed_s, &tok) in cmd.out_ids_init.iter().enumerate() {
                out_ids[packed_s * (block + 1)] = tok;
            }
            if cmd.is_prob {
                let nb = cmd.nb_global;
                let ks = cmd.k_steps.min(block);
                dsp.d_dp_prob_temps.as_mut_slice()[..nb].copy_from_slice(&cmd.temperatures[..nb]);
                if cmd.has_top_p && !cmd.top_ps.is_empty() {
                    dsp.d_dp_prob_top_ps.as_mut_slice()[..nb].copy_from_slice(&cmd.top_ps[..nb]);
                }
                let seed_dst = dsp.d_dp_prob_seeds.as_mut_slice();
                for step in 0..ks {
                    let dst_off = step * super::DSPARK_MAX_DP_PROB_BATCH_STREAMS;
                    seed_dst[dst_off..dst_off + nb]
                        .copy_from_slice(&cmd.rng_seeds[step * nb..(step + 1) * nb]);
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let gkey_tag = u8::try_from(cmd.k_steps & 0x0F).unwrap_or(5)
            | dspark_block_tag_bits(block)
            | if cmd.has_top_p { 0x40 } else { 0 }
            | if cmd.is_prob { 0x80 } else { 0 };
        let gkey = super::dp_attn::dp_graph_key(&cmd.rank_counts, self.ep_size, gkey_tag);
        let allow_graph = !cmd.is_prob || cmd.draft_stream_off == 0;
        let graph_hit = allow_graph
            && self
                .dp_scratch
                .as_ref()
                .is_some_and(|d| d.draft_batch_graphs.contains_key(&gkey));
        if graph_hit {
            self.dp_scratch
                .as_ref()
                .expect("checked Some")
                .draft_batch_graphs[&gkey]
                .launch(&self.stream)?;
            self.stream.sync()?;
            return Ok(());
        }
        self.warm_dp_cublaslt_plans(local_b, cmd.nb_global * block)?;
        if let Some(ref head) = self.head_weight {
            let dp = self.dp_scratch.as_ref().expect("dp_scratch");
            let dsp = self.dspark.as_ref().expect("dspark");
            let m_head_shard = dsp.markov_head_shard_ptr(self.head_vocab_offset);
            let row_stride = count_i32(block * self.head_local_vocab);
            let mut s_off = 0usize;
            while s_off < cmd.nb_global {
                let cur_s = (cmd.nb_global - s_off).min(64);
                let cur_rows = cur_s * block;
                let _ = unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        dp.h_norm_global.as_ptr(),
                        head.as_ptr(),
                        dp.local_logits.as_ptr().cast_mut(),
                        count_i32(cur_rows),
                        count_i32(self.head_local_vocab),
                        count_i32(ds41::HIDDEN_SIZE),
                        self.stream.raw(),
                    )
                };
                if cur_s >= 8 {
                    let _ = unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32_strided_add(
                            dsp.markov_emb_tmp.as_ptr(),
                            m_head_shard,
                            dp.local_logits.as_ptr().cast_mut(),
                            count_i32(cur_s),
                            count_i32(self.head_local_vocab),
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            row_stride,
                            self.stream.raw(),
                        )
                    };
                }
                s_off += cur_s;
            }
            self.stream.sync()?;
        }
        if let Some(ref bar) = self.ep_barrier {
            bar.wait();
        }
        self.record_dspark_draft_batch_dp(
            cmd.local_nb,
            cmd.nb_global,
            &cmd.rank_counts,
            block,
            cmd.k_steps,
            cmd.is_prob,
            cmd.has_top_p,
            cmd.draft_stream_off,
            &self.stream,
        )?;
        self.stream.sync()?;
        let should_capture = if allow_graph
            && let Some(ref mut dp) = self.dp_scratch
        {
            let hits = dp.draft_batch_hits.entry(gkey).or_insert(0);
            *hits = hits.saturating_add(1);
            dp.draft_batch_graphs.len() < 48
                && (*hits >= 2 || super::dp_attn::is_symmetric_counts(&cmd.rank_counts, self.ep_size))
        } else {
            false
        };
        if should_capture {
            let g = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_draft_batch_dp(
                    cmd.local_nb,
                    cmd.nb_global,
                    &cmd.rank_counts,
                    block,
                    cmd.k_steps,
                    cmd.is_prob,
                    cmd.has_top_p,
                    cmd.draft_stream_off,
                    st,
                )
            })?;
            if let Some(ref mut dp) = self.dp_scratch {
                dp.draft_batch_graphs.insert(gkey, g);
            }
        }
        Ok(())
    }

}
