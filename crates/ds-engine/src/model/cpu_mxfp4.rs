//! Pure-Rust Zen 5 AVX-512 MXFP4 CPU executor for cold routed MoE experts.
//!
//! Reads raw unswizzled `EXP_STRIDE = 18_800_640` byte expert slots directly from `uva_expert_slab`
//! and executes `W1 + W3 -> clamped SwiGLU -> W2` with multi-token `B_e` register tiling so each
//! weight matrix streams from DDR5 exactly once across all tokens routed to that expert.
//!
//! Uses `#[target_feature(enable = "avx512f,avx512bw")]` on `x86_64` when supported at runtime
//! (`vpshufb` E2M1×2 LUT + `vpmovsxbd` + `vcvtdq2ps` + `vfmadd231ps` + precomputed
//! `UE8M0_HALF_LUT[256]`) and falls back transparently to a portable safe scalar implementation on
//! other architectures or CPUs without AVX-512.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::{Result, bail};
use parking_lot::{Condvar, Mutex};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

/// `DeepSeek-V4.1` hidden dimension (`K` of `W1`/`W3`, `N` of `W2`).
pub const HIDDEN_DIM: usize = 5120;
/// `DeepSeek-V4.1` routed MoE intermediate dimension (`N` of `W1`/`W3`, `K` of `W2`).
pub const MOE_INTER_DIM: usize = 2304;
/// Elements per MXFP4 UE8M0 scale block.
pub const MXFP4_BLOCK_SIZE: usize = 32;

/// Packed FP4 byte length of `W1` (`[2304, 5120/2]`).
pub const EXP_W1_BYTES: usize = MOE_INTER_DIM * (HIDDEN_DIM / 2);
/// UE8M0 block-scale byte length of `W1` (`[2304, 5120/32]`).
pub const EXP_W1_SC_BYTES: usize = MOE_INTER_DIM * (HIDDEN_DIM / MXFP4_BLOCK_SIZE);
/// Packed FP4 byte length of `W2` (`[5120, 2304/2]`).
pub const EXP_W2_BYTES: usize = HIDDEN_DIM * (MOE_INTER_DIM / 2);
/// UE8M0 block-scale byte length of `W2` (`[5120, 2304/32]`).
pub const EXP_W2_SC_BYTES: usize = HIDDEN_DIM * (MOE_INTER_DIM / MXFP4_BLOCK_SIZE);
/// Packed FP4 byte length of `W3` (`[2304, 5120/2]`).
pub const EXP_W3_BYTES: usize = EXP_W1_BYTES;
/// UE8M0 block-scale byte length of `W3` (`[2304, 5120/32]`).
pub const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

/// Byte offset of `W1` packed FP4 weights inside one `uva_expert_slab` slot.
pub const EXP_W1_OFF: usize = 0;
/// Byte offset of `W1` UE8M0 scales inside one `uva_expert_slab` slot.
pub const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
/// Byte offset of `W2` packed FP4 weights inside one `uva_expert_slab` slot.
pub const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
/// Byte offset of `W2` UE8M0 scales inside one `uva_expert_slab` slot.
pub const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
/// Byte offset of `W3` packed FP4 weights inside one `uva_expert_slab` slot.
pub const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
/// Byte offset of `W3` UE8M0 scales inside one `uva_expert_slab` slot.
pub const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
/// Total contiguous stride of one MXFP4 routed expert slot (`18_800_640` bytes).
pub const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES;

/// Doubled signed E2M1 nibble lookup table (`2 * e2m1(nibble)` as exact `i8`).
///
/// Paired with [`UE8M0_HALF_LUT`] (`0.5 * ue8m0(scale)`), every FP4 value decodes exactly as
/// `f32::from(E2M1_X2_I8_LUT[nib]) * UE8M0_HALF_LUT[scale]` using integer `vpshufb` + widen!
pub const E2M1_X2_I8_LUT: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

/// Precomputed half-scale UE8M0 lookup table (`0.5 * ue8m0_to_f32(b)`).
///
/// - `b == 0xFF` (NaN/invalid): `0.0` (matching GPU `ue8m0_to_f32`)
/// - `b == 0` (`2^-127`): `2^-128` (IEEE-754 subnormal `0x0020_0000`)
/// - `b == 1` (`2^-126`): `2^-127` (IEEE-754 subnormal `0x0040_0000`)
/// - `b in 2..=254` (`2^(b-127)`): `2^(b-128)` (`((b - 1) << 23)`)
pub const UE8M0_HALF_LUT: [f32; 256] = build_ue8m0_half_lut();

const fn build_ue8m0_half_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    // b == 0 -> ue8m0 = 2^-127 -> half = 2^-128 = 2^21 * 2^-149 = 0x0020_0000
    lut[0] = f32::from_bits(0x0020_0000);
    // b == 1 -> ue8m0 = 2^-126 -> half = 2^-127 = 2^22 * 2^-149 = 0x0040_0000
    lut[1] = f32::from_bits(0x0040_0000);
    let mut idx = 2usize;
    let mut exp: u32 = 1;
    while idx <= 254 {
        lut[idx] = f32::from_bits(exp << 23);
        idx += 1;
        exp += 1;
    }
    // b == 255 (0xFF) remains 0.0f32
    lut
}

/// Decodes a single UE8M0 scale byte to `f32`, matching `ue8m0_to_f32` in `ds_common.cuh`.
#[inline]
pub fn decode_ue8m0(scale_byte: u8) -> f32 {
    match scale_byte {
        0xFF => 0.0,
        0 => f32::from_bits(0x0040_0000), // 2^-127
        b => f32::from_bits(u32::from(b) << 23),
    }
}

/// Decodes a 4-bit FP4 E2M1 nibble (`0..16`) to its exact unscaled `f32` value.
#[inline]
pub fn decode_e2m1_nibble(nibble: u8) -> f32 {
    f32::from(E2M1_X2_I8_LUT[usize::from(nibble & 0x0F)]) * 0.5
}

/// Converts a raw IEEE BF16 bit pattern to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Evaluates `DeepSeek-V4.1` clamped `SwiGLU` (`silu(min(g, limit)) * clamp(u, -limit, limit)`).
///
/// When `swiglu_limit <= 0.0`, no clamping is applied.
#[inline]
pub fn swiglu_clamped(gate: f32, up: f32, swiglu_limit: f32) -> f32 {
    let (g, u) = if swiglu_limit > 0.0 {
        (gate.min(swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit))
    } else {
        (gate, up)
    };
    let silu_g = g / (1.0 + (-g).exp());
    silu_g * u
}

/// Returns `true` when running on an `x86_64` CPU supporting AVX-512F and AVX-512BW.
#[inline]
pub fn has_avx512_mxfp4() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// A finite dot can overflow either the unscaled block accumulator or a
// predecoded weight (including AVX-512 `scale in {253, 254}`). Retry any
// non-finite result in `f64` so intermediate FP32 overflow recovers cleanly
// while preserving genuine `NaN`/`Inf` activations and the `scale == 255`
// zero policy across scalar and AVX-512 paths.
#[cold]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "round the widened dot once to the FP32 output format, including overflow"
)]
fn retry_scalar_dot(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0_f64;
    for (i, &activation) in x.iter().enumerate() {
        let byte = packed[i / 2];
        let nibble = if i.is_multiple_of(2) {
            byte & 15
        } else {
            byte >> 4
        };
        let scale = decode_ue8m0(scales[i / MXFP4_BLOCK_SIZE]);
        let weight = f64::from(decode_e2m1_nibble(nibble)) * f64::from(scale);
        total = weight.mul_add(f64::from(activation), total);
    }
    total as f32
}

/// Safe portable scalar MXFP4 row dot product: `sum_k dequant(w_packed, w_scales)[k] * x_f32[k]`.
///
/// # Panics
///
/// Panics if `x_f32.len()` is not a multiple of 32, `w_packed.len() < x_f32.len() / 2`,
/// or `w_scales.len() < x_f32.len() / 32`.
pub fn dot_mxfp4_row_scalar(w_packed: &[u8], w_scales: &[u8], x_f32: &[f32]) -> f32 {
    let k = x_f32.len();
    assert!(
        k.is_multiple_of(MXFP4_BLOCK_SIZE),
        "MXFP4 row length k={k} must be a multiple of 32"
    );
    let n_blks = k / MXFP4_BLOCK_SIZE;
    assert!(
        w_packed.len() >= k / 2,
        "w_packed len {} < required {}",
        w_packed.len(),
        k / 2
    );
    assert!(
        w_scales.len() >= n_blks,
        "w_scales len {} < required {}",
        w_scales.len(),
        n_blks
    );

    let mut total = 0.0f32;
    for blk in 0..n_blks {
        let half_scale = UE8M0_HALF_LUT[usize::from(w_scales[blk])];
        let wp = &w_packed[blk * 16..(blk + 1) * 16];
        let xp = &x_f32[blk * 32..(blk + 1) * 32];
        let mut blk_acc = 0.0f32;
        for j in 0..16 {
            let byte = wp[j];
            let w0 = f32::from(E2M1_X2_I8_LUT[usize::from(byte & 0x0F)]);
            let w1 = f32::from(E2M1_X2_I8_LUT[usize::from((byte >> 4) & 0x0F)]);
            blk_acc = w0.mul_add(xp[2 * j], blk_acc);
            blk_acc = w1.mul_add(xp[2 * j + 1], blk_acc);
        }
        total = blk_acc.mul_add(half_scale, total);
    }
    if total.is_finite() {
        total
    } else {
        retry_scalar_dot(w_packed, w_scales, x_f32)
    }
}

/// Safe portable scalar multi-token MXFP4 row dot product streaming one weight row once across
/// all tokens in `xs`.
///
/// # Panics
///
/// Panics if `out.len() != xs.len()` or if any input vector length mismatches `w_packed`/`w_scales`.
pub fn dot_mxfp4_row_multi_scalar(
    w_packed: &[u8],
    w_scales: &[u8],
    xs: &[&[f32]],
    out: &mut [f32],
) {
    assert_eq!(
        out.len(),
        xs.len(),
        "out len {} must match token count {}",
        out.len(),
        xs.len()
    );
    if xs.is_empty() {
        return;
    }
    let k = xs[0].len();
    assert!(
        k.is_multiple_of(MXFP4_BLOCK_SIZE),
        "MXFP4 row length k={k} must be a multiple of 32"
    );
    let n_blks = k / MXFP4_BLOCK_SIZE;
    assert!(
        w_packed.len() >= k / 2,
        "w_packed len {} < required {}",
        w_packed.len(),
        k / 2
    );
    assert!(
        w_scales.len() >= n_blks,
        "w_scales len {} < required {}",
        w_scales.len(),
        n_blks
    );
    for (idx, x) in xs.iter().enumerate() {
        assert_eq!(
            x.len(),
            k,
            "token {idx} activation length {} != expected {k}",
            x.len()
        );
    }

    out.fill(0.0);
    let mut w_buf = [0.0f32; 32];
    for blk in 0..n_blks {
        let half_scale = UE8M0_HALF_LUT[usize::from(w_scales[blk])];
        let wp = &w_packed[blk * 16..(blk + 1) * 16];
        for j in 0..16 {
            let byte = wp[j];
            w_buf[2 * j] = f32::from(E2M1_X2_I8_LUT[usize::from(byte & 0x0F)]) * half_scale;
            w_buf[2 * j + 1] =
                f32::from(E2M1_X2_I8_LUT[usize::from((byte >> 4) & 0x0F)]) * half_scale;
        }
        let k_off = blk * 32;
        for (acc, x) in out.iter_mut().zip(xs.iter()) {
            let xp = &x[k_off..k_off + 32];
            let mut sum = *acc;
            for (&wv, &xv) in w_buf.iter().zip(xp.iter()) {
                sum = wv.mul_add(xv, sum);
            }
            *acc = sum;
        }
    }
    for (acc, x) in out.iter_mut().zip(xs) {
        if !acc.is_finite() {
            *acc = retry_scalar_dot(w_packed, w_scales, x);
        }
    }
}

/// Zen 5 AVX-512F + AVX-512BW single-token MXFP4 row dot product.
///
/// Uses `vpshufb` on `E2M1_X2_I8_LUT` + `vpunpcklbw`/`vpunpckhbw` + `vpmovsxbd` (`cvtepi8_epi32`)
/// + `vcvtdq2ps` (`cvtepi32_ps`) + `vfmadd231ps` (`fmadd_ps`) with [`UE8M0_HALF_LUT`].
///
/// # Safety
///
/// Caller must guarantee the CPU supports `avx512f` and `avx512bw` (checked via
/// [`has_avx512_mxfp4`]).
///
/// # Panics
///
/// Panics if `x_f32.len()` is not a multiple of 32, `w_packed.len() < x_f32.len() / 2`,
/// or `w_scales.len() < x_f32.len() / 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "AVX-512 SIMD inner loop calls consecutive target-gated x86_64 intrinsics over bounds-checked slices"
)]
pub unsafe fn dot_mxfp4_row_avx512(w_packed: &[u8], w_scales: &[u8], x_f32: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_shuffle_epi8, _mm_srli_epi16,
        _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm512_add_ps, _mm512_cvtepi8_epi32,
        _mm512_cvtepi32_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_reduce_add_ps,
        _mm512_set1_ps, _mm512_setzero_ps,
    };

    let k = x_f32.len();
    assert!(
        k.is_multiple_of(MXFP4_BLOCK_SIZE),
        "MXFP4 row length k={k} must be a multiple of 32"
    );
    let n_blks = k / MXFP4_BLOCK_SIZE;
    assert!(
        w_packed.len() >= k / 2,
        "w_packed len {} < required {}",
        w_packed.len(),
        k / 2
    );
    assert!(
        w_scales.len() >= n_blks,
        "w_scales len {} < required {}",
        w_scales.len(),
        n_blks
    );

    // SAFETY: Caller guaranteed AVX-512F + AVX-512BW; all slice offsets stay strictly in bounds
    // (`blk * 16 + 16 <= w_packed.len()`, `blk * 32 + 32 <= x_f32.len()`, `blk < w_scales.len()`).
    unsafe {
        let lut = _mm_loadu_si128(E2M1_X2_I8_LUT.as_ptr().cast::<__m128i>());
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut acc_lo = _mm512_setzero_ps();
        let mut acc_hi = _mm512_setzero_ps();

        let w_ptr = w_packed.as_ptr();
        let x_ptr = x_f32.as_ptr();

        for blk in 0..n_blks {
            let half_scale = _mm512_set1_ps(UE8M0_HALF_LUT[usize::from(*w_scales.get_unchecked(blk))]);
            let raw16 = _mm_loadu_si128(w_ptr.add(blk * 16).cast::<__m128i>());
            let lo_nib = _mm_and_si128(raw16, mask_0f);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);

            let lo_i8 = _mm_shuffle_epi8(lut, lo_nib);
            let hi_i8 = _mm_shuffle_epi8(lut, hi_nib);

            let q_0_15 = _mm_unpacklo_epi8(lo_i8, hi_i8);
            let q_16_31 = _mm_unpackhi_epi8(lo_i8, hi_i8);

            let w_lo = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_0_15)),
                half_scale,
            );
            let w_hi = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_16_31)),
                half_scale,
            );

            let x_lo = _mm512_loadu_ps(x_ptr.add(blk * 32));
            let x_hi = _mm512_loadu_ps(x_ptr.add(blk * 32 + 16));

            acc_lo = _mm512_fmadd_ps(w_lo, x_lo, acc_lo);
            acc_hi = _mm512_fmadd_ps(w_hi, x_hi, acc_hi);
        }

        let total = _mm512_reduce_add_ps(_mm512_add_ps(acc_lo, acc_hi));
        if total.is_finite() {
            total
        } else {
            retry_scalar_dot(w_packed, w_scales, x_f32)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[expect(
    clippy::multiple_unsafe_ops_per_block,
    reason = "AVX-512 multi-token register-tiled SIMD loop executes consecutive intrinsics over bounds-checked slices"
)]
unsafe fn dot_mxfp4_row_tile8_avx512(
    w_packed: &[u8],
    w_scales: &[u8],
    n_blks: usize,
    x_ptrs: &[*const f32; 8],
    tile: usize,
    out_tile: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_shuffle_epi8, _mm_srli_epi16,
        _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm512_cvtepi8_epi32, _mm512_cvtepi32_ps,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_reduce_add_ps, _mm512_set1_ps,
        _mm512_setzero_ps,
    };

    // SAFETY: Caller verified AVX-512F + AVX-512BW and that all slice/pointer ranges cover `n_blks`.
    unsafe {
        let lut = _mm_loadu_si128(E2M1_X2_I8_LUT.as_ptr().cast::<__m128i>());
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut acc = [_mm512_setzero_ps(); 8];
        let w_ptr = w_packed.as_ptr();

        for blk in 0..n_blks {
            let half_scale =
                _mm512_set1_ps(UE8M0_HALF_LUT[usize::from(*w_scales.get_unchecked(blk))]);
            let raw16 = _mm_loadu_si128(w_ptr.add(blk * 16).cast::<__m128i>());
            let lo_nib = _mm_and_si128(raw16, mask_0f);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);

            let lo_i8 = _mm_shuffle_epi8(lut, lo_nib);
            let hi_i8 = _mm_shuffle_epi8(lut, hi_nib);

            let q_0_15 = _mm_unpacklo_epi8(lo_i8, hi_i8);
            let q_16_31 = _mm_unpackhi_epi8(lo_i8, hi_i8);

            let w_lo = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_0_15)),
                half_scale,
            );
            let w_hi = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_16_31)),
                half_scale,
            );

            let k_off = blk * 32;
            for t in 0..tile {
                let xp = x_ptrs[t].add(k_off);
                acc[t] = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xp), acc[t]);
                acc[t] = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xp.add(16)), acc[t]);
            }
        }

        for t in 0..tile {
            out_tile[t] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

/// Zen 5 AVX-512F + AVX-512BW multi-token MXFP4 row dot product with up-to-8-token ZMM register
/// tiling.
///
/// Dequantizes each 32-element MXFP4 block once into `(w_lo, w_hi)` and accumulates into up to 8
/// token ZMM accumulators simultaneously so each weight matrix streams from DDR5 only once across
/// all tokens routed to an expert.
///
/// # Safety
///
/// Caller must guarantee the CPU supports `avx512f` and `avx512bw` (checked via
/// [`has_avx512_mxfp4`]).
///
/// # Panics
///
/// Panics if `out.len() != xs.len()` or if any input slice length mismatches `w_packed`/`w_scales`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn dot_mxfp4_row_multi_avx512(
    w_packed: &[u8],
    w_scales: &[u8],
    xs: &[&[f32]],
    out: &mut [f32],
) {
    assert_eq!(
        out.len(),
        xs.len(),
        "out len {} must match token count {}",
        out.len(),
        xs.len()
    );
    if xs.is_empty() {
        return;
    }
    if xs.len() == 1 {
        // SAFETY: Caller guaranteed AVX-512F + AVX-512BW.
        out[0] = unsafe { dot_mxfp4_row_avx512(w_packed, w_scales, xs[0]) };
        return;
    }

    let k = xs[0].len();
    assert!(
        k.is_multiple_of(MXFP4_BLOCK_SIZE),
        "MXFP4 row length k={k} must be a multiple of 32"
    );
    let n_blks = k / MXFP4_BLOCK_SIZE;
    assert!(
        w_packed.len() >= k / 2,
        "w_packed len {} < required {}",
        w_packed.len(),
        k / 2
    );
    assert!(
        w_scales.len() >= n_blks,
        "w_scales len {} < required {}",
        w_scales.len(),
        n_blks
    );
    for (idx, x) in xs.iter().enumerate() {
        assert_eq!(
            x.len(),
            k,
            "token {idx} activation length {} != expected {k}",
            x.len()
        );
    }

    let mut tok_base = 0usize;
    while tok_base < xs.len() {
        let tile = (xs.len() - tok_base).min(8);
        let mut x_ptrs = [xs[tok_base].as_ptr(); 8];
        for t in 1..tile {
            x_ptrs[t] = xs[tok_base + t].as_ptr();
        }
        // SAFETY: Caller guaranteed AVX-512F + AVX-512BW and all slices cover `n_blks`.
        unsafe {
            dot_mxfp4_row_tile8_avx512(
                w_packed,
                w_scales,
                n_blks,
                &x_ptrs,
                tile,
                &mut out[tok_base..tok_base + tile],
            );
        }
        tok_base += tile;
    }
    for (acc, x) in out.iter_mut().zip(xs) {
        if !acc.is_finite() {
            *acc = retry_scalar_dot(w_packed, w_scales, x);
        }
    }
}

/// Runtime-dispatched single-token MXFP4 row dot product (AVX-512 on Zen 5 / scalar fallback).
///
/// # Panics
///
/// Panics if slice lengths are incompatible with a block-32 MXFP4 row.
#[inline]
pub fn dot_mxfp4_row(w_packed: &[u8], w_scales: &[u8], x_f32: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_mxfp4() {
            // SAFETY: `has_avx512_mxfp4()` verified both `avx512f` and `avx512bw`.
            return unsafe { dot_mxfp4_row_avx512(w_packed, w_scales, x_f32) };
        }
    }
    dot_mxfp4_row_scalar(w_packed, w_scales, x_f32)
}

/// Runtime-dispatched multi-token MXFP4 row dot product (AVX-512 register-tiled / scalar fallback).
///
/// # Panics
///
/// Panics if `out.len() != xs.len()` or slice lengths are incompatible with a block-32 MXFP4 row.
#[inline]
pub fn dot_mxfp4_row_multi(
    w_packed: &[u8],
    w_scales: &[u8],
    xs: &[&[f32]],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_mxfp4() {
            // SAFETY: `has_avx512_mxfp4()` verified both `avx512f` and `avx512bw`.
            unsafe {
                dot_mxfp4_row_multi_avx512(w_packed, w_scales, xs, out);
            }
            return;
        }
    }
    dot_mxfp4_row_multi_scalar(w_packed, w_scales, xs, out);
}

/// Zero-copy borrowed view of one unswizzled MXFP4 routed expert (`W1`, `W2`, `W3` + UE8M0 scales).
#[derive(Clone, Copy, Debug)]
pub struct Mxfp4ExpertSlice<'a> {
    /// `W1` (gate) packed FP4 weights `[inter_dim, hidden_dim / 2]`.
    pub w1: &'a [u8],
    /// `W1` (gate) UE8M0 block scales `[inter_dim, hidden_dim / 32]`.
    pub w1_scale: &'a [u8],
    /// `W2` (down) packed FP4 weights `[hidden_dim, inter_dim / 2]`.
    pub w2: &'a [u8],
    /// `W2` (down) UE8M0 block scales `[hidden_dim, inter_dim / 32]`.
    pub w2_scale: &'a [u8],
    /// `W3` (up) packed FP4 weights `[inter_dim, hidden_dim / 2]`.
    pub w3: &'a [u8],
    /// `W3` (up) UE8M0 block scales `[inter_dim, hidden_dim / 32]`.
    pub w3_scale: &'a [u8],
    /// Model hidden dimension (must be a positive multiple of 32).
    pub hidden_dim: usize,
    /// Expert intermediate dimension (must be a positive multiple of 32).
    pub inter_dim: usize,
}

impl<'a> Mxfp4ExpertSlice<'a> {
    /// Constructs a zero-copy view directly from one `EXP_STRIDE` (`18_800_640` B) slot of
    /// `uva_expert_slab` (`DeepSeek-V4.1` `hidden_dim = 5120`, `inter_dim = 2304`).
    ///
    /// # Errors
    ///
    /// Returns an error if `slot_bytes.len() < EXP_STRIDE`.
    pub fn from_uva_slab_slot(slot_bytes: &'a [u8]) -> Result<Self> {
        if slot_bytes.len() < EXP_STRIDE {
            bail!(
                "uva_expert_slab slot too short: got {} bytes, need {EXP_STRIDE}",
                slot_bytes.len()
            );
        }
        Ok(Self {
            w1: &slot_bytes[EXP_W1_OFF..EXP_W1_OFF + EXP_W1_BYTES],
            w1_scale: &slot_bytes[EXP_W1_SC_OFF..EXP_W1_SC_OFF + EXP_W1_SC_BYTES],
            w2: &slot_bytes[EXP_W2_OFF..EXP_W2_OFF + EXP_W2_BYTES],
            w2_scale: &slot_bytes[EXP_W2_SC_OFF..EXP_W2_SC_OFF + EXP_W2_SC_BYTES],
            w3: &slot_bytes[EXP_W3_OFF..EXP_W3_OFF + EXP_W3_BYTES],
            w3_scale: &slot_bytes[EXP_W3_SC_OFF..EXP_W3_SC_OFF + EXP_W3_SC_BYTES],
            hidden_dim: HIDDEN_DIM,
            inter_dim: MOE_INTER_DIM,
        })
    }

    /// Constructs a validated view from explicit raw MXFP4 weight and scale slices for arbitrary
    /// block-32 dimensions `(hidden_dim, inter_dim)`.
    ///
    /// # Errors
    ///
    /// Returns an error if either dimension is zero, not a multiple of 32, or any slice is too
    /// short for the given dimensions.
    #[expect(
        clippy::too_many_arguments,
        reason = "MXFP4 expert consists of 6 distinct weight/scale planes plus (hidden_dim, inter_dim)"
    )]
    pub fn from_raw_slices(
        w1: &'a [u8],
        w1_scale: &'a [u8],
        w2: &'a [u8],
        w2_scale: &'a [u8],
        w3: &'a [u8],
        w3_scale: &'a [u8],
        hidden_dim: usize,
        inter_dim: usize,
    ) -> Result<Self> {
        if hidden_dim == 0
            || inter_dim == 0
            || !hidden_dim.is_multiple_of(MXFP4_BLOCK_SIZE)
            || !inter_dim.is_multiple_of(MXFP4_BLOCK_SIZE)
        {
            bail!(
                "MXFP4 expert dimensions ({hidden_dim}, {inter_dim}) must be positive multiples of 32"
            );
        }
        let w13_bytes = inter_dim * (hidden_dim / 2);
        let w13_sc_bytes = inter_dim * (hidden_dim / MXFP4_BLOCK_SIZE);
        let w2_bytes = hidden_dim * (inter_dim / 2);
        let w2_sc_bytes = hidden_dim * (inter_dim / MXFP4_BLOCK_SIZE);
        if w1.len() < w13_bytes
            || w1_scale.len() < w13_sc_bytes
            || w2.len() < w2_bytes
            || w2_scale.len() < w2_sc_bytes
            || w3.len() < w13_bytes
            || w3_scale.len() < w13_sc_bytes
        {
            bail!("MXFP4 expert slice shorter than required by ({hidden_dim}, {inter_dim})");
        }
        Ok(Self {
            w1: &w1[..w13_bytes],
            w1_scale: &w1_scale[..w13_sc_bytes],
            w2: &w2[..w2_bytes],
            w2_scale: &w2_scale[..w2_sc_bytes],
            w3: &w3[..w13_bytes],
            w3_scale: &w3_scale[..w13_sc_bytes],
            hidden_dim,
            inter_dim,
        })
    }
}

/// One cold expert execution task bundling its weight slice and routed `(token_index, weight)` pairs.
#[derive(Clone, Copy, Debug)]
pub struct ColdExpertTask<'a> {
    /// Borrowed MXFP4 weight slice from `uva_expert_slab`.
    pub expert: Mxfp4ExpertSlice<'a>,
    /// Batch token indices routed to this expert (`len == B_e`).
    pub token_indices: &'a [usize],
    /// Corresponding MoE router weights (`len == B_e`).
    pub token_weights: &'a [f32],
}

/// Computes the continuous optimal CPU split `q* = m_cold * t_dma / (t_cpu + t_dma)` that equalizes
/// CPU compute time `q * t_cpu` and GPU DMA+compute time `(m_cold - q) * t_dma`.
///
/// Returns `0.0` when `m_cold == 0` or either timing estimate is non-positive / non-finite.
#[inline]
pub fn continuous_cpu_split_q(m_cold: usize, t_cpu_us: f64, t_dma_us: f64) -> f64 {
    if m_cold == 0
        || !t_cpu_us.is_finite()
        || !t_dma_us.is_finite()
        || t_cpu_us <= 0.0
        || t_dma_us <= 0.0
    {
        return 0.0;
    }
    let m_f = u32::try_from(m_cold).map_or(f64::from(u32::MAX), f64::from);
    (m_f * t_dma_us) / (t_cpu_us + t_dma_us)
}

/// Selects the discrete integer number of cold experts `k* in 0..=m_cold` to offload to the CPU
/// in parallel with GPU DMA, minimizing makespan `max(k * t_cpu_us, (m_cold - k) * t_dma_us)`.
///
/// Ties break toward smaller `k` (keeping work on the GPU when makespan is identical).
#[inline]
pub fn choose_cpu_split_k(m_cold: usize, t_cpu_us: f64, t_dma_us: f64) -> usize {
    let q_star = continuous_cpu_split_q(m_cold, t_cpu_us, t_dma_us);
    if q_star <= 0.0 {
        return 0;
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "q_star is proven finite and strictly inside (0, m_cold], so floor/ceil fit cleanly in usize"
    )]
    let k_lo = (q_star.floor() as usize).min(m_cold);
    let k_hi = (k_lo + 1).min(m_cold);

    let makespan = |k: usize| -> f64 {
        let kf = u32::try_from(k).map_or(f64::from(u32::MAX), f64::from);
        let remf = u32::try_from(m_cold - k).map_or(f64::from(u32::MAX), f64::from);
        (kf * t_cpu_us).max(remf * t_dma_us)
    };

    if makespan(k_hi) < makespan(k_lo) {
        k_hi
    } else {
        k_lo
    }
}

/// Dedicated thread-pool executor for running cold MXFP4 MoE experts on Zen 5 CPU cores in
/// parallel with GPU HBM + DMA staging.
pub struct ColdCpuExecutor {
    pool: rayon::ThreadPool,
    num_threads: usize,
}

impl fmt::Debug for ColdCpuExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColdCpuExecutor")
            .field("num_threads", &self.num_threads)
            .field("avx512_mxfp4", &has_avx512_mxfp4())
            .finish()
    }
}

impl ColdCpuExecutor {
    /// Creates a new `ColdCpuExecutor` backed by a dedicated `rayon::ThreadPool`.
    ///
    /// If `num_threads == 0`, uses all available hardware threads reported by `std::thread`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying Rayon thread pool cannot be constructed.
    pub fn new(num_threads: usize) -> Result<Self> {
        let threads = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        } else {
            num_threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|idx| format!("ds-cpu-mxfp4-{idx}"))
            .build()?;
        Ok(Self {
            pool,
            num_threads: threads,
        })
    }

    /// Returns the number of worker threads in this executor's dedicated pool.
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes one MXFP4 routed expert (`W1 + W3 -> clamped SwiGLU -> W2`) over `FP32` batch
    /// activations `x_f32 [B, hidden_dim]` and accumulates weighted outputs into `out_f32 [B, hidden_dim]`.
    ///
    /// Each weight matrix (`W1`, `W3`, `W2`) is streamed from DDR5 once across all `B_e` tokens in
    /// `token_indices` using register-tiled multi-token dot products.
    ///
    /// # Errors
    ///
    /// Returns an error if `token_indices.len() != token_weights.len()`, if any token index is out
    /// of bounds of `x_f32` or `out_f32`, or if buffer lengths are misaligned with `hidden_dim`.
    pub fn run_expert_f32(
        &self,
        expert: Mxfp4ExpertSlice<'_>,
        x_f32: &[f32],
        token_indices: &[usize],
        token_weights: &[f32],
        swiglu_limit: f32,
        out_f32: &mut [f32],
    ) -> Result<()> {
        if token_indices.len() != token_weights.len() {
            bail!(
                "token_indices len {} != token_weights len {}",
                token_indices.len(),
                token_weights.len()
            );
        }
        let b_e = token_indices.len();
        if b_e == 0 {
            return Ok(());
        }
        let d = expert.hidden_dim;
        let inter = expert.inter_dim;
        if !x_f32.len().is_multiple_of(d) || !out_f32.len().is_multiple_of(d) {
            bail!("x_f32/out_f32 length must be a multiple of hidden_dim={d}");
        }
        let max_x_tok = x_f32.len() / d;
        let max_out_tok = out_f32.len() / d;
        for &tok in token_indices {
            if tok >= max_x_tok || tok >= max_out_tok {
                bail!("token index {tok} out of bounds (x_toks={max_x_tok}, out_toks={max_out_tok})");
            }
        }

        let x_rows: Vec<&[f32]> = token_indices
            .iter()
            .map(|&tok| &x_f32[tok * d..(tok + 1) * d])
            .collect();

        let mut inter_t = vec![0.0f32; inter * b_e];
        let mut out_t = vec![0.0f32; d * b_e];

        self.pool.install(|| {
            run_expert_w13_w2_parallel(
                expert,
                &x_rows,
                token_weights,
                swiglu_limit,
                &mut inter_t,
                &mut out_t,
            );
        });

        for (t, &tok) in token_indices.iter().enumerate() {
            let dst = &mut out_f32[tok * d..(tok + 1) * d];
            for (col, slot) in dst.iter_mut().enumerate() {
                *slot += out_t[col * b_e + t];
            }
        }
        Ok(())
    }

    /// Executes one MXFP4 routed expert over `BF16` batch activations `x_bf16 [B, hidden_dim]` and
    /// accumulates weighted `FP32` outputs into `out_f32 [B, hidden_dim]`.
    ///
    /// Only converts the `B_e` routed rows of `x_bf16` to `f32` (never converting unrouted tokens).
    ///
    /// # Errors
    ///
    /// Returns an error if lengths or token indices are out of bounds.
    pub fn run_expert_bf16(
        &self,
        expert: Mxfp4ExpertSlice<'_>,
        x_bf16: &[u16],
        token_indices: &[usize],
        token_weights: &[f32],
        swiglu_limit: f32,
        out_f32: &mut [f32],
    ) -> Result<()> {
        if token_indices.len() != token_weights.len() {
            bail!(
                "token_indices len {} != token_weights len {}",
                token_indices.len(),
                token_weights.len()
            );
        }
        let b_e = token_indices.len();
        if b_e == 0 {
            return Ok(());
        }
        let d = expert.hidden_dim;
        if !x_bf16.len().is_multiple_of(d) || !out_f32.len().is_multiple_of(d) {
            bail!("x_bf16/out_f32 length must be a multiple of hidden_dim={d}");
        }
        let max_x_tok = x_bf16.len() / d;
        let max_out_tok = out_f32.len() / d;
        for &tok in token_indices {
            if tok >= max_x_tok || tok >= max_out_tok {
                bail!("token index {tok} out of bounds (x_toks={max_x_tok}, out_toks={max_out_tok})");
            }
        }

        let mut x_local = vec![0.0f32; b_e * d];
        for (t, &tok) in token_indices.iter().enumerate() {
            let src = &x_bf16[tok * d..(tok + 1) * d];
            let dst = &mut x_local[t * d..(t + 1) * d];
            for (out_v, &bits) in dst.iter_mut().zip(src.iter()) {
                *out_v = bf16_bits_to_f32(bits);
            }
        }
        let local_idxs: Vec<usize> = (0..b_e).collect();
        let mut local_out = vec![0.0f32; b_e * d];
        self.run_expert_f32(
            expert,
            &x_local,
            &local_idxs,
            token_weights,
            swiglu_limit,
            &mut local_out,
        )?;
        for (t, &tok) in token_indices.iter().enumerate() {
            let dst = &mut out_f32[tok * d..(tok + 1) * d];
            let src = &local_out[t * d..(t + 1) * d];
            for (dst_v, &src_v) in dst.iter_mut().zip(src.iter()) {
                *dst_v += src_v;
            }
        }
        Ok(())
    }

    /// Executes a batch of cold experts sequentially on the dedicated pool (parallelizing each
    /// expert across all Zen 5 cores for optimal DDR5/L3 streaming) and accumulates into `out_f32`.
    ///
    /// Converts `x_bf16 [B, hidden_dim]` to `f32` once upfront for reuse across all cold experts.
    ///
    /// # Errors
    ///
    /// Returns an error if any task has invalid dimensions or out-of-bounds token indices.
    pub fn run_experts_batch_bf16(
        &self,
        tasks: &[ColdExpertTask<'_>],
        x_bf16: &[u16],
        hidden_dim: usize,
        swiglu_limit: f32,
        out_f32: &mut [f32],
    ) -> Result<()> {
        if tasks.is_empty() {
            return Ok(());
        }
        if hidden_dim == 0 || !x_bf16.len().is_multiple_of(hidden_dim) {
            bail!("x_bf16 length {} is not a multiple of hidden_dim={hidden_dim}", x_bf16.len());
        }
        let x_f32: Vec<f32> = x_bf16.iter().map(|&bits| bf16_bits_to_f32(bits)).collect();
        for task in tasks {
            if task.expert.hidden_dim != hidden_dim {
                bail!(
                    "task hidden_dim {} != batch hidden_dim {hidden_dim}",
                    task.expert.hidden_dim
                );
            }
            self.run_expert_f32(
                task.expert,
                &x_f32,
                task.token_indices,
                task.token_weights,
                swiglu_limit,
                out_f32,
            )?;
        }
        Ok(())
    }

    /// Spawns a batch of cold experts asynchronously onto this executor's persistent Rayon thread
    /// pool (zero OS thread spawn overhead) so Zen 5 AVX-512 compute overlaps in parallel with
    /// GPU Copy-Engine H2D DMA and SM120 MoE kernels.
    ///
    /// When `zero_out` is `true`, the worker thread zeroes `out_f32` before accumulating results.
    /// The returned [`ColdCpuJob`] borrows `tasks`, `x_bf16`, and `out_f32` for lifetime `'a` and
    /// automatically blocks in [`Drop`] if the caller unwinds or returns early before calling
    /// [`ColdCpuJob::wait`].
    ///
    /// # Errors
    ///
    /// Returns an error immediately if any task has mismatched lengths, invalid dimensions, or
    /// out-of-bounds token indices.
    pub fn spawn_experts_batch_bf16<'a>(
        &self,
        tasks: &[ColdExpertTask<'a>],
        x_bf16: &'a [u16],
        hidden_dim: usize,
        swiglu_limit: f32,
        out_f32: &'a mut [f32],
        zero_out: bool,
    ) -> Result<ColdCpuJob<'a>> {
        if hidden_dim == 0 || !x_bf16.len().is_multiple_of(hidden_dim) || !out_f32.len().is_multiple_of(hidden_dim) {
            bail!(
                "x_bf16/out_f32 lengths ({}, {}) must be multiples of non-zero hidden_dim={hidden_dim}",
                x_bf16.len(),
                out_f32.len()
            );
        }
        let max_x_tok = x_bf16.len() / hidden_dim;
        let max_out_tok = out_f32.len() / hidden_dim;

        let mut owned_tasks = Vec::with_capacity(tasks.len());
        for task in tasks {
            if task.expert.hidden_dim != hidden_dim {
                bail!(
                    "task hidden_dim {} != batch hidden_dim {hidden_dim}",
                    task.expert.hidden_dim
                );
            }
            if task.token_indices.len() != task.token_weights.len() {
                bail!(
                    "token_indices len {} != token_weights len {}",
                    task.token_indices.len(),
                    task.token_weights.len()
                );
            }
            for &tok in task.token_indices {
                if tok >= max_x_tok || tok >= max_out_tok {
                    bail!(
                        "token index {tok} out of bounds (x_toks={max_x_tok}, out_toks={max_out_tok})"
                    );
                }
            }
            if task.token_indices.is_empty() {
                continue;
            }
            owned_tasks.push(RawColdExpertTask {
                w1: SendConstPtr(task.expert.w1.as_ptr()),
                w1_len: task.expert.w1.len(),
                w1_scale: SendConstPtr(task.expert.w1_scale.as_ptr()),
                w1_scale_len: task.expert.w1_scale.len(),
                w2: SendConstPtr(task.expert.w2.as_ptr()),
                w2_len: task.expert.w2.len(),
                w2_scale: SendConstPtr(task.expert.w2_scale.as_ptr()),
                w2_scale_len: task.expert.w2_scale.len(),
                w3: SendConstPtr(task.expert.w3.as_ptr()),
                w3_len: task.expert.w3.len(),
                w3_scale: SendConstPtr(task.expert.w3_scale.as_ptr()),
                w3_scale_len: task.expert.w3_scale.len(),
                hidden_dim: task.expert.hidden_dim,
                inter_dim: task.expert.inter_dim,
                token_indices: task.token_indices.to_vec(),
                token_weights: task.token_weights.to_vec(),
            });
        }

        if owned_tasks.is_empty() {
            if zero_out {
                out_f32.fill(0.0);
            }
            return Ok(ColdCpuJob {
                state: None,
                _borrow: PhantomData,
            });
        }

        let x_ptr = SendConstPtr(x_bf16.as_ptr());
        let x_len = x_bf16.len();
        let out_ptr = SendMutPtr(out_f32.as_mut_ptr());
        let out_len = out_f32.len();

        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let state_bg = Arc::clone(&state);

        self.pool.spawn(move || {
            // SAFETY: `ColdCpuJob<'a>` holds lifetime `'a` borrows on `x_bf16`, `out_f32`, and
            // every expert weight slice, and its `Drop` blocks on `state` until this closure
            // completes, guaranteeing live reads and exclusive access to `out_f32`.
            unsafe {
                run_raw_tasks_bf16(
                    &owned_tasks,
                    x_ptr,
                    x_len,
                    swiglu_limit,
                    out_ptr,
                    out_len,
                    zero_out,
                );
            }
            let (lock, cv) = &*state_bg;
            *lock.lock() = true;
            cv.notify_one();
        });

        Ok(ColdCpuJob {
            state: Some(state),
            _borrow: PhantomData,
        })
    }
}

/// # Safety
///
/// Caller must guarantee that `x_ptr[..x_len]`, `out_ptr[..out_len]`, and all 6 weight/scale
/// slices in every `RawColdExpertTask` remain live (with exclusive access to `out_ptr`) for the
/// entire duration of this call.
unsafe fn run_raw_tasks_bf16(
    owned_tasks: &[RawColdExpertTask],
    x_ptr: SendConstPtr<u16>,
    x_len: usize,
    swiglu_limit: f32,
    out_ptr: SendMutPtr<f32>,
    out_len: usize,
    zero_out: bool,
) {
    // SAFETY: Guaranteed by caller (`ColdCpuJob<'a>` borrow + drop-join barrier).
    let x_slice = unsafe { std::slice::from_raw_parts(x_ptr.0, x_len) };
    // SAFETY: Guaranteed by caller (`ColdCpuJob<'a>` exclusive borrow + drop-join barrier).
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr.0, out_len) };
    if zero_out {
        out_slice.fill(0.0);
    }
    let x_f32: Vec<f32> = x_slice.iter().map(|&bits| bf16_bits_to_f32(bits)).collect();

    for task in owned_tasks {
        let b_e = task.token_indices.len();
        let d = task.hidden_dim;
        let inter = task.inter_dim;
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "reconstructing the 6 validated MXFP4 weight/scale slices belonging to one live expert slot"
        )]
        // SAFETY: All 6 slices were validated before spawn and remain live for `'a`.
        let expert = unsafe {
            Mxfp4ExpertSlice {
                w1: std::slice::from_raw_parts(task.w1.0, task.w1_len),
                w1_scale: std::slice::from_raw_parts(task.w1_scale.0, task.w1_scale_len),
                w2: std::slice::from_raw_parts(task.w2.0, task.w2_len),
                w2_scale: std::slice::from_raw_parts(task.w2_scale.0, task.w2_scale_len),
                w3: std::slice::from_raw_parts(task.w3.0, task.w3_len),
                w3_scale: std::slice::from_raw_parts(task.w3_scale.0, task.w3_scale_len),
                hidden_dim: d,
                inter_dim: inter,
            }
        };
        let x_rows: Vec<&[f32]> = task
            .token_indices
            .iter()
            .map(|&tok| &x_f32[tok * d..(tok + 1) * d])
            .collect();
        let mut inter_t = vec![0.0f32; inter * b_e];
        let mut out_t = vec![0.0f32; d * b_e];
        run_expert_w13_w2_parallel(
            expert,
            &x_rows,
            &task.token_weights,
            swiglu_limit,
            &mut inter_t,
            &mut out_t,
        );
        for (t, &tok) in task.token_indices.iter().enumerate() {
            let dst = &mut out_slice[tok * d..(tok + 1) * d];
            for (col, slot) in dst.iter_mut().enumerate() {
                *slot += out_t[col * b_e + t];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

// SAFETY: Used exclusively to pass validated read-only `'a` slices into a scoped Rayon job
// joined before `ColdCpuJob<'a>` drops.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Used exclusively to pass a uniquely borrowed `'a` output slice into a scoped Rayon job
// joined before `ColdCpuJob<'a>` drops.
unsafe impl<T: Send> Send for SendMutPtr<T> {}

struct RawColdExpertTask {
    w1: SendConstPtr<u8>,
    w1_len: usize,
    w1_scale: SendConstPtr<u8>,
    w1_scale_len: usize,
    w2: SendConstPtr<u8>,
    w2_len: usize,
    w2_scale: SendConstPtr<u8>,
    w2_scale_len: usize,
    w3: SendConstPtr<u8>,
    w3_len: usize,
    w3_scale: SendConstPtr<u8>,
    w3_scale_len: usize,
    hidden_dim: usize,
    inter_dim: usize,
    token_indices: Vec<usize>,
    token_weights: Vec<f32>,
}

/// Handle to an asynchronous batch of cold MXFP4 experts executing on [`ColdCpuExecutor`].
///
/// Dropping this handle before calling [`ColdCpuJob::wait`] blocks until the background Rayon
/// task completes so all borrowed activation, weight, and output buffers remain valid.
pub struct ColdCpuJob<'a> {
    state: Option<Arc<(Mutex<bool>, Condvar)>>,
    _borrow: PhantomData<&'a mut [f32]>,
}

impl fmt::Debug for ColdCpuJob<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColdCpuJob")
            .field("active", &self.state.is_some())
            .finish()
    }
}

impl ColdCpuJob<'_> {
    /// Blocks until the background CPU expert batch finishes.
    pub fn wait(mut self) {
        if let Some(state) = self.state.take() {
            let (lock, cv) = &*state;
            let mut done = lock.lock();
            while !*done {
                cv.wait(&mut done);
            }
        }
    }
}

impl Drop for ColdCpuJob<'_> {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            let (lock, cv) = &*state;
            let mut done = lock.lock();
            while !*done {
                cv.wait(&mut done);
            }
        }
    }
}

fn run_expert_w13_w2_parallel(
    expert: Mxfp4ExpertSlice<'_>,
    x_rows: &[&[f32]],
    token_weights: &[f32],
    swiglu_limit: f32,
    inter_t: &mut [f32],
    out_t: &mut [f32],
) {
    const CHUNK_ROWS: usize = 64;
    let b_e = x_rows.len();
    let d = expert.hidden_dim;
    let inter = expert.inter_dim;
    let w13_row_bytes = d / 2;
    let w13_sc_bytes = d / MXFP4_BLOCK_SIZE;
    let w2_row_bytes = inter / 2;
    let w2_sc_bytes = inter / MXFP4_BLOCK_SIZE;

    inter_t
        .par_chunks_mut(CHUNK_ROWS * b_e)
        .enumerate()
        .for_each(|(chunk_idx, dst_chunk)| {
            let j0 = chunk_idx * CHUNK_ROWS;
            let n_rows = dst_chunk.len() / b_e;
            let mut gate_buf = vec![0.0f32; b_e];
            let mut up_buf = vec![0.0f32; b_e];
            for r in 0..n_rows {
                let j = j0 + r;
                let w1_row = &expert.w1[j * w13_row_bytes..(j + 1) * w13_row_bytes];
                let s1_row = &expert.w1_scale[j * w13_sc_bytes..(j + 1) * w13_sc_bytes];
                let w3_row = &expert.w3[j * w13_row_bytes..(j + 1) * w13_row_bytes];
                let s3_row = &expert.w3_scale[j * w13_sc_bytes..(j + 1) * w13_sc_bytes];
                dot_mxfp4_row_multi(w1_row, s1_row, x_rows, &mut gate_buf);
                dot_mxfp4_row_multi(w3_row, s3_row, x_rows, &mut up_buf);
                let out_slot = &mut dst_chunk[r * b_e..(r + 1) * b_e];
                for t in 0..b_e {
                    out_slot[t] =
                        swiglu_clamped(gate_buf[t], up_buf[t], swiglu_limit) * token_weights[t];
                }
            }
        });

    let mut inter_act = vec![0.0f32; b_e * inter];
    for j in 0..inter {
        let src = &inter_t[j * b_e..(j + 1) * b_e];
        for t in 0..b_e {
            inter_act[t * inter + j] = src[t];
        }
    }
    let inter_rows: Vec<&[f32]> = (0..b_e)
        .map(|t| &inter_act[t * inter..(t + 1) * inter])
        .collect();

    out_t
        .par_chunks_mut(CHUNK_ROWS * b_e)
        .enumerate()
        .for_each(|(chunk_idx, dst_chunk)| {
            let d0 = chunk_idx * CHUNK_ROWS;
            let n_rows = dst_chunk.len() / b_e;
            for r in 0..n_rows {
                let col = d0 + r;
                let w2_row = &expert.w2[col * w2_row_bytes..(col + 1) * w2_row_bytes];
                let s2_row = &expert.w2_scale[col * w2_sc_bytes..(col + 1) * w2_sc_bytes];
                let out_slot = &mut dst_chunk[r * b_e..(r + 1) * b_e];
                dot_mxfp4_row_multi(w2_row, s2_row, &inter_rows, out_slot);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::{
        ColdCpuExecutor, ColdExpertTask, E2M1_X2_I8_LUT, EXP_STRIDE, Mxfp4ExpertSlice,
        UE8M0_HALF_LUT, choose_cpu_split_k, continuous_cpu_split_q, decode_e2m1_nibble,
        decode_ue8m0, dot_mxfp4_row, dot_mxfp4_row_multi, dot_mxfp4_row_multi_scalar,
        dot_mxfp4_row_scalar, has_avx512_mxfp4, swiglu_clamped,
    };

    #[cfg(target_arch = "x86_64")]
    use super::{dot_mxfp4_row_avx512, dot_mxfp4_row_multi_avx512};

    struct Lcg(u64);

    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            u32::try_from(self.0 >> 32).expect("shifted u64 fits in u32")
        }

        fn next_u8(&mut self) -> u8 {
            u8::try_from(self.next_u32() & 0xFF).expect("masked value fits in u8")
        }

        fn next_f32(&mut self) -> f32 {
            let u = f64::from(self.next_u32()) / f64::from(u32::MAX);
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "unit test synthetic PRNG in [-1.5, 1.5] narrows f64 to f32 intentionally"
            )]
            {
                ((u * 3.0) - 1.5) as f32
            }
        }
    }

    #[test]
    fn ue8m0_half_lut_edge_cases_exact() {
        // b == 0xFF -> 0.0 (NaN/invalid scale maps to 0.0)
        assert_eq!(
            UE8M0_HALF_LUT[0xFF].to_bits(),
            0.0f32.to_bits(),
            "UE8M0 0xFF must map to +0.0"
        );
        assert_eq!(
            decode_ue8m0(0xFF).to_bits(),
            0.0f32.to_bits(),
            "decode_ue8m0(0xFF) must map to +0.0"
        );

        // b == 0 -> 2^-127, half = 2^-128 (subnormal 0x0020_0000)
        assert_eq!(
            UE8M0_HALF_LUT[0].to_bits(),
            0x0020_0000,
            "UE8M0_HALF_LUT[0] must be exact 2^-128 subnormal"
        );
        assert_eq!(
            UE8M0_HALF_LUT[0] * 2.0,
            decode_ue8m0(0),
            "2 * UE8M0_HALF_LUT[0] must equal decode_ue8m0(0)"
        );

        // b == 1 -> 2^-126, half = 2^-127 (subnormal 0x0040_0000)
        assert_eq!(
            UE8M0_HALF_LUT[1].to_bits(),
            0x0040_0000,
            "UE8M0_HALF_LUT[1] must be exact 2^-127 subnormal"
        );
        assert_eq!(
            UE8M0_HALF_LUT[1] * 2.0,
            decode_ue8m0(1),
            "2 * UE8M0_HALF_LUT[1] must equal decode_ue8m0(1)"
        );

        // b == 127 -> 2^0 = 1.0, half = 0.5
        assert_eq!(
            UE8M0_HALF_LUT[127], 0.5,
            "UE8M0_HALF_LUT[127] must be 0.5"
        );
        assert_eq!(decode_ue8m0(127), 1.0, "decode_ue8m0(127) must be 1.0");

        // b == 252 -> 2^125, half = 2^124 (12 * 2^124 = 1.5 * 2^127 < f32::MAX)
        assert!(
            (UE8M0_HALF_LUT[252] * 12.0).is_finite(),
            "max E2M1x2 (12.0) * UE8M0_HALF_LUT[252] must remain finite"
        );
        // b == 254 -> 2^127, half = 2^126 (max finite UE8M0 scale)
        assert!(
            UE8M0_HALF_LUT[254].is_finite(),
            "UE8M0_HALF_LUT[254] must remain finite"
        );
        assert_eq!(
            UE8M0_HALF_LUT[254] * 2.0,
            decode_ue8m0(254),
            "2 * UE8M0_HALF_LUT[254] must equal decode_ue8m0(254)"
        );

        // Verify all 256 scale bytes satisfy 2 * half_lut[b] == decode_ue8m0(b)
        for b in 0u8..=255 {
            let expected = decode_ue8m0(b);
            let actual = UE8M0_HALF_LUT[usize::from(b)] * 2.0;
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "UE8M0 half LUT mismatch at byte {b}"
            );
        }

        // Verify all 16 E2M1 nibbles match IEEE OCP MXFP4 table
        let expected_e2m1 = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        for nib in 0u8..16 {
            let decoded = decode_e2m1_nibble(nib);
            assert_eq!(
                decoded,
                expected_e2m1[usize::from(nib)],
                "E2M1 nibble {nib} mismatch"
            );
            assert_eq!(
                f32::from(E2M1_X2_I8_LUT[usize::from(nib)]) * UE8M0_HALF_LUT[127],
                expected_e2m1[usize::from(nib)],
                "E2M1_X2 * UE8M0_HALF[127] mismatch at nibble {nib}"
            );
        }
    }

    #[test]
    fn swiglu_clamp_accuracy() {
        // Inside clamp bounds: exact SiLU(g) * u
        let g = 1.25f32;
        let u = -2.5f32;
        let expected = (g / (1.0 + (-g).exp())) * u;
        let got = swiglu_clamped(g, u, 7.0);
        assert!(
            (got - expected).abs() < 1e-6,
            "unclamped region mismatch: got={got}, expected={expected}"
        );

        // Positive gate clamped at limit, up clamped symmetrically to [-limit, +limit]
        let limit = 7.0f32;
        let got_pos = swiglu_clamped(20.0, 15.0, limit);
        let exp_pos = (limit / (1.0 + (-limit).exp())) * limit;
        assert!(
            (got_pos - exp_pos).abs() < 1e-5,
            "positive clamp mismatch: got={got_pos}, expected={exp_pos}"
        );

        // Negative gate is NOT clamped on the low side (matching GPU fminf(g, limit))!
        let got_neg = swiglu_clamped(-12.0, -20.0, limit);
        let exp_neg = (-12.0f32 / (1.0 + 12.0f32.exp())) * (-limit);
        assert!(
            (got_neg - exp_neg).abs() < 1e-6,
            "negative gate/up clamp mismatch: got={got_neg}, expected={exp_neg}"
        );

        // limit <= 0 disables clamping
        let got_nolim = swiglu_clamped(10.0, 10.0, 0.0);
        let exp_nolim = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0;
        assert!(
            (got_nolim - exp_nolim).abs() < 1e-5,
            "disabled clamp mismatch: got={got_nolim}, expected={exp_nolim}"
        );
    }

    #[test]
    fn scalar_dots_recover_finite_results_after_intermediate_overflow() {
        let mut packed = [0u8; 32];
        packed[0] = 6; // even k=0: E2M1 +4.0
        packed[16] = 6 << 4; // odd k=33 (block 1): E2M1 +4.0
        let mut x = [0.0f32; 64];
        let zero = [0.0f32; 64];
        let mut out_scalar = [0.0f32; 2];
        let mut out_dispatch = [0.0f32; 2];
        // FP32 predecode overflows at 4 * 2^127 (`scale=254`). The unscaled path can
        // instead overflow on the doubled integer weight times 2^126 (`scale=1` / `scale=255`).
        for (scale0, scale1, idx, input, expected) in [
            (254u8, 127u8, 0usize, 0.25f32, 2.0_f32.powi(127)),
            (127u8, 254u8, 33usize, 0.25f32, 2.0_f32.powi(127)),
            (1u8, 127u8, 0usize, 2.0_f32.powi(126), 4.0f32),
            (254u8, 127u8, 0usize, 1.0f32, f32::INFINITY),
            (255u8, 127u8, 0usize, 2.0_f32.powi(126), 0.0f32),
        ] {
            x.fill(0.0);
            x[idx] = input;
            let scales = [scale0, scale1];
            let single_s = dot_mxfp4_row_scalar(&packed, &scales, &x);
            let single_d = dot_mxfp4_row(&packed, &scales, &x);
            dot_mxfp4_row_multi_scalar(&packed, &scales, &[&x, &zero], &mut out_scalar);
            dot_mxfp4_row_multi(&packed, &scales, &[&x, &zero], &mut out_dispatch);
            assert_eq!(
                single_s.to_bits(),
                expected.to_bits(),
                "scalar single mismatch for scales={scales:?} idx={idx} input={input}"
            );
            assert_eq!(
                single_d.to_bits(),
                expected.to_bits(),
                "dispatched single mismatch for scales={scales:?} idx={idx} input={input}"
            );
            assert_eq!(
                out_scalar[0].to_bits(),
                expected.to_bits(),
                "scalar multi[0] mismatch for scales={scales:?} idx={idx} input={input}"
            );
            assert_eq!(
                out_dispatch[0].to_bits(),
                expected.to_bits(),
                "dispatched multi[0] mismatch for scales={scales:?} idx={idx} input={input}"
            );
            assert_eq!(
                out_scalar[1].to_bits(),
                0,
                "scalar multi[1] zero vector must stay +0.0 for scales={scales:?}"
            );
            assert_eq!(
                out_dispatch[1].to_bits(),
                0,
                "dispatched multi[1] zero vector must stay +0.0 for scales={scales:?}"
            );
        }

        // Mixed `0.0` + `+inf` activation with `scale=254`: must stay `+inf` (not spurious `NaN`)
        // across single-token, multi-token, scalar, and AVX-512 paths.
        let mut packed_mix = [0u8; 16];
        packed_mix[0] = 6; // k=0: +4.0
        packed_mix[1] = 2; // k=2: +1.0
        let mut x_mix = [0.0f32; 32];
        x_mix[2] = f32::INFINITY;
        assert_eq!(
            dot_mxfp4_row_scalar(&packed_mix, &[254], &x_mix),
            f32::INFINITY,
            "scalar mixed 0.0/+inf must yield +inf"
        );
        let mut out_mix = [0.0f32; 1];
        dot_mxfp4_row_multi(&packed_mix, &[254], &[&x_mix], &mut out_mix);
        assert_eq!(
            out_mix[0],
            f32::INFINITY,
            "dispatched multi mixed 0.0/+inf must yield +inf"
        );

        // Genuine `NaN` activation must propagate as `NaN`.
        let mut x_nan = [0.0f32; 32];
        x_nan[0] = f32::NAN;
        assert!(
            dot_mxfp4_row(&packed_mix, &[254], &x_nan).is_nan(),
            "genuine NaN activation must propagate as NaN"
        );
    }

    #[test]
    fn dot_mxfp4_avx512_vs_scalar_accuracy() {
        let mut rng = Lcg(0xDEAD_BEEF_CAFE_BABE);
        for &k in &[32usize, 128, 2304, 5120] {
            let n_blks = k / 32;
            let w_packed: Vec<u8> = (0..k / 2).map(|_| rng.next_u8()).collect();
            let mut w_scales: Vec<u8> = (0..n_blks)
                .map(|_| 120 + (rng.next_u8() % 12))
                .collect();
            // Inject edge scales: 0xFF (zero) and 0 (2^-127)
            if n_blks >= 4 {
                w_scales[0] = 0xFF;
                w_scales[1] = 0;
                w_scales[2] = 1;
            }
            let xs_owned: Vec<Vec<f32>> = (0..11)
                .map(|_| (0..k).map(|_| rng.next_f32()).collect())
                .collect();
            let xs_refs: Vec<&[f32]> = xs_owned.iter().map(Vec::as_slice).collect();

            // Reference scalar single-token vs dispatch
            let ref_single = dot_mxfp4_row_scalar(&w_packed, &w_scales, xs_refs[0]);
            let disp_single = dot_mxfp4_row(&w_packed, &w_scales, xs_refs[0]);
            let diff_single = (ref_single - disp_single).abs();
            let tol = 1e-3f32.max(ref_single.abs() * 1e-4);
            assert!(
                diff_single <= tol,
                "single-row dispatch vs scalar diff={diff_single} > tol={tol} at k={k}"
            );

            // Multi-token scalar vs dispatch (tests 11 tokens -> 8 + 3 register tiles!)
            let mut out_scalar = vec![0.0f32; xs_refs.len()];
            let mut out_disp = vec![0.0f32; xs_refs.len()];
            dot_mxfp4_row_multi_scalar(&w_packed, &w_scales, &xs_refs, &mut out_scalar);
            dot_mxfp4_row_multi(&w_packed, &w_scales, &xs_refs, &mut out_disp);
            for t in 0..xs_refs.len() {
                let d = (out_scalar[t] - out_disp[t]).abs();
                let t_tol = 1e-3f32.max(out_scalar[t].abs() * 1e-4);
                assert!(
                    d <= t_tol,
                    "multi-row token {t} diff={d} > tol={t_tol} at k={k}"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if has_avx512_mxfp4() {
                // SAFETY: guarded by `has_avx512_mxfp4()`.
                let avx_single = unsafe { dot_mxfp4_row_avx512(&w_packed, &w_scales, xs_refs[0]) };
                let d = (ref_single - avx_single).abs();
                assert!(
                    d <= tol,
                    "AVX-512 single-row vs scalar diff={d} > tol={tol} at k={k}"
                );

                let mut out_avx = vec![0.0f32; xs_refs.len()];
                // SAFETY: guarded by `has_avx512_mxfp4()`.
                unsafe {
                    dot_mxfp4_row_multi_avx512(&w_packed, &w_scales, &xs_refs, &mut out_avx);
                }
                for t in 0..xs_refs.len() {
                    let md = (out_scalar[t] - out_avx[t]).abs();
                    let t_tol = 1e-3f32.max(out_scalar[t].abs() * 1e-4);
                    assert!(
                        md <= t_tol,
                        "AVX-512 multi-row token {t} diff={md} > tol={t_tol} at k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn full_expert_forward_matches_scalar_reference() {
        let mut rng = Lcg(0x1234_5678_9ABC_DEF0);
        let hidden = 128usize;
        let inter = 64usize;
        let batch = 5usize;

        let w1: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
        let w1_sc: Vec<u8> = (0..inter * (hidden / 32))
            .map(|_| 122 + (rng.next_u8() % 6))
            .collect();
        let w2: Vec<u8> = (0..hidden * (inter / 2)).map(|_| rng.next_u8()).collect();
        let w2_sc: Vec<u8> = (0..hidden * (inter / 32))
            .map(|_| 122 + (rng.next_u8() % 6))
            .collect();
        let w3: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
        let w3_sc: Vec<u8> = (0..inter * (hidden / 32))
            .map(|_| 122 + (rng.next_u8() % 6))
            .collect();

        let expert =
            Mxfp4ExpertSlice::from_raw_slices(&w1, &w1_sc, &w2, &w2_sc, &w3, &w3_sc, hidden, inter)
                .expect("valid test expert slice");

        // Build exact BF16-representable inputs so bf16 and f32 paths agree bit-for-bit.
        let x_bf16: Vec<u16> = (0..batch * hidden)
            .map(|_| {
                let f = rng.next_f32();
                u16::try_from(f.to_bits() >> 16).expect("top 16 bits fit in u16")
            })
            .collect();
        let x_f32: Vec<f32> = x_bf16
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let tok_idxs = [0usize, 2, 4];
        let tok_wts = [0.4f32, 0.25, 0.6];
        let limit = 7.0f32;

        // Naive scalar reference
        let mut ref_out = vec![0.0f32; batch * hidden];
        for (&tok, &wt) in tok_idxs.iter().zip(tok_wts.iter()) {
            let x_row = &x_f32[tok * hidden..(tok + 1) * hidden];
            let mut inter_v = vec![0.0f32; inter];
            for j in 0..inter {
                let g = dot_mxfp4_row_scalar(
                    &w1[j * (hidden / 2)..(j + 1) * (hidden / 2)],
                    &w1_sc[j * (hidden / 32)..(j + 1) * (hidden / 32)],
                    x_row,
                );
                let u = dot_mxfp4_row_scalar(
                    &w3[j * (hidden / 2)..(j + 1) * (hidden / 2)],
                    &w3_sc[j * (hidden / 32)..(j + 1) * (hidden / 32)],
                    x_row,
                );
                inter_v[j] = swiglu_clamped(g, u, limit) * wt;
            }
            for col in 0..hidden {
                ref_out[tok * hidden + col] += dot_mxfp4_row_scalar(
                    &w2[col * (inter / 2)..(col + 1) * (inter / 2)],
                    &w2_sc[col * (inter / 32)..(col + 1) * (inter / 32)],
                    &inter_v,
                );
            }
        }

        let exec = ColdCpuExecutor::new(2).expect("build ColdCpuExecutor");
        let mut got_out = vec![0.0f32; batch * hidden];
        let tasks = [ColdExpertTask {
            expert,
            token_indices: &tok_idxs,
            token_weights: &tok_wts,
        }];
        exec.run_experts_batch_bf16(&tasks, &x_bf16, hidden, limit, &mut got_out)
            .expect("run_experts_batch_bf16");

        for i in 0..batch * hidden {
            let diff = (ref_out[i] - got_out[i]).abs();
            let tol = 1e-4f32.max(ref_out[i].abs() * 1e-4);
            assert!(
                diff <= tol,
                "expert output mismatch at idx={i}: ref={}, got={}, diff={diff}",
                ref_out[i],
                got_out[i]
            );
        }
        assert_eq!(
            EXP_STRIDE, 18_800_640,
            "EXP_STRIDE must match DeepSeek-V4.1 uva_expert_slab layout"
        );

        // Verify non-blocking `spawn_experts_batch_bf16` matches synchronous path bit-for-bit
        // (including worker-side zeroing of dirty output memory).
        let mut async_out = vec![99.0f32; batch * hidden];
        let job = exec
            .spawn_experts_batch_bf16(&tasks, &x_bf16, hidden, limit, &mut async_out, true)
            .expect("spawn_experts_batch_bf16");
        job.wait();
        for i in 0..batch * hidden {
            assert_eq!(
                async_out[i].to_bits(),
                got_out[i].to_bits(),
                "async spawn_experts_batch_bf16 diverged from sync at idx={i}"
            );
        }
    }

    #[test]
    fn choose_cpu_split_k_math() {
        // Zero / invalid inputs -> 0
        assert_eq!(
            choose_cpu_split_k(0, 1800.0, 450.0),
            0,
            "m_cold=0 must split 0"
        );
        assert_eq!(
            choose_cpu_split_k(8, 0.0, 450.0),
            0,
            "non-positive t_cpu must split 0"
        );
        assert_eq!(
            choose_cpu_split_k(8, 1800.0, -1.0),
            0,
            "negative t_dma must split 0"
        );
        assert_eq!(
            choose_cpu_split_k(8, f64::NAN, 450.0),
            0,
            "NaN t_cpu must split 0"
        );

        // Single cold expert when CPU is 4x slower than DMA -> keep on GPU (k=0)
        assert_eq!(
            choose_cpu_split_k(1, 1800.0, 450.0),
            0,
            "single slow-CPU expert should stay on GPU"
        );

        // Single cold expert when CPU is faster than DMA -> offload to CPU (k=1)
        assert_eq!(
            choose_cpu_split_k(1, 300.0, 450.0),
            1,
            "single fast-CPU expert should offload to CPU"
        );

        // m_cold=8, t_cpu=1800, t_dma=450 -> q*=1.6; k=1 gives 3150us < k=2's 3600us
        let q8 = continuous_cpu_split_q(8, 1800.0, 450.0);
        assert!(
            (q8 - 1.6).abs() < 1e-12,
            "continuous q* for (8, 1800, 450) should be 1.6, got {q8}"
        );
        assert_eq!(
            choose_cpu_split_k(8, 1800.0, 450.0),
            1,
            "discrete optimum for (8, 1800, 450) is k=1 (3150us vs 3600us)"
        );

        // m_cold=10, t_cpu=1800, t_dma=450 -> exact integer q*=2.0 (3600us vs 4050us)
        assert_eq!(
            choose_cpu_split_k(10, 1800.0, 450.0),
            2,
            "discrete optimum for (10, 1800, 450) is k=2"
        );

        // Symmetric timing -> exact half (tie breaks to floor)
        assert_eq!(
            choose_cpu_split_k(5, 500.0, 500.0),
            2,
            "symmetric odd m_cold=5 should tie-break toward GPU (k=2)"
        );
        assert_eq!(
            choose_cpu_split_k(6, 500.0, 500.0),
            3,
            "symmetric even m_cold=6 should split evenly (k=3)"
        );
    }
}
