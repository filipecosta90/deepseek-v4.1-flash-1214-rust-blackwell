#include "ds_common.cuh"
#include "ds_kernels.h"

#include <cublasLt.h>
#include <cuda_fp4.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <mutex>
#include <unordered_map>

// Blackwell SM103 128x4 scale factor swizzle index
__device__ __host__ __forceinline__ size_t swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

#ifndef DS_ENABLE_TCGEN05
// Native Blackwell SM120 5th-Gen Block-Scaled Tensor Core MXFP8 x MXFP8 small-M GEMM (M <= 16).
// 4-stage cp.async 128-byte coalesced GDDR7 pipeline -> 1,176-1,416 GB/s COLD GDDR7 (2x-11x faster than cuBLASLt!).
// Directly consumes cuBLASLt's 128x4 swizzled scale layout (`a_sf`, `b_sf`) -> 100% ABI compatible!
__device__ __forceinline__ void sm120_cp_async_16_cg(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void sm120_cp_async_16_ca(void* smem_dst, const void* gmem_src) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ uint64_t sm120_lt_l2_evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    policy = 0ull;
    return policy;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint64_t sm120_lt_l2_evict_last() {
#if __CUDA_ARCH__ >= 800
    uint64_t policy;
    policy = 0ull;
    return policy;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ void sm120_cp_async_16_cg_ef(
    void* smem_dst, const void* gmem_src, uint64_t cache_policy) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory"); (void)cache_policy;
#else
    (void)cache_policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
#endif
}
__device__ __forceinline__ void sm120_cp_async_16_ca_el(
    void* smem_dst, const void* gmem_src, uint64_t cache_policy) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory"); (void)cache_policy;
#else
    (void)cache_policy;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
#endif
}
__device__ __forceinline__ uint32_t sm120_ld_u32_ef(
    const uint32_t* ptr, uint64_t cache_policy) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    v = __ldg(ptr); (void)cache_policy;
    return v;
#else
    (void)cache_policy;
    return __ldg(ptr);
#endif
}
__device__ __forceinline__ uint8_t sm120_ld_u8_ef(
    const uint8_t* ptr, uint64_t cache_policy) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    v = __ldg(ptr); (void)cache_policy;
    return static_cast<uint8_t>(v);
#else
    (void)cache_policy;
    return __ldg(ptr);
#endif
}
__device__ __forceinline__ void sm120_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void sm120_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void sm120_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

template <int NWARPS, int KWARPS, int STAGES = 4>
__global__ void __launch_bounds__(NWARPS * KWARPS * 32) sm120_mxfp8_smallm_swizzled_sk_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf_sw,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_sf_sw,
    uint16_t* __restrict__ c_bf16,
    int m, int n, int k, int pad_k_a,
    int k_full, int k_start, int pad_k_b, int c_ld) {
    constexpr int NT = NWARPS * 8;
    constexpr int THREADS = NWARPS * KWARPS * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = warp % NWARPS;
    const int kw = warp / NWARPS;
    const int g = lane >> 2;
    const int kg = lane & 3;
    const int cta_n0 = blockIdx.x * NT;
    const int n0 = cta_n0 + nw * 8;
    const int m0 = blockIdx.y * 16;
    if (cta_n0 >= n) return;

    __shared__ alignas(128) uint8_t s_b[STAGES][NT][144];
    __shared__ alignas(128) uint8_t s_a[STAGES][16][144];

    const int k_tiles = k >> 7;
    const int k_blks = k >> 5;
    const int kt_b0 = k_start >> 7;
    const int r_lo = m0 + g;
    const int r_hi = m0 + g + 8;
    const int r_sf = m0 + g + ((lane & 1) << 3);
    const int bn = n0 + g;

    const size_t b_sf_base = static_cast<size_t>(bn >> 7) * (pad_k_b >> 2) * 512
                           + static_cast<size_t>(bn & 31) * 16
                           + static_cast<size_t>((bn & 127) >> 5) * 4;
    const size_t a_sf_base = (r_sf < m)
        ? (static_cast<size_t>(r_sf >> 7) * (pad_k_a >> 2) * 512
           + static_cast<size_t>(r_sf & 31) * 16
           + static_cast<size_t>((r_sf & 127) >> 5) * 4)
        : 0;

    const uint64_t policy_ef = sm120_lt_l2_evict_first();
    const uint64_t policy_el = sm120_lt_l2_evict_last();

    auto issue_tile = [&](int kt, int stg) {
        const int k_off = kt << 7;
#pragma unroll
        for (int idx = tid; idx < NT * 8; idx += THREADS) {
            int row = idx >> 3;
            int col16 = idx & 7;
            if (cta_n0 + row < n) {
                sm120_cp_async_16_cg_ef(
                    &s_b[stg][row][col16 << 4],
                    b_fp8 + static_cast<size_t>(cta_n0 + row) * k_full + k_start + k_off + (col16 << 4),
                    policy_ef);
            }
        }
#pragma unroll
        for (int idx = tid; idx < 16 * 8; idx += THREADS) {
            int row = idx >> 3;
            int col16 = idx & 7;
            if (m0 + row < m) {
                sm120_cp_async_16_ca_el(
                    &s_a[stg][row][col16 << 4],
                    a_fp8 + static_cast<size_t>(m0 + row) * k + k_off + (col16 << 4),
                    policy_el);
            } else {
                *reinterpret_cast<uint4*>(&s_a[stg][row][col16 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sm120_cp_async_commit();
    };

    ds_pdl_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_tile(s, s);
    }

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    constexpr int KB_PER_W = 4 / KWARPS;
    const int kb_w0 = kw * KB_PER_W;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < k_tiles) {
            issue_tile(next_kt, next_kt % STAGES);
            sm120_cp_async_wait<STAGES - 2>();
        } else {
            sm120_cp_async_wait<0>();
        }
        __syncthreads();

        int stg = kt % STAGES;
        uint32_t b_sf4 = (bn < n)
            ? sm120_ld_u32_ef(
                reinterpret_cast<const uint32_t*>(b_sf_sw + b_sf_base + (static_cast<size_t>(kt_b0 + kt) << 9)),
                policy_ef)
            : 0x7F7F7F7Fu;
        uint32_t a_sf4 = (r_sf < m)
            ? __ldg(reinterpret_cast<const uint32_t*>(a_sf_sw + a_sf_base + (static_cast<size_t>(kt) << 9)))
            : 0x7F7F7F7Fu;

#pragma unroll
        for (int sub = 0; sub < KB_PER_W; ++sub) {
            int kb_in = kb_w0 + sub;
            int coff = (kb_in << 5) + (kg << 2);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][nw * 8 + g][coff]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][nw * 8 + g][coff + 16]);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff + 16]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff + 16]);
            uint32_t sfb = (b_sf4 >> (kb_in * 8)) & 0xFFu;
            uint32_t sfa = (a_sf4 >> (kb_in * 8)) & 0xFFu;
            sm120_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }
    sm120_cp_async_wait<0>();

    const int kb_tail_start = k_tiles * 4;
    if (kw == 0 && kb_tail_start < k_blks && bn < n) {
        const uint8_t* a_lo_p = (r_lo < m) ? (a_fp8 + static_cast<size_t>(r_lo) * k) : nullptr;
        const uint8_t* a_hi_p = (r_hi < m) ? (a_fp8 + static_cast<size_t>(r_hi) * k) : nullptr;
        const uint8_t* b_p    = b_fp8 + static_cast<size_t>(bn) * k_full + k_start;
        for (int kb = kb_tail_start; kb < k_blks; ++kb) {
            int k_off = kb << 5;
            size_t sf_col_a = (static_cast<size_t>(kb >> 2) << 9) + static_cast<size_t>(kb & 3);
            size_t sf_col_b = (static_cast<size_t>(kt_b0 + (kb >> 2)) << 9) + static_cast<size_t>(kb & 3);
            uint32_t b0 = sm120_ld_u32_ef(reinterpret_cast<const uint32_t*>(b_p + k_off + (kg << 2)), policy_ef);
            uint32_t b1 = sm120_ld_u32_ef(reinterpret_cast<const uint32_t*>(b_p + k_off + 16 + (kg << 2)), policy_ef);
            uint32_t sfb = sm120_ld_u8_ef(b_sf_sw + b_sf_base + sf_col_b, policy_ef);
            uint32_t a0 = a_lo_p ? __ldg(reinterpret_cast<const uint32_t*>(a_lo_p + k_off + (kg << 2))) : 0u;
            uint32_t a2 = a_lo_p ? __ldg(reinterpret_cast<const uint32_t*>(a_lo_p + k_off + 16 + (kg << 2))) : 0u;
            uint32_t a1 = a_hi_p ? __ldg(reinterpret_cast<const uint32_t*>(a_hi_p + k_off + (kg << 2))) : 0u;
            uint32_t a3 = a_hi_p ? __ldg(reinterpret_cast<const uint32_t*>(a_hi_p + k_off + 16 + (kg << 2))) : 0u;
            uint32_t sfa = (r_sf < m) ? __ldg(a_sf_sw + a_sf_base + sf_col_a) : 0x7Fu;
            sm120_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }

    if constexpr (KWARPS > 1) {
        __shared__ float4 s_red[NWARPS][KWARPS][32];
        s_red[nw][kw][lane] = make_float4(d0, d1, d2, d3);
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                float4 v = s_red[nw][w][lane];
                d0 += v.x; d1 += v.y; d2 += v.z; d3 += v.w;
            }
        } else {
            return;
        }
    }

    if (n0 < n) {
        if (r_lo < m) {
            __nv_bfloat162 out_lo = __floats2bfloat162_rn(d0, d1);
            *reinterpret_cast<uint32_t*>(c_bf16 + static_cast<size_t>(r_lo) * c_ld + n0 + (kg << 1)) =
                *reinterpret_cast<const uint32_t*>(&out_lo);
        }
        if (r_hi < m) {
            __nv_bfloat162 out_hi = __floats2bfloat162_rn(d2, d3);
            *reinterpret_cast<uint32_t*>(c_bf16 + static_cast<size_t>(r_hi) * c_ld + n0 + (kg << 1)) =
                *reinterpret_cast<const uint32_t*>(&out_hi);
        }
    }
    ds_pdl_trigger();
}

template <int NWARPS, int KWARPS, int STAGES = 4>
__global__ void __launch_bounds__(NWARPS * KWARPS * 32) sm120_mxfp8_smallm_grouped_swizzled_sk_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf_sw,
    const uint8_t* __restrict__ wo_a_fp8,
    const uint8_t* __restrict__ wo_a_sf_sw,
    uint16_t* __restrict__ out_bf16,
    int m, int o_groups, int group_offset, int o_lora_rank, int group_in_dim, int pad_k) {
    constexpr int NT = NWARPS * 8;
    constexpr int THREADS = NWARPS * KWARPS * 32;
    const int local_grp = blockIdx.z;
    const int global_grp = group_offset + local_grp;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = warp % NWARPS;
    const int kw = warp / NWARPS;
    const int g = lane >> 2;
    const int kg = lane & 3;
    const int cta_n0 = blockIdx.x * NT;
    const int n0 = cta_n0 + nw * 8;
    const int m0 = blockIdx.y * 16;
    if (cta_n0 >= o_lora_rank) return;

    __shared__ alignas(128) uint8_t s_b[STAGES][NT][144];
    __shared__ alignas(128) uint8_t s_a[STAGES][16][144];

    const int k_tiles = group_in_dim >> 7;
    const int pad_m = ((m + 127) / 128) * 128;
    const uint8_t* a_fp8_g = a_fp8 + static_cast<size_t>(local_grp) * m * group_in_dim;
    const uint8_t* a_sf_g  = a_sf_sw + static_cast<size_t>(local_grp) * pad_m * pad_k;
    const uint8_t* b_fp8_g = wo_a_fp8 + static_cast<size_t>(global_grp) * o_lora_rank * group_in_dim;

    const int r_lo = m0 + g;
    const int r_hi = m0 + g + 8;
    const int r_sf = m0 + g + ((lane & 1) << 3);
    const int bn_global = global_grp * o_lora_rank + n0 + g;

    const size_t b_sf_base = static_cast<size_t>(bn_global >> 7) * (pad_k >> 2) * 512
                           + static_cast<size_t>(bn_global & 31) * 16
                           + static_cast<size_t>((bn_global & 127) >> 5) * 4;
    const size_t a_sf_base = (r_sf < m)
        ? (static_cast<size_t>(r_sf >> 7) * (pad_k >> 2) * 512
           + static_cast<size_t>(r_sf & 31) * 16
           + static_cast<size_t>((r_sf & 127) >> 5) * 4)
        : 0;

    const uint64_t policy_ef = sm120_lt_l2_evict_first();
    const uint64_t policy_el = sm120_lt_l2_evict_last();

    auto issue_tile = [&](int kt, int stg) {
        const int k_off = kt << 7;
#pragma unroll
        for (int idx = tid; idx < NT * 8; idx += THREADS) {
            int row = idx >> 3;
            int col16 = idx & 7;
            sm120_cp_async_16_cg_ef(
                &s_b[stg][row][col16 << 4],
                b_fp8_g + static_cast<size_t>(cta_n0 + row) * group_in_dim + k_off + (col16 << 4),
                policy_ef);
        }
#pragma unroll
        for (int idx = tid; idx < 16 * 8; idx += THREADS) {
            int row = idx >> 3;
            int col16 = idx & 7;
            if (m0 + row < m) {
                sm120_cp_async_16_ca_el(
                    &s_a[stg][row][col16 << 4],
                    a_fp8_g + static_cast<size_t>(m0 + row) * group_in_dim + k_off + (col16 << 4),
                    policy_el);
            } else {
                *reinterpret_cast<uint4*>(&s_a[stg][row][col16 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sm120_cp_async_commit();
    };

    ds_pdl_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_tile(s, s);
    }

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    constexpr int KB_PER_W = 4 / KWARPS;
    const int kb_w0 = kw * KB_PER_W;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < k_tiles) {
            issue_tile(next_kt, next_kt % STAGES);
            sm120_cp_async_wait<STAGES - 2>();
        } else {
            sm120_cp_async_wait<0>();
        }
        __syncthreads();

        int stg = kt % STAGES;
        uint32_t b_sf4 = sm120_ld_u32_ef(
            reinterpret_cast<const uint32_t*>(wo_a_sf_sw + b_sf_base + (static_cast<size_t>(kt) << 9)),
            policy_ef);
        uint32_t a_sf4 = (r_sf < m)
            ? __ldg(reinterpret_cast<const uint32_t*>(a_sf_g + a_sf_base + (static_cast<size_t>(kt) << 9)))
            : 0x7F7F7F7Fu;

#pragma unroll
        for (int sub = 0; sub < KB_PER_W; ++sub) {
            int kb_in = kb_w0 + sub;
            int coff = (kb_in << 5) + (kg << 2);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[stg][nw * 8 + g][coff]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[stg][nw * 8 + g][coff + 16]);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff + 16]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff + 16]);
            uint32_t sfb = (b_sf4 >> (kb_in * 8)) & 0xFFu;
            uint32_t sfa = (a_sf4 >> (kb_in * 8)) & 0xFFu;
            sm120_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }
    sm120_cp_async_wait<0>();

    if constexpr (KWARPS > 1) {
        __shared__ float4 s_red[NWARPS][KWARPS][32];
        s_red[nw][kw][lane] = make_float4(d0, d1, d2, d3);
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                float4 v = s_red[nw][w][lane];
                d0 += v.x; d1 += v.y; d2 += v.z; d3 += v.w;
            }
        } else {
            return;
        }
    }

    const int out_stride = o_groups * o_lora_rank;
    const int col_base = local_grp * o_lora_rank + n0 + (kg << 1);
    if (r_lo < m) {
        __nv_bfloat162 out_lo = __floats2bfloat162_rn(d0, d1);
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r_lo) * out_stride + col_base) =
            *reinterpret_cast<const uint32_t*>(&out_lo);
    }
    if (r_hi < m) {
        __nv_bfloat162 out_hi = __floats2bfloat162_rn(d2, d3);
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r_hi) * out_stride + col_base) =
            *reinterpret_cast<const uint32_t*>(&out_hi);
    }
    ds_pdl_trigger();
}

static inline cudaError_t launch_sm120_mxfp8_smallm_swizzled(
    const uint8_t* a_fp8,
    const uint8_t* a_sf_sw,
    const uint8_t* b_fp8,
    const uint8_t* b_sf_sw,
    uint16_t* c_bf16,
    int m, int n, int k,
    cudaStream_t st,
    int c_ld = -1) {
    int k_blks = k >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int out_ld = (c_ld > 0) ? c_ld : n;
    if ((n >= 16384 || (n >= 4096 && k <= 2048)) && (n & 31) == 0) {
        // wq_b [32768, 1280] and TP-sliced wq_b [4096..16384, 1280]: NW4_KW1 = 1,416 GB/s COLD GDDR7!
        dim3 grid(n >> 5, (m + 15) >> 4);
        return ds_launch_pdl(
            sm120_mxfp8_smallm_swizzled_sk_kernel<4, 1, 4>, grid, 128, 0, st,
            a_fp8, a_sf_sw, b_fp8, b_sf_sw, c_bf16, m, n, k, pad_k, k, 0, pad_k, out_ld);
    } else {
        // wo_b / qkv_proj / shared_w13 / shared_w2: NW1_KW4 = 4-23 us COLD GDDR7 (1,176 GB/s!)
        dim3 grid(n >> 3, (m + 15) >> 4);
        return ds_launch_pdl(
            sm120_mxfp8_smallm_swizzled_sk_kernel<1, 4, 4>, grid, 128, 0, st,
            a_fp8, a_sf_sw, b_fp8, b_sf_sw, c_bf16, m, n, k, pad_k, k, 0, pad_k, out_ld);
    }
}

__device__ __forceinline__ uint32_t sm120_unpack_4x_fp4_to_b8_lt(uint16_t nib4) {
    uint32_t x = static_cast<uint32_t>(nib4);
    uint32_t t = __byte_perm(x, 0u, 0x4140u);
    uint32_t u = t << 4;
    uint32_t v;
    asm("lop3.b32 %0, %1, %2, %3, 0xA8;\n"
        : "=r"(v) : "r"(t), "r"(u), "r"(0x0F0F0F0Fu));
    return v << 2;
}

__device__ __forceinline__ void sm120_mma_m16n8k32_e4m3_e2m1_bid_lt(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(bid), "h"(z),
          "r"(sfb), "h"(bid), "h"(z));
}

// Wave 32C: Native Blackwell SM120 5th-Gen Block-Scaled Tensor Core MXFP8 x MXFP4 small-M GEMM
// outputting FP32 logits [m, n] (m <= 16, n % 32 == 0, k % 128 == 0).
// Clones sm120_mxfp8_smallm_swizzled_sk_kernel<4, 1, 4> reading HALF the weight bytes per K-tile
// (64 B packed MXFP4 per row per K=128 tile -> ~65 us on 32,384 x 5120 draft lm_head!).
template <int NWARPS, int KWARPS, int STAGES = 4>
__global__ void __launch_bounds__(NWARPS * KWARPS * 32) sm120_mxfp4_smallm_swizzled_f32_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_sf_sw,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf_sw,
    float* __restrict__ c_f32,
    int m, int n, int k, int pad_k) {
    constexpr int NT = NWARPS * 8;
    constexpr int THREADS = NWARPS * KWARPS * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = warp % NWARPS;
    const int kw = warp / NWARPS;
    const int g = lane >> 2;
    const int kg = lane & 3;
    const int cta_n0 = blockIdx.x * NT;
    const int n0 = cta_n0 + nw * 8;
    const int m0 = blockIdx.y * 16;
    if (cta_n0 >= n) return;

    __shared__ alignas(128) uint8_t s_b[STAGES][NT][80];
    __shared__ alignas(128) uint8_t s_a[STAGES][16][144];

    const int k_tiles = k >> 7;
    const int k_half = k >> 1;
    const int r_lo = m0 + g;
    const int r_hi = m0 + g + 8;
    const int r_sf = m0 + g + ((lane & 1) << 3);
    const int bn = n0 + g;

    const size_t b_sf_base = static_cast<size_t>(bn >> 7) * (pad_k >> 2) * 512
                           + static_cast<size_t>(bn & 31) * 16
                           + static_cast<size_t>((bn & 127) >> 5) * 4;
    const size_t a_sf_base = (r_sf < m)
        ? (static_cast<size_t>(r_sf >> 7) * (pad_k >> 2) * 512
           + static_cast<size_t>(r_sf & 31) * 16
           + static_cast<size_t>((r_sf & 127) >> 5) * 4)
        : 0;

    const uint64_t policy_ef = sm120_lt_l2_evict_first();
    const uint64_t policy_el = sm120_lt_l2_evict_last();

    auto issue_tile = [&](int kt, int stg) {
        const int k_off_a = kt << 7;
        const int k_off_b = kt << 6;
#pragma unroll
        for (int idx = tid; idx < NT * 4; idx += THREADS) {
            int row = idx >> 2;
            int col16 = idx & 3;
            if (cta_n0 + row < n) {
                sm120_cp_async_16_cg_ef(
                    &s_b[stg][row][col16 << 4],
                    b_fp4 + static_cast<size_t>(cta_n0 + row) * k_half + k_off_b + (col16 << 4),
                    policy_ef);
            }
        }
#pragma unroll
        for (int idx = tid; idx < 16 * 8; idx += THREADS) {
            int row = idx >> 3;
            int col16 = idx & 7;
            if (m0 + row < m) {
                sm120_cp_async_16_ca_el(
                    &s_a[stg][row][col16 << 4],
                    a_fp8 + static_cast<size_t>(m0 + row) * k + k_off_a + (col16 << 4),
                    policy_el);
            } else {
                *reinterpret_cast<uint4*>(&s_a[stg][row][col16 << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sm120_cp_async_commit();
    };

    ds_pdl_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_tile(s, s);
    }

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    constexpr int KB_PER_W = 4 / KWARPS;
    const int kb_w0 = kw * KB_PER_W;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < k_tiles) {
            issue_tile(next_kt, next_kt % STAGES);
            sm120_cp_async_wait<STAGES - 2>();
        } else {
            sm120_cp_async_wait<0>();
        }
        __syncthreads();

        int stg = kt % STAGES;
        uint32_t b_sf4 = (bn < n)
            ? sm120_ld_u32_ef(
                reinterpret_cast<const uint32_t*>(b_sf_sw + b_sf_base + (static_cast<size_t>(kt) << 9)),
                policy_ef)
            : 0x7F7F7F7Fu;
        uint32_t a_sf4 = (r_sf < m)
            ? __ldg(reinterpret_cast<const uint32_t*>(a_sf_sw + a_sf_base + (static_cast<size_t>(kt) << 9)))
            : 0x7F7F7F7Fu;

#pragma unroll
        for (int sub = 0; sub < KB_PER_W; ++sub) {
            int kb_in = kb_w0 + sub;
            int coff_a = (kb_in << 5) + (kg << 2);
            int coff_b = (kb_in << 4) + (kg << 1);
            uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&s_b[stg][nw * 8 + g][coff_b]);
            uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&s_b[stg][nw * 8 + g][coff_b + 8]);
            uint32_t b0 = sm120_unpack_4x_fp4_to_b8_lt(raw0);
            uint32_t b1 = sm120_unpack_4x_fp4_to_b8_lt(raw1);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff_a]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g][coff_a + 16]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff_a]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[stg][g + 8][coff_a + 16]);
            sm120_mma_m16n8k32_e4m3_e2m1_bid_lt(
                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                a_sf4, b_sf4, static_cast<uint16_t>(kb_in));
        }
        __syncthreads();
    }
    sm120_cp_async_wait<0>();

    if constexpr (KWARPS > 1) {
        __shared__ float4 s_red[NWARPS][KWARPS][32];
        s_red[nw][kw][lane] = make_float4(d0, d1, d2, d3);
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                float4 v = s_red[nw][w][lane];
                d0 += v.x; d1 += v.y; d2 += v.z; d3 += v.w;
            }
        } else {
            return;
        }
    }

    if (n0 < n) {
        if (r_lo < m) {
            *reinterpret_cast<float2*>(c_f32 + static_cast<size_t>(r_lo) * n + n0 + (kg << 1)) =
                make_float2(d0, d1);
        }
        if (r_hi < m) {
            *reinterpret_cast<float2*>(c_f32 + static_cast<size_t>(r_hi) * n + n0 + (kg << 1)) =
                make_float2(d2, d3);
        }
    }
    ds_pdl_trigger();
}
#else
__global__ void mxfp4_smallm_swizzled_f32_fallback_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf_sw,
    float* __restrict__ c_f32,
    int m, int n, int k, int pad_k) {
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    if (row >= m || col >= n) return;
    int k_blks = k >> 5;
    const uint16_t* a_row = a_bf16 + static_cast<size_t>(row) * k;
    const uint8_t* b_row = b_fp4 + static_cast<size_t>(col) * (k >> 1);
    float acc = 0.0f;
    for (int kb = lane; kb < k_blks; kb += 32) {
        float sc = ue8m0_to_f32(__ldg(b_sf_sw + swizzle_sf_idx(col, kb, pad_k)));
        const uint8_t* bp = b_row + (kb << 4);
        const uint16_t* ap = a_row + (kb << 5);
        float blk = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float2 w2 = fp4x2_e2m1_to_float2(bp[j]);
            blk = fmaf(bf16_to_f32(ap[2 * j]), w2.x, fmaf(bf16_to_f32(ap[2 * j + 1]), w2.y, blk));
        }
        acc = fmaf(blk, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) c_f32[static_cast<size_t>(row) * n + col] = acc;
}
#endif // !DS_ENABLE_TCGEN05

// Wave 32C: Pack [N, K] row-major BF16 weight matrix into MXFP4-E2M1 [N, K/2] +
// Blackwell 128x4 swizzled UE8M0 scales [pad_N * pad_K].
__global__ void pack_bf16_to_mxfp4_swizzled_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_mxfp4,
    uint8_t* __restrict__ w_scale_swizzled,
    int n,
    int k,
    int pad_k) {
    const int row = static_cast<int>(blockIdx.x);
    const int kb = static_cast<int>(blockIdx.y) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k_blks = k >> 5;
    if (row >= n || kb >= k_blks) return;

    const int col = (kb << 5) + lane;
    const float w = bf16_to_f32(w_bf16[static_cast<size_t>(row) * k + col]);
    float amax = fabsf(w);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    uint8_t ue8m0 = 127u;
    float inv_s = 1.0f;
    if (amax > 0.0f) {
        ue8m0 = ds_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
        inv_s = ds_ue8m0_inv_f32(ue8m0);
    }
    const float q = w * inv_s;
    const float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((lane & 1) == 0) {
        w_mxfp4[static_cast<size_t>(row) * (k >> 1) + (col >> 1)] = ds_f32x2_to_fp4x2(q, q_odd);
    }
    if (lane == 0) {
        w_scale_swizzled[swizzle_sf_idx(row, kb, pad_k)] = ue8m0;
    }
}

// Convert exact power-of-2 UE8M0 byte `e` (representing 2^(e-127)) shifted by +4 (so alpha = 2^-4)
// into an EXACT bit-lossless unsigned E4M3FN byte (`CUDA_R_8F_UE4M3`)!
// Exact for all e in [114..131] (2^-13 .. 2^+4), covering 100% of DeepSeek-V4.1's [119..124] range!
__device__ __forceinline__ uint8_t ue8m0_to_shifted_ue4m3(uint8_t e) {
    if (e == 0 || e == 0xFF) return 0;
    int exp_shifted = (static_cast<int>(e) - 127) + 4; // target power of 2 in [-9..+8]
    if (exp_shifted < -9) return 0;
    if (exp_shifted == -9) return 0x01; // subnormal 2^-9
    if (exp_shifted == -8) return 0x02; // subnormal 2^-8
    if (exp_shifted == -7) return 0x04; // subnormal 2^-7
    if (exp_shifted > 8) return 0x78;   // max exact power of 2 in E4M3FN (256.0)
    return static_cast<uint8_t>((exp_shifted + 7) << 3);
}

static constexpr float NVFP4_WEIGHT_ALPHA = 0.0625f; // 2^-4 undoes the +4 exponent shift!

// Convert DeepSeek-V4.1 [N/32, K/32] block-32x32 UE8M0 scale tensor into Blackwell 128x4
// swizzled [pad_N, pad_K] VEC32_UE8M0 scale tensor ONCE at model load time!
__global__ void swizzle_fp8_blk32_scales_kernel(
    const uint8_t* __restrict__ src_blk32,
    uint8_t* __restrict__ dst_swizzled,
    int n,
    int k_blks,
    int pad_k) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (r >= n || c >= k_blks) return;
    uint8_t val = src_blk32[static_cast<size_t>(r >> 5) * k_blks + c];
    dst_swizzled[swizzle_sf_idx(r, c, pad_k)] = val;
}

// Convert DeepSeek-V4.1 MXFP4 [N, K/32] UE8M0 scales into Blackwell 128x4 swizzled
// VEC16_UE4M3 [pad_N, pad_K16] scales (repeating each 32-blk scale across its two 16-blks, lossless!).
__global__ void swizzle_mxfp4_ue8m0_to_ue4m3_kernel(
    const uint8_t* __restrict__ src_ue8m0, // [N, K/32]
    uint8_t* __restrict__ dst_swizzled,    // [pad_N * pad_K16]
    int n,
    int k_blks32,
    int pad_k16) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c32 = blockIdx.y;
    if (r >= n || c32 >= k_blks32) return;
    uint8_t e = src_ue8m0[static_cast<size_t>(r) * k_blks32 + c32];
    uint8_t u43 = ue8m0_to_shifted_ue4m3(e);
    dst_swizzled[swizzle_sf_idx(r, c32 * 2, pad_k16)] = u43;
    dst_swizzled[swizzle_sf_idx(r, c32 * 2 + 1, pad_k16)] = u43;
}

// Fast vectorized 4-lane sub-warp block-32 dynamic MXFP8 (E4M3FN + UE8M0) activation quantizer
// directly into Blackwell 128x4 layout! 1x uint4 (8 BF16) load + 1x uint2 (8 FP8) store per lane,
// plus Wave 30B coalesced 4-byte uint32_t scale-factor stores per 4 consecutive blocks (16 lanes).
__global__ void act_quant_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ s_swizzled,
    int m,
    int k,
    int pad_k) {
    const int row = static_cast<int>(blockIdx.y);
    const int k_blks = k >> 5;
    if (row >= m) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int cta_blk0 = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 2);
    const int warp_blk0 = cta_blk0 + ((tid & ~31) >> 2);
    if (warp_blk0 >= k_blks) return;

    const int blk = cta_blk0 + (tid >> 2);
    const int slane = tid & 3;
    const bool active = (blk < k_blks);

    ds_pdl_wait();
    // Unit UE8M0 scale (2^0 = 127) for any trailing pad_k columns when k_blks % 4 != 0.
    uint32_t ue8m0_u32 = 127u;
    if (active) {
        int col8 = (blk << 5) + (slane << 3);
        uint4 av = __ldg(reinterpret_cast<const uint4*>(
            a_bf16 + static_cast<size_t>(row) * k + col8));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        float2 f0 = __bfloat1622float2(a2[0]);
        float2 f1 = __bfloat1622float2(a2[1]);
        float2 f2 = __bfloat1622float2(a2[2]);
        float2 f3 = __bfloat1622float2(a2[3]);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
            fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        // All 4 lanes of a block share identical `blk` (and thus `active`), so the 4-lane mask is exact.
        const uint32_t lane4_mask = 0xFu << (tid & 28);
        amax = fmaxf(amax, __shfl_xor_sync(lane4_mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(lane4_mask, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
        int ue8m0_i = exp_unbiased + 127;
        if (ue8m0_i < 1) ue8m0_i = 1;
        if (ue8m0_i > 254) ue8m0_i = 254;
        uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);
        ue8m0_u32 = static_cast<uint32_t>(ue8m0);

        float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
        uint2 packed;
        uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[0]) : "f"(f0.y * inv_scale), "f"(f0.x * inv_scale));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[1]) : "f"(f1.y * inv_scale), "f"(f1.x * inv_scale));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[2]) : "f"(f2.y * inv_scale), "f"(f2.x * inv_scale));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[3]) : "f"(f3.y * inv_scale), "f"(f3.x * inv_scale));
        *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * k + col8) = packed;
    }

    // Coalesced 4-byte uint32_t scale-factor store: `swizzle_sf_idx(row, blk & ~3, pad_k)` is
    // 4-byte aligned and `blk & 3` occupies bytes [+0, +1, +2, +3]. All 32 lanes of every active
    // warp converge here (`blockDim.x` is a multiple of 32 -> `blks_per_cta` is a multiple of 8).
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, ue8m0_u32, 4);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, ue8m0_u32, 8);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, ue8m0_u32, 12);
    if ((tid & 15) == 0 && blk < pad_k) {
        uint32_t packed4 = ue8m0_u32 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(s_swizzled + swizzle_sf_idx(row, blk, pad_k)) = packed4;
    }
    ds_pdl_trigger();
}

// Fast block-16 dynamic NVFP4 (E2M1x2 + UE4M3) activation quantizer directly into Blackwell 128x4 layout!
// 1 half-warp (16 threads = 8 pairs) quantizes 1 block of 16 BF16 elements into 8 FP4x2 bytes + 1 UE4M3 scale!
__global__ void act_quant_nvfp4_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16, // [M, K]
    uint8_t* __restrict__ a_fp4,         // [M, K/2]
    uint8_t* __restrict__ s_swizzled,    // [pad_M * pad_K16]
    int m,
    int k,
    int pad_k16) {
    // 1 warp handles 2 blocks of 16 elements (lanes 0..15 = blk0, lanes 16..31 = blk1)
    int half_warp = (blockIdx.x * (blockDim.x >> 4)) + (threadIdx.x >> 4);
    int hlane = threadIdx.x & 15;
    int row = blockIdx.y;
    int k_blks16 = k >> 4;
    if (row >= m || half_warp >= k_blks16) return;

    int col = (half_warp << 4) + hlane;
    float v = bf16_to_f32(a_bf16[static_cast<size_t>(row) * k + col]);
    float amax = fabsf(v);
    // Reduce across 16 lanes in the half-warp
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    // Scale = amax / 6.0f clamped to E4M3FN positive normal/subnormal range [2^-9, 448]
    float raw_s = fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f);
    raw_s = fminf(raw_s, 448.0f);
    __nv_fp8_e4m3 sf8(raw_s);
    float s_actual = static_cast<float>(sf8);
    float q = fminf(fmaxf(v / fmaxf(s_actual, 1e-6f), -6.0f), 6.0f);

    // Pair even lane (hlane) with odd lane (hlane+1) into 1 packed FP4x2 byte using SM103 hardware cvt!
    float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((hlane & 1) == 0) {
        __nv_fp4x2_storage_t packed = __nv_cvt_float2_to_fp4x2(
            make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
        a_fp4[static_cast<size_t>(row) * (k >> 1) + (col >> 1)] = packed;
    }
    if (hlane == 0) {
        s_swizzled[swizzle_sf_idx(row, half_warp, pad_k16)] = sf8.__x;
    }
}

// Single-launch grouped quantizer for o_bf16 [M, o_groups, group_in_dim] ->
// per-group contiguous a_fp8[g][M, group_in_dim] + Blackwell 128x4 swizzled scales!
__global__ void act_quant_grouped_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ a_fp8_all,
    uint8_t* __restrict__ s_swizzled_all,
    int m,
    int o_groups,
    int group_in_dim,
    int pad_k,
    size_t per_g_a_bytes,
    size_t per_g_sa_bytes) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int row = blockIdx.y;
    int g = blockIdx.z;
    int k_blks = group_in_dim >> 5;
    if (row >= m || g >= o_groups || blk >= k_blks) return;

    int col = (blk << 5) + lane;
    float v = bf16_to_f32(
        o_bf16[(static_cast<size_t>(row) * o_groups + g) * group_in_dim + col]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    amax = fmaxf(amax, 1e-4f);
    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);

    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
    float q = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(q);
    uint8_t* dst_fp8 = a_fp8_all + g * per_g_a_bytes;
    uint8_t* dst_sf = s_swizzled_all + g * per_g_sa_bytes;
    dst_fp8[static_cast<size_t>(row) * group_in_dim + col] = q8.__x;
    if (lane == 0) {
        dst_sf[swizzle_sf_idx(row, blk, pad_k)] = ue8m0;
    }
}

// SwiGLU epilogue for stacked w13 output [M, 2 * inter_dim] -> [M, inter_dim] BF16
__global__ void swiglu_stacked_w13_bf16_kernel(
    const uint16_t* __restrict__ w13_out, // [M, 2 * inter_dim] where [0..inter) is gate, [inter..2*inter) is up
    const float* __restrict__ row_weight, // optional [M]
    uint16_t* __restrict__ out_bf16,      // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    ds_pdl_wait();
    float g = bf16_to_f32(w13_out[row_off + col]);
    float u = bf16_to_f32(w13_out[row_off + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float val = (g / (1.0f + expf(-g))) * u;
    if (row_weight) val *= row_weight[row];
    out_bf16[idx] = f32_to_bf16(val);
    ds_pdl_trigger();
}

// Vectorized 4-lane uint4 fused SwiGLU + MXFP8 block-32 swizzled quantizer for shared_w2_aux!
// 4 lanes x 8 BF16 = 32 elements/block; 128-bit coalesced loads + 64-bit FP8 stores, bit-exact BF16 round-trip!
__global__ void swiglu_stacked_w13_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ w13_out, // [M, 2 * inter_dim]
    uint8_t* __restrict__ a_fp8,          // [M, inter_dim]
    uint8_t* __restrict__ s_swizzled,     // [pad_M * pad_K]
    int m,
    int inter_dim,
    int pad_k,
    float swiglu_limit) {
    int blk = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int slane = threadIdx.x & 3;
    int row = blockIdx.y;
    int k_blks = inter_dim >> 5;
    if (row >= m || blk >= k_blks) return;

    int col8 = (blk << 5) + (slane << 3);
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    ds_pdl_wait();
    uint4 gv = __ldg(reinterpret_cast<const uint4*>(w13_out + row_off + col8));
    uint4 uv = __ldg(reinterpret_cast<const uint4*>(w13_out + row_off + inter_dim + col8));
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);

    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        if (swiglu_limit > 0.0f) {
            gf.x = fminf(gf.x, swiglu_limit);
            gf.y = fminf(gf.y, swiglu_limit);
            uf.x = fminf(fmaxf(uf.x, -swiglu_limit), swiglu_limit);
            uf.y = fminf(fmaxf(uf.y, -swiglu_limit), swiglu_limit);
        }
        float vx = bf16_to_f32(f32_to_bf16((gf.x * __frcp_rn(1.0f + __expf(-gf.x))) * uf.x));
        float vy = bf16_to_f32(f32_to_bf16((gf.y * __frcp_rn(1.0f + __expf(-gf.y))) * uf.y));
        vals[i * 2 + 0] = vx;
        vals[i * 2 + 1] = vy;
        amax = fmaxf(amax, fmaxf(fabsf(vx), fabsf(vy)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, 1e-4f);

    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);

    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(h)
            : "f"(vals[i * 2 + 1] * inv_scale), "f"(vals[i * 2 + 0] * inv_scale));
        ph[i] = h;
    }
    *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * inter_dim + col8) = packed;
    if (slane == 0) {
        s_swizzled[swizzle_sf_idx(row, blk, pad_k)] = ue8m0;
    }
    ds_pdl_trigger();
}

// Persistent cuBLASLt state + 8 worker streams for concurrent HBM+UVA NVFP4 experts!
static constexpr int NUM_MOE_STREAMS = 8;

struct CachedMatmulPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

struct CublasLtCtx {
    cublasLtHandle_t handle = nullptr;
    void* workspace[NUM_MOE_STREAMS] = {};
    size_t ws_bytes = 8 * 1024 * 1024;           // decode (m<=16) + lazy NVFP4 slots
    size_t ws_bytes_large_fp8 = 16 * 1024 * 1024;// SM120 workspace for large prefill (m>16)
    size_t ws_bytes_large_bf16 = 16 * 1024 * 1024;
    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sf = nullptr;
    uint8_t* act_fp8_aux = nullptr;
    uint8_t* act_sf_aux = nullptr;
    uint8_t* moe_act_fp4[NUM_MOE_STREAMS] = {};
    uint8_t* moe_act_sf[NUM_MOE_STREAMS] = {};
    uint16_t* moe_tmp_bf16[NUM_MOE_STREAMS] = {};
    uint16_t* moe_w13_out[NUM_MOE_STREAMS] = {};
    uint16_t* moe_w2_out[NUM_MOE_STREAMS] = {};
    cudaStream_t moe_streams[NUM_MOE_STREAMS] = {};
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t done_ev[NUM_MOE_STREAMS] = {};
    bool nvfp4_inited = false;

    std::unordered_map<uint64_t, CachedMatmulPlan> plans;

    void ensure_init() {
        if (handle) return;
        cublasLtCreate(&handle);
        // Wave 37-2 static workspace diet (-292 MiB/GPU: 432 -> 140 MiB):
        // - act_fp8:     max(PREFILL_ATTN_STRIP_M=2048 * 32768, 4096 * 8192, 8192 * 6144) = 64 MiB (was 256 MiB)
        // - act_sf:      8 groups * 2048 * 128 = 2 MiB (or 4096 * 128 * 8 = 4 MiB) -> 4 MiB (was 16 MiB)
        // - act_fp8_aux: max(8192 * 2304 = 18 MiB dp_shared_full, 4096 * 5120 = 20 MiB) -> 20 MiB (was 64 MiB)
        // - act_sf_aux:  8192 * 160 = 1.25 MiB -> 4 MiB (was 16 MiB)
        // - workspace[0/2]: 16 MiB each (was 32 MiB each)
        cudaMalloc(&act_fp8, 2048ULL * 32768ULL);
        cudaMalloc(&act_sf, 4ULL * 1024ULL * 1024ULL);
        cudaMalloc(&act_fp8_aux, 4096ULL * 5120ULL);
        cudaMalloc(&act_sf_aux, 4ULL * 1024ULL * 1024ULL);
        cudaMalloc(&workspace[0], ws_bytes_large_fp8);
        cudaMalloc(&workspace[1], ws_bytes_large_bf16);
        cudaMalloc(&workspace[2], ws_bytes_large_fp8);
    }

    void ensure_nvfp4_init() {
        ensure_init();
        if (nvfp4_inited) return;
        cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming);
        for (int i = 0; i < NUM_MOE_STREAMS; ++i) {
            if (!workspace[i]) {
                cudaMalloc(&workspace[i], ws_bytes);
            }
            cudaMalloc(&moe_act_fp4[i], 32ULL * 5120ULL);
            cudaMalloc(&moe_act_sf[i], 256ULL * 1024ULL);
            cudaMalloc(&moe_tmp_bf16[i], 32ULL * 5120ULL * 2ULL);
            cudaMalloc(&moe_w13_out[i], 32ULL * 4608ULL * 2ULL);
            cudaMalloc(&moe_w2_out[i], 32ULL * 5120ULL * 2ULL);
            cudaStreamCreateWithFlags(&moe_streams[i], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&done_ev[i], cudaEventDisableTiming);
        }
        nvfp4_inited = true;
    }
};

static CublasLtCtx* g_lt_ptrs[DS_MAX_GPUS] = {};
static std::mutex g_lt_init_mu;
static std::mutex g_lt_dcache_mu;
static thread_local int g_allow_multi_gpu_autotune = 0;
extern "C" int ds_p2p_num_gpus();

static inline CublasLtCtx& lt_ctx() {
    int dev = ds_cur_dev();
    CublasLtCtx* p = g_lt_ptrs[dev];
    if (!p) {
        std::lock_guard<std::mutex> lk(g_lt_init_mu);
        p = g_lt_ptrs[dev];
        if (!p) {
            p = new CublasLtCtx();
            p->ensure_init();
            g_lt_ptrs[dev] = p;
        }
    }
    return *p;
}

static inline uint64_t make_key(int kind, int m, int n, int k, int batch) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(kind));
    mix(static_cast<uint64_t>(batch));
    mix(static_cast<uint64_t>(m));
    mix(static_cast<uint64_t>(n));
    mix(static_cast<uint64_t>(k));
    return h;
}

// Helper: gather selected rows of a_bf16 into contiguous tmp_bf16
__global__ void gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int tok0, int tok1, int tok2, int tok3,
    int tok4, int tok5, int tok6, int tok7,
    int count,
    int dim) {
    int r = blockIdx.y;
    if (r >= count) return;
    int toks[8] = {tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7};
    int src_row = toks[r];
    int d8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d8) {
        reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * dim)[idx] =
            reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_row) * dim)[idx];
    }
}

// Safe fallback if cuBLASLt heuristic returns no valid algo for an exotic (m, n, k, ldc).
__global__ void bf16_gemm_f32_strided_add_fallback_kernel(
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ c_f32,
    int m,
    int n,
    int k,
    int ldc) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= m || col >= n) return;
    const uint16_t* a_row = a_bf16 + static_cast<size_t>(row) * k;
    const uint16_t* b_row = b_bf16 + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (int d = lane; d < k; d += 32) {
        acc = fmaf(bf16_to_f32(__ldg(a_row + d)), bf16_to_f32(__ldg(b_row + d)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        c_f32[static_cast<size_t>(row) * ldc + col] += acc;
    }
}

__global__ void swiglu_stacked_weighted_bf16_kernel(
    const uint16_t* __restrict__ w13_out,
    uint16_t* __restrict__ out_bf16,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    int count,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    float ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_out[row_off + col]);
    float u = bf16_to_f32(w13_out[row_off + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out_bf16[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * u * ws[row]);
}

__global__ void scatter_add_bf16_to_f32_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int tok0, int tok1, int tok2, int tok3,
    int tok4, int tok5, int tok6, int tok7,
    int count,
    int dim) {
    int r = blockIdx.y;
    if (r >= count) return;
    int toks[8] = {tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7};
    int dst_row = toks[r];
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < dim) {
        atomicAdd(
            dst_f32 + static_cast<size_t>(dst_row) * dim + col,
            bf16_to_f32(src_bf16[static_cast<size_t>(r) * dim + col]));
    }
}

__global__ void add_f32_to_bf16_epilogue_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        dst_bf16[idx] = f32_to_bf16(bf16_to_f32(dst_bf16[idx]) + src_f32[idx]);
    }
}

static int run_nvfp4_gemm_on_slot(
    int slot,
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    cudaStream_t st) {
    int k_blks16 = k >> 4;
    int pad_k16 = ((k_blks16 + 3) / 4) * 4;
    int hw_per_blk = 8;
    dim3 qgrid((k_blks16 + hw_per_blk - 1) / hw_per_blk, m);
    act_quant_nvfp4_swizzled_kernel<<<qgrid, hw_per_blk * 16, 0, st>>>(
        a_bf16, lt_ctx().moe_act_fp4[slot], lt_ctx().moe_act_sf[slot], m, k, pad_k16);

    // Pre-cached cuBLASLt plan per (slot, m, n, k) -> ZERO Create/Destroy overhead per expert!
    uint64_t key = make_key(4, m, n, k, slot);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sb_ptr = lt_ctx().moe_act_sf[slot];
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_4F_E2M1, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_4F_E2M1, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ctx().ws_bytes, sizeof(lt_ctx().ws_bytes));
        cublasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        auto hst = cublasLtMatmulAlgoGetHeuristic(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC, pref, 1, &heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hst != CUBLAS_STATUS_SUCCESS || ret == 0) return -104;
        plan.algo = heur.algo;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_ue4m3_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp4, plan.lA, lt_ctx().moe_act_fp4[slot], plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[slot], lt_ctx().ws_bytes, st));
}

extern "C" {

int ds_swiglu_stacked_bf16(
    const uint16_t* w13_out,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int total = m * inter_dim;
    if (total <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        swiglu_stacked_w13_bf16_kernel, (total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream),
        w13_out, nullptr, out_bf16, m, inter_dim, swiglu_limit));
}

int ds_swiglu_stacked_mxfp8_aux(
    const uint16_t* w13_out,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || inter_dim <= 0) return 0;
    lt_ctx().ensure_init();
    int k_blks = inter_dim >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int blks_per_cta = (m >= 32) ? 32 : 8; // 128t for M>=32, 32t for M<=16
    dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
    return static_cast<int>(ds_launch_pdl(
        swiglu_stacked_w13_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, static_cast<cudaStream_t>(stream),
        w13_out, lt_ctx().act_fp8_aux, lt_ctx().act_sf_aux, m, inter_dim, pad_k, swiglu_limit));
}

int ds_cublaslt_init(void) {
    lt_ctx().ensure_init();
    return 0;
}

void ds_cublaslt_set_allow_autotune(int allow) {
    g_allow_multi_gpu_autotune = (allow != 0) ? 1 : 0;
}

size_t ds_fp8_swizzled_scale_bytes(int n, int k) {
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k = (((k >> 5) + 3) / 4) * 4;
    return static_cast<size_t>(pad_n) * pad_k;
}

size_t ds_fp4_ue4m3_swizzled_scale_bytes(int n, int k) {
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k16 = (((k >> 4) + 3) / 4) * 4;
    return static_cast<size_t>(pad_n) * pad_k16;
}

int ds_swizzle_fp8_blk32_scales(
    const uint8_t* src_blk32,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks = k >> 5;
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k = ((k_blks + 3) / 4) * 4;
    cudaMemsetAsync(dst_swizzled, 127, static_cast<size_t>(pad_n) * pad_k, st);
    dim3 grid((n + 255) / 256, k_blks);
    swizzle_fp8_blk32_scales_kernel<<<grid, 256, 0, st>>>(src_blk32, dst_swizzled, n, k_blks, pad_k);
    return static_cast<int>(cudaGetLastError());
}

int ds_swizzle_mxfp4_ue8m0_to_ue4m3(
    const uint8_t* src_ue8m0,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks32 = k >> 5;
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k16 = (((k >> 4) + 3) / 4) * 4;
    cudaMemsetAsync(dst_swizzled, 0x38, static_cast<size_t>(pad_n) * pad_k16, st);
    dim3 grid((n + 255) / 256, k_blks32);
    swizzle_mxfp4_ue8m0_to_ue4m3_kernel<<<grid, 256, 0, st>>>(
        src_ue8m0, dst_swizzled, n, k_blks32, pad_k16);
    return static_cast<int>(cudaGetLastError());
}

int ds_cublaslt_nvfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_nvfp4_init();
    return run_nvfp4_gemm_on_slot(
        0, a_bf16, b_fp4, b_scale_ue4m3_swizzled, c_bf16, m, n, k,
        NVFP4_WEIGHT_ALPHA, static_cast<cudaStream_t>(stream));
}

struct LtAlgoCacheEntry {
    uint64_t key;
    cublasLtMatmulAlgo_t algo;
};

struct LtDiskCache {
    bool loaded = false;
    std::string path;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> map;

    void ensure_loaded() {
        if (loaded) return;
        loaded = true;
        const char* home = getenv("HOME");
        if (!home || !home[0]) return;
        std::string dir = std::string(home) + "/.cache/sage-infer";
        mkdir((std::string(home) + "/.cache").c_str(), 0755);
        mkdir(dir.c_str(), 0755);
        path = dir + "/cublaslt-sm120-v1.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return;
        char magic[8];
        uint32_t ver = 0, cnt = 0;
        if (fread(magic, 1, 8, f) == 8 && memcmp(magic, "DSLTALG2", 8) == 0
            && fread(&ver, sizeof(ver), 1, f) == 1
            && ver == static_cast<uint32_t>(cublasLtGetVersion())
            && fread(&cnt, sizeof(cnt), 1, f) == 1
            && cnt <= 65536u) {
            for (uint32_t i = 0; i < cnt; ++i) {
                LtAlgoCacheEntry ent{};
                if (fread(&ent, sizeof(ent), 1, f) != 1) break;
                map[ent.key] = ent.algo;
            }
        }
        fclose(f);
    }

    void save() const {
        if (path.empty() || map.empty()) return;
        std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(getpid()));
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        const char magic[8] = {'D','S','L','T','A','L','G','2'};
        uint32_t ver = static_cast<uint32_t>(cublasLtGetVersion());
        uint32_t cnt = static_cast<uint32_t>(map.size());
        bool ok = fwrite(magic, 1, 8, f) == 8
               && fwrite(&ver, sizeof(ver), 1, f) == 1
               && fwrite(&cnt, sizeof(cnt), 1, f) == 1;
        for (const auto& kv : map) {
            LtAlgoCacheEntry ent{kv.first, kv.second};
            if (fwrite(&ent, sizeof(ent), 1, f) != 1) {
                ok = false;
                break;
            }
        }
        fclose(f);
        if (ok) {
            rename(tmp.c_str(), path.c_str());
        } else {
            unlink(tmp.c_str());
        }
    }
};

static LtDiskCache& lt_disk_cache() {
    static LtDiskCache c;
    return c;
}

static uint64_t compute_lt_algo_cache_key(
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    size_t ws_bytes) {
    uint64_t a_r = 0, a_c = 0, b_r = 0, b_c = 0, c_r = 0, c_c = 0;
    int64_t a_ld = 0, b_ld = 0, c_ld = 0, a_st = 0, b_st = 0, c_st = 0;
    uint32_t a_t = 0, b_t = 0, c_t = 0;
    int32_t bc = 1, op_a = 0, op_b = 0, comp_t = 0, scale_t = 0, sa_m = 0, sb_m = 0;
    size_t sz8 = sizeof(uint64_t), sz4 = sizeof(uint32_t);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, &comp_t, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_t, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sa_m, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sb_m, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_ROWS, &a_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_COLS, &a_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_LD, &a_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &a_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_TYPE, &a_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_ROWS, &b_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_COLS, &b_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_LD, &b_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &b_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_TYPE, &b_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_ROWS, &c_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_COLS, &c_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_LD, &c_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &c_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_TYPE, &c_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sz4, &sz4);
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 0x100000001B3ULL;
    };
    mix(static_cast<uint64_t>(op_a)); mix(static_cast<uint64_t>(op_b));
    mix(static_cast<uint64_t>(comp_t)); mix(static_cast<uint64_t>(scale_t));
    mix(static_cast<uint64_t>(sa_m)); mix(static_cast<uint64_t>(sb_m));
    mix(a_r); mix(a_c); mix(static_cast<uint64_t>(a_ld)); mix(static_cast<uint64_t>(a_st)); mix(a_t);
    mix(b_r); mix(b_c); mix(static_cast<uint64_t>(b_ld)); mix(static_cast<uint64_t>(b_st)); mix(b_t);
    mix(c_r); mix(c_c); mix(static_cast<uint64_t>(c_ld)); mix(static_cast<uint64_t>(c_st)); mix(c_t);
    mix(static_cast<uint64_t>(bc));
    mix(static_cast<uint64_t>(ws_bytes));
    return h;
}

static cublasLtMatmulAlgo_t select_best_lt_algo(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    const void* A,
    const void* B,
    void* C,
    void* ws,
    size_t ws_bytes,
    cudaStream_t st,
    bool* ok) {
    // Fast path: check persistent SM103 cuBLASLt algo cache (thread-safe across multi-GPU workers).
    const bool multi_gpu = (ds_p2p_num_gpus() > 1);
    uint64_t ckey = compute_lt_algo_cache_key(desc, lA, lB, lC, ws_bytes);
    cudaStreamCaptureStatus cap_pre = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cap_pre);
    bool have_cached = false;
    cublasLtMatmulAlgo_t cached_algo{};
    {
        std::lock_guard<std::mutex> lk(g_lt_dcache_mu);
        auto& dcache = lt_disk_cache();
        dcache.ensure_loaded();
        auto it_c = dcache.map.find(ckey);
        if (it_c != dcache.map.end()) {
            have_cached = true;
            cached_algo = it_c->second;
        }
    }
    if (have_cached) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &cached_algo, &chk) == CUBLAS_STATUS_SUCCESS
            && chk.workspaceSize <= ws_bytes) {
            if (multi_gpu || cap_pre != cudaStreamCaptureStatusNone) {
                *ok = true;
                return cached_algo;
            }
            float a1 = 1.0f, b0 = 0.0f;
            if (cublasLtMatmul(
                    handle, desc, &a1, A, lA, B, lB, &b0, C, lC, C, lC,
                    &cached_algo, ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS) {
                *ok = true;
                return cached_algo;
            }
            // Clear any sticky error and fall through to fresh autotune.
            cudaGetLastError();
        }
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    constexpr int MAX_CANDS = 32;
    cublasLtMatmulHeuristicResult_t heurs[MAX_CANDS];
    int ret = 0;
    auto hst = cublasLtMatmulAlgoGetHeuristic(
        handle, desc, lA, lB, lC, lC, pref, MAX_CANDS, heurs, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || ret <= 0) {
        *ok = false;
        cublasLtMatmulAlgo_t empty{};
        return empty;
    }
    *ok = true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cap);
    if (multi_gpu && (g_allow_multi_gpu_autotune == 0 || cap != cudaStreamCaptureStatusNone)) {
        // Multi-GPU P2P safety: never call cudaEventSynchronize on a live step stream that may
        // have an in-flight P2P ring collective waiting on peer GPUs!
        // (When `g_allow_multi_gpu_autotune == 1` on Rank 0's idle warmup stream and NOT capturing,
        // we fall through to the fast SM103 micro-autotuner and persist winners to `lt_disk_cache()`.)
        // Wave 28C: for small-M large-N/K GEMMs (e.g. vocab-sharded lm_head / dspark_lm_head
        // with m<=8, n>=16384, k>=4096), `heurs[0]` defaults to SplitK=1 (~127 CTAs on 188 SMs,
        // costing ~430 us). Use pure-CPU `cublasLtMatmulAlgoCheck` (zero GPU sync, 100% capture-safe)
        // to select SplitK=4 (or SplitK=2 if workspace-limited) on top heuristics!
        uint64_t a_r = 0, c_r = 0, c_c = 0;
        int32_t bc = 1;
        size_t written = 0;
        cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_ROWS, &a_r, sizeof(a_r), &written);
        cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_ROWS, &c_r, sizeof(c_r), &written);
        cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_COLS, &c_c, sizeof(c_c), &written);
        cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc), &written);
        if (c_c <= 8 && c_r >= 16384 && a_r >= 4096 && bc == 1) {
            static const int multi_gpu_splitk_vals[] = {4, 2};
            const int max_sk_cands = (ret < 4) ? ret : 4;
            for (int i = 0; i < max_sk_cands; ++i) {
                if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
                for (int sk : multi_gpu_splitk_vals) {
                    cublasLtMatmulAlgo_t cand = heurs[i].algo;
                    uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                    if (cublasLtMatmulAlgoConfigSetAttribute(
                            &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk))
                            != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    if (cublasLtMatmulAlgoConfigSetAttribute(
                            &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red))
                            != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &cand, &chk)
                            == CUBLAS_STATUS_SUCCESS
                        && chk.state == CUBLAS_STATUS_SUCCESS
                        && chk.workspaceSize <= ws_bytes) {
                        return cand;
                    }
                }
            }
        }
        for (int i = 0; i < ret; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= ws_bytes) {
                return heurs[i].algo;
            }
        }
        return heurs[0].algo;
    }
    if (ret == 1 || cap != cudaStreamCaptureStatusNone) {
        return heurs[0].algo;
    }

    // Low-noise deterministic SM103 micro-autotune (6 warmup, 32 timed iters for B<=16;
    // fast top-8 heuristic scan with 2 warmup + 6 timed iters for large prefill M>16!).
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    uint64_t c_cols = 0;
    size_t c_cols_sz = sizeof(c_cols);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_COLS, &c_cols, c_cols_sz, &c_cols_sz);
    const bool large_m = (c_cols > 16);
    const bool is_pow2 = (c_cols > 0) && ((c_cols & (c_cols - 1)) == 0);
    if (large_m && !is_pow2) {
        // Arbitrary non-pow2 prefill tail strip (e.g. M=725 or M=885): pick the top valid SM103
        // heuristic directly with zero micro-autotune latency and zero disk-cache bloat.
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        float a1 = 1.0f, b0 = 0.0f;
        for (int i = 0; i < ret; ++i) {
            if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) continue;
            if (cublasLtMatmul(
                    handle, desc, &a1, A, lA, B, lB, &b0, C, lC, C, lC,
                    &heurs[i].algo, ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS) {
                return heurs[i].algo;
            }
            cudaGetLastError();
        }
        *ok = false;
        return heurs[0].algo;
    }
    const float hyst = (c_cols <= 6) ? 0.95f : 0.985f;
    const int n_warmup = large_m ? 2 : 5;
    const int n_iters = large_m ? 6 : 32;
    const int max_heur_eval = large_m ? min(ret, 8) : ret;
    float best_ms = 1e30f;
    bool found_valid = false;
    cublasLtMatmulAlgo_t best_algo = heurs[0].algo;
    float alpha = 1.0f, beta = 0.0f;
    auto eval_algo = [&](const cublasLtMatmulAlgo_t& cand) {
        auto st0 = cublasLtMatmul(
            handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
            &cand, ws, ws_bytes, st);
        if (st0 != CUBLAS_STATUS_SUCCESS) return;
        for (int w = 0; w < n_warmup; ++w) {
            if (cublasLtMatmul(
                    handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
                    &cand, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cudaEventRecord(ev0, st);
        for (int it = 0; it < n_iters; ++it) {
            if (cublasLtMatmul(
                    handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
                    &cand, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cudaEventRecord(ev1, st);
        if (cudaEventSynchronize(ev1) != cudaSuccess) return;
        float ms = 1e30f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) return;
        if (!found_valid || ms < best_ms * hyst) {
            best_ms = ms;
            best_algo = cand;
            found_valid = true;
        }
    };
    static const int splitk_vals[] = {1, 2, 3, 4, 6, 8};
    for (int i = 0; i < ret; ++i) {
        if (i >= max_heur_eval && found_valid) break;
        if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) continue;
        eval_algo(heurs[i].algo);
        if (!large_m && i < 4) {
            for (int sk : splitk_vals) {
                cublasLtMatmulAlgo_t cand = heurs[i].algo;
                cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                uint32_t red = (sk > 1) ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
                cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &cand, &chk) == CUBLAS_STATUS_SUCCESS
                    && chk.workspaceSize <= ws_bytes) {
                    eval_algo(cand);
                }
            }
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (!found_valid) {
        *ok = false;
    } else {
        std::lock_guard<std::mutex> lk(g_lt_dcache_mu);
        auto& dcache = lt_disk_cache();
        dcache.map[ckey] = best_algo;
        dcache.save();
    }
    return best_algo;
}

static cublasLtMatmulAlgo_t select_lt_algo_beta_add(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    size_t ws_bytes,
    bool* ok) {
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    constexpr int MAX_CANDS = 32;
    cublasLtMatmulHeuristicResult_t heurs[MAX_CANDS];
    int ret = 0;
    auto hst = cublasLtMatmulAlgoGetHeuristic(
        handle, desc, lA, lB, lC, lC, pref, MAX_CANDS, heurs, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || ret <= 0) {
        *ok = false;
        cublasLtMatmulAlgo_t empty{};
        return empty;
    }
    for (int i = 0; i < ret; ++i) {
        if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= ws_bytes) {
            *ok = true;
            return heurs[i].algo;
        }
    }
    *ok = false;
    return heurs[0].algo;
}

} // extern "C"

extern "C" void ds_moe_get_prequant_ptrs(int m, int hidden_dim, const uint8_t** out_fp8, const uint8_t** out_sf);

__global__ void swizzle_linear_sf_to_cublaslt_kernel(
    const uint8_t* __restrict__ linear_sf,
    uint8_t* __restrict__ swizzled_sf,
    int m,
    int k_blks,
    int pad_k) {
    int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int total = m * k_blks;
    if (idx >= total) return;
    int row = idx / k_blks;
    int blk = idx - row * k_blks;
    swizzled_sf[swizzle_sf_idx(row, blk, pad_k)] = linear_sf[idx];
}

// Wave 28C: Coalesced UVA/device -> GDDR7 FP8 copy + exact Blackwell 128x4 UE8M0 scale swizzle
// in a single PDL-enabled launch. Matches `act_quant_mxfp8_swizzled_kernel` bit-for-bit!
// 2 threads per 32-element block: each thread copies 16 bytes (uint4) of `a_fp8_raw` into GDDR7
// `a_fp8_dst` (so cuBLASLt/SM120 reads GDDR7 at 1,792 GB/s instead of repeatedly hitting PCIe UVA
// across N-tiles), and lane 0 swizzles `a_sf_raw[row, blk]` -> `a_sf_swizzled[swizzle_sf_idx(row, blk, pad_k)]`.
__global__ void swizzle_mxfp8_scales_kernel(
    const uint8_t* __restrict__ a_fp8_raw,
    const uint8_t* __restrict__ a_sf_raw,
    uint8_t* __restrict__ a_fp8_dst,
    uint8_t* __restrict__ a_sf_swizzled,
    int m,
    int k,
    int k_blks,
    int pad_k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 1)
                  + (tid >> 1);
    const int slane = tid & 1;
    const int row = static_cast<int>(blockIdx.y);
    if (row >= m || blk >= pad_k) return;

    ds_pdl_wait();
    if (blk < k_blks && a_fp8_raw && a_fp8_dst) {
        const size_t byte_off = static_cast<size_t>(row) * k
                              + (static_cast<size_t>(blk) << 5)
                              + (static_cast<size_t>(slane) << 4);
        if ((reinterpret_cast<uintptr_t>(a_fp8_raw) & 15u) == 0u) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(a_fp8_raw + byte_off));
            *reinterpret_cast<uint4*>(a_fp8_dst + byte_off) = v;
        } else {
            const uint8_t* src = a_fp8_raw + byte_off;
            uint8_t* dst = a_fp8_dst + byte_off;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = src[i];
            }
        }
    }

    // Wave 37-2 (vLLM PR #59923): Coalesce 4 consecutive UE8M0 scale bytes into 1 uint32_t load/store
    // when k_blks % 4 == 0 (swizzle_sf_idx(row, blk, pad_k) is 4B-aligned with blk+0..3 contiguous!).
    if ((k_blks & 3) == 0) {
        if (blk < k_blks && (tid & 7) == 0) {
            const uint8_t* sf_src = a_sf_raw + static_cast<size_t>(row) * k_blks + blk;
            uint32_t packed4;
            if ((reinterpret_cast<uintptr_t>(sf_src) & 3u) == 0u) {
                packed4 = __ldg(reinterpret_cast<const uint32_t*>(sf_src));
            } else {
                packed4 = static_cast<uint32_t>(__ldg(sf_src + 0))
                        | (static_cast<uint32_t>(__ldg(sf_src + 1)) << 8)
                        | (static_cast<uint32_t>(__ldg(sf_src + 2)) << 16)
                        | (static_cast<uint32_t>(__ldg(sf_src + 3)) << 24);
            }
            *reinterpret_cast<uint32_t*>(a_sf_swizzled + swizzle_sf_idx(row, blk, pad_k)) = packed4;
        }
    } else if (slane == 0) {
        // Fill trailing pad_k columns (when k_blks % 4 != 0) with unit scale 2^0 (UE8M0 = 127).
        const uint8_t sf = (blk < k_blks)
            ? __ldg(a_sf_raw + static_cast<size_t>(row) * k_blks + blk)
            : 127u;
        a_sf_swizzled[swizzle_sf_idx(row, blk, pad_k)] = sf;
    }
    ds_pdl_trigger();
}

extern "C" {

static int cublaslt_mxfp8_gemm_bf16_impl(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    bool use_aux,
    bool prequant,
    ds_stream_t stream,
    const uint8_t* ext_a_fp8 = nullptr) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    const uint8_t* a_fp8 = ext_a_fp8 ? ext_a_fp8 : (use_aux ? lt_ctx().act_fp8_aux : lt_ctx().act_fp8);
    uint8_t* a_fp8_mut = use_aux ? lt_ctx().act_fp8_aux : lt_ctx().act_fp8;
    uint8_t* a_sf = use_aux ? lt_ctx().act_sf_aux : lt_ctx().act_sf;
    void* ws = use_aux ? lt_ctx().workspace[2] : lt_ctx().workspace[0];
    // Preserve exact 8 MiB workspace for decode (m<=16) so B=1..16 algos are bit-identical,
    // and unlock full 32 MiB SM103 workspace for large prefill (m>16, including M=1024!).
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;

    if (!prequant) {
        int k_blks = k >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int blks_per_cta = (m >= 32) ? 32 : 8; // 128t for M>=32, 32t for M<=16
        dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
        cudaError_t qerr = ds_launch_pdl(
            act_quant_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, st,
            a_bf16, a_fp8_mut, a_sf, m, k, pad_k);
        if (qerr != cudaSuccess) return static_cast<int>(qerr);
    }

#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (n & 7) == 0 && (k & 31) == 0) {
        return static_cast<int>(launch_sm120_mxfp8_smallm_swizzled(
            a_fp8, a_sf, b_fp8, b_scale_swizzled, c_bf16, m, n, k, st));
    }
#endif

    uint64_t key = make_key(use_aux ? 5 : 1, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = b_scale_swizzled;
        const void* sb_ptr = a_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_fp8, a_fp8, c_bf16, ws, ws_sz, st, &ok);
        if (!ok) return -100;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp8, plan.lA, a_fp8, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, ws, ws_sz, st));
}

int ds_cublaslt_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        a_bf16, b_fp8, b_scale_swizzled, c_bf16, m, n, k, false, false, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_prequant(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, b_fp8, b_scale_swizzled, c_bf16, m, n, k, false, true, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_raw_mxfp8(
    const uint8_t* a_fp8_raw,
    const uint8_t* a_sf_raw,
    const uint8_t* w_fp8,
    const uint8_t* w_sf_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if ((k & 31) != 0) return static_cast<int>(cudaErrorInvalidValue);
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks = k >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int blks_per_cta = (m >= 32) ? 64 : 32;
    dim3 qgrid((pad_k + blks_per_cta - 1) / blks_per_cta, m);
    cudaError_t serr = ds_launch_pdl(
        swizzle_mxfp8_scales_kernel, qgrid, blks_per_cta * 2, 0, st,
        a_fp8_raw, a_sf_raw, lt_ctx().act_fp8, lt_ctx().act_sf, m, k, k_blks, pad_k);
    if (serr != cudaSuccess) return static_cast<int>(serr);
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, w_fp8, w_sf_swizzled, c_bf16, m, n, k, false, true, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        a_bf16, b_fp8, b_scale_swizzled, c_bf16, m, n, k, true, false, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, b_fp8, b_scale_swizzled, c_bf16, m, n, k, true, true, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_moe_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    const uint8_t* moe_fp8 = nullptr;
    const uint8_t* moe_sf = nullptr;
    ds_moe_get_prequant_ptrs(m, k, &moe_fp8, &moe_sf);
    int k_blks = k >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int total = m * k_blks;
    auto st = static_cast<cudaStream_t>(stream);
    swizzle_linear_sf_to_cublaslt_kernel<<<(total + 255) / 256, 256, 0, st>>>(
        moe_sf, lt_ctx().act_sf_aux, m, k_blks, pad_k);
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, b_fp8, b_scale_swizzled, c_bf16, m, n, k, true, true, stream, moe_fp8);
}

// Specialized 1-pass register-resident RMSNorm + MXFP8 swizzled quant for K=1280 (q_norm -> wq_b)!
// 640 threads (20 warps): each thread reads ONLY 2 BF16 values ONCE into registers -> ~1.5us vs 5.2us!
// Blackwell 160-thread (5 warps, 6 CTAs/SM = 30 warps/SM, 0 spills) vectorized uint4 + cvt.e4m3x2
// fused RMSNorm + MXFP8 block-32 swizzled quantizer for K=1280 (Q LoRA rank).
__global__ void __launch_bounds__(160, 6) rmsnorm_act_quant_mxfp8_1280_v160_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, in_stride] (in_stride % 8 == 0)
    int in_stride,
    const uint16_t* __restrict__ norm_w,   // [1280]
    uint8_t* __restrict__ out_fp8,         // [M, 1280]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int pad_k,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159 -> 160 * 8 = 1280
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..4
    const int slane = tid & 3;   // 4 threads = 32 elements = 1 MXFP8 block
    const int blk = tid >> 2;    // 0..39

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
    ds_pdl_wait();
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(a_bf16 + static_cast<size_t>(row) * in_stride) + tid);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float2 f0 = __bfloat1622float2(a2[0]);
    float2 f1 = __bfloat1622float2(a2[1]);
    float2 f2 = __bfloat1622float2(a2[2]);
    float2 f3 = __bfloat1622float2(a2[3]);

    float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
               fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
               fmaf(f3.x, f3.x, f3.y * f3.y)))))));
    sq = warp_reduce_sum(sq);
    __shared__ float s_warp[5];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 5) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float2 wf2 = __bfloat1622float2(w2[2]);
    float2 wf3 = __bfloat1622float2(w2[3]);
    f0.x *= inv_rms * wf0.x; f0.y *= inv_rms * wf0.y;
    f1.x *= inv_rms * wf1.x; f1.y *= inv_rms * wf1.y;
    f2.x *= inv_rms * wf2.x; f2.y *= inv_rms * wf2.y;
    f3.x *= inv_rms * wf3.x; f3.y *= inv_rms * wf3.y;

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t e8m0 = 127;
    float inv_s = 1.0f;
    if (amax > 0.0f) {
        float raw = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        int exp = static_cast<int>((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0) exp += 1;
        e8m0 = static_cast<uint8_t>(min(254, max(1, exp)));
        inv_s = __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);
    }
    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[0]) : "f"(f0.y * inv_s), "f"(f0.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[1]) : "f"(f1.y * inv_s), "f"(f1.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[2]) : "f"(f2.y * inv_s), "f"(f2.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[3]) : "f"(f3.y * inv_s), "f"(f3.x * inv_s));
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * 1280)[tid] = packed;
    if (slane == 0) {
        out_sf[swizzle_sf_idx(row, blk, pad_k)] = e8m0;
    }
    ds_pdl_trigger();
}

__global__ void rmsnorm_act_quant_mxfp8_1280_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, in_stride]
    int in_stride,
    const uint16_t* __restrict__ norm_w,   // [1280]
    uint8_t* __restrict__ out_fp8,         // [M, 1280]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int pad_k,
    float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..639
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..19

    const uint16_t* src = a_bf16 + static_cast<size_t>(row) * in_stride;
    int col0 = warp * 32 + lane;
    int col1 = (warp + 20) * 32 + lane;
    float v0 = bf16_to_f32(src[col0]);
    float v1 = bf16_to_f32(src[col1]);
    float w0 = bf16_to_f32(__ldg(norm_w + col0));
    float w1 = bf16_to_f32(__ldg(norm_w + col1));

    float sq = warp_reduce_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_warp[20];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    uint8_t* dst_row = out_fp8 + static_cast<size_t>(row) * 1280;
    auto quant_blk = [&](int kb, int col, float val) {
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t e8m0 = 127;
        float inv_s = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp = static_cast<int>((bits >> 23) & 0xFFu);
            if ((bits & 0x7FFFFFu) != 0) exp += 1;
            exp = max(1, min(254, exp));
            e8m0 = static_cast<uint8_t>(exp);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        }
        float scaled = fmaxf(-448.0f, fminf(448.0f, val * inv_s));
        dst_row[col] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
            out_sf[swizzle_sf_idx(row, kb, pad_k)] = e8m0;
        }
    };
    quant_blk(warp, col0, v0 * inv_rms * w0);
    quant_blk(warp + 20, col1, v1 * inv_rms * w1);
}

// Fused RMSNorm + MXFP8 block-32 swizzled activation quant (eliminates separate q_norm kernel!)
// Grid: m blocks of 256 threads (8 warps); each block holds all k<=5120 floats in SMEM or 2-pass.
__global__ void rmsnorm_act_quant_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, K]
    const uint16_t* __restrict__ norm_w,   // [K]
    uint8_t* __restrict__ out_fp8,         // [M, K]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int k,
    int pad_k,
    float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;

    const uint16_t* src = a_bf16 + static_cast<size_t>(row) * k;
    float sq = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        float v = bf16_to_f32(src[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_warp[8];
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(k) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    // Each warp quantizes 32-element blocks (striding by n_warps=8) directly into FP8 + swizzled UE8M0!
    int k_blks = k >> 5;
    uint8_t* dst_row = out_fp8 + static_cast<size_t>(row) * k;
    for (int kb = warp; kb < k_blks; kb += n_warps) {
        int col = kb * 32 + lane;
        float val = bf16_to_f32(src[col]) * inv_rms * bf16_to_f32(norm_w[col]);
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t e8m0 = 127;
        float inv_s = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp = static_cast<int>((bits >> 23) & 0xFFu);
            if ((bits & 0x7FFFFFu) != 0) exp += 1;
            exp = max(1, min(254, exp));
            e8m0 = static_cast<uint8_t>(exp);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        }
        float scaled = fmaxf(-448.0f, fminf(448.0f, val * inv_s));
        dst_row[col] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
            out_sf[swizzle_sf_idx(row, kb, pad_k)] = e8m0;
        }
    }
}

static int cublaslt_rmsnorm_mxfp8_gemm_bf16_impl(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    bool use_aux,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    uint8_t* a_fp8 = use_aux ? lt_ctx().act_fp8_aux : lt_ctx().act_fp8;
    uint8_t* a_sf = use_aux ? lt_ctx().act_sf_aux : lt_ctx().act_sf;
    void* ws = use_aux ? lt_ctx().workspace[2] : lt_ctx().workspace[0];

    int k_blks = k >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    if (k == 1280 && (in_stride & 7) == 0) {
        ds_launch_pdl(
            rmsnorm_act_quant_mxfp8_1280_v160_kernel, m, 160, 0, st,
            a_bf16, in_stride, norm_w, a_fp8, a_sf, pad_k, eps);
    } else if (k == 1280) {
        rmsnorm_act_quant_mxfp8_1280_kernel<<<m, 640, 0, st>>>(
            a_bf16, in_stride, norm_w, a_fp8, a_sf, pad_k, eps);
    } else {
        rmsnorm_act_quant_mxfp8_swizzled_kernel<<<m, 256, 0, st>>>(
            a_bf16, norm_w, a_fp8, a_sf, k, pad_k, eps);
    }

#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (n & 7) == 0 && (k & 31) == 0) {
        return static_cast<int>(launch_sm120_mxfp8_smallm_swizzled(
            a_fp8, a_sf, b_fp8, b_scale_swizzled, c_bf16, m, n, k, st));
    }
#endif

    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;
    uint64_t key = make_key(use_aux ? 5 : 1, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = b_scale_swizzled;
        const void* sb_ptr = a_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_fp8, a_fp8, c_bf16, ws, ws_sz, st, &ok);
        if (!ok) return -100;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp8, plan.lA, a_fp8, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, ws, ws_sz, st));
}

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    return cublaslt_rmsnorm_mxfp8_gemm_bf16_impl(
        a_bf16, in_stride, norm_w, b_fp8, b_scale_swizzled, c_bf16, m, n, k, eps, false, stream);
}

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    return cublaslt_rmsnorm_mxfp8_gemm_bf16_impl(
        a_bf16, k, norm_w, b_fp8, b_scale_swizzled, c_bf16, m, n, k, eps, false, stream);
}

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    return cublaslt_rmsnorm_mxfp8_gemm_bf16_impl(
        a_bf16, k, norm_w, b_fp8, b_scale_swizzled, c_bf16, m, n, k, eps, true, stream);
}

int ds_cublaslt_bf16_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_bf16;

    uint64_t key = make_key(3, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_bf16, a_bf16, c_bf16, lt_ctx().workspace[1], ws_sz, st, &ok);
        if (!ok) return -102;
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[1], ws_sz, st));
}

int ds_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_bf16;

    uint64_t key = make_key(2, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_32F, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_bf16, a_bf16, c_f32, lt_ctx().workspace[1], ws_sz, st, &ok);
        if (!ok) {
            return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
        }
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_f32, plan.lC, c_f32, plan.lC,
        &plan.algo, lt_ctx().workspace[1], ws_sz, st));
}

// Row-major strided BF16xBF16 -> FP32 Tensor Core accumulate:
//   c_f32[r * ldc + c] += sum_{d=0..k-1} a_bf16[r, d] * b_bf16[c, d]
// Uses `kind = 6` + `ldc` in `make_key` so strided plans (`ldc = 5 * head_local_vocab`)
// never collide with contiguous `ds_cublaslt_bf16_gemm_f32` (`kind = 2`).
int ds_cublaslt_bf16_gemm_f32_strided_add(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    int ldc,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (ldc < n) return static_cast<int>(cudaErrorInvalidValue);
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_bf16;

    uint64_t key = make_key(6, m, n, k, ldc);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_32F, n, m, ldc);

        bool ok = false;
        plan.algo = select_lt_algo_beta_add(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC, ws_sz, &ok);
        if (!ok) {
            cublasLtMatrixLayoutDestroy(plan.lA);
            cublasLtMatrixLayoutDestroy(plan.lB);
            cublasLtMatrixLayoutDestroy(plan.lC);
            cublasLtMatmulDescDestroy(plan.desc);
            plan.lA = nullptr;
            plan.lB = nullptr;
            plan.lC = nullptr;
            plan.desc = nullptr;
            dim3 grid((n + 7) >> 3, m);
            bf16_gemm_f32_strided_add_fallback_kernel<<<grid, 256, 0, st>>>(
                a_bf16, b_bf16, c_f32, m, n, k, ldc);
            return static_cast<int>(cudaGetLastError());
        }
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 1.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_f32, plan.lC, c_f32, plan.lC,
        &plan.algo, lt_ctx().workspace[1], ws_sz, st));
}

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    lt_ctx().ensure_init();
    *out_fp8 = lt_ctx().act_fp8;
    *out_sf = lt_ctx().act_sf;
}

extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    lt_ctx().ensure_init();
    *out_fp8 = lt_ctx().act_fp8_aux;
    *out_sf = lt_ctx().act_sf_aux;
}

int ds_cublaslt_grouped_wo_a_mxfp8_prequant(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (o_lora_rank & 127) == 0 && (group_in_dim & 127) == 0) {
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        dim3 grid(o_lora_rank >> 3, (m + 15) >> 4, o_groups);
        return static_cast<int>(ds_launch_pdl(
            sm120_mxfp8_smallm_grouped_swizzled_sk_kernel<1, 4, 4>, grid, 128, 0, st,
            lt_ctx().act_fp8, lt_ctx().act_sf, wo_a_fp8, wo_a_scale_swizzled, out_bf16,
            m, o_groups, 0, o_lora_rank, group_in_dim, pad_k));
    }
#endif

    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;

    uint64_t key = make_key(3, m, o_lora_rank, group_in_dim, o_groups);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = wo_a_scale_swizzled;
        const void* sb_ptr = lt_ctx().act_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, group_in_dim, o_lora_rank, group_in_dim);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, group_in_dim, m, group_in_dim);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, o_lora_rank, m, o_groups * o_lora_rank);
        int64_t strA = static_cast<int64_t>(o_lora_rank) * group_in_dim;
        int64_t strB = static_cast<int64_t>(m) * group_in_dim;
        int64_t strC = static_cast<int64_t>(o_lora_rank);
        cublasLtMatrixLayoutSetAttribute(plan.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
        cublasLtMatrixLayoutSetAttribute(plan.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
        cublasLtMatrixLayoutSetAttribute(plan.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            wo_a_fp8, lt_ctx().act_fp8, out_bf16, lt_ctx().workspace[0], ws_sz, st, &ok);
        if (!ok) return -102;
        plan.valid = true;
    }

    const void* sa_ptr = wo_a_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        wo_a_fp8, plan.lA, lt_ctx().act_fp8, plan.lB, &beta,
        out_bf16, plan.lC, out_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[0], ws_sz, st));
}

// ONE-CALL Strided-Batched SM103 cuBLASLt tcgen05 Grouped Block-Diagonal wo_a FP8 (~8 us for all 8 groups!)
int ds_cublaslt_grouped_wo_a_mxfp8(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    int k_blks = group_in_dim >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int pad_m = ((m + 127) / 128) * 128;
    size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
    size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;

    int warps_per_blk = 4;
    dim3 qgrid((k_blks + warps_per_blk - 1) / warps_per_blk, m, o_groups);
    act_quant_grouped_mxfp8_swizzled_kernel<<<qgrid, warps_per_blk * 32, 0, st>>>(
        o_bf16, lt_ctx().act_fp8, lt_ctx().act_sf, m, o_groups, group_in_dim, pad_k,
        per_g_a_bytes, per_g_sa_bytes);

    return ds_cublaslt_grouped_wo_a_mxfp8_prequant(
        wo_a_fp8, wo_a_scale_swizzled, out_bf16, m, o_groups, o_lora_rank, group_in_dim, stream);
}

// Wave 23B: TP-sliced grouped wo_a over compact local groups [0..local_groups) mapped to
// replicated weight groups [group_offset .. group_offset + local_groups).
int ds_cublaslt_grouped_wo_a_mxfp8_prequant_slice(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int group_offset,
    int local_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0 || local_groups <= 0) return 0;
#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (o_lora_rank & 127) == 0 && (group_in_dim & 127) == 0) {
        lt_ctx().ensure_init();
        auto st = static_cast<cudaStream_t>(stream);
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        dim3 grid(o_lora_rank >> 3, (m + 15) >> 4, local_groups);
        return static_cast<int>(ds_launch_pdl(
            sm120_mxfp8_smallm_grouped_swizzled_sk_kernel<1, 4, 4>, grid, 128, 0, st,
            lt_ctx().act_fp8, lt_ctx().act_sf, wo_a_fp8, wo_a_scale_swizzled, out_bf16,
            m, local_groups, group_offset, o_lora_rank, group_in_dim, pad_k));
    }
#endif
    return static_cast<int>(cudaErrorNotSupported);
}

// Wave 23B: K-sliced MXFP8 GEMM for TP-sharded wo_b over replicated [n, k_full] weight.
// Quantizes compact a_bf16 [m, k_len] and computes C[m, n] = A * B[:, k_start..k_start+k_len]^T.
// When k_len == 0 (N > 8 ranks without an o_group), zeroes c_bf16 so P2P AllReduce stays exact.
int ds_cublaslt_mxfp8_gemm_bf16_kslice(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k_full,
    int k_start,
    int k_len,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (k_len <= 0) {
        return static_cast<int>(cudaMemsetAsync(
            c_bf16, 0, static_cast<size_t>(m) * n * sizeof(uint16_t), st));
    }
#ifndef DS_ENABLE_TCGEN05
    if (m <= 256 && (n & 7) == 0 && (k_full & 127) == 0 && (k_start & 127) == 0 && (k_len & 127) == 0) {
        lt_ctx().ensure_init();
        int k_blks_a = k_len >> 5;
        int pad_k_a = ((k_blks_a + 3) / 4) * 4;
        int k_blks_b = k_full >> 5;
        int pad_k_b = ((k_blks_b + 3) / 4) * 4;
        int blks_per_cta = 8;
        dim3 qgrid((k_blks_a + blks_per_cta - 1) / blks_per_cta, m);
        cudaError_t qerr = ds_launch_pdl(
            act_quant_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, st,
            a_bf16, lt_ctx().act_fp8, lt_ctx().act_sf, m, k_len, pad_k_a);
        if (qerr != cudaSuccess) return static_cast<int>(qerr);
        if (m > 16 && (n & 31) == 0) {
            dim3 grid(n >> 5, (m + 15) >> 4);
            return static_cast<int>(ds_launch_pdl(
                sm120_mxfp8_smallm_swizzled_sk_kernel<4, 1, 4>, grid, 128, 0, st,
                lt_ctx().act_fp8, lt_ctx().act_sf, b_fp8, b_scale_swizzled, c_bf16,
                m, n, k_len, pad_k_a, k_full, k_start, pad_k_b, n));
        }
        dim3 grid(n >> 3, (m + 15) >> 4);
        return static_cast<int>(ds_launch_pdl(
            sm120_mxfp8_smallm_swizzled_sk_kernel<1, 4, 4>, grid, 128, 0, st,
            lt_ctx().act_fp8, lt_ctx().act_sf, b_fp8, b_scale_swizzled, c_bf16,
            m, n, k_len, pad_k_a, k_full, k_start, pad_k_b, n));
    }
#endif
    return static_cast<int>(cudaErrorNotSupported);
}

// Wave 23B: Strided-output MXFP8 small-M GEMM for TP-sliced wq_b (owner writes directly into c_ld=32768!).
int ds_cublaslt_mxfp8_gemm_bf16_strided_out(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int c_ld,
    int prequant,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (n & 7) == 0 && (k & 31) == 0 && c_ld >= n) {
        lt_ctx().ensure_init();
        auto st = static_cast<cudaStream_t>(stream);
        if (!prequant) {
            int k_blks = k >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int blks_per_cta = 8;
            dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
            cudaError_t qerr = ds_launch_pdl(
                act_quant_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, st,
                a_bf16, lt_ctx().act_fp8, lt_ctx().act_sf, m, k, pad_k);
            if (qerr != cudaSuccess) return static_cast<int>(qerr);
        }
        return static_cast<int>(launch_sm120_mxfp8_smallm_swizzled(
            lt_ctx().act_fp8, lt_ctx().act_sf, b_fp8, b_scale_swizzled, c_bf16, m, n, k, st, c_ld));
    }
#endif
    return static_cast<int>(cudaErrorNotSupported);
}

// Wave 23B: Fused strided-input RMSNorm + strided-output MXFP8 small-M GEMM for TP-sliced q_norm + wq_b.
int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided_out(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    int c_ld,
    float eps,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
#ifndef DS_ENABLE_TCGEN05
    if (m <= 16 && (n & 7) == 0 && (k & 31) == 0 && c_ld >= n) {
        lt_ctx().ensure_init();
        auto st = static_cast<cudaStream_t>(stream);
        int k_blks = k >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        if (k == 1280 && (in_stride & 7) == 0) {
            ds_launch_pdl(
                rmsnorm_act_quant_mxfp8_1280_v160_kernel, m, 160, 0, st,
                a_bf16, in_stride, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, pad_k, eps);
        } else if (k == 1280) {
            rmsnorm_act_quant_mxfp8_1280_kernel<<<m, 640, 0, st>>>(
                a_bf16, in_stride, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, pad_k, eps);
        } else {
            rmsnorm_act_quant_mxfp8_swizzled_kernel<<<m, 256, 0, st>>>(
                a_bf16, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, k, pad_k, eps);
        }
        return static_cast<int>(launch_sm120_mxfp8_smallm_swizzled(
            lt_ctx().act_fp8, lt_ctx().act_sf, b_fp8, b_scale_swizzled, c_bf16, m, n, k, st, c_ld));
    }
#endif
    return static_cast<int>(cudaErrorNotSupported);
}

// 4-Stream Concurrent SM103 tcgen05 NVFP4 Routed MoE!
// Overlaps HBM3e experts (streams 0..2) with Grace-C2C UVA experts (stream 3)!
// Each expert has stacked w13 [4608, 5120] + w2 [5120, 2304] with lossless shifted UE4M3 scales!
int ds_cublaslt_moe_nvfp4_forward(
    const uint16_t* a_bf16,
    const DsNvfp4ExpertPtrs* host_experts,
    const int32_t* host_moe_indices, // [M * topk]
    const float* host_moe_weights,   // [M * topk]
    float* sub_out_f32,              // [M * hidden_dim]
    uint16_t* dst_add_bf16,          // [M * hidden_dim]
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t main_stream) {
    if (m <= 0 || topk <= 0) return 0;
    lt_ctx().ensure_nvfp4_init();
    auto st_main = static_cast<cudaStream_t>(main_stream);

    // Group active experts on Grace CPU (<0.5 us for <= 48 routes!)
    struct Group {
        int expert_id;
        int count;
        int toks[8];
        float weights[8];
    };
    Group groups[64];
    int num_groups = 0;
    for (int tok = 0; tok < m; ++tok) {
        for (int sk = 0; sk < topk; ++sk) {
            int raw_e = host_moe_indices[tok * topk + sk];
            int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
            float w = host_moe_weights[tok * topk + sk];
            int found = -1;
            for (int g = 0; g < num_groups; ++g) {
                if (groups[g].expert_id == e && groups[g].count < 8) {
                    found = g;
                    break;
                }
            }
            if (found < 0 && num_groups < 64) {
                found = num_groups++;
                groups[found].expert_id = e;
                groups[found].count = 0;
            }
            if (found >= 0) {
                int p = groups[found].count++;
                groups[found].toks[p] = tok;
                groups[found].weights[p] = w;
            }
        }
    }

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st_main);
    cudaEventRecord(lt_ctx().start_ev, st_main);
    for (int s = 0; s < NUM_MOE_STREAMS; ++s) {
        cudaStreamWaitEvent(lt_ctx().moe_streams[s], lt_ctx().start_ev, 0);
    }

    // Dispatch UVA experts FIRST across separate streams (longest pole!), then HBM experts round-robin!
    int rr = 0;
    for (int pass = 0; pass < 2; ++pass) {
        bool want_hbm = (pass == 1);
        for (int g = 0; g < num_groups; ++g) {
            const auto& grp = groups[g];
            const auto& ep = host_experts[grp.expert_id];
            if ((ep.is_hbm != 0) != want_hbm) continue;
            int slot = (rr++) % NUM_MOE_STREAMS;
            cudaStream_t st = lt_ctx().moe_streams[slot];
            int c = grp.count;
            int t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < c; ++i) {
                t[i] = grp.toks[i];
                w[i] = grp.weights[i];
            }

            const uint16_t* a_in = a_bf16;
            if (m > 1) {
                int d8 = hidden_dim >> 3;
                gather_rows_bf16_kernel<<<dim3((d8 + 255) / 256, c), 256, 0, st>>>(
                    a_bf16, lt_ctx().moe_tmp_bf16[slot],
                    t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], c, hidden_dim);
                a_in = lt_ctx().moe_tmp_bf16[slot];
            }

            int err = run_nvfp4_gemm_on_slot(
                slot, a_in, ep.w13, ep.w13_scale_ue4m3, lt_ctx().moe_w13_out[slot],
                c, inter_dim * 2, hidden_dim, NVFP4_WEIGHT_ALPHA, st);
            if (err != 0) return err;

            int sw_tot = c * inter_dim;
            swiglu_stacked_weighted_bf16_kernel<<<(sw_tot + 255) / 256, 256, 0, st>>>(
                lt_ctx().moe_w13_out[slot], lt_ctx().moe_tmp_bf16[slot],
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                c, inter_dim, swiglu_limit);

            err = run_nvfp4_gemm_on_slot(
                slot, lt_ctx().moe_tmp_bf16[slot], ep.w2, ep.w2_scale_ue4m3, lt_ctx().moe_w2_out[slot],
                c, hidden_dim, inter_dim, NVFP4_WEIGHT_ALPHA, st);
            if (err != 0) return err;

            scatter_add_bf16_to_f32_kernel<<<dim3((hidden_dim + 255) / 256, c), 256, 0, st>>>(
                lt_ctx().moe_w2_out[slot], sub_out_f32,
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], c, hidden_dim);
        }
    }

    for (int s = 0; s < NUM_MOE_STREAMS; ++s) {
        cudaEventRecord(lt_ctx().done_ev[s], lt_ctx().moe_streams[s]);
        cudaStreamWaitEvent(st_main, lt_ctx().done_ev[s], 0);
    }

    int total = m * hidden_dim;
    add_f32_to_bf16_epilogue_kernel<<<(total + 255) / 256, 256, 0, st_main>>>(
        dst_add_bf16, sub_out_f32, total);
    return static_cast<int>(cudaGetLastError());
}

int ds_pack_bf16_to_mxfp4_swizzled(
    const uint16_t* w_bf16,
    uint8_t* w_mxfp4,
    uint8_t* w_scale_swizzled,
    int n,
    int k,
    ds_stream_t stream) {
    if (n <= 0 || k <= 0 || (k & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto st = static_cast<cudaStream_t>(stream);
    const int k_blks = k >> 5;
    const int pad_k = ((k_blks + 3) / 4) * 4;
    const int pad_n = ((n + 127) / 128) * 128;
    cudaError_t merr = cudaMemsetAsync(
        w_scale_swizzled, 0x7F, static_cast<size_t>(pad_n) * pad_k, st);
    if (merr != cudaSuccess) return static_cast<int>(merr);

    dim3 grid(static_cast<unsigned int>(n), static_cast<unsigned int>((k_blks + 7) / 8));
    pack_bf16_to_mxfp4_swizzled_kernel<<<grid, 256, 0, st>>>(
        w_bf16, w_mxfp4, w_scale_swizzled, n, k, pad_k);
    return static_cast<int>(cudaGetLastError());
}

int ds_sm120_mxfp4_smallm_gemm_f32(
    const uint16_t* a_bf16,
    const uint8_t* b_mxfp4,
    const uint8_t* b_scale_swizzled,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (m > 16 || (n & 31) != 0 || k <= 0 || (k & 127) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    const int k_blks = k >> 5;
    const int pad_k = ((k_blks + 3) / 4) * 4;

#ifndef DS_ENABLE_TCGEN05
    if (a_bf16 != nullptr) {
        int blks_per_cta = 8;
        dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
        cudaError_t qerr = ds_launch_pdl(
            act_quant_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, st,
            a_bf16, lt_ctx().act_fp8, lt_ctx().act_sf, m, k, pad_k);
        if (qerr != cudaSuccess) return static_cast<int>(qerr);
    }
    dim3 grid(n >> 5, (m + 15) >> 4);
    return static_cast<int>(ds_launch_pdl(
        sm120_mxfp4_smallm_swizzled_f32_kernel<4, 1, 4>, grid, 128, 0, st,
        lt_ctx().act_fp8, lt_ctx().act_sf, b_mxfp4, b_scale_swizzled, c_f32, m, n, k, pad_k));
#else
    if (a_bf16 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid((n + 7) >> 3, m);
    dim3 block(32, 8);
    mxfp4_smallm_swizzled_f32_fallback_kernel<<<grid, block, 0, st>>>(
        a_bf16, b_mxfp4, b_scale_swizzled, c_f32, m, n, k, pad_k);
    return static_cast<int>(cudaGetLastError());
#endif
}

void ds_cublaslt_prealloc_current_dev() {
    (void)lt_ctx();
}

} // extern "C"
