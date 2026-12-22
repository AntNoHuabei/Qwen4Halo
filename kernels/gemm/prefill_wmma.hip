#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    return (uint32_t)f32_to_bf16_rn(a) | ((uint32_t)f32_to_bf16_rn(b) << 16);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float half_wave_reduce_sum(float val) {
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float dot_q4x8_f4x2(uint32_t p, float4 x0, float4 x1) {
    float a0 = (float)(p & 0xFu) * x0.x;
    float a1 = (float)((p >> 4) & 0xFu) * x0.y;
    a0 = fmaf((float)((p >> 8)  & 0xFu), x0.z, a0);
    a1 = fmaf((float)((p >> 12) & 0xFu), x0.w, a1);
    a0 = fmaf((float)((p >> 16) & 0xFu), x1.x, a0);
    a1 = fmaf((float)((p >> 20) & 0xFu), x1.y, a1);
    a0 = fmaf((float)((p >> 24) & 0xFu), x1.z, a0);
    a1 = fmaf((float)((p >> 28) & 0xFu), x1.w, a1);
    float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    return fmaf(-8.0f, sx, a0 + a1);
}

__device__ __forceinline__ uint4 load_x_f32_to_bf16x8(
    const float* __restrict__ x,
    uint32_t row,
    uint32_t batch,
    uint32_t k,
    uint32_t col
) {
    if (row < batch) {
        const float4* p = reinterpret_cast<const float4*>(x + (uint64_t)row * k + col);
        float4 v0 = p[0];
        float4 v1 = p[1];
        return make_uint4(
            pack_bf16x2(v0.x, v0.y),
            pack_bf16x2(v0.z, v0.w),
            pack_bf16x2(v1.x, v1.y),
            pack_bf16x2(v1.z, v1.w)
        );
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint4 load_wq4_to_bf16x8(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    uint32_t row,
    uint32_t m,
    uint32_t k,
    uint32_t col
) {
    if (row < m) {
        uint32_t p = *reinterpret_cast<const uint32_t*>(
            w_qs + (uint64_t)row * (k >> 1) + (col >> 1)
        );
        float sc = w_scales[(uint64_t)row * (k >> 6) + (col >> 6)];
        float f0 = ((float)(p & 0xFu) - 8.0f) * sc;
        float f1 = ((float)((p >> 4) & 0xFu) - 8.0f) * sc;
        float f2 = ((float)((p >> 8) & 0xFu) - 8.0f) * sc;
        float f3 = ((float)((p >> 12) & 0xFu) - 8.0f) * sc;
        float f4 = ((float)((p >> 16) & 0xFu) - 8.0f) * sc;
        float f5 = ((float)((p >> 20) & 0xFu) - 8.0f) * sc;
        float f6 = ((float)((p >> 24) & 0xFu) - 8.0f) * sc;
        float f7 = ((float)((p >> 28) & 0xFu) - 8.0f) * sc;
        return make_uint4(
            pack_bf16x2(f0, f1),
            pack_bf16x2(f2, f3),
            pack_bf16x2(f4, f5),
            pack_bf16x2(f6, f7)
        );
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

// ============================================================================
// [1] RDNA 3.5 Hardware WMMA 16x16x16 Q4_G64 Prefill GEMM:
//     Y[B, M] = X[B, K] * dequant(W_q4[M, K])^T
// Block tile: 64 x 64 (B x M), K tile = 32, 256 threads (4x2 Wave32 grid).
// Double-buffered LDS = 20 KB (>=3 blocks/WGP residency on gfx1151).
// Requires K % 64 == 0 (all Qwen4-35B-A3B text linear dims satisfy K % 64 == 0).
// Grid: ((M + 63) / 64, (B + 63) / 64, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_gemm_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 16 rows of X each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols of W each

    uint32_t block_m = blockIdx.y * 64u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ uint16_t s_a[2][64][40];
    __shared__ uint16_t s_b[2][64][40];

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t ld_row = tid >> 2;         // 0..63
    uint32_t ld_col = (tid & 3u) << 3;  // 0, 8, 16, 24

    // Prologue: load kt = 0 into buffer 0
    {
        uint4 a0 = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, ld_col);
        uint4 b0 = load_wq4_to_bf16x8(w_qs, w_scales, block_n + ld_row, m, k, ld_col);
        *reinterpret_cast<uint4*>(&s_a[0][ld_row][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_b[0][ld_row][ld_col]) = b0;
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 32u) {
        uint32_t next_kt = kt + 32u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, next_kt + ld_col);
            pb = load_wq4_to_bf16x8(w_qs, w_scales, block_n + ld_row, m, k, next_kt + ld_col);
        }

        union Frag16 {
            short16 vec;
            uint4 u[2];
        };

        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 32u; k_sub += 16u) {
            Frag16 af0, bf0, bf1;
            const uint4* sa0 = reinterpret_cast<const uint4*>(&s_a[buf][a_r0][k_sub]);
            const uint4* sb0 = reinterpret_cast<const uint4*>(&s_b[buf][b_r0][k_sub]);
            const uint4* sb1 = reinterpret_cast<const uint4*>(&s_b[buf][b_r1][k_sub]);
            af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
            bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
            bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];

            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, c1);
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row][ld_col]) = pa;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_row][ld_col]) = pb;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t col0 = block_n + wave_n * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    uint32_t row_base = block_m + wave_m * 16u + (lane >> 4);

    if (col0 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col0] = c0[i];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col1] = c1[i];
        }
    }
}

// ============================================================================
// [2] RDNA 3.5 Hardware WMMA 16x16x16 BF16-Weight Prefill GEMM:
//     Y[B, M] = X_f32[B, K] * W_bf16[M, K]^T
// Grid: ((M + 63) / 64, (B + 63) / 64, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_gemm_bf16_f32in_f32out(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;

    uint32_t block_m = blockIdx.y * 64u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ uint16_t s_a[2][64][40];
    __shared__ uint16_t s_b[2][64][40];

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t ld_row = tid >> 2;
    uint32_t ld_col = (tid & 3u) << 3;

    auto load_w_bf16_u4 = [&](uint32_t row, uint32_t col) -> uint4 {
        if (row < m) {
            return *reinterpret_cast<const uint4*>(w_bf16 + (uint64_t)row * k + col);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    {
        uint4 a0 = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, ld_col);
        uint4 b0 = load_w_bf16_u4(block_n + ld_row, ld_col);
        *reinterpret_cast<uint4*>(&s_a[0][ld_row][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_b[0][ld_row][ld_col]) = b0;
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 32u) {
        uint32_t next_kt = kt + 32u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, next_kt + ld_col);
            pb = load_w_bf16_u4(block_n + ld_row, next_kt + ld_col);
        }

        union Frag16 {
            short16 vec;
            uint4 u[2];
        };

        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 32u; k_sub += 16u) {
            Frag16 af0, bf0, bf1;
            const uint4* sa0 = reinterpret_cast<const uint4*>(&s_a[buf][a_r0][k_sub]);
            const uint4* sb0 = reinterpret_cast<const uint4*>(&s_b[buf][b_r0][k_sub]);
            const uint4* sb1 = reinterpret_cast<const uint4*>(&s_b[buf][b_r1][k_sub]);
            af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
            bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
            bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];

            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, c1);
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row][ld_col]) = pa;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_row][ld_col]) = pb;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t col0 = block_n + wave_n * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    uint32_t row_base = block_m + wave_m * 16u + (lane >> 4);

    if (col0 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col0] = c0[i];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col1] = c1[i];
        }
    }
}

// ============================================================================
// [3] Batch-256 Grouped MoE: Expert Grouping (Zero-Atomic Shared-Memory Scan)
// Grid: (1, 1, 1), Block: (256, 1, 1). Requires batch * top_k <= 2048, num_experts <= 256.
// ============================================================================
extern "C" __global__ void moe_build_expert_groups_f32(
    const int32_t* __restrict__ topk_idx,   // [B, top_k]
    const float* __restrict__ topk_w,       // [B, top_k]
    uint32_t* __restrict__ exp_counts,      // [num_experts]
    uint32_t* __restrict__ exp_tokens,      // [num_experts, max_b]
    uint32_t* __restrict__ exp_slots,       // [num_experts, max_b]
    float* __restrict__ exp_weights,        // [num_experts, max_b]
    uint32_t batch,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t max_b
) {
    __shared__ int32_t s_idx[2048];
    __shared__ float s_w[2048];

    uint32_t tid = threadIdx.x;
    uint32_t total = batch * top_k;
    for (uint32_t i = tid; i < total; i += blockDim.x) {
        s_idx[i] = topk_idx[i];
        s_w[i] = topk_w[i];
    }
    __syncthreads();

    if (tid >= num_experts) return;
    int32_t e = (int32_t)tid;
    uint32_t cnt = 0u;
    uint32_t base = tid * max_b;
    for (uint32_t i = 0u; i < total; ++i) {
        if (s_idx[i] == e) {
            exp_tokens[base + cnt] = i / top_k;
            exp_slots[base + cnt] = i % top_k;
            exp_weights[base + cnt] = s_w[i];
            cnt++;
        }
    }
    exp_counts[tid] = cnt;
}

// ============================================================================
// [4] Grouped MoE Gate+Up+SwiGLU for Q4_G64 (Register-Hoisted Infinite Weight Reuse!)
// For hidden == 2048 (num_u4 == 64), each lane hoists its 2x uint4 wg & 2x uint4 wu ONCE
// into registers and reuses them across ALL `cnt` tokens routed to this expert!
// Grid: ((inter_dim + 3) / 4, num_experts, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_gate_up_swiglu_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,            // [B, hidden]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t col = blockIdx.x * 4u + wave_in_block;
    if (col >= inter_dim) return;

    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    uint32_t num_u4 = hidden >> 5;
    uint32_t e_base = expert * max_b;

    if (num_u4 == 64u) {
        uint32_t i0 = lane;
        uint32_t i1 = lane + 32u;
        uint4 wg0 = wg_u4[i0], wg1 = wg_u4[i1];
        uint4 wu0 = wu_u4[i0], wu1 = wu_u4[i1];
        float sg0 = sg_row[i0 >> 1], sg1 = sg_row[i1 >> 1];
        float su0 = su_row[i0 >> 1], su1 = su_row[i1 >> 1];
        uint32_t o0 = i0 * 8u;
        uint32_t o1 = i1 * 8u;

        for (uint32_t t = 0u; t < cnt; ++t) {
            uint32_t tk = exp_tokens[e_base + t];
            const float4* xf = reinterpret_cast<const float4*>(x + (uint64_t)tk * hidden);

            float g = 0.0f, u = 0.0f;
            {
                float4 a0 = xf[o0 + 0u], a1 = xf[o0 + 1u], a2 = xf[o0 + 2u], a3 = xf[o0 + 3u];
                float4 a4 = xf[o0 + 4u], a5 = xf[o0 + 5u], a6 = xf[o0 + 6u], a7 = xf[o0 + 7u];
                g = fmaf(dot_q4x8_f4x2(wg0.x, a0, a1) + dot_q4x8_f4x2(wg0.y, a2, a3)
                       + dot_q4x8_f4x2(wg0.z, a4, a5) + dot_q4x8_f4x2(wg0.w, a6, a7), sg0, g);
                u = fmaf(dot_q4x8_f4x2(wu0.x, a0, a1) + dot_q4x8_f4x2(wu0.y, a2, a3)
                       + dot_q4x8_f4x2(wu0.z, a4, a5) + dot_q4x8_f4x2(wu0.w, a6, a7), su0, u);
            }
            {
                float4 a0 = xf[o1 + 0u], a1 = xf[o1 + 1u], a2 = xf[o1 + 2u], a3 = xf[o1 + 3u];
                float4 a4 = xf[o1 + 4u], a5 = xf[o1 + 5u], a6 = xf[o1 + 6u], a7 = xf[o1 + 7u];
                g = fmaf(dot_q4x8_f4x2(wg1.x, a0, a1) + dot_q4x8_f4x2(wg1.y, a2, a3)
                       + dot_q4x8_f4x2(wg1.z, a4, a5) + dot_q4x8_f4x2(wg1.w, a6, a7), sg1, g);
                u = fmaf(dot_q4x8_f4x2(wu1.x, a0, a1) + dot_q4x8_f4x2(wu1.y, a2, a3)
                       + dot_q4x8_f4x2(wu1.z, a4, a5) + dot_q4x8_f4x2(wu1.w, a6, a7), su1, u);
            }
            g = wave_reduce_sum(g);
            u = wave_reduce_sum(u);
            if (lane == 0u) {
                uint32_t sl = exp_slots[e_base + t];
                out_h[((uint64_t)tk * top_k + sl) * inter_dim + col] = silu_f32(g) * u;
            }
        }
        return;
    }

    for (uint32_t t = 0u; t < cnt; ++t) {
        uint32_t tk = exp_tokens[e_base + t];
        const float4* xf = reinterpret_cast<const float4*>(x + (uint64_t)tk * hidden);
        float g = 0.0f, u = 0.0f;
        for (uint32_t i = lane; i < num_u4; i += 32u) {
            uint4 wg = wg_u4[i], wu = wu_u4[i];
            float sg = sg_row[i >> 1], su = su_row[i >> 1];
            uint32_t o = i * 8u;
            g = fmaf(dot_q4x8_f4x2(wg.x, xf[o], xf[o+1]) + dot_q4x8_f4x2(wg.y, xf[o+2], xf[o+3])
                   + dot_q4x8_f4x2(wg.z, xf[o+4], xf[o+5]) + dot_q4x8_f4x2(wg.w, xf[o+6], xf[o+7]), sg, g);
            u = fmaf(dot_q4x8_f4x2(wu.x, xf[o], xf[o+1]) + dot_q4x8_f4x2(wu.y, xf[o+2], xf[o+3])
                   + dot_q4x8_f4x2(wu.z, xf[o+4], xf[o+5]) + dot_q4x8_f4x2(wu.w, xf[o+6], xf[o+7]), su, u);
        }
        g = wave_reduce_sum(g);
        u = wave_reduce_sum(u);
        if (lane == 0u) {
            uint32_t sl = exp_slots[e_base + t];
            out_h[((uint64_t)tk * top_k + sl) * inter_dim + col] = silu_f32(g) * u;
        }
    }
}

// ============================================================================
// [5] Grouped MoE Down + Weighted Scatter-Add for Q4_G64 (Register-Hoisted Infinite Reuse!)
// For inter_dim == 512 (num_u4 == 16), each half-wave lane hoists its SINGLE uint4 wv ONCE
// into registers and reuses it across ALL `cnt` tokens routed to this expert!
// Caller MUST zero out_y[batch * hidden] before launching!
// Grid: ((hidden + 15) / 16, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_down_accum_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,            // [B, top_k, inter_dim]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out_y,              // [B, hidden] (pre-zeroed)
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    if (row >= hidden) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
    );
    const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
    uint32_t num_u4 = inter_dim >> 5;
    uint32_t e_base = expert * max_b;

    if (num_u4 == 16u) {
        uint4 wv = w_u4[sub_lane];
        float sc = s_row[sub_lane >> 1];
        uint32_t o = sub_lane * 8u;

        for (uint32_t t = 0u; t < cnt; ++t) {
            uint32_t tk = exp_tokens[e_base + t];
            uint32_t sl = exp_slots[e_base + t];
            const float4* hf = reinterpret_cast<const float4*>(h + ((uint64_t)tk * top_k + sl) * inter_dim);
            float sub = dot_q4x8_f4x2(wv.x, hf[o], hf[o+1]) + dot_q4x8_f4x2(wv.y, hf[o+2], hf[o+3])
                      + dot_q4x8_f4x2(wv.z, hf[o+4], hf[o+5]) + dot_q4x8_f4x2(wv.w, hf[o+6], hf[o+7]);
            float a = half_wave_reduce_sum(sub * sc);
            if (sub_lane == 0u) {
                atomicAdd(&out_y[(uint64_t)tk * hidden + row], exp_weights[e_base + t] * a);
            }
        }
        return;
    }

    for (uint32_t t = 0u; t < cnt; ++t) {
        uint32_t tk = exp_tokens[e_base + t];
        uint32_t sl = exp_slots[e_base + t];
        const float4* hf = reinterpret_cast<const float4*>(h + ((uint64_t)tk * top_k + sl) * inter_dim);
        float a = 0.0f;
        for (uint32_t i = sub_lane; i < num_u4; i += 16u) {
            uint4 wv = w_u4[i];
            float sc = s_row[i >> 1];
            uint32_t o = i * 8u;
            a = fmaf(dot_q4x8_f4x2(wv.x, hf[o], hf[o+1]) + dot_q4x8_f4x2(wv.y, hf[o+2], hf[o+3])
                   + dot_q4x8_f4x2(wv.z, hf[o+4], hf[o+5]) + dot_q4x8_f4x2(wv.w, hf[o+6], hf[o+7]), sc, a);
        }
        a = half_wave_reduce_sum(a);
        if (sub_lane == 0u) {
            atomicAdd(&out_y[(uint64_t)tk * hidden + row], exp_weights[e_base + t] * a);
        }
    }
}

// ============================================================================
// [6] High-Occupancy 128-thread Batch-B Gated DeltaNet + Sigmoid-Gated RMSNorm
// Keeps 64 KB state_s hot in L2 across all B tokens (up to B=64)!
// Grid: (num_v_heads, 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ void gated_deltanet_rmsnorm_batch128_f32(
    const float* __restrict__ mixed_qkv,   // [B, 2*key_dim + val_dim]
    const float* __restrict__ decay_all,   // [B, num_v_heads]
    const float* __restrict__ beta_all,    // [B, num_v_heads]
    const float* __restrict__ gate_z,      // [B, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ out_normed,        // [B, num_v_heads, 128]
    uint32_t batch,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t j = threadIdx.x; // 0..127
    uint32_t lane = j & 31u;
    uint32_t wave = j >> 5;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wq[4];
    __shared__ float s_wk[4];

    float* s_head = state_s + (uint64_t)vh * 128u * 128u;
    float nw = bf16_to_f32(norm_w[j]);
    float q_scale = rsqrtf(128.0f);

    for (uint32_t b = 0u; b < batch; ++b) {
        const float* qkv_b = mixed_qkv + (uint64_t)b * qkv_stride;
        float qv = qkv_b[(uint64_t)kh * 128u + j];
        float kv = qkv_b[key_dim + (uint64_t)kh * 128u + j];

        float rq = wave_reduce_sum(qv * qv);
        float rk = wave_reduce_sum(kv * kv);
        if (lane == 0u) { s_wq[wave] = rq; s_wk[wave] = rk; }
        __syncthreads();

        s_q[j] = qv * rsqrtf(s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + eps) * q_scale;
        s_k[j] = kv * rsqrtf(s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + eps);
        __syncthreads();

        float decay = decay_all[(uint64_t)b * num_v_heads + vh];
        float beta  = beta_all[(uint64_t)b * num_v_heads + vh];
        float vj    = qkv_b[key_dim * 2u + (uint64_t)vh * 128u + j];

        float vp = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0u; i < 128u; ++i) {
            vp = fmaf(s_head[i * 128u + j] * decay, s_k[i], vp);
        }
        float delta = beta * (vj - vp);

        float out_j = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0u; i < 128u; ++i) {
            uint32_t idx = i * 128u + j;
            float sn = fmaf(s_k[i], delta, s_head[idx] * decay);
            s_head[idx] = sn;
            out_j = fmaf(sn, s_q[i], out_j);
        }

        float sq = wave_reduce_sum(out_j * out_j);
        if (lane == 0u) s_wq[wave] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3]) * (1.0f / 128.0f) + eps);
        float zj = gate_z[(uint64_t)b * val_dim + (uint64_t)vh * 128u + j];
        out_normed[(uint64_t)b * val_dim + (uint64_t)vh * 128u + j] =
            out_j * inv_rms * nw * sigmoid_f32(zj);
        __syncthreads();
    }
}

// ============================================================================
// [7] Epilogue helpers for Batch-64 WMMA HC & Shared Expert
// ============================================================================
extern "C" __global__ void hc_gated_mean_batch_f32(
    const float* __restrict__ h_norm,    // [B, hc_count, hidden]
    const float* __restrict__ up_logits, // [B, hc_count, hidden]
    float* __restrict__ mixed_out,       // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= hidden || b >= batch) return;
    uint64_t base = (uint64_t)b * hc_count * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint64_t idx = base + (uint64_t)s * hidden + d;
        acc = fmaf(sigmoid_f32(up_logits[idx]), h_norm[idx], acc);
    }
    mixed_out[(uint64_t)b * hidden + d] = acc / (float)hc_count;
}

extern "C" __global__ void swiglu_mul_batch_f32(
    float* __restrict__ gate,      // [N] -> silu(gate) * up
    const float* __restrict__ up,  // [N]
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }
}

extern "C" __global__ void add_gated_residual_batch_f32(
    float* __restrict__ dst,               // [B, hidden]
    const float* __restrict__ src,         // [B, hidden]
    const float* __restrict__ gate_scalar, // [B]
    uint32_t batch,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= hidden || b >= batch) return;
    float g = sigmoid_f32(gate_scalar[b]);
    uint64_t idx = (uint64_t)b * hidden + d;
    dst[idx] = fmaf(g, src[idx], dst[idx]);
}

extern "C" __global__ void zero_f32(float* __restrict__ dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}
