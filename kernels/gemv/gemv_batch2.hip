#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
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

__device__ __forceinline__ float quarter_wave_reduce_sum(float val) {
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float dot_i8x4_f4(uint32_t packed_i8, float4 x) {
    int8_t b0 = (int8_t)(packed_i8 & 0xFFu);
    int8_t b1 = (int8_t)((packed_i8 >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((packed_i8 >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((packed_i8 >> 24) & 0xFFu);
    float acc = (float)b0 * x.x;
    acc = fmaf((float)b1, x.y, acc);
    acc = fmaf((float)b2, x.z, acc);
    acc = fmaf((float)b3, x.w, acc);
    return acc;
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

// Batch-2 weight-sharing Q4_G64 GEMV: reads each weight ONCE for both tokens!
// x: [2, K], y: [2, M].
extern "C" __global__ void gemv2_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (k >> 1));
    const float* s_row = w_scales + (uint64_t)row * (k >> 6);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    uint32_t num_u4 = k >> 5;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];

        float s0 = dot_q4x8_f4x2(wv.x, x0_f4[i * 8u + 0u], x0_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x0_f4[i * 8u + 2u], x0_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x0_f4[i * 8u + 4u], x0_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x0_f4[i * 8u + 6u], x0_f4[i * 8u + 7u]);
        float s1 = dot_q4x8_f4x2(wv.x, x1_f4[i * 8u + 0u], x1_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x1_f4[i * 8u + 2u], x1_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x1_f4[i * 8u + 4u], x1_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x1_f4[i * 8u + 6u], x1_f4[i * 8u + 7u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }

    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y[row] = acc0;
        y[m + row] = acc1;
    }
}



// Batch-2 weight-sharing BF16 GEMV: reads each BF16 weight ONCE for both tokens!
extern "C" __global__ void gemv2_bf16_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16 + (uint64_t)row * k);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);
    uint32_t k_u4 = k >> 3;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t i = lane; i < k_u4; i += 32u) {
        uint4 wp = w_u4[i];
        float w0 = bf16_to_f32((uint16_t)(wp.x & 0xFFFFu));
        float w1 = bf16_to_f32((uint16_t)(wp.x >> 16));
        float w2 = bf16_to_f32((uint16_t)(wp.y & 0xFFFFu));
        float w3 = bf16_to_f32((uint16_t)(wp.y >> 16));
        float w4 = bf16_to_f32((uint16_t)(wp.z & 0xFFFFu));
        float w5 = bf16_to_f32((uint16_t)(wp.z >> 16));
        float w6 = bf16_to_f32((uint16_t)(wp.w & 0xFFFFu));
        float w7 = bf16_to_f32((uint16_t)(wp.w >> 16));

        float4 a0 = x0_f4[i * 2u], a1 = x0_f4[i * 2u + 1u];
        acc0 = fmaf(w0, a0.x, acc0); acc0 = fmaf(w1, a0.y, acc0);
        acc0 = fmaf(w2, a0.z, acc0); acc0 = fmaf(w3, a0.w, acc0);
        acc0 = fmaf(w4, a1.x, acc0); acc0 = fmaf(w5, a1.y, acc0);
        acc0 = fmaf(w6, a1.z, acc0); acc0 = fmaf(w7, a1.w, acc0);

        float4 b0 = x1_f4[i * 2u], b1 = x1_f4[i * 2u + 1u];
        acc1 = fmaf(w0, b0.x, acc1); acc1 = fmaf(w1, b0.y, acc1);
        acc1 = fmaf(w2, b0.z, acc1); acc1 = fmaf(w3, b0.w, acc1);
        acc1 = fmaf(w4, b1.x, acc1); acc1 = fmaf(w5, b1.y, acc1);
        acc1 = fmaf(w6, b1.z, acc1); acc1 = fmaf(w7, b1.w, acc1);
    }

    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y[row] = acc0;
        y[m + row] = acc1;
    }
}



// Batch-2 weight-sharing HC Down + SiLU(x * inv_scale) for Q4_G64.
extern "C" __global__ void gemv2_q4g64_silu_scale_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k,
    float inv_scale
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (k >> 1));
    const float* s_row = w_scales + (uint64_t)row * (k >> 6);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    uint32_t num_u4 = k >> 5;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_q4x8_f4x2(wv.x, x0_f4[i * 8u + 0u], x0_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x0_f4[i * 8u + 2u], x0_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x0_f4[i * 8u + 4u], x0_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x0_f4[i * 8u + 6u], x0_f4[i * 8u + 7u]);
        float s1 = dot_q4x8_f4x2(wv.x, x1_f4[i * 8u + 0u], x1_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x1_f4[i * 8u + 2u], x1_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x1_f4[i * 8u + 4u], x1_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x1_f4[i * 8u + 6u], x1_f4[i * 8u + 7u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }

    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        float v0 = acc0 * inv_scale;
        float v1 = acc1 * inv_scale;
        y[row] = v0 / (1.0f + expf(-v0));
        y[m + row] = v1 / (1.0f + expf(-v1));
    }
}

// Batch-2 weight-sharing HC Up + Gated Mean for Q4_G64 (8-lane quarter-waves).
// lowrank_x: [2, lowrank], h_norm: [2, hc_count, hidden], mixed_out: [2, hidden].
extern "C" __global__ void hc_up_gated_mean2_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t q_lane = threadIdx.x & 7u;
    uint32_t q_id = threadIdx.x >> 3;
    uint32_t d = blockIdx.x * 32u + q_id;
    if (d >= hidden) return;

    uint64_t row_q_bytes = lowrank >> 1;
    uint64_t row_s_elems = lowrank >> 6;
    uint32_t num_u4 = lowrank >> 5;
    const float4* x0_f4 = reinterpret_cast<const float4*>(lowrank_x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(lowrank_x + lowrank);
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float mixed0 = 0.0f;
    float mixed1 = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * row_q_bytes);
        const float* s_row = w_scales + row * row_s_elems;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t i = q_lane; i < num_u4; i += 8u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            float s0 = dot_q4x8_f4x2(wv.x, x0_f4[i * 8u + 0u], x0_f4[i * 8u + 1u])
                     + dot_q4x8_f4x2(wv.y, x0_f4[i * 8u + 2u], x0_f4[i * 8u + 3u])
                     + dot_q4x8_f4x2(wv.z, x0_f4[i * 8u + 4u], x0_f4[i * 8u + 5u])
                     + dot_q4x8_f4x2(wv.w, x0_f4[i * 8u + 6u], x0_f4[i * 8u + 7u]);
            float s1 = dot_q4x8_f4x2(wv.x, x1_f4[i * 8u + 0u], x1_f4[i * 8u + 1u])
                     + dot_q4x8_f4x2(wv.y, x1_f4[i * 8u + 2u], x1_f4[i * 8u + 3u])
                     + dot_q4x8_f4x2(wv.z, x1_f4[i * 8u + 4u], x1_f4[i * 8u + 5u])
                     + dot_q4x8_f4x2(wv.w, x1_f4[i * 8u + 6u], x1_f4[i * 8u + 7u]);
            acc0 = fmaf(s0, scale, acc0);
            acc1 = fmaf(s1, scale, acc1);
        }
        acc0 = quarter_wave_reduce_sum(acc0);
        acc1 = quarter_wave_reduce_sum(acc1);
        if (q_lane == 0u) {
            mixed0 = fmaf(1.0f / (1.0f + expf(-acc0)), h_norm[row], mixed0);
            mixed1 = fmaf(1.0f / (1.0f + expf(-acc1)), h_norm[hc_stride + row], mixed1);
        }
    }

    if (q_lane == 0u) {
        mixed_out[d] = mixed0 / (float)hc_count;
        mixed_out[hidden + d] = mixed1 / (float)hc_count;
    }
}

// Batch-2 weight-sharing Shared Expert Gate+Up+SwiGLU for Q4_G64.
extern "C" __global__ void shared_gate_up_swiglu2_q4g64_f32(
    const uint8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,   // [2, hidden]
    float* __restrict__ out,       // [2, inter_dim]
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= inter_dim) return;

    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_qs + (uint64_t)row * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_qs + (uint64_t)row * row_q_bytes);
    const float* sg_row = wg_scales + (uint64_t)row * row_s_elems;
    const float* su_row = wu_scales + (uint64_t)row * row_s_elems;
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + hidden);

    uint32_t num_u4 = hidden >> 5;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];

        {
            float4 a0 = x0_f4[i * 8u + 0u], a1 = x0_f4[i * 8u + 1u];
            float4 a2 = x0_f4[i * 8u + 2u], a3 = x0_f4[i * 8u + 3u];
            float4 a4 = x0_f4[i * 8u + 4u], a5 = x0_f4[i * 8u + 5u];
            float4 a6 = x0_f4[i * 8u + 6u], a7 = x0_f4[i * 8u + 7u];
            g0 = fmaf(dot_q4x8_f4x2(wg.x, a0, a1) + dot_q4x8_f4x2(wg.y, a2, a3)
                    + dot_q4x8_f4x2(wg.z, a4, a5) + dot_q4x8_f4x2(wg.w, a6, a7), sg, g0);
            u0 = fmaf(dot_q4x8_f4x2(wu.x, a0, a1) + dot_q4x8_f4x2(wu.y, a2, a3)
                    + dot_q4x8_f4x2(wu.z, a4, a5) + dot_q4x8_f4x2(wu.w, a6, a7), su, u0);
        }
        {
            float4 b0 = x1_f4[i * 8u + 0u], b1 = x1_f4[i * 8u + 1u];
            float4 b2 = x1_f4[i * 8u + 2u], b3 = x1_f4[i * 8u + 3u];
            float4 b4 = x1_f4[i * 8u + 4u], b5 = x1_f4[i * 8u + 5u];
            float4 b6 = x1_f4[i * 8u + 6u], b7 = x1_f4[i * 8u + 7u];
            g1 = fmaf(dot_q4x8_f4x2(wg.x, b0, b1) + dot_q4x8_f4x2(wg.y, b2, b3)
                    + dot_q4x8_f4x2(wg.z, b4, b5) + dot_q4x8_f4x2(wg.w, b6, b7), sg, g1);
            u1 = fmaf(dot_q4x8_f4x2(wu.x, b0, b1) + dot_q4x8_f4x2(wu.y, b2, b3)
                    + dot_q4x8_f4x2(wu.z, b4, b5) + dot_q4x8_f4x2(wu.w, b6, b7), su, u1);
        }
    }

    g0 = wave_reduce_sum(g0); u0 = wave_reduce_sum(u0);
    g1 = wave_reduce_sum(g1); u1 = wave_reduce_sum(u1);
    if (lane == 0u) {
        out[row] = (g0 / (1.0f + expf(-g0))) * u0;
        out[inter_dim + row] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

// Batch-2 weight-sharing Shared Expert Down + Gated Residual Add for Q4_G64.
extern "C" __global__ void shared_down_add_gated2_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,           // [2, inter_dim]
    const float* __restrict__ gate_scalar, // [2]
    float* __restrict__ dst,               // [2, hidden]
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    if (row >= hidden) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (inter_dim >> 1));
    const float* s_row = w_scales + (uint64_t)row * (inter_dim >> 6);
    const float4* h0_f4 = reinterpret_cast<const float4*>(h);
    const float4* h1_f4 = reinterpret_cast<const float4*>(h + inter_dim);

    uint32_t num_u4 = inter_dim >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = sub_lane; i < num_u4; i += 16u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_q4x8_f4x2(wv.x, h0_f4[i * 8u + 0u], h0_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, h0_f4[i * 8u + 2u], h0_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, h0_f4[i * 8u + 4u], h0_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, h0_f4[i * 8u + 6u], h0_f4[i * 8u + 7u]);
        float s1 = dot_q4x8_f4x2(wv.x, h1_f4[i * 8u + 0u], h1_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, h1_f4[i * 8u + 2u], h1_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, h1_f4[i * 8u + 4u], h1_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, h1_f4[i * 8u + 6u], h1_f4[i * 8u + 7u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }

    acc0 = half_wave_reduce_sum(acc0);
    acc1 = half_wave_reduce_sum(acc1);
    if (sub_lane == 0u) {
        float g0 = 1.0f / (1.0f + expf(-gate_scalar[0]));
        float g1 = 1.0f / (1.0f + expf(-gate_scalar[1]));
        dst[row] = fmaf(g0, acc0, dst[row]);
        dst[hidden + row] = fmaf(g1, acc1, dst[hidden + row]);
    }
}

// Batch-2 MoE Top-K Gate+Up+SwiGLU for Q4_G64.
// Grid: ((inter_dim + 3) / 4, top_k, 2), Block: (128, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu2_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,         // [2, hidden]
    const int32_t* __restrict__ topk_idx,// [2, top_k]
    float* __restrict__ out_h,           // [2, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;

    uint32_t col = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t slot = blockIdx.y;
    uint32_t tok = blockIdx.z; // 0 or 1
    if (col >= inter_dim || slot >= top_k || tok >= 2u) return;

    int32_t expert = topk_idx[tok * top_k + slot];
    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    const float4* x_f4 = reinterpret_cast<const float4*>(x + (uint64_t)tok * hidden);

    uint32_t num_u4 = hidden >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;
    if (num_u4 == 64u) {
        uint32_t i0 = lane, i1 = lane + 32u;
        uint4 wg0 = wg_u4[i0], wg1 = wg_u4[i1];
        uint4 wu0 = wu_u4[i0], wu1 = wu_u4[i1];
        float sg0 = sg_row[i0 >> 1], sg1 = sg_row[i1 >> 1];
        float su0 = su_row[i0 >> 1], su1 = su_row[i1 >> 1];
        {
            float4 x0 = x_f4[i0 * 8u + 0u], x1 = x_f4[i0 * 8u + 1u];
            float4 x2 = x_f4[i0 * 8u + 2u], x3 = x_f4[i0 * 8u + 3u];
            float4 x4 = x_f4[i0 * 8u + 4u], x5 = x_f4[i0 * 8u + 5u];
            float4 x6 = x_f4[i0 * 8u + 6u], x7 = x_f4[i0 * 8u + 7u];
            acc_g = fmaf(dot_q4x8_f4x2(wg0.x, x0, x1) + dot_q4x8_f4x2(wg0.y, x2, x3)
                       + dot_q4x8_f4x2(wg0.z, x4, x5) + dot_q4x8_f4x2(wg0.w, x6, x7), sg0, acc_g);
            acc_u = fmaf(dot_q4x8_f4x2(wu0.x, x0, x1) + dot_q4x8_f4x2(wu0.y, x2, x3)
                       + dot_q4x8_f4x2(wu0.z, x4, x5) + dot_q4x8_f4x2(wu0.w, x6, x7), su0, acc_u);
        }
        {
            float4 x0 = x_f4[i1 * 8u + 0u], x1 = x_f4[i1 * 8u + 1u];
            float4 x2 = x_f4[i1 * 8u + 2u], x3 = x_f4[i1 * 8u + 3u];
            float4 x4 = x_f4[i1 * 8u + 4u], x5 = x_f4[i1 * 8u + 5u];
            float4 x6 = x_f4[i1 * 8u + 6u], x7 = x_f4[i1 * 8u + 7u];
            acc_g = fmaf(dot_q4x8_f4x2(wg1.x, x0, x1) + dot_q4x8_f4x2(wg1.y, x2, x3)
                       + dot_q4x8_f4x2(wg1.z, x4, x5) + dot_q4x8_f4x2(wg1.w, x6, x7), sg1, acc_g);
            acc_u = fmaf(dot_q4x8_f4x2(wu1.x, x0, x1) + dot_q4x8_f4x2(wu1.y, x2, x3)
                       + dot_q4x8_f4x2(wu1.z, x4, x5) + dot_q4x8_f4x2(wu1.w, x6, x7), su1, acc_u);
        }
    } else {
        for (uint32_t i = lane; i < num_u4; i += 32u) {
            uint4 wg = wg_u4[i];
            uint4 wu = wu_u4[i];
            float sg = sg_row[i >> 1];
            float su = su_row[i >> 1];
            float4 x0 = x_f4[i * 8u + 0u], x1 = x_f4[i * 8u + 1u];
            float4 x2 = x_f4[i * 8u + 2u], x3 = x_f4[i * 8u + 3u];
            float4 x4 = x_f4[i * 8u + 4u], x5 = x_f4[i * 8u + 5u];
            float4 x6 = x_f4[i * 8u + 6u], x7 = x_f4[i * 8u + 7u];
            acc_g = fmaf(dot_q4x8_f4x2(wg.x, x0, x1) + dot_q4x8_f4x2(wg.y, x2, x3)
                       + dot_q4x8_f4x2(wg.z, x4, x5) + dot_q4x8_f4x2(wg.w, x6, x7), sg, acc_g);
            acc_u = fmaf(dot_q4x8_f4x2(wu.x, x0, x1) + dot_q4x8_f4x2(wu.y, x2, x3)
                       + dot_q4x8_f4x2(wu.z, x4, x5) + dot_q4x8_f4x2(wu.w, x6, x7), su, acc_u);
        }
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0u) {
        out_h[((uint64_t)tok * top_k + slot) * inter_dim + col] =
            (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// Batch-2 MoE Top-K Down + Weighted Accum for Q4_G64 (16-lane half-waves).
// Grid: ((hidden + 15) / 16, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_topk_down_accum2_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,          // [2, top_k, inter_dim]
    const int32_t* __restrict__ topk_idx, // [2, top_k]
    const float* __restrict__ topk_w,     // [2, top_k]
    float* __restrict__ out_y,            // [2, hidden]
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    uint32_t tok = blockIdx.y; // 0 or 1
    if (row >= hidden || tok >= 2u) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 5;

    float total = 0.0f;
    if (num_u4 == 16u && top_k == 8u) {
        uint4 wv[8];
        float rw_sc[8];
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            int32_t expert = topk_idx[tok * 8u + slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            wv[slot] = w_u4[sub_lane];
            rw_sc[slot] = topk_w[tok * 8u + slot] * s_row[sub_lane >> 1];
        }
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            const float4* h_f4 = reinterpret_cast<const float4*>(
                h + ((uint64_t)tok * 8u + slot) * inter_dim
            );
            float sub = dot_q4x8_f4x2(wv[slot].x, h_f4[sub_lane * 8u + 0u], h_f4[sub_lane * 8u + 1u])
                      + dot_q4x8_f4x2(wv[slot].y, h_f4[sub_lane * 8u + 2u], h_f4[sub_lane * 8u + 3u])
                      + dot_q4x8_f4x2(wv[slot].z, h_f4[sub_lane * 8u + 4u], h_f4[sub_lane * 8u + 5u])
                      + dot_q4x8_f4x2(wv[slot].w, h_f4[sub_lane * 8u + 6u], h_f4[sub_lane * 8u + 7u]);
            total = fmaf(rw_sc[slot], sub, total);
        }
        total = half_wave_reduce_sum(total);
    } else {
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            int32_t expert = topk_idx[tok * top_k + slot];
            float router_w = topk_w[tok * top_k + slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            const float4* h_f4 = reinterpret_cast<const float4*>(
                h + ((uint64_t)tok * top_k + slot) * inter_dim
            );
            float acc = 0.0f;
            for (uint32_t i = sub_lane; i < num_u4; i += 16u) {
                uint4 wv = w_u4[i];
                float scale = s_row[i >> 1];
                float sub = dot_q4x8_f4x2(wv.x, h_f4[i * 8u + 0u], h_f4[i * 8u + 1u])
                          + dot_q4x8_f4x2(wv.y, h_f4[i * 8u + 2u], h_f4[i * 8u + 3u])
                          + dot_q4x8_f4x2(wv.z, h_f4[i * 8u + 4u], h_f4[i * 8u + 5u])
                          + dot_q4x8_f4x2(wv.w, h_f4[i * 8u + 6u], h_f4[i * 8u + 7u]);
                acc = fmaf(sub, scale, acc);
            }
            total = fmaf(router_w, acc, total);
        }
        total = half_wave_reduce_sum(total);
    }

    if (sub_lane == 0u) {
        out_y[(uint64_t)tok * hidden + row] = total;
    }
}

// Batch-2 weight-sharing Q8_G32 GEMV (16-byte coalesced uint4 loads): reads each weight ONCE for both tokens!
extern "C" __global__ void gemv2_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * k);
    const float* s_row = w_scales + (uint64_t)row * (k >> 5);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    uint32_t num_u4 = k >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 7u) * 32u) : 0u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_i8x4_f4(wv.x, x0_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x0_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x0_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x0_f4[i * 4u + 3u]);
        float s1 = dot_i8x4_f4(wv.x, x1_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x1_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x1_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x1_f4[i * 4u + 3u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y[row] = acc0;
        y[m + row] = acc1;
    }
}

// Batch-2 MoE Top-K Gate+Up+SwiGLU for Q8_G32.
// Grid: ((inter_dim + 3) / 4, top_k, 2), Block: (128, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu2_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,         // [2, hidden]
    const int32_t* __restrict__ topk_idx,// [2, top_k]
    float* __restrict__ out_h,           // [2, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;

    uint32_t col = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t slot = blockIdx.y;
    uint32_t tok = blockIdx.z;
    if (col >= inter_dim || slot >= top_k || tok >= 2u) return;

    int32_t expert = topk_idx[tok * top_k + slot];
    uint64_t row_q_bytes = hidden;
    uint64_t row_s_elems = hidden >> 5;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    const float4* x_f4 = reinterpret_cast<const float4*>(x + (uint64_t)tok * hidden);

    uint32_t num_u4 = hidden >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];
        float4 x0 = x_f4[i * 4u + 0u], x1 = x_f4[i * 4u + 1u];
        float4 x2 = x_f4[i * 4u + 2u], x3 = x_f4[i * 4u + 3u];
        acc_g = fmaf(dot_i8x4_f4(wg.x, x0) + dot_i8x4_f4(wg.y, x1)
                   + dot_i8x4_f4(wg.z, x2) + dot_i8x4_f4(wg.w, x3), sg, acc_g);
        acc_u = fmaf(dot_i8x4_f4(wu.x, x0) + dot_i8x4_f4(wu.y, x1)
                   + dot_i8x4_f4(wu.z, x2) + dot_i8x4_f4(wu.w, x3), su, acc_u);
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0u) {
        out_h[((uint64_t)tok * top_k + slot) * inter_dim + col] =
            (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// Batch-2 MoE Top-K Down + Weighted Accum for Q8_G32 (32-lane Wave32 per row).
// Grid: ((hidden + 7) / 8, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_topk_down_accum2_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,          // [2, top_k, inter_dim]
    const int32_t* __restrict__ topk_idx, // [2, top_k]
    const float* __restrict__ topk_w,     // [2, top_k]
    float* __restrict__ out_y,            // [2, hidden]
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t tok = blockIdx.y;
    if (row >= hidden || tok >= 2u) return;

    uint64_t row_q_bytes = inter_dim;
    uint64_t row_s_elems = inter_dim >> 5;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 4;

    float total = 0.0f;
    if (num_u4 == 32u && top_k == 8u) {
        uint4 wv[8];
        float rw_sc[8];
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            int32_t expert = topk_idx[tok * 8u + slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            wv[slot] = w_u4[lane];
            rw_sc[slot] = topk_w[tok * 8u + slot] * s_row[lane >> 1];
        }
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            const float4* h_f4 = reinterpret_cast<const float4*>(
                h + ((uint64_t)tok * 8u + slot) * inter_dim
            );
            float sub = dot_i8x4_f4(wv[slot].x, h_f4[lane * 4u + 0u])
                      + dot_i8x4_f4(wv[slot].y, h_f4[lane * 4u + 1u])
                      + dot_i8x4_f4(wv[slot].z, h_f4[lane * 4u + 2u])
                      + dot_i8x4_f4(wv[slot].w, h_f4[lane * 4u + 3u]);
            total = fmaf(rw_sc[slot], sub, total);
        }
        total = wave_reduce_sum(total);
    } else {
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            int32_t expert = topk_idx[tok * top_k + slot];
            float router_w = topk_w[tok * top_k + slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            const float4* h_f4 = reinterpret_cast<const float4*>(
                h + ((uint64_t)tok * top_k + slot) * inter_dim
            );
            float acc = 0.0f;
            for (uint32_t i = lane; i < num_u4; i += 32u) {
                uint4 wv = w_u4[i];
                float scale = s_row[i >> 1];
                float sub = dot_i8x4_f4(wv.x, h_f4[i * 4u + 0u])
                          + dot_i8x4_f4(wv.y, h_f4[i * 4u + 1u])
                          + dot_i8x4_f4(wv.z, h_f4[i * 4u + 2u])
                          + dot_i8x4_f4(wv.w, h_f4[i * 4u + 3u]);
                acc = fmaf(sub, scale, acc);
            }
            total = fmaf(router_w, acc, total);
        }
        total = wave_reduce_sum(total);
    }

    if (lane == 0u) {
        out_y[(uint64_t)tok * hidden + row] = total;
    }
}

// Batch-2 Fused HC Down (Q4_G64) + SiLU AND Block-Inject (BF16) in ONE launch!
extern "C" __global__ void hc_down_inject2_q4g64_f32(
    const uint8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ _unused_wi_scales,
    const float* __restrict__ x,       // [2, k]
    float* __restrict__ y_down,        // [2, m_down]
    float* __restrict__ y_inj,         // [2, m_inj]
    uint32_t m_down,
    uint32_t m_inj,
    uint32_t k,
    float inv_scale
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;
    if (idx >= m_down + m_inj) return;

    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t i = lane; i < k_u4; i += 32u) {
            uint4 wp = w_u4[i];
            float w0 = __uint_as_float((wp.x & 0xFFFFu) << 16);
            float w1 = __uint_as_float(wp.x & 0xFFFF0000u);
            float w2 = __uint_as_float((wp.y & 0xFFFFu) << 16);
            float w3 = __uint_as_float(wp.y & 0xFFFF0000u);
            float w4 = __uint_as_float((wp.z & 0xFFFFu) << 16);
            float w5 = __uint_as_float(wp.z & 0xFFFF0000u);
            float w6 = __uint_as_float((wp.w & 0xFFFFu) << 16);
            float w7 = __uint_as_float(wp.w & 0xFFFF0000u);
            float4 a0 = x0_f4[i * 2u], a1 = x0_f4[i * 2u + 1u];
            acc0 = fmaf(w0, a0.x, acc0); acc0 = fmaf(w1, a0.y, acc0);
            acc0 = fmaf(w2, a0.z, acc0); acc0 = fmaf(w3, a0.w, acc0);
            acc0 = fmaf(w4, a1.x, acc0); acc0 = fmaf(w5, a1.y, acc0);
            acc0 = fmaf(w6, a1.z, acc0); acc0 = fmaf(w7, a1.w, acc0);
            float4 b0 = x1_f4[i * 2u], b1 = x1_f4[i * 2u + 1u];
            acc1 = fmaf(w0, b0.x, acc1); acc1 = fmaf(w1, b0.y, acc1);
            acc1 = fmaf(w2, b0.z, acc1); acc1 = fmaf(w3, b0.w, acc1);
            acc1 = fmaf(w4, b1.x, acc1); acc1 = fmaf(w5, b1.y, acc1);
            acc1 = fmaf(w6, b1.z, acc1); acc1 = fmaf(w7, b1.w, acc1);
        }
        acc0 = wave_reduce_sum(acc0);
        acc1 = wave_reduce_sum(acc1);
        if (lane == 0u) {
            y_inj[row] = acc0;
            y_inj[m_inj + row] = acc1;
        }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * (k >> 1));
    const float* s_row = wd_scales + (uint64_t)row * (k >> 6);
    uint32_t num_u4 = k >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_q4x8_f4x2(wv.x, x0_f4[i * 8u + 0u], x0_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x0_f4[i * 8u + 2u], x0_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x0_f4[i * 8u + 4u], x0_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x0_f4[i * 8u + 6u], x0_f4[i * 8u + 7u]);
        float s1 = dot_q4x8_f4x2(wv.x, x1_f4[i * 8u + 0u], x1_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x1_f4[i * 8u + 2u], x1_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x1_f4[i * 8u + 4u], x1_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x1_f4[i * 8u + 6u], x1_f4[i * 8u + 7u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        float v0 = acc0 * inv_scale;
        float v1 = acc1 * inv_scale;
        y_down[row] = v0 / (1.0f + expf(-v0));
        y_down[m_down + row] = v1 / (1.0f + expf(-v1));
    }
}

// Batch-2 4-in-1 Fused Linear Attention Input Projections: QKV + Z + A + B in ONE launch!
extern "C" __global__ void lin_in_proj_qkvzab2_q4g64_f32(
    const uint8_t* __restrict__ w_qkv_qs, const float* __restrict__ w_qkv_s,
    const uint8_t* __restrict__ w_z_qs,   const float* __restrict__ w_z_s,
    const uint8_t* __restrict__ w_a_qs,   const float* __restrict__ w_a_s,
    const uint8_t* __restrict__ w_b_qs,   const float* __restrict__ w_b_s,
    const float* __restrict__ x,          // [2, k]
    float* __restrict__ y_qkv,            // [2, m_qkv]
    float* __restrict__ y_z,              // [2, m_z]
    float* __restrict__ y_a,              // [2, m_a]
    float* __restrict__ y_b,              // [2, m_b]
    uint32_t m_qkv,
    uint32_t m_z,
    uint32_t m_a,
    uint32_t m_b,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;

    const uint8_t* qs_base;
    const float* sc_base;
    float* y_dst;
    uint32_t row, m_cur;

    if (idx < m_qkv) {
        qs_base = w_qkv_qs; sc_base = w_qkv_s; y_dst = y_qkv; row = idx; m_cur = m_qkv;
    } else if (idx < m_qkv + m_z) {
        qs_base = w_z_qs;   sc_base = w_z_s;   y_dst = y_z;   row = idx - m_qkv; m_cur = m_z;
    } else if (idx < m_qkv + m_z + m_a) {
        qs_base = w_a_qs;   sc_base = w_a_s;   y_dst = y_a;   row = idx - m_qkv - m_z; m_cur = m_a;
    } else if (idx < m_qkv + m_z + m_a + m_b) {
        qs_base = w_b_qs;   sc_base = w_b_s;   y_dst = y_b;   row = idx - m_qkv - m_z - m_a; m_cur = m_b;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * (k >> 1));
    const float* s_row = sc_base + (uint64_t)row * (k >> 6);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    uint32_t num_u4 = k >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_q4x8_f4x2(wv.x, x0_f4[i * 8u + 0u], x0_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x0_f4[i * 8u + 2u], x0_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x0_f4[i * 8u + 4u], x0_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x0_f4[i * 8u + 6u], x0_f4[i * 8u + 7u]);
        float s1 = dot_q4x8_f4x2(wv.x, x1_f4[i * 8u + 0u], x1_f4[i * 8u + 1u])
                 + dot_q4x8_f4x2(wv.y, x1_f4[i * 8u + 2u], x1_f4[i * 8u + 3u])
                 + dot_q4x8_f4x2(wv.z, x1_f4[i * 8u + 4u], x1_f4[i * 8u + 5u])
                 + dot_q4x8_f4x2(wv.w, x1_f4[i * 8u + 6u], x1_f4[i * 8u + 7u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y_dst[row] = acc0;
        y_dst[m_cur + row] = acc1;
    }
}

// ==================== Fused Q8_G32 Batch-2 (Verify2) Kernels ====================

extern "C" __global__ void hc_down_inject2_q8g32_f32(
    const int8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ x,       // [2, k]
    float* __restrict__ y_down,        // [2, m_down]
    float* __restrict__ y_inj,         // [2, m_inj]
    uint32_t m_down,
    uint32_t m_inj,
    uint32_t k,
    float inv_scale
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;
    if (idx >= m_down + m_inj) return;

    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t i = lane; i < k_u4; i += 32u) {
            uint4 wp = w_u4[i];
            float w0 = bf16_to_f32((uint16_t)(wp.x & 0xFFFFu));
            float w1 = bf16_to_f32((uint16_t)(wp.x >> 16));
            float w2 = bf16_to_f32((uint16_t)(wp.y & 0xFFFFu));
            float w3 = bf16_to_f32((uint16_t)(wp.y >> 16));
            float w4 = bf16_to_f32((uint16_t)(wp.z & 0xFFFFu));
            float w5 = bf16_to_f32((uint16_t)(wp.z >> 16));
            float w6 = bf16_to_f32((uint16_t)(wp.w & 0xFFFFu));
            float w7 = bf16_to_f32((uint16_t)(wp.w >> 16));

            float4 a0 = x0_f4[i * 2u], a1 = x0_f4[i * 2u + 1u];
            acc0 = fmaf(w0, a0.x, acc0); acc0 = fmaf(w1, a0.y, acc0);
            acc0 = fmaf(w2, a0.z, acc0); acc0 = fmaf(w3, a0.w, acc0);
            acc0 = fmaf(w4, a1.x, acc0); acc0 = fmaf(w5, a1.y, acc0);
            acc0 = fmaf(w6, a1.z, acc0); acc0 = fmaf(w7, a1.w, acc0);

            float4 b0 = x1_f4[i * 2u], b1 = x1_f4[i * 2u + 1u];
            acc1 = fmaf(w0, b0.x, acc1); acc1 = fmaf(w1, b0.y, acc1);
            acc1 = fmaf(w2, b0.z, acc1); acc1 = fmaf(w3, b0.w, acc1);
            acc1 = fmaf(w4, b1.x, acc1); acc1 = fmaf(w5, b1.y, acc1);
            acc1 = fmaf(w6, b1.z, acc1); acc1 = fmaf(w7, b1.w, acc1);
        }
        acc0 = wave_reduce_sum(acc0);
        acc1 = wave_reduce_sum(acc1);
        if (lane == 0u) {
            y_inj[row] = acc0;
            y_inj[m_inj + row] = acc1;
        }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * k);
    const float* s_row = wd_scales + (uint64_t)row * (k >> 5);
    uint32_t num_u4 = k >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_i8x4_f4(wv.x, x0_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x0_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x0_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x0_f4[i * 4u + 3u]);
        float s1 = dot_i8x4_f4(wv.x, x1_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x1_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x1_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x1_f4[i * 4u + 3u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        float v0 = acc0 * inv_scale;
        float v1 = acc1 * inv_scale;
        y_down[row] = v0 / (1.0f + expf(-v0));
        y_down[m_down + row] = v1 / (1.0f + expf(-v1));
    }
}

extern "C" __global__ void hc_up_gated_mean2_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x, // [2, lowrank]
    const float* __restrict__ h_norm,    // [2, hc_count, hidden]
    float* __restrict__ mixed_out,       // [2, hidden]
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t h_lane = threadIdx.x & 15u;
    uint32_t h_id = threadIdx.x >> 4;
    uint32_t d = blockIdx.x * 16u + h_id;
    if (d >= hidden) return;

    uint64_t row_s_elems = lowrank >> 5;
    uint32_t num_u4 = lowrank >> 4;
    const float4* x0_f4 = reinterpret_cast<const float4*>(lowrank_x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(lowrank_x + lowrank);
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float mixed0 = 0.0f, mixed1 = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * lowrank);
        const float* s_row = w_scales + row * row_s_elems;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t i = h_lane; i < num_u4; i += 16u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            float s0 = dot_i8x4_f4(wv.x, x0_f4[i * 4u + 0u])
                     + dot_i8x4_f4(wv.y, x0_f4[i * 4u + 1u])
                     + dot_i8x4_f4(wv.z, x0_f4[i * 4u + 2u])
                     + dot_i8x4_f4(wv.w, x0_f4[i * 4u + 3u]);
            float s1 = dot_i8x4_f4(wv.x, x1_f4[i * 4u + 0u])
                     + dot_i8x4_f4(wv.y, x1_f4[i * 4u + 1u])
                     + dot_i8x4_f4(wv.z, x1_f4[i * 4u + 2u])
                     + dot_i8x4_f4(wv.w, x1_f4[i * 4u + 3u]);
            acc0 = fmaf(s0, scale, acc0);
            acc1 = fmaf(s1, scale, acc1);
        }
        acc0 = half_wave_reduce_sum(acc0);
        acc1 = half_wave_reduce_sum(acc1);
        if (h_lane == 0u) {
            mixed0 = fmaf(1.0f / (1.0f + expf(-acc0)), h_norm[row], mixed0);
            mixed1 = fmaf(1.0f / (1.0f + expf(-acc1)), h_norm[hc_stride + row], mixed1);
        }
    }
    if (h_lane == 0u) {
        mixed_out[d] = mixed0 / (float)hc_count;
        mixed_out[hidden + d] = mixed1 / (float)hc_count;
    }
}

extern "C" __global__ void lin_in_proj_qkvzab2_q8g32_f32(
    const int8_t* __restrict__ w_qkv_qs, const float* __restrict__ w_qkv_s,
    const int8_t* __restrict__ w_z_qs,   const float* __restrict__ w_z_s,
    const int8_t* __restrict__ w_a_qs,   const float* __restrict__ w_a_s,
    const int8_t* __restrict__ w_b_qs,   const float* __restrict__ w_b_s,
    const float* __restrict__ x,
    float* __restrict__ y_qkv,
    float* __restrict__ y_z,
    float* __restrict__ y_a,
    float* __restrict__ y_b,
    uint32_t m_qkv,
    uint32_t m_z,
    uint32_t m_a,
    uint32_t m_b,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;

    const int8_t* qs_base;
    const float* sc_base;
    float* y_dst;
    uint32_t row, m_cur;

    if (idx < m_qkv) {
        qs_base = w_qkv_qs; sc_base = w_qkv_s; y_dst = y_qkv; row = idx; m_cur = m_qkv;
    } else if (idx < m_qkv + m_z) {
        qs_base = w_z_qs;   sc_base = w_z_s;   y_dst = y_z;   row = idx - m_qkv; m_cur = m_z;
    } else if (idx < m_qkv + m_z + m_a) {
        qs_base = w_a_qs;   sc_base = w_a_s;   y_dst = y_a;   row = idx - m_qkv - m_z; m_cur = m_a;
    } else if (idx < m_qkv + m_z + m_a + m_b) {
        qs_base = w_b_qs;   sc_base = w_b_s;   y_dst = y_b;   row = idx - m_qkv - m_z - m_a; m_cur = m_b;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * k);
    const float* s_row = sc_base + (uint64_t)row * (k >> 5);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);
    uint32_t num_u4 = k >> 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_i8x4_f4(wv.x, x0_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x0_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x0_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x0_f4[i * 4u + 3u]);
        float s1 = dot_i8x4_f4(wv.x, x1_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x1_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x1_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x1_f4[i * 4u + 3u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y_dst[row] = acc0;
        y_dst[m_cur + row] = acc1;
    }
}

extern "C" __global__ void full_qkv_proj2_q8g32_f32(
    const int8_t* __restrict__ w_q_qs, const float* __restrict__ w_q_s,
    const int8_t* __restrict__ w_k_qs, const float* __restrict__ w_k_s,
    const int8_t* __restrict__ w_v_qs, const float* __restrict__ w_v_s,
    const float* __restrict__ x,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    uint32_t m_q,
    uint32_t m_k,
    uint32_t m_v,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;

    const int8_t* qs_base;
    const float* sc_base;
    float* y_dst;
    uint32_t row, m_cur;

    if (idx < m_q) {
        qs_base = w_q_qs; sc_base = w_q_s; y_dst = y_q; row = idx; m_cur = m_q;
    } else if (idx < m_q + m_k) {
        qs_base = w_k_qs; sc_base = w_k_s; y_dst = y_k; row = idx - m_q; m_cur = m_k;
    } else if (idx < m_q + m_k + m_v) {
        qs_base = w_v_qs; sc_base = w_v_s; y_dst = y_v; row = idx - m_q - m_k; m_cur = m_v;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * k);
    const float* s_row = sc_base + (uint64_t)row * (k >> 5);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + k);
    uint32_t num_u4 = k >> 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_i8x4_f4(wv.x, x0_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x0_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x0_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x0_f4[i * 4u + 3u]);
        float s1 = dot_i8x4_f4(wv.x, x1_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, x1_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, x1_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, x1_f4[i * 4u + 3u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        y_dst[row] = acc0;
        y_dst[m_cur + row] = acc1;
    }
}

extern "C" __global__ void shared_gate_up_swiglu2_q8g32_f32(
    const int8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const int8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,   // [2, hidden]
    float* __restrict__ out,       // [2, inter_dim]
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= inter_dim) return;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_qs + (uint64_t)row * hidden);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_qs + (uint64_t)row * hidden);
    const float* sg_row = wg_scales + (uint64_t)row * (hidden >> 5);
    const float* su_row = wu_scales + (uint64_t)row * (hidden >> 5);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x + hidden);
    uint32_t num_u4 = hidden >> 4;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];

        float4 a0 = x0_f4[i * 4u + 0u], a1 = x0_f4[i * 4u + 1u];
        float4 a2 = x0_f4[i * 4u + 2u], a3 = x0_f4[i * 4u + 3u];
        g0 = fmaf(dot_i8x4_f4(wg.x, a0) + dot_i8x4_f4(wg.y, a1)
                + dot_i8x4_f4(wg.z, a2) + dot_i8x4_f4(wg.w, a3), sg, g0);
        u0 = fmaf(dot_i8x4_f4(wu.x, a0) + dot_i8x4_f4(wu.y, a1)
                + dot_i8x4_f4(wu.z, a2) + dot_i8x4_f4(wu.w, a3), su, u0);

        float4 b0 = x1_f4[i * 4u + 0u], b1 = x1_f4[i * 4u + 1u];
        float4 b2 = x1_f4[i * 4u + 2u], b3 = x1_f4[i * 4u + 3u];
        g1 = fmaf(dot_i8x4_f4(wg.x, b0) + dot_i8x4_f4(wg.y, b1)
                + dot_i8x4_f4(wg.z, b2) + dot_i8x4_f4(wg.w, b3), sg, g1);
        u1 = fmaf(dot_i8x4_f4(wu.x, b0) + dot_i8x4_f4(wu.y, b1)
                + dot_i8x4_f4(wu.z, b2) + dot_i8x4_f4(wu.w, b3), su, u1);
    }
    g0 = wave_reduce_sum(g0); u0 = wave_reduce_sum(u0);
    g1 = wave_reduce_sum(g1); u1 = wave_reduce_sum(u1);
    if (lane == 0u) {
        out[row] = (g0 / (1.0f + expf(-g0))) * u0;
        out[inter_dim + row] = (g1 / (1.0f + expf(-g1))) * u1;
    }
}

extern "C" __global__ void shared_down_add_gated2_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ act,         // [2, inter_dim]
    const float* __restrict__ gate_scalar, // [2]
    float* __restrict__ y_accum,           // [2, hidden]
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= hidden) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * inter_dim);
    const float* s_row = w_scales + (uint64_t)row * (inter_dim >> 5);
    const float4* a0_f4 = reinterpret_cast<const float4*>(act);
    const float4* a1_f4 = reinterpret_cast<const float4*>(act + inter_dim);
    uint32_t num_u4 = inter_dim >> 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float s0 = dot_i8x4_f4(wv.x, a0_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, a0_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, a0_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, a0_f4[i * 4u + 3u]);
        float s1 = dot_i8x4_f4(wv.x, a1_f4[i * 4u + 0u])
                 + dot_i8x4_f4(wv.y, a1_f4[i * 4u + 1u])
                 + dot_i8x4_f4(wv.z, a1_f4[i * 4u + 2u])
                 + dot_i8x4_f4(wv.w, a1_f4[i * 4u + 3u]);
        acc0 = fmaf(s0, scale, acc0);
        acc1 = fmaf(s1, scale, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0u) {
        float g0 = 1.0f / (1.0f + expf(-gate_scalar[0]));
        float g1 = 1.0f / (1.0f + expf(-gate_scalar[1]));
        y_accum[row] = fmaf(g0, acc0, y_accum[row]);
        y_accum[hidden + row] = fmaf(g1, acc1, y_accum[hidden + row]);
    }
}
