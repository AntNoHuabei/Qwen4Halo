#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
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

// Ultra-fast Q4x8 dot product: pulls `-8` bias out of the inner loop (eliminates 8 integer subtracts)
// and splits into 2 independent FMA chains to hide RDNA 3.5 ALU latency (exact FP32 precision).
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

// Q8_G32 GEMV: y[M] = dequant(W_q8[M, K], S[M, K/32]) * x[K]
// Each uint4 loads 16 signed int8 weights (half of a 32-element group, sharing 1 FP32 scale).
// Requires K % 32 == 0.
extern "C" __global__ void gemv_q8g32_f32(
    const int8_t* __restrict__ w_qs,     // [M, K]
    const float* __restrict__ w_scales,  // [M, K/32]
    const float* __restrict__ x,         // [K]
    float* __restrict__ y,               // [M]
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = k >> 4; // 16 int8 per uint4
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 7u) * 32u) : 0u;
    float acc = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1]; // 2 uint4s per 32-elem group
        float4 x0 = x_f4[i * 4u + 0u];
        float4 x1 = x_f4[i * 4u + 1u];
        float4 x2 = x_f4[i * 4u + 2u];
        float4 x3 = x_f4[i * 4u + 3u];

        float sub = dot_i8x4_f4(wv.x, x0)
                  + dot_i8x4_f4(wv.y, x1)
                  + dot_i8x4_f4(wv.z, x2)
                  + dot_i8x4_f4(wv.w, x3);
        acc = fmaf(sub, scale, acc);
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// Q4_G64 GEMV: y[M] = dequant(W_q4[M, K/2], S[M, K/64]) * x[K]
// Each uint4 loads 32 packed 4-bit weights (half of a 64-element group, sharing 1 FP32 scale).
// Requires K % 64 == 0.
extern "C" __global__ void gemv_q4g64_f32(
    const uint8_t* __restrict__ w_qs,    // [M, K/2]
    const float* __restrict__ w_scales,  // [M, K/64]
    const float* __restrict__ x,         // [K]
    float* __restrict__ y,               // [M]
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = k >> 5; // 32 4-bit weights = 16 bytes = 1 uint4
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1]; // 2 uint4s per 64-elem group

        float sub = dot_q4x8_f4x2(wv.x, x_f4[i * 8u + 0u], x_f4[i * 8u + 1u])
                  + dot_q4x8_f4x2(wv.y, x_f4[i * 8u + 2u], x_f4[i * 8u + 3u])
                  + dot_q4x8_f4x2(wv.z, x_f4[i * 8u + 4u], x_f4[i * 8u + 5u])
                  + dot_q4x8_f4x2(wv.w, x_f4[i * 8u + 6u], x_f4[i * 8u + 7u]);
        acc = fmaf(sub, scale, acc);
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// Fused Decode Top-K MoE Gate+Up+SwiGLU for Q4_G64 packed 3D expert tensors.
// Qwen4-35B-A3B: num_experts=256, top_k=8, inter_dim=512, hidden=2048.
//   w_qs:     [num_experts, 2 * inter_dim, hidden / 2] uint8
//   w_scales: [num_experts, 2 * inter_dim, hidden / 64] f32
// Grid: ((inter_dim + waves_per_block - 1) / waves_per_block, top_k, 1)
// Block: (waves_per_block * 32, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out_h,
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;

    uint32_t col = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t slot = blockIdx.y;
    if (col >= inter_dim || slot >= top_k) return;

    int32_t expert = topk_idx[slot];
    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = hidden >> 5;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (num_u4 == 64u) {
        // Fast path for Qwen4 hidden=2048: issue ALL 4 weight loads (wg0, wg1, wu0, wu1)
        // upfront in parallel to completely hide 120ns DRAM latency!
        uint32_t i0 = lane;
        uint32_t i1 = lane + 32u;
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

    if (lane == 0) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out_h[(uint64_t)slot * inter_dim + col] = silu * acc_u;
    }
}

__device__ __forceinline__ float half_wave_reduce_sum(float val) {
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

// Fused Decode Top-K MoE Down Projection + Router-Weighted Accumulation for Q4_G64.
// Uses 16-lane half-waves (2 rows per Wave32) so inter_dim=512 (16 uint4s) achieves 100% lane utilization!
//   w_qs:     [num_experts, hidden, inter_dim / 2] uint8
//   w_scales: [num_experts, hidden, inter_dim / 64] f32
// Grid: ((hidden + rows_per_block - 1) / rows_per_block, 1, 1), Block: (256, 1, 1) -> 16 rows/block!
extern "C" __global__ void moe_topk_down_accum_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    float* __restrict__ out_y,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;   // 0..15
    uint32_t sub_id = threadIdx.x >> 4;      // 0..15 (16 half-waves per 256-thread block)
    uint32_t rows_per_block = blockDim.x >> 4;
    uint32_t row = blockIdx.x * rows_per_block + sub_id;
    if (row >= hidden) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 5; // For inter_dim=512, num_u4=16 -> 1 uint4/lane, 100% active!

    float total = 0.0f;
    if (num_u4 == 16u && top_k == 8u) {
        // Ultra-fast Qwen4 path (inter_dim=512, top_k=8):
        // 1) Issue ALL 8 experts' uint4 + scale loads in parallel to saturate memory controller!
        // 2) Accumulate router_w * scale * sub BEFORE reducing -> 1 half_wave_reduce_sum instead of 8!
        uint4 wv[8];
        float rw_sc[8];
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            int32_t expert = topk_idx[slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            wv[slot] = w_u4[sub_lane];
            rw_sc[slot] = topk_w[slot] * s_row[sub_lane >> 1];
        }
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            const float4* h_f4 = reinterpret_cast<const float4*>(h + (uint64_t)slot * inter_dim);
            float sub = dot_q4x8_f4x2(wv[slot].x, h_f4[sub_lane * 8u + 0u], h_f4[sub_lane * 8u + 1u])
                      + dot_q4x8_f4x2(wv[slot].y, h_f4[sub_lane * 8u + 2u], h_f4[sub_lane * 8u + 3u])
                      + dot_q4x8_f4x2(wv[slot].z, h_f4[sub_lane * 8u + 4u], h_f4[sub_lane * 8u + 5u])
                      + dot_q4x8_f4x2(wv[slot].w, h_f4[sub_lane * 8u + 6u], h_f4[sub_lane * 8u + 7u]);
            total = fmaf(rw_sc[slot], sub, total);
        }
        total = half_wave_reduce_sum(total);
    } else {
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            int32_t expert = topk_idx[slot];
            float router_w = topk_w[slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            const float4* h_f4 = reinterpret_cast<const float4*>(h + (uint64_t)slot * inter_dim);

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
        out_y[row] = total;
    }
}

__device__ __forceinline__ float quarter_wave_reduce_sum(float val) {
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

// Fused Hyper-Connections Down Projection + SiLU(x * inv_scale) for Q4_G64.
// Eliminates separate silu_div_inplace kernel (81 launches/token).
// Grid: ((m + waves_per_block - 1) / waves_per_block, 1, 1), Block: (waves_per_block * 32, 1, 1).
extern "C" __global__ void gemv_q4g64_silu_scale_f32(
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = k >> 5;
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_q4x8_f4x2(wv.x, x_f4[i * 8u + 0u], x_f4[i * 8u + 1u])
                  + dot_q4x8_f4x2(wv.y, x_f4[i * 8u + 2u], x_f4[i * 8u + 3u])
                  + dot_q4x8_f4x2(wv.z, x_f4[i * 8u + 4u], x_f4[i * 8u + 5u])
                  + dot_q4x8_f4x2(wv.w, x_f4[i * 8u + 6u], x_f4[i * 8u + 7u]);
        acc = fmaf(sub, scale, acc);
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        float v = acc * inv_scale;
        y[row] = v / (1.0f + expf(-v));
    }
}

// Fused Hyper-Connections Up Projection [hc_count * hidden, lowrank=256] + Sigmoid Gated Mean -> [hidden].
// Uses 8-lane quarter-waves (4 outputs per Wave32) so lowrank=256 (8 uint4s) achieves 100% lane utilization!
// Eliminates hc_up_logits [8192] global round-trip and 81 separate hc_gated_mean launches!
// Grid: ((hidden + 31) / 32, 1, 1), Block: (256, 1, 1) -> 32 quarter-waves = 32 hidden dims/block.
extern "C" __global__ void hc_up_gated_mean_q4g64_f32(
    const uint8_t* __restrict__ w_qs,     // [hc_count * hidden, lowrank / 2]
    const float* __restrict__ w_scales,   // [hc_count * hidden, lowrank / 64]
    const float* __restrict__ lowrank_x,  // [lowrank] (256)
    const float* __restrict__ h_norm,     // [hc_count, hidden]
    float* __restrict__ mixed_out,        // [hidden]
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t q_lane = threadIdx.x & 7u;   // 0..7 (8 lanes per quarter-wave)
    uint32_t q_id = threadIdx.x >> 3;     // 0..31 (32 outputs per 256-thread block)
    uint32_t d = blockIdx.x * 32u + q_id;
    if (d >= hidden) return;

    uint64_t row_q_bytes = lowrank >> 1;
    uint64_t row_s_elems = lowrank >> 6;
    uint32_t num_u4 = lowrank >> 5; // For lowrank=256, num_u4=8 -> 1 uint4/lane, 100% active!
    const float4* x_f4 = reinterpret_cast<const float4*>(lowrank_x);

    float mixed_acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * row_q_bytes);
        const float* s_row = w_scales + row * row_s_elems;

        float acc = 0.0f;
        for (uint32_t i = q_lane; i < num_u4; i += 8u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            float sub = dot_q4x8_f4x2(wv.x, x_f4[i * 8u + 0u], x_f4[i * 8u + 1u])
                      + dot_q4x8_f4x2(wv.y, x_f4[i * 8u + 2u], x_f4[i * 8u + 3u])
                      + dot_q4x8_f4x2(wv.z, x_f4[i * 8u + 4u], x_f4[i * 8u + 5u])
                      + dot_q4x8_f4x2(wv.w, x_f4[i * 8u + 6u], x_f4[i * 8u + 7u]);
            acc = fmaf(sub, scale, acc);
        }
        acc = quarter_wave_reduce_sum(acc);
        if (q_lane == 0u) {
            float gate = 1.0f / (1.0f + expf(-acc));
            mixed_acc = fmaf(gate, h_norm[row], mixed_acc);
        }
    }

    if (q_lane == 0u) {
        mixed_out[d] = mixed_acc / (float)hc_count;
    }
}

// Fused Shared Expert Gate + Up + SwiGLU for Q4_G64 (1 launch instead of 3, reads x once).
// Grid: ((inter_dim + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void shared_gate_up_swiglu_q4g64_f32(
    const uint8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,
    float* __restrict__ out,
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = hidden >> 5;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];

        float4 x0 = x_f4[i * 8u + 0u], x1 = x_f4[i * 8u + 1u];
        float4 x2 = x_f4[i * 8u + 2u], x3 = x_f4[i * 8u + 3u];
        float4 x4 = x_f4[i * 8u + 4u], x5 = x_f4[i * 8u + 5u];
        float4 x6 = x_f4[i * 8u + 6u], x7 = x_f4[i * 8u + 7u];

        acc_g = fmaf(
            dot_q4x8_f4x2(wg.x, x0, x1) + dot_q4x8_f4x2(wg.y, x2, x3)
                + dot_q4x8_f4x2(wg.z, x4, x5) + dot_q4x8_f4x2(wg.w, x6, x7),
            sg,
            acc_g
        );
        acc_u = fmaf(
            dot_q4x8_f4x2(wu.x, x0, x1) + dot_q4x8_f4x2(wu.y, x2, x3)
                + dot_q4x8_f4x2(wu.z, x4, x5) + dot_q4x8_f4x2(wu.w, x6, x7),
            su,
            acc_u
        );
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out[row] = silu * acc_u;
    }
}

// Fused Shared Expert Down Projection + Sigmoid Scalar Gate + Residual Add into `dst` (block_out).
// Uses 16-lane half-waves for 100% lane utilization at inter_dim = 512.
// Grid: ((hidden + 15) / 16, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void shared_down_add_gated_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,
    const float* __restrict__ gate_scalar,
    float* __restrict__ dst,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    if (row >= hidden) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (inter_dim >> 1));
    const float* s_row = w_scales + (uint64_t)row * (inter_dim >> 6);
    const float4* h_f4 = reinterpret_cast<const float4*>(h);

    uint32_t num_u4 = inter_dim >> 5;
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

    acc = half_wave_reduce_sum(acc);
    if (sub_lane == 0u) {
        float g = 1.0f / (1.0f + expf(-gate_scalar[0]));
        dst[row] = fmaf(g, acc, dst[row]);
    }
}

// Fused Hyper-Connections Down [m_down=256, k=8192] (Q4_G64) + SiLU(v*inv_scale)
// AND Block-Inject [m_inj=4, k=8192] (BF16) in ONE launch!
// Eliminates ALL 80 tiny 4-row BF16 block_inject launches per token!
// Grid: ((m_down + m_inj + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void hc_down_inject_q4g64_f32(
    const uint8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ _unused_wi_scales,
    const float* __restrict__ x,
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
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

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc = 0.0f;
        for (uint32_t i = lane; i < k_u4; i += 32u) {
            uint4 wp = w_u4[i];
            float4 a0 = x_f4[i * 2u], a1 = x_f4[i * 2u + 1u];
            acc = fmaf(__uint_as_float((wp.x & 0xFFFFu) << 16), a0.x, acc);
            acc = fmaf(__uint_as_float(wp.x & 0xFFFF0000u),     a0.y, acc);
            acc = fmaf(__uint_as_float((wp.y & 0xFFFFu) << 16), a0.z, acc);
            acc = fmaf(__uint_as_float(wp.y & 0xFFFF0000u),     a0.w, acc);
            acc = fmaf(__uint_as_float((wp.z & 0xFFFFu) << 16), a1.x, acc);
            acc = fmaf(__uint_as_float(wp.z & 0xFFFF0000u),     a1.y, acc);
            acc = fmaf(__uint_as_float((wp.w & 0xFFFFu) << 16), a1.z, acc);
            acc = fmaf(__uint_as_float(wp.w & 0xFFFF0000u),     a1.w, acc);
        }
        acc = wave_reduce_sum(acc);
        if (lane == 0u) y_inj[row] = acc;
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * (k >> 1));
    const float* s_row = wd_scales + (uint64_t)row * (k >> 6);
    uint32_t num_u4 = k >> 5;
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_q4x8_f4x2(wv.x, x_f4[i * 8u + 0u], x_f4[i * 8u + 1u])
                  + dot_q4x8_f4x2(wv.y, x_f4[i * 8u + 2u], x_f4[i * 8u + 3u])
                  + dot_q4x8_f4x2(wv.z, x_f4[i * 8u + 4u], x_f4[i * 8u + 5u])
                  + dot_q4x8_f4x2(wv.w, x_f4[i * 8u + 6u], x_f4[i * 8u + 7u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        float v = acc * inv_scale;
        y_down[row] = v / (1.0f + expf(-v));
    }
}

// 4-in-1 Fused Linear Attention Input Projections: QKV (8192) + Z (4096) + A (32) + B (32) in ONE launch!
// Eliminates 90 kernel launches/token and 60 under-saturated 32-row GEMVs!
// Grid: ((m_qkv + m_z + m_a + m_b + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void lin_in_proj_qkvzab_q4g64_f32(
    const uint8_t* __restrict__ w_qkv_qs, const float* __restrict__ w_qkv_s,
    const uint8_t* __restrict__ w_z_qs,   const float* __restrict__ w_z_s,
    const uint8_t* __restrict__ w_a_qs,   const float* __restrict__ w_a_s,
    const uint8_t* __restrict__ w_b_qs,   const float* __restrict__ w_b_s,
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

    const uint8_t* qs_base;
    const float* sc_base;
    float* y_dst;
    uint32_t row;

    if (idx < m_qkv) {
        qs_base = w_qkv_qs; sc_base = w_qkv_s; y_dst = y_qkv; row = idx;
    } else if (idx < m_qkv + m_z) {
        qs_base = w_z_qs;   sc_base = w_z_s;   y_dst = y_z;   row = idx - m_qkv;
    } else if (idx < m_qkv + m_z + m_a) {
        qs_base = w_a_qs;   sc_base = w_a_s;   y_dst = y_a;   row = idx - m_qkv - m_z;
    } else if (idx < m_qkv + m_z + m_a + m_b) {
        qs_base = w_b_qs;   sc_base = w_b_s;   y_dst = y_b;   row = idx - m_qkv - m_z - m_a;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * (k >> 1));
    const float* s_row = sc_base + (uint64_t)row * (k >> 6);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = k >> 5;
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_q4x8_f4x2(wv.x, x_f4[i * 8u + 0u], x_f4[i * 8u + 1u])
                  + dot_q4x8_f4x2(wv.y, x_f4[i * 8u + 2u], x_f4[i * 8u + 3u])
                  + dot_q4x8_f4x2(wv.z, x_f4[i * 8u + 4u], x_f4[i * 8u + 5u])
                  + dot_q4x8_f4x2(wv.w, x_f4[i * 8u + 6u], x_f4[i * 8u + 7u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        y_dst[row] = acc;
    }
}

// Fused Decode Top-K MoE Gate+Up+SwiGLU for Q8_G32 packed 3D expert tensors.
//   w_qs:     [num_experts, 2 * inter_dim, hidden] int8
//   w_scales: [num_experts, 2 * inter_dim, hidden / 32] f32
// Grid: ((inter_dim + 3) / 4, top_k, 1), Block: (128, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out_h,
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;

    uint32_t col = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t slot = blockIdx.y;
    if (col >= inter_dim || slot >= top_k) return;

    int32_t expert = topk_idx[slot];
    uint64_t row_q_bytes = hidden;
    uint64_t row_s_elems = hidden >> 5;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t num_u4 = hidden >> 4; // 16 int8 per uint4
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];

        float4 x0 = x_f4[i * 4u + 0u];
        float4 x1 = x_f4[i * 4u + 1u];
        float4 x2 = x_f4[i * 4u + 2u];
        float4 x3 = x_f4[i * 4u + 3u];

        acc_g = fmaf(dot_i8x4_f4(wg.x, x0) + dot_i8x4_f4(wg.y, x1)
                   + dot_i8x4_f4(wg.z, x2) + dot_i8x4_f4(wg.w, x3), sg, acc_g);
        acc_u = fmaf(dot_i8x4_f4(wu.x, x0) + dot_i8x4_f4(wu.y, x1)
                   + dot_i8x4_f4(wu.z, x2) + dot_i8x4_f4(wu.w, x3), su, acc_u);
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);

    if (lane == 0u) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out_h[(uint64_t)slot * inter_dim + col] = silu * acc_u;
    }
}

// Fused Decode Top-K MoE Down Projection + Router-Weighted Accumulation for Q8_G32.
// For Qwen4 inter_dim=512: num_u4=32 -> EXACTLY 1 uint4/lane across Wave32 (100% lane occupancy!).
// Grid: ((hidden + 7) / 8, 1, 1), Block: (256, 1, 1) -> 8 rows/block.
extern "C" __global__ void moe_topk_down_accum_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    float* __restrict__ out_y,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= hidden) return;

    uint64_t row_q_bytes = inter_dim;
    uint64_t row_s_elems = inter_dim >> 5;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 4; // 32 for inter_dim=512

    float total = 0.0f;
    if (num_u4 == 32u && top_k == 8u) {
        uint4 wv[8];
        float rw_sc[8];
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            int32_t expert = topk_idx[slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            wv[slot] = w_u4[lane];
            rw_sc[slot] = topk_w[slot] * s_row[lane >> 1];
        }
        #pragma unroll
        for (uint32_t slot = 0; slot < 8u; ++slot) {
            const float4* h_f4 = reinterpret_cast<const float4*>(h + (uint64_t)slot * inter_dim);
            float sub = dot_i8x4_f4(wv[slot].x, h_f4[lane * 4u + 0u])
                      + dot_i8x4_f4(wv[slot].y, h_f4[lane * 4u + 1u])
                      + dot_i8x4_f4(wv[slot].z, h_f4[lane * 4u + 2u])
                      + dot_i8x4_f4(wv[slot].w, h_f4[lane * 4u + 3u]);
            total = fmaf(rw_sc[slot], sub, total);
        }
        total = wave_reduce_sum(total);
    } else {
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            int32_t expert = topk_idx[slot];
            float router_w = topk_w[slot];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;
            const float4* h_f4 = reinterpret_cast<const float4*>(h + (uint64_t)slot * inter_dim);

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
        out_y[row] = total;
    }
}

// ==================== Fused Q8_G32 Decode Kernels (B=1) ====================

// Fused HC Down (Q8_G32) + SiLU(x * inv_scale) AND Block-Inject (BF16) in ONE launch!
extern "C" __global__ void hc_down_inject_q8g32_f32(
    const int8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ x,
    float* __restrict__ y_down,
    float* __restrict__ y_inj,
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

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc = 0.0f;
        for (uint32_t i = lane; i < k_u4; i += 32u) {
            uint4 wp = w_u4[i];
            float4 a0 = x_f4[i * 2u], a1 = x_f4[i * 2u + 1u];
            acc = fmaf(__uint_as_float((wp.x & 0xFFFFu) << 16), a0.x, acc);
            acc = fmaf(__uint_as_float(wp.x & 0xFFFF0000u),     a0.y, acc);
            acc = fmaf(__uint_as_float((wp.y & 0xFFFFu) << 16), a0.z, acc);
            acc = fmaf(__uint_as_float(wp.y & 0xFFFF0000u),     a0.w, acc);
            acc = fmaf(__uint_as_float((wp.z & 0xFFFFu) << 16), a1.x, acc);
            acc = fmaf(__uint_as_float(wp.z & 0xFFFF0000u),     a1.y, acc);
            acc = fmaf(__uint_as_float((wp.w & 0xFFFFu) << 16), a1.z, acc);
            acc = fmaf(__uint_as_float(wp.w & 0xFFFF0000u),     a1.w, acc);
        }
        acc = wave_reduce_sum(acc);
        if (lane == 0u) y_inj[row] = acc;
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * k);
    const float* s_row = wd_scales + (uint64_t)row * (k >> 5);
    uint32_t num_u4 = k >> 4;
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_i8x4_f4(wv.x, x_f4[i * 4u + 0u])
                  + dot_i8x4_f4(wv.y, x_f4[i * 4u + 1u])
                  + dot_i8x4_f4(wv.z, x_f4[i * 4u + 2u])
                  + dot_i8x4_f4(wv.w, x_f4[i * 4u + 3u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        float v = acc * inv_scale;
        y_down[row] = v / (1.0f + expf(-v));
    }
}

// Fused HC Up (Q8_G32) + Sigmoid Gated Mean (16-lane half-waves: 1 uint4/lane for lowrank=256!).
// Grid: ((hidden + 15) / 16, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hc_up_gated_mean_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t h_lane = threadIdx.x & 15u; // 0..15
    uint32_t h_id = threadIdx.x >> 4;    // 0..15 (16 hidden dims per 256-thread block)
    uint32_t d = blockIdx.x * 16u + h_id;
    if (d >= hidden) return;

    uint64_t row_s_elems = lowrank >> 5;
    uint32_t num_u4 = lowrank >> 4; // 16 for lowrank=256 -> 1 uint4/lane!
    const float4* x_f4 = reinterpret_cast<const float4*>(lowrank_x);

    float mixed_acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * lowrank);
        const float* s_row = w_scales + row * row_s_elems;

        float acc = 0.0f;
        for (uint32_t i = h_lane; i < num_u4; i += 16u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            float sub = dot_i8x4_f4(wv.x, x_f4[i * 4u + 0u])
                      + dot_i8x4_f4(wv.y, x_f4[i * 4u + 1u])
                      + dot_i8x4_f4(wv.z, x_f4[i * 4u + 2u])
                      + dot_i8x4_f4(wv.w, x_f4[i * 4u + 3u]);
            acc = fmaf(sub, scale, acc);
        }
        acc = half_wave_reduce_sum(acc);
        if (h_lane == 0u) {
            float gate = 1.0f / (1.0f + expf(-acc));
            mixed_acc = fmaf(gate, h_norm[row], mixed_acc);
        }
    }
    if (h_lane == 0u) {
        mixed_out[d] = mixed_acc / (float)hc_count;
    }
}

// 4-in-1 Fused Linear Attention Input Projections (Q8_G32): QKV + Z + A + B in ONE launch!
extern "C" __global__ void lin_in_proj_qkvzab_q8g32_f32(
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
    uint32_t row;

    if (idx < m_qkv) {
        qs_base = w_qkv_qs; sc_base = w_qkv_s; y_dst = y_qkv; row = idx;
    } else if (idx < m_qkv + m_z) {
        qs_base = w_z_qs;   sc_base = w_z_s;   y_dst = y_z;   row = idx - m_qkv;
    } else if (idx < m_qkv + m_z + m_a) {
        qs_base = w_a_qs;   sc_base = w_a_s;   y_dst = y_a;   row = idx - m_qkv - m_z;
    } else if (idx < m_qkv + m_z + m_a + m_b) {
        qs_base = w_b_qs;   sc_base = w_b_s;   y_dst = y_b;   row = idx - m_qkv - m_z - m_a;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * k);
    const float* s_row = sc_base + (uint64_t)row * (k >> 5);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 4;

    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_i8x4_f4(wv.x, x_f4[i * 4u + 0u])
                  + dot_i8x4_f4(wv.y, x_f4[i * 4u + 1u])
                  + dot_i8x4_f4(wv.z, x_f4[i * 4u + 2u])
                  + dot_i8x4_f4(wv.w, x_f4[i * 4u + 3u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) y_dst[row] = acc;
}

// 3-in-1 Fused Full Attention Input Projections (Q8_G32): Q+Gate + K + V in ONE launch!
extern "C" __global__ void full_qkv_proj_q8g32_f32(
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
    uint32_t row;

    if (idx < m_q) {
        qs_base = w_q_qs; sc_base = w_q_s; y_dst = y_q; row = idx;
    } else if (idx < m_q + m_k) {
        qs_base = w_k_qs; sc_base = w_k_s; y_dst = y_k; row = idx - m_q;
    } else if (idx < m_q + m_k + m_v) {
        qs_base = w_v_qs; sc_base = w_v_s; y_dst = y_v; row = idx - m_q - m_k;
    } else {
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(qs_base + (uint64_t)row * k);
    const float* s_row = sc_base + (uint64_t)row * (k >> 5);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 4;

    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_i8x4_f4(wv.x, x_f4[i * 4u + 0u])
                  + dot_i8x4_f4(wv.y, x_f4[i * 4u + 1u])
                  + dot_i8x4_f4(wv.z, x_f4[i * 4u + 2u])
                  + dot_i8x4_f4(wv.w, x_f4[i * 4u + 3u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) y_dst[row] = acc;
}

// Fused Shared Expert Gate + Up + SwiGLU for Q8_G32 (1 launch instead of 3, reads x once).
extern "C" __global__ void shared_gate_up_swiglu_q8g32_f32(
    const int8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const int8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,
    float* __restrict__ out,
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = hidden >> 4;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];
        float4 x0 = x_f4[i * 4u + 0u];
        float4 x1 = x_f4[i * 4u + 1u];
        float4 x2 = x_f4[i * 4u + 2u];
        float4 x3 = x_f4[i * 4u + 3u];
        acc_g = fmaf(dot_i8x4_f4(wg.x, x0) + dot_i8x4_f4(wg.y, x1)
                   + dot_i8x4_f4(wg.z, x2) + dot_i8x4_f4(wg.w, x3), sg, acc_g);
        acc_u = fmaf(dot_i8x4_f4(wu.x, x0) + dot_i8x4_f4(wu.y, x1)
                   + dot_i8x4_f4(wu.z, x2) + dot_i8x4_f4(wu.w, x3), su, acc_u);
    }
    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0u) {
        out[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// Fused Shared Expert Down + Sigmoid(scalar) Residual Add for Q8_G32.
extern "C" __global__ void shared_down_add_gated_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ act,
    const float* __restrict__ gate_scalar,
    float* __restrict__ y_accum,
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
    const float4* a_f4 = reinterpret_cast<const float4*>(act);
    uint32_t num_u4 = inter_dim >> 4;

    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = dot_i8x4_f4(wv.x, a_f4[i * 4u + 0u])
                  + dot_i8x4_f4(wv.y, a_f4[i * 4u + 1u])
                  + dot_i8x4_f4(wv.z, a_f4[i * 4u + 2u])
                  + dot_i8x4_f4(wv.w, a_f4[i * 4u + 3u]);
        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        float g = 1.0f / (1.0f + expf(-gate_scalar[0]));
        y_accum[row] = fmaf(g, acc, y_accum[row]);
    }
}
