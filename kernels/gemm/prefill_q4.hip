#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

#define PREFILL_MAX_B 8u

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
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

// Batch-B (1..=8) weight-sharing Q4_G64 GEMM: reads each Q4 weight ONCE for up to 8 tokens!
// x: [B, K], y: [B, M].
extern "C" __global__ void gemm_q4g64_batch_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m || batch == 0u) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (k >> 1));
    const float* s_row = w_scales + (uint64_t)row * (k >> 6);
    uint32_t num_u4 = k >> 5;
    uint32_t k_f4 = k >> 2;
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 8u;
            float sub = dot_q4x8_f4x2(wv.x, xb[0], xb[1])
                      + dot_q4x8_f4x2(wv.y, xb[2], xb[3])
                      + dot_q4x8_f4x2(wv.z, xb[4], xb[5])
                      + dot_q4x8_f4x2(wv.w, xb[6], xb[7]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }

    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y[(uint64_t)b * m + row] = v;
    }
}

// Batch-B (1..=8) weight-sharing BF16 GEMM.
extern "C" __global__ void gemm_bf16_batch_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m || batch == 0u) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16 + (uint64_t)row * k);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t k_u4 = k >> 3;
    uint32_t k_f4 = k >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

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
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 2u;
            float4 a0 = xb[0], a1 = xb[1];
            float a = acc[b];
            a = fmaf(w0, a0.x, a); a = fmaf(w1, a0.y, a);
            a = fmaf(w2, a0.z, a); a = fmaf(w3, a0.w, a);
            a = fmaf(w4, a1.x, a); a = fmaf(w5, a1.y, a);
            a = fmaf(w6, a1.z, a); a = fmaf(w7, a1.w, a);
            acc[b] = a;
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y[(uint64_t)b * m + row] = v;
    }
}

// Batch-B (1..=8) weight-sharing Q8_G32 GEMM (16-byte coalesced uint4 loads).
extern "C" __global__ void gemm_q8g32_batch_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m || batch == 0u) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * k);
    const float* s_row = w_scales + (uint64_t)row * (k >> 5);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 4;
    uint32_t k_f4 = k >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 4u;
            float sub = dot_i8x4_f4(wv.x, xb[0])
                      + dot_i8x4_f4(wv.y, xb[1])
                      + dot_i8x4_f4(wv.z, xb[2])
                      + dot_i8x4_f4(wv.w, xb[3]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y[(uint64_t)b * m + row] = v;
    }
}

// Batch-B Fused HC Down (Q4_G64) + SiLU AND Block-Inject (BF16).
extern "C" __global__ void hc_down_inject_batch_q4g64_f32(
    const uint8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ x,       // [B, k]
    float* __restrict__ y_down,        // [B, m_down]
    float* __restrict__ y_inj,         // [B, m_inj]
    uint32_t batch,
    uint32_t m_down,
    uint32_t m_inj,
    uint32_t k,
    float inv_scale
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;
    if (idx >= m_down + m_inj || batch == 0u) return;

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t k_f4 = k >> 2;

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc[PREFILL_MAX_B];
        #pragma unroll
        for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;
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
            for (uint32_t b = 0; b < batch; ++b) {
                const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 2u;
                float4 a0 = xb[0], a1 = xb[1];
                float a = acc[b];
                a = fmaf(w0, a0.x, a); a = fmaf(w1, a0.y, a);
                a = fmaf(w2, a0.z, a); a = fmaf(w3, a0.w, a);
                a = fmaf(w4, a1.x, a); a = fmaf(w5, a1.y, a);
                a = fmaf(w6, a1.z, a); a = fmaf(w7, a1.w, a);
                acc[b] = a;
            }
        }
        for (uint32_t b = 0; b < batch; ++b) {
            float v = wave_reduce_sum(acc[b]);
            if (lane == 0u) y_inj[(uint64_t)b * m_inj + row] = v;
        }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * (k >> 1));
    const float* s_row = wd_scales + (uint64_t)row * (k >> 6);
    uint32_t num_u4 = k >> 5;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 8u;
            float sub = dot_q4x8_f4x2(wv.x, xb[0], xb[1])
                      + dot_q4x8_f4x2(wv.y, xb[2], xb[3])
                      + dot_q4x8_f4x2(wv.z, xb[4], xb[5])
                      + dot_q4x8_f4x2(wv.w, xb[6], xb[7]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }

    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y_down[(uint64_t)b * m_down + row] = silu_f32(v * inv_scale);
    }
}

// Batch-B HC Up + Gated Mean for Q4_G64 (8-lane quarter-waves).
extern "C" __global__ void hc_up_gated_mean_batch_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x, // [B, lowrank]
    const float* __restrict__ h_norm,    // [B, hc_count, hidden]
    float* __restrict__ mixed_out,       // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t q_lane = threadIdx.x & 7u;
    uint32_t q_id = threadIdx.x >> 3;
    uint32_t d = blockIdx.x * 32u + q_id;
    if (d >= hidden || batch == 0u) return;

    uint64_t row_q_bytes = lowrank >> 1;
    uint64_t row_s_elems = lowrank >> 6;
    uint32_t num_u4 = lowrank >> 5;
    uint32_t lr_f4 = lowrank >> 2;
    const float4* x_f4 = reinterpret_cast<const float4*>(lowrank_x);
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float mixed[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) mixed[b] = 0.0f;

    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * row_q_bytes);
        const float* s_row = w_scales + row * row_s_elems;

        float acc[PREFILL_MAX_B];
        #pragma unroll
        for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

        for (uint32_t i = q_lane; i < num_u4; i += 8u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            for (uint32_t b = 0; b < batch; ++b) {
                const float4* xb = x_f4 + (uint64_t)b * lr_f4 + i * 8u;
                float sub = dot_q4x8_f4x2(wv.x, xb[0], xb[1])
                          + dot_q4x8_f4x2(wv.y, xb[2], xb[3])
                          + dot_q4x8_f4x2(wv.z, xb[4], xb[5])
                          + dot_q4x8_f4x2(wv.w, xb[6], xb[7]);
                acc[b] = fmaf(sub, scale, acc[b]);
            }
        }
        for (uint32_t b = 0; b < batch; ++b) {
            float v = quarter_wave_reduce_sum(acc[b]);
            if (q_lane == 0u) {
                mixed[b] = fmaf(sigmoid_f32(v), h_norm[(uint64_t)b * hc_stride + row], mixed[b]);
            }
        }
    }

    if (q_lane == 0u) {
        float inv_hc = 1.0f / (float)hc_count;
        for (uint32_t b = 0; b < batch; ++b) {
            mixed_out[(uint64_t)b * hidden + d] = mixed[b] * inv_hc;
        }
    }
}

// Batch-B 4-in-1 Fused LinearAttn Input Projections: QKV + Z + A + B in ONE launch!
extern "C" __global__ void lin_in_proj_qkvzab_batch_q4g64_f32(
    const uint8_t* __restrict__ w_qkv_qs, const float* __restrict__ w_qkv_s,
    const uint8_t* __restrict__ w_z_qs,   const float* __restrict__ w_z_s,
    const uint8_t* __restrict__ w_a_qs,   const float* __restrict__ w_a_s,
    const uint8_t* __restrict__ w_b_qs,   const float* __restrict__ w_b_s,
    const float* __restrict__ x,          // [B, k]
    float* __restrict__ y_qkv,            // [B, m_qkv]
    float* __restrict__ y_z,              // [B, m_z]
    float* __restrict__ y_a,              // [B, m_a]
    float* __restrict__ y_b,              // [B, m_b]
    uint32_t batch,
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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 5;
    uint32_t k_f4 = k >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 8u;
            float sub = dot_q4x8_f4x2(wv.x, xb[0], xb[1])
                      + dot_q4x8_f4x2(wv.y, xb[2], xb[3])
                      + dot_q4x8_f4x2(wv.z, xb[4], xb[5])
                      + dot_q4x8_f4x2(wv.w, xb[6], xb[7]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y_dst[(uint64_t)b * m_cur + row] = v;
    }
}

// Batch-B Shared Expert Gate+Up+SwiGLU for Q4_G64.
extern "C" __global__ void shared_gate_up_swiglu_batch_q4g64_f32(
    const uint8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,   // [B, hidden]
    float* __restrict__ out,       // [B, inter_dim]
    uint32_t batch,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= inter_dim || batch == 0u) return;

    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_qs + (uint64_t)row * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_qs + (uint64_t)row * row_q_bytes);
    const float* sg_row = wg_scales + (uint64_t)row * row_s_elems;
    const float* su_row = wu_scales + (uint64_t)row * row_s_elems;
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = hidden >> 5;
    uint32_t h_f4 = hidden >> 2;

    float g[PREFILL_MAX_B], u[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) { g[b] = 0.0f; u[b] = 0.0f; }

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i], wu = wu_u4[i];
        float sg = sg_row[i >> 1], su = su_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * h_f4 + i * 8u;
            g[b] = fmaf(dot_q4x8_f4x2(wg.x, xb[0], xb[1]) + dot_q4x8_f4x2(wg.y, xb[2], xb[3])
                      + dot_q4x8_f4x2(wg.z, xb[4], xb[5]) + dot_q4x8_f4x2(wg.w, xb[6], xb[7]), sg, g[b]);
            u[b] = fmaf(dot_q4x8_f4x2(wu.x, xb[0], xb[1]) + dot_q4x8_f4x2(wu.y, xb[2], xb[3])
                      + dot_q4x8_f4x2(wu.z, xb[4], xb[5]) + dot_q4x8_f4x2(wu.w, xb[6], xb[7]), su, u[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float gv = wave_reduce_sum(g[b]);
        float uv = wave_reduce_sum(u[b]);
        if (lane == 0u) out[(uint64_t)b * inter_dim + row] = silu_f32(gv) * uv;
    }
}

// Batch-B Shared Expert Down + Gated Residual Add for Q4_G64.
extern "C" __global__ void shared_down_add_gated_batch_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,           // [B, inter_dim]
    const float* __restrict__ gate_scalar, // [B]
    float* __restrict__ dst,               // [B, hidden]
    uint32_t batch,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    if (row >= hidden || batch == 0u) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (inter_dim >> 1));
    const float* s_row = w_scales + (uint64_t)row * (inter_dim >> 6);
    const float4* h_f4 = reinterpret_cast<const float4*>(h);
    uint32_t num_u4 = inter_dim >> 5;
    uint32_t i_f4 = inter_dim >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = sub_lane; i < num_u4; i += 16u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* hb = h_f4 + (uint64_t)b * i_f4 + i * 8u;
            float sub = dot_q4x8_f4x2(wv.x, hb[0], hb[1])
                      + dot_q4x8_f4x2(wv.y, hb[2], hb[3])
                      + dot_q4x8_f4x2(wv.z, hb[4], hb[5])
                      + dot_q4x8_f4x2(wv.w, hb[6], hb[7]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = half_wave_reduce_sum(acc[b]);
        if (sub_lane == 0u) {
            float g = sigmoid_f32(gate_scalar[b]);
            dst[(uint64_t)b * hidden + row] = fmaf(g, v, dst[(uint64_t)b * hidden + row]);
        }
    }
}

// Batch-B MoE Top-K Gate+Up+SwiGLU for Q4_G64. Grid: ((inter_dim+3)/4, top_k, batch), Block: (128, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu_batch_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out_h,
    uint32_t batch,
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
    if (col >= inter_dim || slot >= top_k || tok >= batch) return;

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
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i], wu = wu_u4[i];
        float sg = sg_row[i >> 1], su = su_row[i >> 1];
        float4 x0 = x_f4[i * 8u + 0u], x1 = x_f4[i * 8u + 1u];
        float4 x2 = x_f4[i * 8u + 2u], x3 = x_f4[i * 8u + 3u];
        float4 x4 = x_f4[i * 8u + 4u], x5 = x_f4[i * 8u + 5u];
        float4 x6 = x_f4[i * 8u + 6u], x7 = x_f4[i * 8u + 7u];
        acc_g = fmaf(dot_q4x8_f4x2(wg.x, x0, x1) + dot_q4x8_f4x2(wg.y, x2, x3)
                   + dot_q4x8_f4x2(wg.z, x4, x5) + dot_q4x8_f4x2(wg.w, x6, x7), sg, acc_g);
        acc_u = fmaf(dot_q4x8_f4x2(wu.x, x0, x1) + dot_q4x8_f4x2(wu.y, x2, x3)
                   + dot_q4x8_f4x2(wu.z, x4, x5) + dot_q4x8_f4x2(wu.w, x6, x7), su, acc_u);
    }
    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0u) {
        out_h[((uint64_t)tok * top_k + slot) * inter_dim + col] = silu_f32(acc_g) * acc_u;
    }
}

// Batch-B MoE Top-K Down + Weighted Accum for Q4_G64. Grid: ((hidden+15)/16, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_topk_down_accum_batch_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    float* __restrict__ out_y,
    uint32_t batch,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t sub_lane = threadIdx.x & 15u;
    uint32_t sub_id = threadIdx.x >> 4;
    uint32_t row = blockIdx.x * 16u + sub_id;
    uint32_t tok = blockIdx.y;
    if (row >= hidden || tok >= batch) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 5;

    float total = 0.0f;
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
    if (sub_lane == 0u) out_y[(uint64_t)tok * hidden + row] = total;
}

// Batch-B Causal Conv1d (kernel_dim=4) sequentially advancing conv_state across B tokens in 1 launch!
extern "C" __global__ void causal_conv1d_batch_f32_bf16w(
    const float* __restrict__ x_new,        // [B, channels]
    float* __restrict__ conv_state,         // [channels, 3]
    const uint16_t* __restrict__ weight_bf16, // [channels, 4]
    float* __restrict__ out,                // [B, channels]
    uint32_t batch,
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = conv_state + (uint64_t)c * 3u;
    const uint16_t* w = weight_bf16 + (uint64_t)c * 4u;
    float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (uint32_t b = 0; b < batch; ++b) {
        float x = x_new[(uint64_t)b * channels + c];
        float a = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(uint64_t)b * channels + c] = silu_f32(a);
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// Parallel Batch Causal Conv1D (k=4, 16 tokens/block across batch -> 4096 blocks on 40 CUs!).
// Read-only on conv_state so all batch tiles run 100% in parallel with zero data race.
// Grid: ((channels + 255) / 256, (batch + 15) / 16, 1), Block: (256, 1, 1).
extern "C" __global__ void causal_conv1d_parallel_f32_bf16w(
    const float* __restrict__ x_new,
    const float* __restrict__ conv_state,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b0 = blockIdx.y * 16u;
    if (c >= channels || b0 >= batch) return;

    const uint16_t* w = weight_bf16 + (uint64_t)c * 4u;
    float w0 = bf16_to_f32(w[0]);
    float w1 = bf16_to_f32(w[1]);
    float w2 = bf16_to_f32(w[2]);
    float w3 = bf16_to_f32(w[3]);

    float s0, s1, s2;
    if (b0 == 0u) {
        const float* st = conv_state + (uint64_t)c * 3u;
        s0 = st[0]; s1 = st[1]; s2 = st[2];
    } else {
        s0 = x_new[(uint64_t)(b0 - 3u) * channels + c];
        s1 = x_new[(uint64_t)(b0 - 2u) * channels + c];
        s2 = x_new[(uint64_t)(b0 - 1u) * channels + c];
    }

    uint32_t b_end = b0 + 16u;
    if (b_end > batch) b_end = batch;
    for (uint32_t b = b0; b < b_end; ++b) {
        float x = x_new[(uint64_t)b * channels + c];
        float a = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(uint64_t)b * channels + c] = silu_f32(a);
        s0 = s1; s1 = s2; s2 = x;
    }
}

extern "C" __global__ void causal_conv1d_update_state_f32(
    const float* __restrict__ x_new,
    float* __restrict__ conv_state,
    uint32_t batch,
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || batch == 0u) return;
    float* st = conv_state + (uint64_t)c * 3u;
    if (batch >= 3u) {
        st[0] = x_new[(uint64_t)(batch - 3u) * channels + c];
        st[1] = x_new[(uint64_t)(batch - 2u) * channels + c];
        st[2] = x_new[(uint64_t)(batch - 1u) * channels + c];
    } else if (batch == 2u) {
        st[0] = st[2];
        st[1] = x_new[c];
        st[2] = x_new[(uint64_t)channels + c];
    } else {
        st[0] = st[1];
        st[1] = st[2];
        st[2] = x_new[c];
    }
}

// Batch-B Fused float4 Gated DeltaNet + Sigmoid-Gated RMSNorm across B tokens in ONE launch!
// Keeps state_s hot in L2 cache across all B steps!
// Grid: (num_v_heads, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void gated_deltanet_rmsnorm_batch_f32(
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
    uint32_t lane = threadIdx.x;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];

    float4* s_head = reinterpret_cast<float4*>(state_s + (uint64_t)vh * 128u * 128u);
    uint32_t base_j = lane * 4u;
    float nw0 = bf16_to_f32(norm_w[base_j + 0u]);
    float nw1 = bf16_to_f32(norm_w[base_j + 1u]);
    float nw2 = bf16_to_f32(norm_w[base_j + 2u]);
    float nw3 = bf16_to_f32(norm_w[base_j + 3u]);

    for (uint32_t b = 0; b < batch; ++b) {
        const float* qkv_b = mixed_qkv + (uint64_t)b * qkv_stride;
        const float* q_ptr = qkv_b + (uint64_t)kh * 128u;
        const float* k_ptr = qkv_b + key_dim + (uint64_t)kh * 128u;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (uint32_t i = lane; i < 128u; i += 32u) {
            float qv = q_ptr[i], kv = k_ptr[i];
            s_q[i] = qv; s_k[i] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        float inv_qn = rsqrtf(wave_reduce_sum(q_sq) + eps) * rsqrtf(128.0f);
        float inv_kn = rsqrtf(wave_reduce_sum(k_sq) + eps);
        for (uint32_t i = lane; i < 128u; i += 32u) {
            s_q[i] *= inv_qn;
            s_k[i] *= inv_kn;
        }

        float decay = decay_all[b * num_v_heads + vh];
        float beta = beta_all[b * num_v_heads + vh];
        const float4* v_f4 = reinterpret_cast<const float4*>(qkv_b + key_dim * 2u + (uint64_t)vh * 128u);
        float4 v_val = v_f4[lane];

        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0; i < 128u; ++i) {
            float4 sv = s_head[i * 32u + lane];
            float kd = s_k[i] * decay;
            vp0 = fmaf(sv.x, kd, vp0);
            vp1 = fmaf(sv.y, kd, vp1);
            vp2 = fmaf(sv.z, kd, vp2);
            vp3 = fmaf(sv.w, kd, vp3);
        }
        float d0 = beta * (v_val.x - vp0);
        float d1 = beta * (v_val.y - vp1);
        float d2 = beta * (v_val.z - vp2);
        float d3 = beta * (v_val.w - vp3);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0; i < 128u; ++i) {
            uint32_t idx = i * 32u + lane;
            float4 sv = s_head[idx];
            float ki = s_k[i], qi = s_q[i];
            float4 sn;
            sn.x = fmaf(ki, d0, sv.x * decay);
            sn.y = fmaf(ki, d1, sv.y * decay);
            sn.z = fmaf(ki, d2, sv.z * decay);
            sn.w = fmaf(ki, d3, sv.w * decay);
            s_head[idx] = sn;
            o0 = fmaf(sn.x, qi, o0);
            o1 = fmaf(sn.y, qi, o1);
            o2 = fmaf(sn.z, qi, o2);
            o3 = fmaf(sn.w, qi, o3);
        }

        float sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
        float inv_rms = rsqrtf(wave_reduce_sum(sq) * (1.0f / 128.0f) + eps);
        const float4* z_f4 = reinterpret_cast<const float4*>(gate_z + (uint64_t)b * val_dim + (uint64_t)vh * 128u);
        float4 zv = z_f4[lane];
        float4 out4;
        out4.x = o0 * inv_rms * nw0 * sigmoid_f32(zv.x);
        out4.y = o1 * inv_rms * nw1 * sigmoid_f32(zv.y);
        out4.z = o2 * inv_rms * nw2 * sigmoid_f32(zv.z);
        out4.w = o3 * inv_rms * nw3 * sigmoid_f32(zv.w);
        float4* dst_f4 = reinterpret_cast<float4*>(out_normed + (uint64_t)b * val_dim + (uint64_t)vh * 128u);
        dst_f4[lane] = out4;
    }
}

__device__ __forceinline__ uint16_t prefill_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Batch-B BF16 KV cache append at [base_pos .. base_pos + batch).
extern "C" __global__ void kv_cache_append_batch_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint32_t base_pos,
    uint32_t batch,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= kv_dim || b >= batch) return;
    uint64_t dst = (uint64_t)(base_pos + b) * kv_dim + i;
    uint64_t src = (uint64_t)b * kv_dim + i;
    k_cache[dst] = prefill_f32_to_bf16_rn(k_new[src]);
    v_cache[dst] = prefill_f32_to_bf16_rn(v_new[src]);
}

// Batch-B Causal BF16-KV GQA Attention: tok b attends to [0 ..= base_pos + b].
// Grid: (num_q_heads, batch, 1), Block: (head_dim=256, 1, 1).
extern "C" __global__ void gqa_causal_attn_batch_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t base_pos,
    uint32_t batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || tok >= batch || num_kv_heads == 0u) return;

    uint32_t seq_len = base_pos + tok + 1u;
    uint32_t lane = d & 31u;
    uint32_t wave = d >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t q_stride = (uint64_t)num_q_heads * head_dim;
    float q_val = (d < head_dim) ? q[tok * q_stride + (uint64_t)qh * head_dim + d] : 0.0f;

    __shared__ float s_wave[8];
    __shared__ float s_score;

    float m_run = -1e30f, l_run = 0.0f, acc_v = 0.0f;
    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;
    uint64_t head_off = (uint64_t)kvh * head_dim + d;

    for (uint32_t t = 0; t < seq_len; ++t) {
        uint64_t idx = (uint64_t)t * kv_stride + head_off;
        float k_val = (d < head_dim) ? bf16_to_f32(k_cache[idx]) : 0.0f;
        float wsum = wave_reduce_sum(q_val * k_val);
        if (lane == 0u) s_wave[wave] = wsum;
        __syncthreads();
        if (wave == 0u) {
            float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0u) s_score = tot * attn_scale;
        }
        __syncthreads();
        float score = s_score;
        float v_val = (d < head_dim) ? bf16_to_f32(v_cache[idx]) : 0.0f;
        if (t == 0u) {
            m_run = score; l_run = 1.0f; acc_v = v_val;
        } else {
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float p = expf(score - m_new);
            l_run = l_run * alpha + p;
            acc_v = fmaf(p, v_val, acc_v * alpha);
            m_run = m_new;
        }
    }
    if (d < head_dim) {
        out[tok * q_stride + (uint64_t)qh * head_dim + d] = (l_run > 0.0f) ? (acc_v / l_run) : 0.0f;
    }
}

// Batch-B helpers (repeat_streams, hc_broadcast_inject, rmsnorm_grouped, deltanet_decay_beta, ple_gated_value, dilated_conv1d)
extern "C" __global__ void repeat_streams_batch_f32(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t batch, uint32_t hc_count, uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (d >= hidden || tok >= batch) return;
    float v = src[(uint64_t)tok * hidden + d];
    uint64_t base = (uint64_t)tok * hc_count * hidden;
    for (uint32_t s = 0; s < hc_count; ++s) dst[base + (uint64_t)s * hidden + d] = v;
}

extern "C" __global__ void hc_broadcast_inject_batch_f32(
    float* __restrict__ hyper_streams, const float* __restrict__ block_out, const float* __restrict__ inj_logits,
    uint32_t batch, uint32_t hc_count, uint32_t hidden
) {
    uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d = d4 * 4u;
    uint32_t tok = blockIdx.y;
    if (d >= hidden || tok >= batch) return;
    uint64_t h_base = (uint64_t)tok * hc_count * hidden;
    const float* inj = inj_logits + (uint64_t)tok * hc_count;
    float inv_hc = 1.0f / (float)hc_count;
    if (d + 3u < hidden) {
        float4 bo = *reinterpret_cast<const float4*>(block_out + (uint64_t)tok * hidden + d);
        for (uint32_t s = 0; s < hc_count; ++s) {
            float w = 2.0f * sigmoid_f32(inj[s] * inv_hc);
            float4* dst = reinterpret_cast<float4*>(hyper_streams + h_base + (uint64_t)s * hidden + d);
            float4 hs = *dst;
            hs.x = fmaf(w, bo.x, hs.x);
            hs.y = fmaf(w, bo.y, hs.y);
            hs.z = fmaf(w, bo.z, hs.z);
            hs.w = fmaf(w, bo.w, hs.w);
            *dst = hs;
        }
    } else {
        for (uint32_t i = d; i < hidden && i < d + 4u; ++i) {
            float bo = block_out[(uint64_t)tok * hidden + i];
            for (uint32_t s = 0; s < hc_count; ++s) {
                float w = 2.0f * sigmoid_f32(inj[s] * inv_hc);
                hyper_streams[h_base + (uint64_t)s * hidden + i] =
                    fmaf(w, bo, hyper_streams[h_base + (uint64_t)s * hidden + i]);
            }
        }
    }
}

extern "C" __global__ void rmsnorm_grouped_batch_f32_bf16w(
    const float* __restrict__ x, const uint16_t* __restrict__ weight_bf16, float* __restrict__ out,
    uint32_t batch, uint32_t num_groups, uint32_t group_size, float eps, float weight_offset
) {
    uint32_t g = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (g >= num_groups || tok >= batch) return;
    uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    uint64_t offset = ((uint64_t)tok * num_groups + g) * group_size;
    const float* x_g = x + offset;
    float* o_g = out + offset;
    const uint16_t* w_g = weight_bf16 + (uint64_t)g * group_size;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += blockDim.x) { float v = x_g[i]; sum_sq += v * v; }
    sum_sq = wave_reduce_sum(sum_sq);
    __shared__ float s_wave[8];
    if (lane == 0u) s_wave[wave] = sum_sq;
    __syncthreads();
    if (wave == 0u) {
        float tot = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0u) s_wave[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    float inv_rms = s_wave[0];
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        o_g[i] = x_g[i] * inv_rms * (weight_offset + bf16_to_f32(w_g[i]));
    }
}

extern "C" __global__ void deltanet_decay_beta_batch_f32(
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const uint16_t* __restrict__ a_log_bf16, const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ decay_out, float* __restrict__ beta_out,
    uint32_t batch, uint32_t num_v_heads
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (h >= num_v_heads || tok >= batch) return;
    uint32_t idx = tok * num_v_heads + h;
    float a = a_in[idx], b = b_in[idx];
    float a_log = bf16_to_f32(a_log_bf16[h]);
    float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    float sp = (a + dt_b > 20.0f) ? (a + dt_b) : log1pf(expf(a + dt_b));
    decay_out[idx] = expf(-expf(a_log) * sp);
    beta_out[idx] = sigmoid_f32(b);
}

extern "C" __global__ void ple_gated_value_batch_f32(
    const float* __restrict__ key_normed, const float* __restrict__ query_normed,
    const float* __restrict__ value, float* __restrict__ out,
    uint32_t batch, uint32_t hc_count, uint32_t hidden
) {
    uint32_t s = blockIdx.x, tok = blockIdx.y;
    if (s >= hc_count || tok >= batch) return;
    uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    uint64_t off = ((uint64_t)tok * hc_count + s) * hidden;
    const float* k_s = key_normed + off;
    const float* q_s = query_normed + off;
    const float* v_t = value + (uint64_t)tok * hidden;
    float* o_s = out + off;
    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) dot = fmaf(k_s[d], q_s[d], dot);
    dot = wave_reduce_sum(dot);
    __shared__ float s_wave[8];
    if (lane == 0u) s_wave[wave] = dot;
    __syncthreads();
    if (wave == 0u) {
        float tot = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0u) {
            float g = tot * rsqrtf((float)hidden);
            float sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sign;
            s_wave[0] = sigmoid_f32(gs);
        }
    }
    __syncthreads();
    float gate_s = s_wave[0];
    for (uint32_t d = tid; d < hidden; d += blockDim.x) o_s[d] = gate_s * v_t[d];
}

extern "C" __global__ void dilated_conv1d_batch_f32_bf16w(
    const float* __restrict__ x_new, float* __restrict__ conv_state,
    const uint16_t* __restrict__ weight_bf16, float* __restrict__ out,
    uint32_t batch, uint32_t channels, uint32_t kernel_dim, uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;
    uint32_t state_len = (kernel_dim - 1u) * dilation;
    float* st = conv_state + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;
    for (uint32_t b = 0; b < batch; ++b) {
        float acc = 0.0f;
        for (uint32_t k = 0; k + 1u < kernel_dim; ++k) {
            acc = fmaf(st[k * dilation], bf16_to_f32(w[k]), acc);
        }
        float x = x_new[(uint64_t)b * channels + c];
        acc = fmaf(x, bf16_to_f32(w[kernel_dim - 1u]), acc);
        out[(uint64_t)b * channels + c] = silu_f32(acc);
        for (uint32_t i = 0; i + 1u < state_len; ++i) st[i] = st[i + 1u];
        if (state_len > 0u) st[state_len - 1u] = x;
    }
}

// ==================== Dedicated Zero-Spill Batch-3 Kernels (MTP K=2 Verify) ====================
// Separate __global__ entry points ensure AMDGPU allocates minimal VGPRs (3 scalar accumulators,
// zero local-memory scratch spills, maximum wave occupancy on RDNA 3.5 gfx1151)!

// Lean unpack-once 4-nibble-at-a-time Q4_G64 dot for 3 tokens (minimal VGPR pressure!).
__device__ __forceinline__ void dot3_q4x8_f4x2(
    uint32_t p,
    float4 a0, float4 a1,
    float4 b0, float4 b1,
    float4 c0, float4 c1,
    float& s0, float& s1, float& s2
) {
    float sa = (a0.x + a0.y) + (a0.z + a0.w) + (a1.x + a1.y) + (a1.z + a1.w);
    float sb = (b0.x + b0.y) + (b0.z + b0.w) + (b1.x + b1.y) + (b1.z + b1.w);
    float sc = (c0.x + c0.y) + (c0.z + c0.w) + (c1.x + c1.y) + (c1.z + c1.w);
    float w0 = (float)(p & 0xFu),         w1 = (float)((p >> 4)  & 0xFu);
    float w2 = (float)((p >> 8)  & 0xFu), w3 = (float)((p >> 12) & 0xFu);
    s0 = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a0.z, fmaf(w3, a0.w, fmaf(-8.0f, sa, s0)))));
    s1 = fmaf(w0, b0.x, fmaf(w1, b0.y, fmaf(w2, b0.z, fmaf(w3, b0.w, fmaf(-8.0f, sb, s1)))));
    s2 = fmaf(w0, c0.x, fmaf(w1, c0.y, fmaf(w2, c0.z, fmaf(w3, c0.w, fmaf(-8.0f, sc, s2)))));
    w0 = (float)((p >> 16) & 0xFu); w1 = (float)((p >> 20) & 0xFu);
    w2 = (float)((p >> 24) & 0xFu); w3 = (float)((p >> 28) & 0xFu);
    s0 = fmaf(w0, a1.x, fmaf(w1, a1.y, fmaf(w2, a1.z, fmaf(w3, a1.w, s0))));
    s1 = fmaf(w0, b1.x, fmaf(w1, b1.y, fmaf(w2, b1.z, fmaf(w3, b1.w, s1))));
    s2 = fmaf(w0, c1.x, fmaf(w1, c1.y, fmaf(w2, c1.z, fmaf(w3, c1.w, s2))));
}

extern "C" __global__ void gemv3_q4g64_f32(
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
    uint32_t num_u4 = k >> 5;
    uint32_t k_f4 = k >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = x0 + k_f4;
    const float4* x2 = x0 + (uint64_t)k_f4 * 2u;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 3u) * 32u) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        uint32_t o = i * 8u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_q4x8_f4x2(wv.x, x0[o], x0[o+1], x1[o], x1[o+1], x2[o], x2[o+1], s0, s1, s2);
        dot3_q4x8_f4x2(wv.y, x0[o+2], x0[o+3], x1[o+2], x1[o+3], x2[o+2], x2[o+3], s0, s1, s2);
        dot3_q4x8_f4x2(wv.z, x0[o+4], x0[o+5], x1[o+4], x1[o+5], x2[o+4], x2[o+5], s0, s1, s2);
        dot3_q4x8_f4x2(wv.w, x0[o+6], x0[o+7], x1[o+6], x1[o+7], x2[o+6], x2[o+7], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) { y[row] = a0; y[m + row] = a1; y[(uint64_t)m * 2u + row] = a2; }
}

extern "C" __global__ void gemv3_bf16_f32(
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
    uint32_t k_u4 = k >> 3;
    uint32_t k_f4 = k >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = x0 + k_f4;
    const float4* x2 = x0 + (uint64_t)k_f4 * 2u;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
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
        uint32_t o = i * 2u;
        {
            float4 a0 = x0[o], a1 = x0[o + 1u];
            r0 = fmaf(w0, a0.x, r0); r0 = fmaf(w1, a0.y, r0);
            r0 = fmaf(w2, a0.z, r0); r0 = fmaf(w3, a0.w, r0);
            r0 = fmaf(w4, a1.x, r0); r0 = fmaf(w5, a1.y, r0);
            r0 = fmaf(w6, a1.z, r0); r0 = fmaf(w7, a1.w, r0);
        }
        {
            float4 a0 = x1[o], a1 = x1[o + 1u];
            r1 = fmaf(w0, a0.x, r1); r1 = fmaf(w1, a0.y, r1);
            r1 = fmaf(w2, a0.z, r1); r1 = fmaf(w3, a0.w, r1);
            r1 = fmaf(w4, a1.x, r1); r1 = fmaf(w5, a1.y, r1);
            r1 = fmaf(w6, a1.z, r1); r1 = fmaf(w7, a1.w, r1);
        }
        {
            float4 a0 = x2[o], a1 = x2[o + 1u];
            r2 = fmaf(w0, a0.x, r2); r2 = fmaf(w1, a0.y, r2);
            r2 = fmaf(w2, a0.z, r2); r2 = fmaf(w3, a0.w, r2);
            r2 = fmaf(w4, a1.x, r2); r2 = fmaf(w5, a1.y, r2);
            r2 = fmaf(w6, a1.z, r2); r2 = fmaf(w7, a1.w, r2);
        }
    }
    r0 = wave_reduce_sum(r0); r1 = wave_reduce_sum(r1); r2 = wave_reduce_sum(r2);
    if (lane == 0u) { y[row] = r0; y[m + row] = r1; y[(uint64_t)m * 2u + row] = r2; }
}

extern "C" __global__ void hc_down_inject3_q4g64_f32(
    const uint8_t* __restrict__ wd_qs,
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

    uint32_t k_f4 = k >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = x0 + k_f4;
    const float4* x2 = x0 + (uint64_t)k_f4 * 2u;

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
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
            uint32_t o = i * 2u;
            {
                float4 a0 = x0[o], a1 = x0[o + 1u];
                r0 = fmaf(w0, a0.x, r0); r0 = fmaf(w1, a0.y, r0);
                r0 = fmaf(w2, a0.z, r0); r0 = fmaf(w3, a0.w, r0);
                r0 = fmaf(w4, a1.x, r0); r0 = fmaf(w5, a1.y, r0);
                r0 = fmaf(w6, a1.z, r0); r0 = fmaf(w7, a1.w, r0);
            }
            {
                float4 a0 = x1[o], a1 = x1[o + 1u];
                r1 = fmaf(w0, a0.x, r1); r1 = fmaf(w1, a0.y, r1);
                r1 = fmaf(w2, a0.z, r1); r1 = fmaf(w3, a0.w, r1);
                r1 = fmaf(w4, a1.x, r1); r1 = fmaf(w5, a1.y, r1);
                r1 = fmaf(w6, a1.z, r1); r1 = fmaf(w7, a1.w, r1);
            }
            {
                float4 a0 = x2[o], a1 = x2[o + 1u];
                r2 = fmaf(w0, a0.x, r2); r2 = fmaf(w1, a0.y, r2);
                r2 = fmaf(w2, a0.z, r2); r2 = fmaf(w3, a0.w, r2);
                r2 = fmaf(w4, a1.x, r2); r2 = fmaf(w5, a1.y, r2);
                r2 = fmaf(w6, a1.z, r2); r2 = fmaf(w7, a1.w, r2);
            }
        }
        r0 = wave_reduce_sum(r0); r1 = wave_reduce_sum(r1); r2 = wave_reduce_sum(r2);
        if (lane == 0u) { y_inj[row] = r0; y_inj[m_inj + row] = r1; y_inj[(uint64_t)m_inj * 2u + row] = r2; }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * (k >> 1));
    const float* s_row = wd_scales + (uint64_t)row * (k >> 6);
    uint32_t num_u4 = k >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        uint32_t o = i * 8u;
        a0 = fmaf(dot_q4x8_f4x2(wv.x, x0[o], x0[o+1]) + dot_q4x8_f4x2(wv.y, x0[o+2], x0[o+3])
                + dot_q4x8_f4x2(wv.z, x0[o+4], x0[o+5]) + dot_q4x8_f4x2(wv.w, x0[o+6], x0[o+7]), sc, a0);
        a1 = fmaf(dot_q4x8_f4x2(wv.x, x1[o], x1[o+1]) + dot_q4x8_f4x2(wv.y, x1[o+2], x1[o+3])
                + dot_q4x8_f4x2(wv.z, x1[o+4], x1[o+5]) + dot_q4x8_f4x2(wv.w, x1[o+6], x1[o+7]), sc, a1);
        a2 = fmaf(dot_q4x8_f4x2(wv.x, x2[o], x2[o+1]) + dot_q4x8_f4x2(wv.y, x2[o+2], x2[o+3])
                + dot_q4x8_f4x2(wv.z, x2[o+4], x2[o+5]) + dot_q4x8_f4x2(wv.w, x2[o+6], x2[o+7]), sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) {
        y_down[row] = silu_f32(a0 * inv_scale);
        y_down[m_down + row] = silu_f32(a1 * inv_scale);
        y_down[(uint64_t)m_down * 2u + row] = silu_f32(a2 * inv_scale);
    }
}

extern "C" __global__ void hc_up_gated_mean3_q4g64_f32(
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
    uint32_t lr_f4 = lowrank >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(lowrank_x);
    const float4* x1 = x0 + lr_f4;
    const float4* x2 = x0 + (uint64_t)lr_f4 * 2u;
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * row_q_bytes);
        const float* s_row = w_scales + row * row_s_elems;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint32_t i = q_lane; i < num_u4; i += 8u) {
            uint4 wv = w_u4[i];
            float sc = s_row[i >> 1];
            uint32_t o = i * 8u;
            a0 = fmaf(dot_q4x8_f4x2(wv.x, x0[o], x0[o+1]) + dot_q4x8_f4x2(wv.y, x0[o+2], x0[o+3])
                    + dot_q4x8_f4x2(wv.z, x0[o+4], x0[o+5]) + dot_q4x8_f4x2(wv.w, x0[o+6], x0[o+7]), sc, a0);
            a1 = fmaf(dot_q4x8_f4x2(wv.x, x1[o], x1[o+1]) + dot_q4x8_f4x2(wv.y, x1[o+2], x1[o+3])
                    + dot_q4x8_f4x2(wv.z, x1[o+4], x1[o+5]) + dot_q4x8_f4x2(wv.w, x1[o+6], x1[o+7]), sc, a1);
            a2 = fmaf(dot_q4x8_f4x2(wv.x, x2[o], x2[o+1]) + dot_q4x8_f4x2(wv.y, x2[o+2], x2[o+3])
                    + dot_q4x8_f4x2(wv.z, x2[o+4], x2[o+5]) + dot_q4x8_f4x2(wv.w, x2[o+6], x2[o+7]), sc, a2);
        }
        a0 = quarter_wave_reduce_sum(a0);
        a1 = quarter_wave_reduce_sum(a1);
        a2 = quarter_wave_reduce_sum(a2);
        if (q_lane == 0u) {
            m0 = fmaf(sigmoid_f32(a0), h_norm[row], m0);
            m1 = fmaf(sigmoid_f32(a1), h_norm[hc_stride + row], m1);
            m2 = fmaf(sigmoid_f32(a2), h_norm[hc_stride * 2u + row], m2);
        }
    }
    if (q_lane == 0u) {
        float inv_hc = 1.0f / (float)hc_count;
        mixed_out[d] = m0 * inv_hc;
        mixed_out[hidden + d] = m1 * inv_hc;
        mixed_out[(uint64_t)hidden * 2u + d] = m2 * inv_hc;
    }
}

extern "C" __global__ void lin_in_proj_qkvzab3_q4g64_f32(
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
    uint32_t num_u4 = k >> 5;
    uint32_t k_f4 = k >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = x0 + k_f4;
    const float4* x2 = x0 + (uint64_t)k_f4 * 2u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        uint32_t o = i * 8u;
        a0 = fmaf(dot_q4x8_f4x2(wv.x, x0[o], x0[o+1]) + dot_q4x8_f4x2(wv.y, x0[o+2], x0[o+3])
                + dot_q4x8_f4x2(wv.z, x0[o+4], x0[o+5]) + dot_q4x8_f4x2(wv.w, x0[o+6], x0[o+7]), sc, a0);
        a1 = fmaf(dot_q4x8_f4x2(wv.x, x1[o], x1[o+1]) + dot_q4x8_f4x2(wv.y, x1[o+2], x1[o+3])
                + dot_q4x8_f4x2(wv.z, x1[o+4], x1[o+5]) + dot_q4x8_f4x2(wv.w, x1[o+6], x1[o+7]), sc, a1);
        a2 = fmaf(dot_q4x8_f4x2(wv.x, x2[o], x2[o+1]) + dot_q4x8_f4x2(wv.y, x2[o+2], x2[o+3])
                + dot_q4x8_f4x2(wv.z, x2[o+4], x2[o+5]) + dot_q4x8_f4x2(wv.w, x2[o+6], x2[o+7]), sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) { y_dst[row] = a0; y_dst[m_cur + row] = a1; y_dst[(uint64_t)m_cur * 2u + row] = a2; }
}

extern "C" __global__ void shared_gate_up_swiglu3_q4g64_f32(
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
    uint32_t num_u4 = hidden >> 5;
    uint32_t h_f4 = hidden >> 2;
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = x0 + h_f4;
    const float4* x2 = x0 + (uint64_t)h_f4 * 2u;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i], wu = wu_u4[i];
        float sg = sg_row[i >> 1], su = su_row[i >> 1];
        uint32_t o = i * 8u;
        g0 = fmaf(dot_q4x8_f4x2(wg.x, x0[o], x0[o+1]) + dot_q4x8_f4x2(wg.y, x0[o+2], x0[o+3])
                + dot_q4x8_f4x2(wg.z, x0[o+4], x0[o+5]) + dot_q4x8_f4x2(wg.w, x0[o+6], x0[o+7]), sg, g0);
        u0 = fmaf(dot_q4x8_f4x2(wu.x, x0[o], x0[o+1]) + dot_q4x8_f4x2(wu.y, x0[o+2], x0[o+3])
                + dot_q4x8_f4x2(wu.z, x0[o+4], x0[o+5]) + dot_q4x8_f4x2(wu.w, x0[o+6], x0[o+7]), su, u0);
        g1 = fmaf(dot_q4x8_f4x2(wg.x, x1[o], x1[o+1]) + dot_q4x8_f4x2(wg.y, x1[o+2], x1[o+3])
                + dot_q4x8_f4x2(wg.z, x1[o+4], x1[o+5]) + dot_q4x8_f4x2(wg.w, x1[o+6], x1[o+7]), sg, g1);
        u1 = fmaf(dot_q4x8_f4x2(wu.x, x1[o], x1[o+1]) + dot_q4x8_f4x2(wu.y, x1[o+2], x1[o+3])
                + dot_q4x8_f4x2(wu.z, x1[o+4], x1[o+5]) + dot_q4x8_f4x2(wu.w, x1[o+6], x1[o+7]), su, u1);
        g2 = fmaf(dot_q4x8_f4x2(wg.x, x2[o], x2[o+1]) + dot_q4x8_f4x2(wg.y, x2[o+2], x2[o+3])
                + dot_q4x8_f4x2(wg.z, x2[o+4], x2[o+5]) + dot_q4x8_f4x2(wg.w, x2[o+6], x2[o+7]), sg, g2);
        u2 = fmaf(dot_q4x8_f4x2(wu.x, x2[o], x2[o+1]) + dot_q4x8_f4x2(wu.y, x2[o+2], x2[o+3])
                + dot_q4x8_f4x2(wu.z, x2[o+4], x2[o+5]) + dot_q4x8_f4x2(wu.w, x2[o+6], x2[o+7]), su, u2);
    }
    g0 = wave_reduce_sum(g0); u0 = wave_reduce_sum(u0);
    g1 = wave_reduce_sum(g1); u1 = wave_reduce_sum(u1);
    g2 = wave_reduce_sum(g2); u2 = wave_reduce_sum(u2);
    if (lane == 0u) {
        out[row] = silu_f32(g0) * u0;
        out[inter_dim + row] = silu_f32(g1) * u1;
        out[(uint64_t)inter_dim * 2u + row] = silu_f32(g2) * u2;
    }
}

extern "C" __global__ void shared_down_add_gated3_q4g64_f32(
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
    uint32_t num_u4 = inter_dim >> 5;
    uint32_t i_f4 = inter_dim >> 2;
    const float4* h0 = reinterpret_cast<const float4*>(h);
    const float4* h1 = h0 + i_f4;
    const float4* h2 = h0 + (uint64_t)i_f4 * 2u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = sub_lane; i < num_u4; i += 16u) {
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        uint32_t o = i * 8u;
        a0 = fmaf(dot_q4x8_f4x2(wv.x, h0[o], h0[o+1]) + dot_q4x8_f4x2(wv.y, h0[o+2], h0[o+3])
                + dot_q4x8_f4x2(wv.z, h0[o+4], h0[o+5]) + dot_q4x8_f4x2(wv.w, h0[o+6], h0[o+7]), sc, a0);
        a1 = fmaf(dot_q4x8_f4x2(wv.x, h1[o], h1[o+1]) + dot_q4x8_f4x2(wv.y, h1[o+2], h1[o+3])
                + dot_q4x8_f4x2(wv.z, h1[o+4], h1[o+5]) + dot_q4x8_f4x2(wv.w, h1[o+6], h1[o+7]), sc, a1);
        a2 = fmaf(dot_q4x8_f4x2(wv.x, h2[o], h2[o+1]) + dot_q4x8_f4x2(wv.y, h2[o+2], h2[o+3])
                + dot_q4x8_f4x2(wv.z, h2[o+4], h2[o+5]) + dot_q4x8_f4x2(wv.w, h2[o+6], h2[o+7]), sc, a2);
    }
    a0 = half_wave_reduce_sum(a0); a1 = half_wave_reduce_sum(a1); a2 = half_wave_reduce_sum(a2);
    if (sub_lane == 0u) {
        dst[row] = fmaf(sigmoid_f32(gate_scalar[0]), a0, dst[row]);
        dst[hidden + row] = fmaf(sigmoid_f32(gate_scalar[1]), a1, dst[hidden + row]);
        dst[(uint64_t)hidden * 2u + row] = fmaf(sigmoid_f32(gate_scalar[2]), a2, dst[(uint64_t)hidden * 2u + row]);
    }
}

// Batch-B MoE Top-K Gate+Up+SwiGLU for Q8_G32 (used for B=3 Verify3 and B<=8 Prefill).
// Grid: ((inter_dim + 3) / 4, top_k, batch), Block: (128, 1, 1).
extern "C" __global__ void moe_topk_gate_up_swiglu_batch_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,         // [B, hidden]
    const int32_t* __restrict__ topk_idx,// [B, top_k]
    float* __restrict__ out_h,           // [B, top_k, inter_dim]
    uint32_t batch,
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
    if (col >= inter_dim || slot >= top_k || tok >= batch) return;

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
        out_h[((uint64_t)tok * top_k + slot) * inter_dim + col] = silu_f32(acc_g) * acc_u;
    }
}

// Batch-B MoE Top-K Down + Weighted Accum for Q8_G32 (used for B=3 Verify3 and B<=8 Prefill).
// Grid: ((hidden + 7) / 8, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_topk_down_accum_batch_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,          // [B, top_k, inter_dim]
    const int32_t* __restrict__ topk_idx, // [B, top_k]
    const float* __restrict__ topk_w,     // [B, top_k]
    float* __restrict__ out_y,            // [B, hidden]
    uint32_t batch,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t tok = blockIdx.y;
    if (row >= hidden || tok >= batch) return;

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

// ==================== Fused Q8_G32 Batch-B (B=1..=8, Verify3 + Small Prefill) ====================

extern "C" __global__ void hc_down_inject_batch_q8g32_f32(
    const int8_t* __restrict__ wd_qs,
    const float* __restrict__ wd_scales,
    const uint16_t* __restrict__ wi_bf16,
    const float* __restrict__ x,       // [B, k]
    float* __restrict__ y_down,        // [B, m_down]
    float* __restrict__ y_inj,         // [B, m_inj]
    uint32_t batch,
    uint32_t m_down,
    uint32_t m_inj,
    uint32_t k,
    float inv_scale
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;
    if (idx >= m_down + m_inj || batch == 0u) return;

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t k_f4 = k >> 2;

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float acc[PREFILL_MAX_B];
        #pragma unroll
        for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;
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
            for (uint32_t b = 0; b < batch; ++b) {
                const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 2u;
                float4 a0 = xb[0], a1 = xb[1];
                float a = acc[b];
                a = fmaf(w0, a0.x, a); a = fmaf(w1, a0.y, a);
                a = fmaf(w2, a0.z, a); a = fmaf(w3, a0.w, a);
                a = fmaf(w4, a1.x, a); a = fmaf(w5, a1.y, a);
                a = fmaf(w6, a1.z, a); a = fmaf(w7, a1.w, a);
                acc[b] = a;
            }
        }
        for (uint32_t b = 0; b < batch; ++b) {
            float v = wave_reduce_sum(acc[b]);
            if (lane == 0u) y_inj[(uint64_t)b * m_inj + row] = v;
        }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * k);
    const float* s_row = wd_scales + (uint64_t)row * (k >> 5);
    uint32_t num_u4 = k >> 4;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 4u;
            float sub = dot_i8x4_f4(wv.x, xb[0])
                      + dot_i8x4_f4(wv.y, xb[1])
                      + dot_i8x4_f4(wv.z, xb[2])
                      + dot_i8x4_f4(wv.w, xb[3]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y_down[(uint64_t)b * m_down + row] = silu_f32(v * inv_scale);
    }
}

extern "C" __global__ void hc_up_gated_mean_batch_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x, // [B, lowrank]
    const float* __restrict__ h_norm,    // [B, hc_count, hidden]
    float* __restrict__ mixed_out,       // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden,
    uint32_t lowrank
) {
    uint32_t h_lane = threadIdx.x & 15u;
    uint32_t h_id = threadIdx.x >> 4;
    uint32_t d = blockIdx.x * 16u + h_id;
    if (d >= hidden || batch == 0u) return;

    uint64_t row_s_elems = lowrank >> 5;
    uint32_t num_u4 = lowrank >> 4;
    uint32_t lr_f4 = lowrank >> 2;
    const float4* x_f4 = reinterpret_cast<const float4*>(lowrank_x);
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float mixed[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) mixed[b] = 0.0f;

    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * lowrank);
        const float* s_row = w_scales + row * row_s_elems;

        float acc[PREFILL_MAX_B];
        #pragma unroll
        for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

        for (uint32_t i = h_lane; i < num_u4; i += 16u) {
            uint4 wv = w_u4[i];
            float scale = s_row[i >> 1];
            for (uint32_t b = 0; b < batch; ++b) {
                const float4* xb = x_f4 + (uint64_t)b * lr_f4 + i * 4u;
                float sub = dot_i8x4_f4(wv.x, xb[0])
                          + dot_i8x4_f4(wv.y, xb[1])
                          + dot_i8x4_f4(wv.z, xb[2])
                          + dot_i8x4_f4(wv.w, xb[3]);
                acc[b] = fmaf(sub, scale, acc[b]);
            }
        }
        for (uint32_t b = 0; b < batch; ++b) {
            float v = half_wave_reduce_sum(acc[b]);
            if (h_lane == 0u) {
                mixed[b] = fmaf(sigmoid_f32(v), h_norm[(uint64_t)b * hc_stride + row], mixed[b]);
            }
        }
    }
    if (h_lane == 0u) {
        float inv_hc = 1.0f / (float)hc_count;
        for (uint32_t b = 0; b < batch; ++b) {
            mixed_out[(uint64_t)b * hidden + d] = mixed[b] * inv_hc;
        }
    }
}

extern "C" __global__ void lin_in_proj_qkvzab_batch_q8g32_f32(
    const int8_t* __restrict__ w_qkv_qs, const float* __restrict__ w_qkv_s,
    const int8_t* __restrict__ w_z_qs,   const float* __restrict__ w_z_s,
    const int8_t* __restrict__ w_a_qs,   const float* __restrict__ w_a_s,
    const int8_t* __restrict__ w_b_qs,   const float* __restrict__ w_b_s,
    const float* __restrict__ x,
    float* __restrict__ y_qkv,
    float* __restrict__ y_z,
    float* __restrict__ y_a,
    float* __restrict__ y_b,
    uint32_t batch,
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
    if (batch == 0u) return;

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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 4;
    uint32_t k_f4 = k >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 4u;
            float sub = dot_i8x4_f4(wv.x, xb[0])
                      + dot_i8x4_f4(wv.y, xb[1])
                      + dot_i8x4_f4(wv.z, xb[2])
                      + dot_i8x4_f4(wv.w, xb[3]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y_dst[(uint64_t)b * m_cur + row] = v;
    }
}

extern "C" __global__ void full_qkv_proj_batch_q8g32_f32(
    const int8_t* __restrict__ w_q_qs, const float* __restrict__ w_q_s,
    const int8_t* __restrict__ w_k_qs, const float* __restrict__ w_k_s,
    const int8_t* __restrict__ w_v_qs, const float* __restrict__ w_v_s,
    const float* __restrict__ x,
    float* __restrict__ y_q,
    float* __restrict__ y_k,
    float* __restrict__ y_v,
    uint32_t batch,
    uint32_t m_q,
    uint32_t m_k,
    uint32_t m_v,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t idx = blockIdx.x * waves_per_block + wave_in_block;
    if (batch == 0u) return;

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
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = k >> 4;
    uint32_t k_f4 = k >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 4u;
            float sub = dot_i8x4_f4(wv.x, xb[0])
                      + dot_i8x4_f4(wv.y, xb[1])
                      + dot_i8x4_f4(wv.z, xb[2])
                      + dot_i8x4_f4(wv.w, xb[3]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) y_dst[(uint64_t)b * m_cur + row] = v;
    }
}

extern "C" __global__ void shared_gate_up_swiglu_batch_q8g32_f32(
    const int8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const int8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,   // [B, hidden]
    float* __restrict__ out,       // [B, inter_dim]
    uint32_t batch,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= inter_dim || batch == 0u) return;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_qs + (uint64_t)row * hidden);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_qs + (uint64_t)row * hidden);
    const float* sg_row = wg_scales + (uint64_t)row * (hidden >> 5);
    const float* su_row = wu_scales + (uint64_t)row * (hidden >> 5);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t num_u4 = hidden >> 4;
    uint32_t k_f4 = hidden >> 2;

    float g[PREFILL_MAX_B];
    float u[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) { g[b] = 0.0f; u[b] = 0.0f; }

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wg = wg_u4[i];
        uint4 wu = wu_u4[i];
        float sg = sg_row[i >> 1];
        float su = su_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* xb = x_f4 + (uint64_t)b * k_f4 + i * 4u;
            g[b] = fmaf(dot_i8x4_f4(wg.x, xb[0]) + dot_i8x4_f4(wg.y, xb[1])
                      + dot_i8x4_f4(wg.z, xb[2]) + dot_i8x4_f4(wg.w, xb[3]), sg, g[b]);
            u[b] = fmaf(dot_i8x4_f4(wu.x, xb[0]) + dot_i8x4_f4(wu.y, xb[1])
                      + dot_i8x4_f4(wu.z, xb[2]) + dot_i8x4_f4(wu.w, xb[3]), su, u[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float vg = wave_reduce_sum(g[b]);
        float vu = wave_reduce_sum(u[b]);
        if (lane == 0u) out[(uint64_t)b * inter_dim + row] = silu_f32(vg) * vu;
    }
}

extern "C" __global__ void shared_down_add_gated_batch_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ act,         // [B, inter_dim]
    const float* __restrict__ gate_scalar, // [B]
    float* __restrict__ y_accum,           // [B, hidden]
    uint32_t batch,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= hidden || batch == 0u) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * inter_dim);
    const float* s_row = w_scales + (uint64_t)row * (inter_dim >> 5);
    const float4* a_f4 = reinterpret_cast<const float4*>(act);
    uint32_t num_u4 = inter_dim >> 4;
    uint32_t i_f4 = inter_dim >> 2;

    float acc[PREFILL_MAX_B];
    #pragma unroll
    for (uint32_t b = 0; b < PREFILL_MAX_B; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* ab = a_f4 + (uint64_t)b * i_f4 + i * 4u;
            float sub = dot_i8x4_f4(wv.x, ab[0])
                      + dot_i8x4_f4(wv.y, ab[1])
                      + dot_i8x4_f4(wv.z, ab[2])
                      + dot_i8x4_f4(wv.w, ab[3]);
            acc[b] = fmaf(sub, scale, acc[b]);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        float v = wave_reduce_sum(acc[b]);
        if (lane == 0u) {
            float g = sigmoid_f32(gate_scalar[b]);
            y_accum[(uint64_t)b * hidden + row] = fmaf(g, v, y_accum[(uint64_t)b * hidden + row]);
        }
    }
}

// ==================== Cross-Token Expert Deduplication for Verify2 (B=2) & Verify3 (B=3) ====================
// Deduplicates top-K routed experts across B<=3 speculative tokens in ~1.5 us so shared experts
// are read ONCE from DRAM instead of 2x-3x!
// Layout of packed `dedup_meta` buffer (zero extra device allocations, reuses `moe_exp_tokens` scratch!):
//   dedup_meta[0]          = num_unique (<= B * top_k <= 24)
//   For each u in 0..num_unique:
//     dedup_exp[u]         = expert_id (int32)
//     dedup_mask[u]        = bitmask of tokens b in 0..B that use expert u (bits 0..2)
//     dedup_slots[u*4 + b] = top-k slot index for token b (0..top_k-1)
//     dedup_w[u*4 + b]     = router weight for token b
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void moe_dedup_small_batch(
    const int32_t* __restrict__ topk_idx,   // [B, top_k]
    const float* __restrict__ topk_w,       // [B, top_k]
    int32_t* __restrict__ dedup_exp,        // [24]
    uint32_t* __restrict__ dedup_mask,      // [24]
    uint32_t* __restrict__ dedup_slots,     // [24 * 4]
    float* __restrict__ dedup_w,            // [24 * 4]
    uint32_t* __restrict__ dedup_count,     // [1]
    uint32_t batch,
    uint32_t top_k
) {
    if (threadIdx.x != 0u) return;
    uint32_t n_uniq = 0u;
    for (uint32_t b = 0u; b < batch; ++b) {
        for (uint32_t s = 0u; s < top_k; ++s) {
            int32_t e = topk_idx[b * top_k + s];
            float w = topk_w[b * top_k + s];
            uint32_t found = n_uniq;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (dedup_exp[u] == e) {
                    found = u;
                    break;
                }
            }
            if (found == n_uniq) {
                dedup_exp[n_uniq] = e;
                dedup_mask[n_uniq] = (1u << b);
                dedup_slots[n_uniq * 4u + b] = s;
                dedup_w[n_uniq * 4u + b] = w;
                n_uniq++;
            } else {
                dedup_mask[found] |= (1u << b);
                dedup_slots[found * 4u + b] = s;
                dedup_w[found * 4u + b] = w;
            }
        }
    }
    dedup_count[0] = n_uniq;
}

// Weight-Sharing Deduplicated MoE Gate+Up+SwiGLU for Q8_G32 (B=2 or B=3).
// Reads each unique expert's gate+up weights ONCE across all tokens in the verify batch!
// Unpack 4 signed int8 weights ONCE and accumulate dot products for 3 tokens (3x less unpack ALU!).
__device__ __forceinline__ void dot3_i8x4_f4(
    uint32_t packed_i8, float4 a, float4 b, float4 c,
    float& s0, float& s1, float& s2
) {
    float w0 = (float)(int8_t)(packed_i8 & 0xFFu);
    float w1 = (float)(int8_t)((packed_i8 >> 8) & 0xFFu);
    float w2 = (float)(int8_t)((packed_i8 >> 16) & 0xFFu);
    float w3 = (float)(int8_t)(packed_i8 >> 24);
    s0 = fmaf(w0, a.x, fmaf(w1, a.y, fmaf(w2, a.z, fmaf(w3, a.w, s0))));
    s1 = fmaf(w0, b.x, fmaf(w1, b.y, fmaf(w2, b.z, fmaf(w3, b.w, s1))));
    s2 = fmaf(w0, c.x, fmaf(w1, c.y, fmaf(w2, c.z, fmaf(w3, c.w, s2))));
}

__device__ __forceinline__ void dot_mask3_i8x4_f4(
    uint32_t packed_i8, bool b0, bool b1, bool b2,
    float4 a, float4 b, float4 c,
    float& s0, float& s1, float& s2
) {
    float w0 = (float)(int8_t)(packed_i8 & 0xFFu);
    float w1 = (float)(int8_t)((packed_i8 >> 8) & 0xFFu);
    float w2 = (float)(int8_t)((packed_i8 >> 16) & 0xFFu);
    float w3 = (float)(int8_t)(packed_i8 >> 24);
    if (b0) s0 = fmaf(w0, a.x, fmaf(w1, a.y, fmaf(w2, a.z, fmaf(w3, a.w, s0))));
    if (b1) s1 = fmaf(w0, b.x, fmaf(w1, b.y, fmaf(w2, b.z, fmaf(w3, b.w, s1))));
    if (b2) s2 = fmaf(w0, c.x, fmaf(w1, c.y, fmaf(w2, c.z, fmaf(w3, c.w, s2))));
}

// Weight-Sharing Deduplicated MoE Gate+Up+SwiGLU for Q8_G32 (B=2 or B=3).
// 8 cols/block (256 threads, ZERO __shared__, ZERO __syncthreads()!) + K-phase DRAM channel swizzle
// + compact valid token pointers (zero conditional x-loads, minimal VGPRs -> peak occupancy!).
// Grid: ((inter_dim + 7) / 8, B * top_k, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_dedup_gate_up_swiglu_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,            // [B, hidden]
    const int32_t* __restrict__ dedup_exp,
    const uint32_t* __restrict__ dedup_mask,
    const uint32_t* __restrict__ dedup_slots,
    const uint32_t* __restrict__ dedup_count,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t u = blockIdx.y;
    if (u >= dedup_count[0]) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave = threadIdx.x >> 5; // 0..7
    uint32_t col = blockIdx.x * 8u + wave;
    if (col >= inter_dim) return;

    int32_t expert = dedup_exp[u];
    uint32_t mask = dedup_mask[u];
    uint64_t row_q_bytes = hidden;
    uint64_t row_s_elems = hidden >> 5;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    uint32_t num_u4 = hidden >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? (((col + u) & 3u) * 32u) : 0u;

    // Compact active token list (1..3 valid pointers, ZERO conditional loads inside inner loop!)
    uint32_t toks[3];
    uint32_t nt = 0u;
    if (mask & 1u) toks[nt++] = 0u;
    if (mask & 2u) toks[nt++] = 1u;
    if (mask & 4u) toks[nt++] = 2u;

    const float4* xa = reinterpret_cast<const float4*>(x + (uint64_t)toks[0] * hidden);
    const float4* xb = (nt > 1u) ? reinterpret_cast<const float4*>(x + (uint64_t)toks[1] * hidden) : xa;
    const float4* xc = (nt > 2u) ? reinterpret_cast<const float4*>(x + (uint64_t)toks[2] * hidden) : xa;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f;

    if (nt == 1u) {
        // Loop 1: sequential wg reads (100% LPDDR5X row-buffer hits; x stays in L1 for Loop 2!)
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wg = wg_u4[i];
            float sg = sg_row[i >> 1];
            g0 = fmaf(dot_i8x4_f4(wg.x, xa[i*4u+0u]) + dot_i8x4_f4(wg.y, xa[i*4u+1u])
                    + dot_i8x4_f4(wg.z, xa[i*4u+2u]) + dot_i8x4_f4(wg.w, xa[i*4u+3u]), sg, g0);
        }
        // Loop 2: sequential wu reads (zero 1MB bank conflict with wg!)
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wu = wu_u4[i];
            float su = su_row[i >> 1];
            u0 = fmaf(dot_i8x4_f4(wu.x, xa[i*4u+0u]) + dot_i8x4_f4(wu.y, xa[i*4u+1u])
                    + dot_i8x4_f4(wu.z, xa[i*4u+2u]) + dot_i8x4_f4(wu.w, xa[i*4u+3u]), su, u0);
        }
    } else if (nt == 2u) {
        float dummy = 0.0f;
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wg = wg_u4[i];
            float sg = sg_row[i >> 1];
            float tg0 = 0.0f, tg1 = 0.0f;
            dot_mask3_i8x4_f4(wg.x, true, true, false, xa[i*4u+0u], xb[i*4u+0u], xa[i*4u+0u], tg0, tg1, dummy);
            dot_mask3_i8x4_f4(wg.y, true, true, false, xa[i*4u+1u], xb[i*4u+1u], xa[i*4u+1u], tg0, tg1, dummy);
            dot_mask3_i8x4_f4(wg.z, true, true, false, xa[i*4u+2u], xb[i*4u+2u], xa[i*4u+2u], tg0, tg1, dummy);
            dot_mask3_i8x4_f4(wg.w, true, true, false, xa[i*4u+3u], xb[i*4u+3u], xa[i*4u+3u], tg0, tg1, dummy);
            g0 = fmaf(tg0, sg, g0); g1 = fmaf(tg1, sg, g1);
        }
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wu = wu_u4[i];
            float su = su_row[i >> 1];
            float tu0 = 0.0f, tu1 = 0.0f;
            dot_mask3_i8x4_f4(wu.x, true, true, false, xa[i*4u+0u], xb[i*4u+0u], xa[i*4u+0u], tu0, tu1, dummy);
            dot_mask3_i8x4_f4(wu.y, true, true, false, xa[i*4u+1u], xb[i*4u+1u], xa[i*4u+1u], tu0, tu1, dummy);
            dot_mask3_i8x4_f4(wu.z, true, true, false, xa[i*4u+2u], xb[i*4u+2u], xa[i*4u+2u], tu0, tu1, dummy);
            dot_mask3_i8x4_f4(wu.w, true, true, false, xa[i*4u+3u], xb[i*4u+3u], xa[i*4u+3u], tu0, tu1, dummy);
            u0 = fmaf(tu0, su, u0); u1 = fmaf(tu1, su, u1);
        }
    } else {
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wg = wg_u4[i];
            float sg = sg_row[i >> 1];
            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f;
            dot3_i8x4_f4(wg.x, xa[i*4u+0u], xb[i*4u+0u], xc[i*4u+0u], tg0, tg1, tg2);
            dot3_i8x4_f4(wg.y, xa[i*4u+1u], xb[i*4u+1u], xc[i*4u+1u], tg0, tg1, tg2);
            dot3_i8x4_f4(wg.z, xa[i*4u+2u], xb[i*4u+2u], xc[i*4u+2u], tg0, tg1, tg2);
            dot3_i8x4_f4(wg.w, xa[i*4u+3u], xb[i*4u+3u], xc[i*4u+3u], tg0, tg1, tg2);
            g0 = fmaf(tg0, sg, g0); g1 = fmaf(tg1, sg, g1); g2 = fmaf(tg2, sg, g2);
        }
        for (uint32_t step = lane; step < num_u4; step += 32u) {
            uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
            uint4 wu = wu_u4[i];
            float su = su_row[i >> 1];
            float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f;
            dot3_i8x4_f4(wu.x, xa[i*4u+0u], xb[i*4u+0u], xc[i*4u+0u], tu0, tu1, tu2);
            dot3_i8x4_f4(wu.y, xa[i*4u+1u], xb[i*4u+1u], xc[i*4u+1u], tu0, tu1, tu2);
            dot3_i8x4_f4(wu.z, xa[i*4u+2u], xb[i*4u+2u], xc[i*4u+2u], tu0, tu1, tu2);
            dot3_i8x4_f4(wu.w, xa[i*4u+3u], xb[i*4u+3u], xc[i*4u+3u], tu0, tu1, tu2);
            u0 = fmaf(tu0, su, u0); u1 = fmaf(tu1, su, u1); u2 = fmaf(tu2, su, u2);
        }
    }

    g0 = wave_reduce_sum(g0); u0 = wave_reduce_sum(u0);
    if (lane == 0u) {
        uint32_t t0 = toks[0];
        out_h[((uint64_t)t0 * top_k + dedup_slots[u * 4u + t0]) * inter_dim + col] = silu_f32(g0) * u0;
    }
    if (nt > 1u) {
        g1 = wave_reduce_sum(g1); u1 = wave_reduce_sum(u1);
        if (lane == 0u) {
            uint32_t t1 = toks[1];
            out_h[((uint64_t)t1 * top_k + dedup_slots[u * 4u + t1]) * inter_dim + col] = silu_f32(g1) * u1;
        }
    }
    if (nt > 2u) {
        g2 = wave_reduce_sum(g2); u2 = wave_reduce_sum(u2);
        if (lane == 0u) {
            uint32_t t2 = toks[2];
            out_h[((uint64_t)t2 * top_k + dedup_slots[u * 4u + t2]) * inter_dim + col] = silu_f32(g2) * u2;
        }
    }
}

// Weight-Sharing Deduplicated MoE Down + Weighted Accum for Q8_G32 (B=2 or B=3).
// Swizzles expert order across blocks & lane offset across experts to break 1MB channel camping!
// Grid: ((hidden + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_dedup_down_accum_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,            // [B, top_k, inter_dim]
    const int32_t* __restrict__ dedup_exp,
    const uint32_t* __restrict__ dedup_mask,
    const uint32_t* __restrict__ dedup_slots,
    const float* __restrict__ dedup_w,
    const uint32_t* __restrict__ dedup_count,
    float* __restrict__ out_y,              // [B, hidden]
    uint32_t batch,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= hidden) return;

    uint32_t n_uniq = dedup_count[0];
    uint64_t row_q_bytes = inter_dim;
    uint64_t row_s_elems = inter_dim >> 5;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 4;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f;
    if (num_u4 == 32u) {
        // Fast path for Qwen4 inter_dim=512: swizzle expert iteration order per block AND
        // prefetch 2 experts at a time with distinct lane offsets to saturate all 8 LPDDR5X channels!
        uint32_t u_off = blockIdx.x % (n_uniq > 0u ? n_uniq : 1u);
        for (uint32_t step = 0u; step < n_uniq; ++step) {
            uint32_t u = step + u_off;
            if (u >= n_uniq) u -= n_uniq;
            int32_t e = dedup_exp[u];
            uint32_t mask = dedup_mask[u];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)e * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)e * exp_s_stride + (uint64_t)row * row_s_elems;
            uint32_t l = (lane + ((u + row) & 7u) * 4u) & 31u;
            uint4 wv = w_u4[l];
            float sc = s_row[l >> 1];
            uint32_t o = l * 4u;
            if (mask == 1u) {
                const float4* h0 = reinterpret_cast<const float4*>(h + (uint64_t)dedup_slots[u * 4u + 0u] * inter_dim);
                float sub = dot_i8x4_f4(wv.x, h0[o+0u]) + dot_i8x4_f4(wv.y, h0[o+1u])
                          + dot_i8x4_f4(wv.z, h0[o+2u]) + dot_i8x4_f4(wv.w, h0[o+3u]);
                tot0 = fmaf(dedup_w[u * 4u + 0u] * sc, sub, tot0);
            } else if (mask == 2u) {
                const float4* h1 = reinterpret_cast<const float4*>(h + ((uint64_t)top_k + dedup_slots[u * 4u + 1u]) * inter_dim);
                float sub = dot_i8x4_f4(wv.x, h1[o+0u]) + dot_i8x4_f4(wv.y, h1[o+1u])
                          + dot_i8x4_f4(wv.z, h1[o+2u]) + dot_i8x4_f4(wv.w, h1[o+3u]);
                tot1 = fmaf(dedup_w[u * 4u + 1u] * sc, sub, tot1);
            } else if (mask == 4u) {
                const float4* h2 = reinterpret_cast<const float4*>(h + ((uint64_t)2u * top_k + dedup_slots[u * 4u + 2u]) * inter_dim);
                float sub = dot_i8x4_f4(wv.x, h2[o+0u]) + dot_i8x4_f4(wv.y, h2[o+1u])
                          + dot_i8x4_f4(wv.z, h2[o+2u]) + dot_i8x4_f4(wv.w, h2[o+3u]);
                tot2 = fmaf(dedup_w[u * 4u + 2u] * sc, sub, tot2);
            } else {
                bool b0 = (mask & 1u) != 0u, b1 = (mask & 2u) != 0u, b2 = (mask & 4u) != 0u;
                const float4* h0 = b0 ? reinterpret_cast<const float4*>(h + (uint64_t)dedup_slots[u * 4u + 0u] * inter_dim) : nullptr;
                const float4* h1 = b1 ? reinterpret_cast<const float4*>(h + ((uint64_t)top_k + dedup_slots[u * 4u + 1u]) * inter_dim) : nullptr;
                const float4* h2 = b2 ? reinterpret_cast<const float4*>(h + ((uint64_t)2u * top_k + dedup_slots[u * 4u + 2u]) * inter_dim) : nullptr;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                dot_mask3_i8x4_f4(wv.x, b0, b1, b2, b0 ? h0[o+0u] : make_float4(0,0,0,0), b1 ? h1[o+0u] : make_float4(0,0,0,0), b2 ? h2[o+0u] : make_float4(0,0,0,0), s0, s1, s2);
                dot_mask3_i8x4_f4(wv.y, b0, b1, b2, b0 ? h0[o+1u] : make_float4(0,0,0,0), b1 ? h1[o+1u] : make_float4(0,0,0,0), b2 ? h2[o+1u] : make_float4(0,0,0,0), s0, s1, s2);
                dot_mask3_i8x4_f4(wv.z, b0, b1, b2, b0 ? h0[o+2u] : make_float4(0,0,0,0), b1 ? h1[o+2u] : make_float4(0,0,0,0), b2 ? h2[o+2u] : make_float4(0,0,0,0), s0, s1, s2);
                dot_mask3_i8x4_f4(wv.w, b0, b1, b2, b0 ? h0[o+3u] : make_float4(0,0,0,0), b1 ? h1[o+3u] : make_float4(0,0,0,0), b2 ? h2[o+3u] : make_float4(0,0,0,0), s0, s1, s2);
                if (b0) tot0 = fmaf(dedup_w[u * 4u + 0u] * sc, s0, tot0);
                if (b1) tot1 = fmaf(dedup_w[u * 4u + 1u] * sc, s1, tot1);
                if (b2) tot2 = fmaf(dedup_w[u * 4u + 2u] * sc, s2, tot2);
            }
        }
    } else {
        for (uint32_t u = 0u; u < n_uniq; ++u) {
            int32_t expert = dedup_exp[u];
            uint32_t mask = dedup_mask[u];
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                w_qs + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_q_bytes
            );
            const float* s_row = w_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_s_elems;

            bool b0 = (mask & 1u) != 0u;
            bool b1 = (mask & 2u) != 0u;
            bool b2 = (mask & 4u) != 0u;
            const float4* h0 = b0 ? reinterpret_cast<const float4*>(h + (uint64_t)dedup_slots[u * 4u + 0u] * inter_dim) : nullptr;
            const float4* h1 = b1 ? reinterpret_cast<const float4*>(h + ((uint64_t)top_k + dedup_slots[u * 4u + 1u]) * inter_dim) : nullptr;
            const float4* h2 = b2 ? reinterpret_cast<const float4*>(h + ((uint64_t)2u * top_k + dedup_slots[u * 4u + 2u]) * inter_dim) : nullptr;
            float rw0 = b0 ? dedup_w[u * 4u + 0u] : 0.0f;
            float rw1 = b1 ? dedup_w[u * 4u + 1u] : 0.0f;
            float rw2 = b2 ? dedup_w[u * 4u + 2u] : 0.0f;

            for (uint32_t i = lane; i < num_u4; i += 32u) {
                uint4 wv = w_u4[i];
                float sc = s_row[i >> 1];
                if (b0) {
                    float sub = dot_i8x4_f4(wv.x, h0[i * 4u + 0u]) + dot_i8x4_f4(wv.y, h0[i * 4u + 1u])
                              + dot_i8x4_f4(wv.z, h0[i * 4u + 2u]) + dot_i8x4_f4(wv.w, h0[i * 4u + 3u]);
                    tot0 = fmaf(rw0 * sc, sub, tot0);
                }
                if (b1) {
                    float sub = dot_i8x4_f4(wv.x, h1[i * 4u + 0u]) + dot_i8x4_f4(wv.y, h1[i * 4u + 1u])
                              + dot_i8x4_f4(wv.z, h1[i * 4u + 2u]) + dot_i8x4_f4(wv.w, h1[i * 4u + 3u]);
                    tot1 = fmaf(rw1 * sc, sub, tot1);
                }
                if (b2) {
                    float sub = dot_i8x4_f4(wv.x, h2[i * 4u + 0u]) + dot_i8x4_f4(wv.y, h2[i * 4u + 1u])
                              + dot_i8x4_f4(wv.z, h2[i * 4u + 2u]) + dot_i8x4_f4(wv.w, h2[i * 4u + 3u]);
                    tot2 = fmaf(rw2 * sc, sub, tot2);
                }
            }
        }
    }

    tot0 = wave_reduce_sum(tot0);
    if (batch > 1u) tot1 = wave_reduce_sum(tot1);
    if (batch > 2u) tot2 = wave_reduce_sum(tot2);
    if (lane == 0u) {
        out_y[row] = tot0;
        if (batch > 1u) out_y[hidden + row] = tot1;
        if (batch > 2u) out_y[(uint64_t)2u * hidden + row] = tot2;
    }
}

// ==================== Zero-Spill Scalar-Register Batch-3 (Verify3) Q8_G32 Kernels ====================
// Eliminates `float acc[8]` local-memory scratch spills on RDNA 3.5 for ALL Verify3 projections!

extern "C" __global__ void gemv3_q8g32_f32(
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
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + k);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * k);
    uint32_t num_u4 = k >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 7u) * 32u) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0);
    a1 = wave_reduce_sum(a1);
    a2 = wave_reduce_sum(a2);
    if (lane == 0u) {
        y[row] = a0;
        y[m + row] = a1;
        y[(uint64_t)2u * m + row] = a2;
    }
}

// 4-Wave Split-K Per Row Q8_G32 Batch-3 GEMV with K-phase DRAM channel swizzle!
// Grid: ((m + 1) / 2, 1, 1), Block: (256, 1, 1) -> 2 rows x 4 waves/row.
extern "C" __global__ void gemv3_q8g32_splitk4_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;        // 0..7
    uint32_t row_in_blk = wave >> 2; // 0 or 1
    uint32_t split_w = wave & 3u;    // 0..3
    uint32_t row = blockIdx.x * 2u + row_in_blk;
    if (row >= m) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * k);
    const float* s_row = w_scales + (uint64_t)row * (k >> 5);
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + k);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * k);
    uint32_t num_u4 = k >> 4;
    uint32_t k_tid = split_w * 32u + lane;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 7u) * 32u) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t step = k_tid; step < num_u4; step += 128u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0);
    a1 = wave_reduce_sum(a1);
    a2 = wave_reduce_sum(a2);

    __shared__ float s_red[2][4][3];
    if (lane == 0u) {
        s_red[row_in_blk][split_w][0] = a0;
        s_red[row_in_blk][split_w][1] = a1;
        s_red[row_in_blk][split_w][2] = a2;
    }
    __syncthreads();
    if (split_w == 0u && lane == 0u) {
        y[row]                    = s_red[row_in_blk][0][0] + s_red[row_in_blk][1][0] + s_red[row_in_blk][2][0] + s_red[row_in_blk][3][0];
        y[m + row]                = s_red[row_in_blk][0][1] + s_red[row_in_blk][1][1] + s_red[row_in_blk][2][1] + s_red[row_in_blk][3][1];
        y[(uint64_t)2u * m + row] = s_red[row_in_blk][0][2] + s_red[row_in_blk][1][2] + s_red[row_in_blk][2][2] + s_red[row_in_blk][3][2];
    }
}

// 4-Wave Split-K Per Row HC Down (Q8_G32) + Inject (BF16) for Verify3!
// Eliminates 8KB channel aliasing and boosts block count from 65 -> 260 across 40 CUs!
// Grid: (m_down + m_inj, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void hc_down_inject3_q8g32_f32(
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
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5; // 0..3 (4 waves cooperate on 1 row!)
    uint32_t idx = blockIdx.x;
    if (idx >= m_down + m_inj) return;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + k);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * k);
    __shared__ float s_red[4][3];

    if (idx >= m_down) {
        uint32_t row = idx - m_down;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(wi_bf16 + (uint64_t)row * k);
        uint32_t k_u4 = k >> 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint32_t i = tid; i < k_u4; i += 128u) {
            uint4 wp = w_u4[i];
            float w0 = bf16_to_f32((uint16_t)(wp.x & 0xFFFFu)), w1 = bf16_to_f32((uint16_t)(wp.x >> 16));
            float w2 = bf16_to_f32((uint16_t)(wp.y & 0xFFFFu)), w3 = bf16_to_f32((uint16_t)(wp.y >> 16));
            float w4 = bf16_to_f32((uint16_t)(wp.z & 0xFFFFu)), w5 = bf16_to_f32((uint16_t)(wp.z >> 16));
            float w6 = bf16_to_f32((uint16_t)(wp.w & 0xFFFFu)), w7 = bf16_to_f32((uint16_t)(wp.w >> 16));
            float4 p0 = x0[i*2u], p1 = x0[i*2u+1u];
            a0 = fmaf(w0, p0.x, fmaf(w1, p0.y, fmaf(w2, p0.z, fmaf(w3, p0.w, fmaf(w4, p1.x, fmaf(w5, p1.y, fmaf(w6, p1.z, fmaf(w7, p1.w, a0))))))));
            float4 q0 = x1[i*2u], q1 = x1[i*2u+1u];
            a1 = fmaf(w0, q0.x, fmaf(w1, q0.y, fmaf(w2, q0.z, fmaf(w3, q0.w, fmaf(w4, q1.x, fmaf(w5, q1.y, fmaf(w6, q1.z, fmaf(w7, q1.w, a1))))))));
            float4 r0 = x2[i*2u], r1 = x2[i*2u+1u];
            a2 = fmaf(w0, r0.x, fmaf(w1, r0.y, fmaf(w2, r0.z, fmaf(w3, r0.w, fmaf(w4, r1.x, fmaf(w5, r1.y, fmaf(w6, r1.z, fmaf(w7, r1.w, a2))))))));
        }
        a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
        if (lane == 0u) { s_red[wave][0] = a0; s_red[wave][1] = a1; s_red[wave][2] = a2; }
        __syncthreads();
        if (tid == 0u) {
            y_inj[row]            = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
            y_inj[m_inj + row]    = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
            y_inj[2u*m_inj + row] = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2];
        }
        return;
    }

    uint32_t row = idx;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * k);
    const float* s_row = wd_scales + (uint64_t)row * (k >> 5);
    uint32_t num_u4 = k >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = tid; i < num_u4; i += 128u) {
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) { s_red[wave][0] = a0; s_red[wave][1] = a1; s_red[wave][2] = a2; }
    __syncthreads();
    if (tid == 0u) {
        float t0 = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
        float t1 = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
        float t2 = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2];
        y_down[row]             = silu_f32(t0 * inv_scale);
        y_down[m_down + row]    = silu_f32(t1 * inv_scale);
        y_down[2u*m_down + row] = silu_f32(t2 * inv_scale);
    }
}

extern "C" __global__ void hc_up_gated_mean3_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ lowrank_x,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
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
    const float4* x0 = reinterpret_cast<const float4*>(lowrank_x);
    const float4* x1 = reinterpret_cast<const float4*>(lowrank_x + lowrank);
    const float4* x2 = reinterpret_cast<const float4*>(lowrank_x + (uint64_t)2u * lowrank);
    uint64_t hc_stride = (uint64_t)hc_count * hidden;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint64_t row = (uint64_t)s * hidden + d;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + row * lowrank);
        const float* s_row = w_scales + row * row_s_elems;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint32_t i = h_lane; i < num_u4; i += 16u) {
            uint4 wv = w_u4[i];
            float sc = s_row[i >> 1];
            a0 = fmaf(dot_i8x4_f4(wv.x, x0[i*4u+0u]) + dot_i8x4_f4(wv.y, x0[i*4u+1u])
                    + dot_i8x4_f4(wv.z, x0[i*4u+2u]) + dot_i8x4_f4(wv.w, x0[i*4u+3u]), sc, a0);
            a1 = fmaf(dot_i8x4_f4(wv.x, x1[i*4u+0u]) + dot_i8x4_f4(wv.y, x1[i*4u+1u])
                    + dot_i8x4_f4(wv.z, x1[i*4u+2u]) + dot_i8x4_f4(wv.w, x1[i*4u+3u]), sc, a1);
            a2 = fmaf(dot_i8x4_f4(wv.x, x2[i*4u+0u]) + dot_i8x4_f4(wv.y, x2[i*4u+1u])
                    + dot_i8x4_f4(wv.z, x2[i*4u+2u]) + dot_i8x4_f4(wv.w, x2[i*4u+3u]), sc, a2);
        }
        a0 = half_wave_reduce_sum(a0); a1 = half_wave_reduce_sum(a1); a2 = half_wave_reduce_sum(a2);
        if (h_lane == 0u) {
            m0 = fmaf(sigmoid_f32(a0), h_norm[row], m0);
            m1 = fmaf(sigmoid_f32(a1), h_norm[hc_stride + row], m1);
            m2 = fmaf(sigmoid_f32(a2), h_norm[2u * hc_stride + row], m2);
        }
    }
    if (h_lane == 0u) {
        float inv_hc = 1.0f / (float)hc_count;
        mixed_out[d] = m0 * inv_hc;
        mixed_out[hidden + d] = m1 * inv_hc;
        mixed_out[2u * hidden + d] = m2 * inv_hc;
    }
}

extern "C" __global__ void lin_in_proj_qkvzab3_q8g32_f32(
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

    const int8_t* qs_base; const float* sc_base; float* y_dst; uint32_t row, m_cur;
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
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + k);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * k);
    uint32_t num_u4 = k >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 3u) * 32u) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) {
        y_dst[row] = a0; y_dst[m_cur + row] = a1; y_dst[(uint64_t)2u * m_cur + row] = a2;
    }
}

extern "C" __global__ void full_qkv_proj3_q8g32_f32(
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

    const int8_t* qs_base; const float* sc_base; float* y_dst; uint32_t row, m_cur;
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
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + k);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * k);
    uint32_t num_u4 = k >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 3u) * 32u) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], s0, s1, s2);
        a0 = fmaf(s0, sc, a0);
        a1 = fmaf(s1, sc, a1);
        a2 = fmaf(s2, sc, a2);
    }
    a0 = wave_reduce_sum(a0); a1 = wave_reduce_sum(a1); a2 = wave_reduce_sum(a2);
    if (lane == 0u) {
        y_dst[row] = a0; y_dst[m_cur + row] = a1; y_dst[(uint64_t)2u * m_cur + row] = a2;
    }
}

// 2-Wave Split-K Per Row Shared Gate+Up+SwiGLU for Verify3!
// Doubles block count (64 -> 128 blocks x 256 threads) + upfront prefetch + unpack-once!
// Grid: ((inter_dim + 3) / 4, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void shared_gate_up_swiglu3_q8g32_f32(
    const int8_t* __restrict__ wg_qs,
    const float* __restrict__ wg_scales,
    const int8_t* __restrict__ wu_qs,
    const float* __restrict__ wu_scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;        // 0..7
    uint32_t row_in_blk = wave >> 1; // 0..3
    uint32_t split_w = wave & 1u;    // 0 or 1
    uint32_t row = blockIdx.x * 4u + row_in_blk;
    if (row >= inter_dim) return;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_qs + (uint64_t)row * hidden);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_qs + (uint64_t)row * hidden);
    const float* sg_row = wg_scales + (uint64_t)row * (hidden >> 5);
    const float* su_row = wu_scales + (uint64_t)row * (hidden >> 5);
    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + hidden);
    const float4* x2 = reinterpret_cast<const float4*>(x + (uint64_t)2u * hidden);
    uint32_t num_u4 = hidden >> 4;
    uint32_t k_tid = split_w * 32u + lane;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? ((row & 3u) * 32u) : 0u;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
    for (uint32_t step = k_tid; step < num_u4; step += 64u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wg = wg_u4[i];
        float sg = sg_row[i >> 1];
        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f;
        dot3_i8x4_f4(wg.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], tg0, tg1, tg2);
        dot3_i8x4_f4(wg.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], tg0, tg1, tg2);
        dot3_i8x4_f4(wg.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], tg0, tg1, tg2);
        dot3_i8x4_f4(wg.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], tg0, tg1, tg2);
        g0 = fmaf(tg0, sg, g0); g1 = fmaf(tg1, sg, g1); g2 = fmaf(tg2, sg, g2);
    }
    for (uint32_t step = k_tid; step < num_u4; step += 64u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wu = wu_u4[i];
        float su = su_row[i >> 1];
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f;
        dot3_i8x4_f4(wu.x, x0[i*4u+0u], x1[i*4u+0u], x2[i*4u+0u], tu0, tu1, tu2);
        dot3_i8x4_f4(wu.y, x0[i*4u+1u], x1[i*4u+1u], x2[i*4u+1u], tu0, tu1, tu2);
        dot3_i8x4_f4(wu.z, x0[i*4u+2u], x1[i*4u+2u], x2[i*4u+2u], tu0, tu1, tu2);
        dot3_i8x4_f4(wu.w, x0[i*4u+3u], x1[i*4u+3u], x2[i*4u+3u], tu0, tu1, tu2);
        u0 = fmaf(tu0, su, u0); u1 = fmaf(tu1, su, u1); u2 = fmaf(tu2, su, u2);
    }
    g0 = wave_reduce_sum(g0); u0 = wave_reduce_sum(u0);
    g1 = wave_reduce_sum(g1); u1 = wave_reduce_sum(u1);
    g2 = wave_reduce_sum(g2); u2 = wave_reduce_sum(u2);

    __shared__ float s_red[4][6];
    if (split_w == 1u && lane == 0u) {
        s_red[row_in_blk][0] = g0; s_red[row_in_blk][1] = u0;
        s_red[row_in_blk][2] = g1; s_red[row_in_blk][3] = u1;
        s_red[row_in_blk][4] = g2; s_red[row_in_blk][5] = u2;
    }
    __syncthreads();
    if (split_w == 0u && lane == 0u) {
        out[row]                  = silu_f32(g0 + s_red[row_in_blk][0]) * (u0 + s_red[row_in_blk][1]);
        out[inter_dim + row]      = silu_f32(g1 + s_red[row_in_blk][2]) * (u1 + s_red[row_in_blk][3]);
        out[2u * inter_dim + row] = silu_f32(g2 + s_red[row_in_blk][4]) * (u2 + s_red[row_in_blk][5]);
    }
}

extern "C" __global__ void shared_down_add_gated3_q8g32_f32(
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
    const float4* a0 = reinterpret_cast<const float4*>(act);
    const float4* a1 = reinterpret_cast<const float4*>(act + inter_dim);
    const float4* a2 = reinterpret_cast<const float4*>(act + (uint64_t)2u * inter_dim);
    uint32_t num_u4 = inter_dim >> 4;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float sc = s_row[i >> 1];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        dot3_i8x4_f4(wv.x, a0[i*4u+0u], a1[i*4u+0u], a2[i*4u+0u], s0, s1, s2);
        dot3_i8x4_f4(wv.y, a0[i*4u+1u], a1[i*4u+1u], a2[i*4u+1u], s0, s1, s2);
        dot3_i8x4_f4(wv.z, a0[i*4u+2u], a1[i*4u+2u], a2[i*4u+2u], s0, s1, s2);
        dot3_i8x4_f4(wv.w, a0[i*4u+3u], a1[i*4u+3u], a2[i*4u+3u], s0, s1, s2);
        v0 = fmaf(s0, sc, v0);
        v1 = fmaf(s1, sc, v1);
        v2 = fmaf(s2, sc, v2);
    }
    v0 = wave_reduce_sum(v0); v1 = wave_reduce_sum(v1); v2 = wave_reduce_sum(v2);
    if (lane == 0u) {
        y_accum[row] = fmaf(sigmoid_f32(gate_scalar[0]), v0, y_accum[row]);
        y_accum[hidden + row] = fmaf(sigmoid_f32(gate_scalar[1]), v1, y_accum[hidden + row]);
        y_accum[2u * hidden + row] = fmaf(sigmoid_f32(gate_scalar[2]), v2, y_accum[2u * hidden + row]);
    }
}

// ==================== Cross-Token Expert Deduplication for Verify6 (B <= 6) ====================
// Deduplicates top-K routed experts across B <= 6 speculative tokens (up to 48 unique experts)
// using stride-8 per-unique-expert metadata (`dedup_slots[u*8 + b]`, `dedup_w[u*8 + b]`).
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void moe_dedup_b6_small_batch(
    const int32_t* __restrict__ topk_idx,   // [B, top_k]
    const float* __restrict__ topk_w,       // [B, top_k]
    int32_t* __restrict__ dedup_exp,        // [48]
    uint32_t* __restrict__ dedup_mask,      // [48]
    uint32_t* __restrict__ dedup_slots,     // [48 * 8]
    float* __restrict__ dedup_w,            // [48 * 8]
    uint32_t* __restrict__ dedup_count,     // [1]
    uint32_t batch,
    uint32_t top_k
) {
    if (threadIdx.x != 0u) return;
    uint32_t n_uniq = 0u;
    for (uint32_t b = 0u; b < batch; ++b) {
        for (uint32_t s = 0u; s < top_k; ++s) {
            int32_t e = topk_idx[b * top_k + s];
            float w = topk_w[b * top_k + s];
            uint32_t found = n_uniq;
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                if (dedup_exp[u] == e) { found = u; break; }
            }
            if (found == n_uniq) {
                dedup_exp[n_uniq] = e;
                dedup_mask[n_uniq] = (1u << b);
                dedup_slots[n_uniq * 8u + b] = s;
                dedup_w[n_uniq * 8u + b] = w;
                n_uniq++;
            } else {
                dedup_mask[found] |= (1u << b);
                dedup_slots[found * 8u + b] = s;
                dedup_w[found * 8u + b] = w;
            }
        }
    }
    dedup_count[0] = n_uniq;
}

// Weight-Sharing Deduplicated MoE Gate+Up+SwiGLU for Q8_G32 (B <= 6, Verify6!).
// Grid: ((inter_dim + 7) / 8, B * top_k, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_dedup_b6_gate_up_swiglu_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,            // [B, hidden]
    const int32_t* __restrict__ dedup_exp,
    const uint32_t* __restrict__ dedup_mask,
    const uint32_t* __restrict__ dedup_slots,
    const uint32_t* __restrict__ dedup_count,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t u = blockIdx.y;
    if (u >= dedup_count[0]) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t col = blockIdx.x * 8u + wave;
    if (col >= inter_dim) return;

    int32_t expert = dedup_exp[u];
    uint32_t mask = dedup_mask[u];
    uint64_t row_q_bytes = hidden;
    uint64_t row_s_elems = hidden >> 5;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)col * row_q_bytes);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_qs + exp_q_off + (uint64_t)(col + inter_dim) * row_q_bytes);
    const float* sg_row = w_scales + exp_s_off + (uint64_t)col * row_s_elems;
    const float* su_row = w_scales + exp_s_off + (uint64_t)(col + inter_dim) * row_s_elems;
    uint32_t num_u4 = hidden >> 4;
    bool pow2 = (num_u4 & (num_u4 - 1u)) == 0u;
    uint32_t k_phase = pow2 ? (((col + u) & 3u) * 32u) : 0u;

    uint32_t toks[6];
    uint32_t nt = 0u;
    for (uint32_t b = 0u; b < 6u; ++b) {
        if (mask & (1u << b)) toks[nt++] = b;
    }

    float g[6] = {0,0,0,0,0,0};
    float up[6] = {0,0,0,0,0,0};

    // Split wg and wu passes for 100% LPDDR5X row-buffer hits; unpack each int8x4 ONCE across active tokens!
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wg = wg_u4[i];
        float sg = sg_row[i >> 1];
        for (uint32_t k = 0u; k < nt; ++k) {
            const float4* xk = reinterpret_cast<const float4*>(x + (uint64_t)toks[k] * hidden);
            float sub = dot_i8x4_f4(wg.x, xk[i*4u+0u]) + dot_i8x4_f4(wg.y, xk[i*4u+1u])
                      + dot_i8x4_f4(wg.z, xk[i*4u+2u]) + dot_i8x4_f4(wg.w, xk[i*4u+3u]);
            g[k] = fmaf(sub, sg, g[k]);
        }
    }
    for (uint32_t step = lane; step < num_u4; step += 32u) {
        uint32_t i = pow2 ? ((step + k_phase) & (num_u4 - 1u)) : step;
        uint4 wu = wu_u4[i];
        float su = su_row[i >> 1];
        for (uint32_t k = 0u; k < nt; ++k) {
            const float4* xk = reinterpret_cast<const float4*>(x + (uint64_t)toks[k] * hidden);
            float sub = dot_i8x4_f4(wu.x, xk[i*4u+0u]) + dot_i8x4_f4(wu.y, xk[i*4u+1u])
                      + dot_i8x4_f4(wu.z, xk[i*4u+2u]) + dot_i8x4_f4(wu.w, xk[i*4u+3u]);
            up[k] = fmaf(sub, su, up[k]);
        }
    }

    for (uint32_t k = 0u; k < nt; ++k) {
        float vg = wave_reduce_sum(g[k]);
        float vu = wave_reduce_sum(up[k]);
        if (lane == 0u) {
            uint32_t tb = toks[k];
            uint32_t slot = dedup_slots[u * 8u + tb];
            out_h[((uint64_t)tb * top_k + slot) * inter_dim + col] = silu_f32(vg) * vu;
        }
    }
}

// Weight-Sharing Deduplicated MoE Down + Weighted Accum for Q8_G32 (B <= 6, Verify6!).
// Grid: ((hidden + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_dedup_b6_down_accum_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,            // [B, top_k, inter_dim]
    const int32_t* __restrict__ dedup_exp,
    const uint32_t* __restrict__ dedup_mask,
    const uint32_t* __restrict__ dedup_slots,
    const float* __restrict__ dedup_w,
    const uint32_t* __restrict__ dedup_count,
    float* __restrict__ out_y,              // [B, hidden]
    uint32_t batch,
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8u + wave;
    if (row >= hidden) return;

    uint32_t n_uniq = dedup_count[0];
    uint64_t row_q_bytes = inter_dim;
    uint64_t row_s_elems = inter_dim >> 5;
    uint64_t exp_q_stride = (uint64_t)hidden * row_q_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden * row_s_elems;
    uint32_t num_u4 = inter_dim >> 4;

    float tot[6] = {0,0,0,0,0,0};
    uint32_t u_off = (n_uniq > 0u) ? (blockIdx.x % n_uniq) : 0u;
    for (uint32_t step_u = 0u; step_u < n_uniq; ++step_u) {
        uint32_t u = step_u + u_off;
        if (u >= n_uniq) u -= n_uniq;
        int32_t e = dedup_exp[u];
        uint32_t mask = dedup_mask[u];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            w_qs + (uint64_t)e * exp_q_stride + (uint64_t)row * row_q_bytes
        );
        const float* s_row = w_scales + (uint64_t)e * exp_s_stride + (uint64_t)row * row_s_elems;

        if (num_u4 == 32u) {
            uint32_t l = (lane + ((u + row) & 7u) * 4u) & 31u;
            uint4 wv = w_u4[l];
            float sc = s_row[l >> 1];
            uint32_t o = l * 4u;
            for (uint32_t b = 0u; b < 6u; ++b) {
                if (mask & (1u << b)) {
                    const float4* hb = reinterpret_cast<const float4*>(
                        h + ((uint64_t)b * top_k + dedup_slots[u * 8u + b]) * inter_dim
                    );
                    float sub = dot_i8x4_f4(wv.x, hb[o+0u]) + dot_i8x4_f4(wv.y, hb[o+1u])
                              + dot_i8x4_f4(wv.z, hb[o+2u]) + dot_i8x4_f4(wv.w, hb[o+3u]);
                    tot[b] = fmaf(dedup_w[u * 8u + b] * sc, sub, tot[b]);
                }
            }
        } else {
            for (uint32_t i = lane; i < num_u4; i += 32u) {
                uint4 wv = w_u4[i];
                float sc = s_row[i >> 1];
                for (uint32_t b = 0u; b < 6u; ++b) {
                    if (mask & (1u << b)) {
                        const float4* hb = reinterpret_cast<const float4*>(
                            h + ((uint64_t)b * top_k + dedup_slots[u * 8u + b]) * inter_dim
                        );
                        float sub = dot_i8x4_f4(wv.x, hb[i*4u+0u]) + dot_i8x4_f4(wv.y, hb[i*4u+1u])
                                  + dot_i8x4_f4(wv.z, hb[i*4u+2u]) + dot_i8x4_f4(wv.w, hb[i*4u+3u]);
                        tot[b] = fmaf(dedup_w[u * 8u + b] * sc, sub, tot[b]);
                    }
                }
            }
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        float v = wave_reduce_sum(tot[b]);
        if (lane == 0u) out_y[(uint64_t)b * hidden + row] = v;
    }
}
