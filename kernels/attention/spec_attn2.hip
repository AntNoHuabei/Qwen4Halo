#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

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

// Batch-2 causal Conv1d with snapshot of state after token 0 into `conv_backup` (for lossless rollback).
// x_new: [2, channels], out: [2, channels], conv_state/conv_backup: [channels, kernel_dim - 1].
extern "C" __global__ void causal_conv1d_step2_spec_f32_bf16w(
    const float* __restrict__ x_new,
    float* __restrict__ conv_state,
    float* __restrict__ conv_backup,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t channels,
    uint32_t kernel_dim
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u) return;

    uint32_t state_len = kernel_dim - 1u;
    float* st = conv_state + (uint64_t)c * state_len;
    float* bk = conv_backup + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    // Load weights & state into registers (kernel_dim = 4)
    float w0 = bf16_to_f32(w[0]);
    float w1 = bf16_to_f32(w[1]);
    float w2 = bf16_to_f32(w[2]);
    float w3 = bf16_to_f32(w[3]);

    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x0 = x_new[c];
    float x1 = x_new[channels + c];

    // Step 0
    float a0 = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x0 * w3)));
    out[c] = silu_f32(a0);
    // Snapshot state after token 0: [s1, s2, x0]
    bk[0] = s1;
    bk[1] = s2;
    bk[2] = x0;

    // Step 1
    float a1 = fmaf(s1, w0, fmaf(s2, w1, fmaf(x0, w2, x1 * w3)));
    out[channels + c] = silu_f32(a1);
    // Final state after token 1: [s2, x0, x1]
    st[0] = s2;
    st[1] = x0;
    st[2] = x1;
}

// Batch-2 Gated DeltaNet FP32 recurrent update with zero-overhead snapshot of S_after_0 into `state_backup`!
// Reads `state_s` once, computes token 0 -> writes S_after_0 to `state_backup`, computes token 1 -> writes S_after_1 to `state_s`.
// Grid: (num_v_heads, v_dim/32, 1), Block: (32, 1, 1).
extern "C" __global__ void gated_deltanet_step2_spec_f32(
    const float* __restrict__ mixed_qkv, // [2, 2*key_dim + value_dim]
    const float* __restrict__ decay_all, // [2, num_v_heads]
    const float* __restrict__ beta_all,  // [2, num_v_heads]
    float* __restrict__ state_s,         // [num_v_heads, k_dim, v_dim]
    float* __restrict__ state_backup,    // [num_v_heads, k_dim, v_dim]
    float* __restrict__ out_all,         // [2, num_v_heads, v_dim]
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t k_dim,
    uint32_t v_dim,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t v_tile = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * k_dim;
    uint64_t val_dim = (uint64_t)num_v_heads * v_dim;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q0[128], s_k0[128];
    __shared__ float s_q1[128], s_k1[128];

    float q_scale = rsqrtf((float)k_dim);

    // Load & L2-normalize Q0, K0, Q1, K1
    const float* q0_ptr = mixed_qkv + (uint64_t)kh * k_dim;
    const float* k0_ptr = mixed_qkv + key_dim + (uint64_t)kh * k_dim;
    const float* q1_ptr = mixed_qkv + qkv_stride + (uint64_t)kh * k_dim;
    const float* k1_ptr = mixed_qkv + qkv_stride + key_dim + (uint64_t)kh * k_dim;

    float q0_sq = 0.0f, k0_sq = 0.0f, q1_sq = 0.0f, k1_sq = 0.0f;
    for (uint32_t i = lane; i < k_dim; i += 32u) {
        float q0 = q0_ptr[i], k0 = k0_ptr[i], q1 = q1_ptr[i], k1 = k1_ptr[i];
        s_q0[i] = q0; s_k0[i] = k0; s_q1[i] = q1; s_k1[i] = k1;
        q0_sq = fmaf(q0, q0, q0_sq); k0_sq = fmaf(k0, k0, k0_sq);
        q1_sq = fmaf(q1, q1, q1_sq); k1_sq = fmaf(k1, k1, k1_sq);
    }
    float iq0 = rsqrtf(wave_reduce_sum(q0_sq) + eps) * q_scale;
    float ik0 = rsqrtf(wave_reduce_sum(k0_sq) + eps);
    float iq1 = rsqrtf(wave_reduce_sum(q1_sq) + eps) * q_scale;
    float ik1 = rsqrtf(wave_reduce_sum(k1_sq) + eps);
    for (uint32_t i = lane; i < k_dim; i += 32u) {
        s_q0[i] *= iq0; s_k0[i] *= ik0;
        s_q1[i] *= iq1; s_k1[i] *= ik1;
    }

    uint32_t j = v_tile * 32u + lane;
    if (j >= v_dim) return;

    float d0 = decay_all[vh], b0 = beta_all[vh];
    float d1 = decay_all[num_v_heads + vh], b1 = beta_all[num_v_heads + vh];
    float v0 = mixed_qkv[key_dim * 2u + (uint64_t)vh * v_dim + j];
    float v1 = mixed_qkv[qkv_stride + key_dim * 2u + (uint64_t)vh * v_dim + j];

    float* s_head = state_s + (uint64_t)vh * k_dim * v_dim;
    float* b_head = state_backup + (uint64_t)vh * k_dim * v_dim;

    // Pass 1 (Token 0): v_pred0 = sum_i (d0 * S[i,j]) * k0[i]
    float vp0 = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < k_dim; ++i) {
        vp0 = fmaf(s_head[(uint64_t)i * v_dim + j] * d0, s_k0[i], vp0);
    }
    float delta0 = b0 * (v0 - vp0);

    // Pass 2 (Token 0 write backup + Token 1 v_pred1 fused!):
    // Computes S_after_0, saves it to b_head, accumulates out0 AND vp1 in a single pass!
    float out0 = 0.0f;
    float vp1 = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < k_dim; ++i) {
        uint64_t idx = (uint64_t)i * v_dim + j;
        float s_mid = fmaf(s_k0[i], delta0, s_head[idx] * d0);
        b_head[idx] = s_mid;
        out0 = fmaf(s_mid, s_q0[i], out0);
        vp1 = fmaf(s_mid * d1, s_k1[i], vp1);
    }
    float delta1 = b1 * (v1 - vp1);

    // Pass 3 (Token 1 write final S_after_1 + out1):
    float out1 = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < k_dim; ++i) {
        uint64_t idx = (uint64_t)i * v_dim + j;
        float s_fin = fmaf(s_k1[i], delta1, b_head[idx] * d1);
        s_head[idx] = s_fin;
        out1 = fmaf(s_fin, s_q1[i], out1);
    }

    out_all[(uint64_t)vh * v_dim + j] = out0;
    out_all[val_dim + (uint64_t)vh * v_dim + j] = out1;
}

// Zero-Spill 512-thread (4 i-chunks x 128 j-cols) Batch-2 Gated DeltaNet FP32 recurrent update:
//   1) 32-element fully unrolled `s_reg[32]` -> 100% VGPR, ZERO scratch DRAM spill!
//   2) Single DRAM read of `state_s`, coalesced writes of `state_backup` and `state_s`
//   3) Fused 128-dim Sigmoid-Gated RMSNorm
// Grid: (num_v_heads, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void gated_deltanet_rmsnorm_step2_spec_f32(
    const float* __restrict__ mixed_qkv,   // [2, 2*key_dim + value_dim]
    const float* __restrict__ decay_all,   // [2, num_v_heads]
    const float* __restrict__ beta_all,    // [2, num_v_heads]
    const float* __restrict__ gate_z,      // [2, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ state_backup,      // [num_v_heads, 128, 128]
    float* __restrict__ out_normed,        // [2, num_v_heads, 128]
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 127u;
    uint32_t i_chunk = tid >> 7;
    uint32_t i_base = i_chunk << 5;
    uint32_t lane = tid & 31u;
    uint32_t j_wave = (tid >> 5) & 3u;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q0[128], s_k0[128], s_q1[128], s_k1[128];
    __shared__ float s_w0[4], s_w1[4], s_w2[4], s_w3[4];
    __shared__ float s_vp0[4][128], s_vp1[4][128];
    __shared__ float s_out0[4][128], s_out1[4][128];

    float q0 = (i_chunk == 0u) ? mixed_qkv[(uint64_t)kh * 128u + j] : 0.0f;
    float k0 = (i_chunk == 0u) ? mixed_qkv[key_dim + (uint64_t)kh * 128u + j] : 0.0f;
    float q1 = (i_chunk == 0u) ? mixed_qkv[qkv_stride + (uint64_t)kh * 128u + j] : 0.0f;
    float k1 = (i_chunk == 0u) ? mixed_qkv[qkv_stride + key_dim + (uint64_t)kh * 128u + j] : 0.0f;

    float r0 = wave_reduce_sum(q0 * q0);
    float r1 = wave_reduce_sum(k0 * k0);
    float r2 = wave_reduce_sum(q1 * q1);
    float r3 = wave_reduce_sum(k1 * k1);
    if (i_chunk == 0u && lane == 0u) { s_w0[j_wave] = r0; s_w1[j_wave] = r1; s_w2[j_wave] = r2; s_w3[j_wave] = r3; }
    __syncthreads();

    if (i_chunk == 0u) {
        float q_scale = rsqrtf(128.0f);
        s_q0[j] = q0 * rsqrtf(s_w0[0] + s_w0[1] + s_w0[2] + s_w0[3] + eps) * q_scale;
        s_k0[j] = k0 * rsqrtf(s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3] + eps);
        s_q1[j] = q1 * rsqrtf(s_w2[0] + s_w2[1] + s_w2[2] + s_w2[3] + eps) * q_scale;
        s_k1[j] = k1 * rsqrtf(s_w3[0] + s_w3[1] + s_w3[2] + s_w3[3] + eps);
    }
    __syncthreads();

    float d0 = decay_all[vh], b0 = beta_all[vh];
    float d1 = decay_all[num_v_heads + vh], b1 = beta_all[num_v_heads + vh];
    float v0 = mixed_qkv[key_dim * 2u + (uint64_t)vh * 128u + j];
    float v1 = mixed_qkv[qkv_stride + key_dim * 2u + (uint64_t)vh * 128u + j];

    float* s_head = state_s + (uint64_t)vh * 128u * 128u;
    float* b_head = state_backup + (uint64_t)vh * 128u * 128u;

    float s_reg[32];
    float vp0_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float sd0 = s_head[i * 128u + j] * d0;
        s_reg[ii] = sd0;
        vp0_p = fmaf(sd0, s_k0[i], vp0_p);
    }
    s_vp0[i_chunk][j] = vp0_p;
    __syncthreads();
    float vp0 = (s_vp0[0][j] + s_vp0[1][j]) + (s_vp0[2][j] + s_vp0[3][j]);
    float delta0 = b0 * (v0 - vp0);

    float out0_p = 0.0f, vp1_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_mid = fmaf(s_k0[i], delta0, s_reg[ii]);
        b_head[i * 128u + j] = s_mid;
        float sd1 = s_mid * d1;
        s_reg[ii] = sd1;
        out0_p = fmaf(s_mid, s_q0[i], out0_p);
        vp1_p = fmaf(sd1, s_k1[i], vp1_p);
    }
    s_out0[i_chunk][j] = out0_p;
    s_vp1[i_chunk][j] = vp1_p;
    __syncthreads();
    float vp1 = (s_vp1[0][j] + s_vp1[1][j]) + (s_vp1[2][j] + s_vp1[3][j]);
    float delta1 = b1 * (v1 - vp1);

    float out1_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_fin = fmaf(s_k1[i], delta1, s_reg[ii]);
        s_head[i * 128u + j] = s_fin;
        out1_p = fmaf(s_fin, s_q1[i], out1_p);
    }
    s_out1[i_chunk][j] = out1_p;
    __syncthreads();

    float out0 = (i_chunk == 0u) ? ((s_out0[0][j] + s_out0[1][j]) + (s_out0[2][j] + s_out0[3][j])) : 0.0f;
    float out1 = (i_chunk == 0u) ? ((s_out1[0][j] + s_out1[1][j]) + (s_out1[2][j] + s_out1[3][j])) : 0.0f;
    float sq0 = wave_reduce_sum(out0 * out0);
    float sq1 = wave_reduce_sum(out1 * out1);
    if (i_chunk == 0u && lane == 0u) { s_w0[j_wave] = sq0; s_w1[j_wave] = sq1; }
    __syncthreads();
    if (i_chunk == 0u) {
        float irms0 = rsqrtf((s_w0[0] + s_w0[1] + s_w0[2] + s_w0[3]) * (1.0f / 128.0f) + eps);
        float irms1 = rsqrtf((s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3]) * (1.0f / 128.0f) + eps);
        float nw = bf16_to_f32(norm_w[j]);
        float z0 = gate_z[(uint64_t)vh * 128u + j];
        float z1 = gate_z[val_dim + (uint64_t)vh * 128u + j];

        out_normed[(uint64_t)vh * 128u + j] = out0 * irms0 * nw * sigmoid_f32(z0);
        out_normed[val_dim + (uint64_t)vh * 128u + j] = out1 * irms1 * nw * sigmoid_f32(z1);
    }
}

__device__ __forceinline__ uint16_t spec_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ void spec_gqa_wave32_bf16_hd256(
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_head,
    uint32_t seq_len,
    uint64_t kv_stride,
    uint64_t kvh_off,
    float attn_scale
) {
    uint32_t lane = threadIdx.x;
    uint32_t d8 = lane * 8u;
    const float4* q4 = reinterpret_cast<const float4*>(q_head + d8);
    float4 qa = q4[0];
    float4 qb = q4[1];

    float m_run = -1e30f, l_run = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint64_t base_off = kvh_off + d8;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        uint64_t off = (uint64_t)t * kv_stride + base_off;
        uint4 kp = *reinterpret_cast<const uint4*>(k_cache + off);
        float dot = qa.x * bf16_to_f32((uint16_t)(kp.x & 0xFFFFu))
                  + qa.y * bf16_to_f32((uint16_t)(kp.x >> 16))
                  + qa.z * bf16_to_f32((uint16_t)(kp.y & 0xFFFFu))
                  + qa.w * bf16_to_f32((uint16_t)(kp.y >> 16))
                  + qb.x * bf16_to_f32((uint16_t)(kp.z & 0xFFFFu))
                  + qb.y * bf16_to_f32((uint16_t)(kp.z >> 16))
                  + qb.z * bf16_to_f32((uint16_t)(kp.w & 0xFFFFu))
                  + qb.w * bf16_to_f32((uint16_t)(kp.w >> 16));
        float score = wave_reduce_sum(dot) * attn_scale;

        uint4 vp = *reinterpret_cast<const uint4*>(v_cache + off);
        float v0 = bf16_to_f32((uint16_t)(vp.x & 0xFFFFu));
        float v1 = bf16_to_f32((uint16_t)(vp.x >> 16));
        float v2 = bf16_to_f32((uint16_t)(vp.y & 0xFFFFu));
        float v3 = bf16_to_f32((uint16_t)(vp.y >> 16));
        float v4 = bf16_to_f32((uint16_t)(vp.z & 0xFFFFu));
        float v5 = bf16_to_f32((uint16_t)(vp.z >> 16));
        float v6 = bf16_to_f32((uint16_t)(vp.w & 0xFFFFu));
        float v7 = bf16_to_f32((uint16_t)(vp.w >> 16));

        if (t == 0u) {
            m_run = score; l_run = 1.0f;
            a0 = v0; a1 = v1; a2 = v2; a3 = v3;
            a4 = v4; a5 = v5; a6 = v6; a7 = v7;
        } else {
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float p = expf(score - m_new);
            l_run = l_run * alpha + p;
            a0 = fmaf(p, v0, a0 * alpha); a1 = fmaf(p, v1, a1 * alpha);
            a2 = fmaf(p, v2, a2 * alpha); a3 = fmaf(p, v3, a3 * alpha);
            a4 = fmaf(p, v4, a4 * alpha); a5 = fmaf(p, v5, a5 * alpha);
            a6 = fmaf(p, v6, a6 * alpha); a7 = fmaf(p, v7, a7 * alpha);
            m_run = m_new;
        }
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4* o4 = reinterpret_cast<float4*>(out_head + d8);
    o4[0] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    o4[1] = make_float4(a4 * inv_l, a5 * inv_l, a6 * inv_l, a7 * inv_l);
}

// Batch-2 causal BF16 KV append at pos and pos+1 (reads pos from pos_ptr[0]).
extern "C" __global__ void kv_cache_append2_posptr_f32(
    const float* __restrict__ k_new, // [2, kv_dim]
    const float* __restrict__ v_new, // [2, kv_dim]
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ pos_ptr,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    uint32_t pos = (uint32_t)pos_ptr[0];
    uint64_t dst0 = (uint64_t)pos * kv_dim + i;
    uint64_t dst1 = (uint64_t)(pos + 1u) * kv_dim + i;
    k_cache[dst0] = spec_f32_to_bf16_rn(k_new[i]);
    v_cache[dst0] = spec_f32_to_bf16_rn(v_new[i]);
    k_cache[dst1] = spec_f32_to_bf16_rn(k_new[kv_dim + i]);
    v_cache[dst1] = spec_f32_to_bf16_rn(v_new[kv_dim + i]);
}

// Batch-2 causal BF16-KV GQA Decode Attention (Zero-Sync Wave32 when blockDim.x==32 && head_dim==256).
extern "C" __global__ void gqa_decode_attn2_posptr_f32(
    const float* __restrict__ q,       // [2, num_q_heads, head_dim]
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,           // [2, num_q_heads, head_dim]
    const int32_t* __restrict__ pos_ptr,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y; // 0 or 1
    if (qh >= num_q_heads || tok >= 2u || num_kv_heads == 0u) return;

    uint32_t seq_len = (uint32_t)(pos_ptr[0] + 1 + (int32_t)tok);
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t q_stride = (uint64_t)num_q_heads * head_dim;
    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;

    if (blockDim.x == 32u && head_dim == 256u) {
        spec_gqa_wave32_bf16_hd256(
            q + tok * q_stride + (uint64_t)qh * 256u,
            k_cache,
            v_cache,
            out + tok * q_stride + (uint64_t)qh * 256u,
            seq_len,
            kv_stride,
            (uint64_t)kvh * 256u,
            attn_scale
        );
        return;
    }

    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31u;
    uint32_t wave = d >> 5;
    uint32_t num_waves = blockDim.x >> 5;
    float q_val = (d < head_dim) ? q[tok * q_stride + (uint64_t)qh * head_dim + d] : 0.0f;

    __shared__ float s_wave[8];
    __shared__ float s_score;
    float m_running = -1e30f, l_running = 0.0f, acc_v = 0.0f;
    uint64_t head_off = (uint64_t)kvh * head_dim + d;

    for (uint32_t t = 0; t < seq_len; ++t) {
        uint64_t idx = (uint64_t)t * kv_stride + head_off;
        float k_val = (d < head_dim) ? bf16_to_f32(k_cache[idx]) : 0.0f;
        float wsum = wave_reduce_sum(q_val * k_val);
        if (lane == 0) s_wave[wave] = wsum;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0) s_score = tot * attn_scale;
        }
        __syncthreads();
        float score = s_score;
        float v_val = (d < head_dim) ? bf16_to_f32(v_cache[idx]) : 0.0f;
        if (t == 0u) {
            m_running = score; l_running = 1.0f; acc_v = v_val;
        } else {
            float m_new = fmaxf(m_running, score);
            float alpha = expf(m_running - m_new);
            float p = expf(score - m_new);
            l_running = l_running * alpha + p;
            acc_v = fmaf(p, v_val, acc_v * alpha);
            m_running = m_new;
        }
    }
    if (d < head_dim) {
        out[tok * q_stride + (uint64_t)qh * head_dim + d] =
            (l_running > 0.0f) ? (acc_v / l_running) : 0.0f;
    }
}

// Batch-2 GPU Argmax over logits[2, n] -> out_idx[2].
// Grid: (2, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void argmax2_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_idx,
    uint32_t n
) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    const float* row = logits + (uint64_t)tok * n;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset, 32);
        uint32_t oi = __shfl_xor(best_i, offset, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0u) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();
    if (wave == 0u) {
        float v = (lane < 8u) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < 8u) ? s_idx[lane] : 0u;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(v, offset, 32);
            uint32_t oi = __shfl_xor(idx, offset, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) out_idx[tok] = idx;
    }
}

// Batch-2 helper: repeat_streams2 [2, hidden] -> [2, hc_count, hidden]
extern "C" __global__ void repeat_streams2_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (d >= hidden || tok >= 2u) return;
    float v = src[(uint64_t)tok * hidden + d];
    uint64_t base = (uint64_t)tok * hc_count * hidden;
    for (uint32_t s = 0; s < hc_count; ++s) {
        dst[base + (uint64_t)s * hidden + d] = v;
    }
}

// Batch-2 helper: hc_broadcast_inject2 [2, hc_count, hidden] += 2*sigmoid(inj[2, hc_count]/hc) * block_out[2, hidden]
extern "C" __global__ void hc_broadcast_inject2_f32(
    float* __restrict__ hyper_streams,
    const float* __restrict__ block_out,
    const float* __restrict__ inj_logits,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (d >= hidden || tok >= 2u) return;
    float bo = block_out[(uint64_t)tok * hidden + d];
    uint64_t h_base = (uint64_t)tok * hc_count * hidden;
    const float* inj = inj_logits + (uint64_t)tok * hc_count;
    for (uint32_t s = 0; s < hc_count; ++s) {
        float w = 2.0f * sigmoid_f32(inj[s] / (float)hc_count);
        hyper_streams[h_base + (uint64_t)s * hidden + d] =
            fmaf(w, bo, hyper_streams[h_base + (uint64_t)s * hidden + d]);
    }
}

// Batch-2 helper: deltanet_decay_beta2 [2, num_v_heads]
extern "C" __global__ void deltanet_decay_beta2_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    uint32_t num_v_heads
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (h >= num_v_heads || tok >= 2u) return;
    uint32_t idx = tok * num_v_heads + h;
    float a = a_in[idx];
    float b = b_in[idx];
    float a_log = bf16_to_f32(a_log_bf16[h]);
    float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    float sp = (a + dt_b > 20.0f) ? (a + dt_b) : log1pf(expf(a + dt_b));
    decay_out[idx] = expf(-expf(a_log) * sp);
    beta_out[idx] = sigmoid_f32(b);
}

// Batch-2 PLE dilated Conv1d with snapshot after token 0 into `conv_backup`.
extern "C" __global__ void dilated_conv1d_step2_spec_f32_bf16w(
    const float* __restrict__ x_new,      // [2, channels]
    float* __restrict__ conv_state,       // [channels, state_len=9]
    float* __restrict__ conv_backup,      // [channels, state_len=9]
    const uint16_t* __restrict__ weight_bf16, // [channels, 4]
    float* __restrict__ out,              // [2, channels]
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;
    uint32_t state_len = (kernel_dim - 1u) * dilation;
    float* st = conv_state + (uint64_t)c * state_len;
    float* bk = conv_backup + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    // Step 0
    float acc0 = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) {
        acc0 = fmaf(st[k * dilation], bf16_to_f32(w[k]), acc0);
    }
    float x0 = x_new[c];
    acc0 = fmaf(x0, bf16_to_f32(w[kernel_dim - 1u]), acc0);
    out[c] = silu_f32(acc0);

    // Save rolled state after step 0 into bk
    for (uint32_t i = 0; i + 1u < state_len; ++i) {
        bk[i] = st[i + 1u];
    }
    if (state_len > 0u) bk[state_len - 1u] = x0;

    // Step 1 using bk
    float acc1 = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) {
        acc1 = fmaf(bk[k * dilation], bf16_to_f32(w[k]), acc1);
    }
    float x1 = x_new[channels + c];
    acc1 = fmaf(x1, bf16_to_f32(w[kernel_dim - 1u]), acc1);
    out[channels + c] = silu_f32(acc1);

    // Final rolled state after step 1 into st
    for (uint32_t i = 0; i + 1u < state_len; ++i) {
        st[i] = bk[i + 1u];
    }
    if (state_len > 0u) st[state_len - 1u] = x1;
}

// GPU-only 4-stream MTP fc_hidden + fc_embedding fusion (zero CPU round-trip!):
// Applies `fc_hidden` (Q4_G64 [hidden, hidden]) to each of 4 streams in `h_norm [4, hidden]`
// and adds `e_proj [hidden]`, writing `mtp_streams [4, hidden]`.
// Grid: ((hidden + 7) / 8, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void mtp_fc_hidden_add_embed_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h_norm, // [4, hidden]
    const float* __restrict__ e_proj, // [hidden]
    float* __restrict__ out_streams,  // [4, hidden]
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8u + wave_in_block;
    uint32_t s = blockIdx.y;
    if (row >= hidden || s >= hc_count) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * (hidden >> 1));
    const float* s_row = w_scales + (uint64_t)row * (hidden >> 6);
    const float4* x_f4 = reinterpret_cast<const float4*>(h_norm + (uint64_t)s * hidden);

    uint32_t num_u4 = hidden >> 5;
    float acc = 0.0f;
    for (uint32_t i = lane; i < num_u4; i += 32u) {
        uint4 wv = w_u4[i];
        float scale = s_row[i >> 1];
        float sub = (float)((int)(wv.x & 0xFu) - 8) * x_f4[i * 8u + 0u].x;
        sub = fmaf((float)((int)((wv.x >> 4) & 0xFu) - 8),  x_f4[i * 8u + 0u].y, sub);
        sub = fmaf((float)((int)((wv.x >> 8) & 0xFu) - 8),  x_f4[i * 8u + 0u].z, sub);
        sub = fmaf((float)((int)((wv.x >> 12) & 0xFu) - 8), x_f4[i * 8u + 0u].w, sub);
        sub = fmaf((float)((int)((wv.x >> 16) & 0xFu) - 8), x_f4[i * 8u + 1u].x, sub);
        sub = fmaf((float)((int)((wv.x >> 20) & 0xFu) - 8), x_f4[i * 8u + 1u].y, sub);
        sub = fmaf((float)((int)((wv.x >> 24) & 0xFu) - 8), x_f4[i * 8u + 1u].z, sub);
        sub = fmaf((float)((int)((wv.x >> 28) & 0xFu) - 8), x_f4[i * 8u + 1u].w, sub);

        sub = fmaf((float)((int)(wv.y & 0xFu) - 8),         x_f4[i * 8u + 2u].x, sub);
        sub = fmaf((float)((int)((wv.y >> 4) & 0xFu) - 8),  x_f4[i * 8u + 2u].y, sub);
        sub = fmaf((float)((int)((wv.y >> 8) & 0xFu) - 8),  x_f4[i * 8u + 2u].z, sub);
        sub = fmaf((float)((int)((wv.y >> 12) & 0xFu) - 8), x_f4[i * 8u + 2u].w, sub);
        sub = fmaf((float)((int)((wv.y >> 16) & 0xFu) - 8), x_f4[i * 8u + 3u].x, sub);
        sub = fmaf((float)((int)((wv.y >> 20) & 0xFu) - 8), x_f4[i * 8u + 3u].y, sub);
        sub = fmaf((float)((int)((wv.y >> 24) & 0xFu) - 8), x_f4[i * 8u + 3u].z, sub);
        sub = fmaf((float)((int)((wv.y >> 28) & 0xFu) - 8), x_f4[i * 8u + 3u].w, sub);

        sub = fmaf((float)((int)(wv.z & 0xFu) - 8),         x_f4[i * 8u + 4u].x, sub);
        sub = fmaf((float)((int)((wv.z >> 4) & 0xFu) - 8),  x_f4[i * 8u + 4u].y, sub);
        sub = fmaf((float)((int)((wv.z >> 8) & 0xFu) - 8),  x_f4[i * 8u + 4u].z, sub);
        sub = fmaf((float)((int)((wv.z >> 12) & 0xFu) - 8), x_f4[i * 8u + 4u].w, sub);
        sub = fmaf((float)((int)((wv.z >> 16) & 0xFu) - 8), x_f4[i * 8u + 5u].x, sub);
        sub = fmaf((float)((int)((wv.z >> 20) & 0xFu) - 8), x_f4[i * 8u + 5u].y, sub);
        sub = fmaf((float)((int)((wv.z >> 24) & 0xFu) - 8), x_f4[i * 8u + 5u].z, sub);
        sub = fmaf((float)((int)((wv.z >> 28) & 0xFu) - 8), x_f4[i * 8u + 5u].w, sub);

        sub = fmaf((float)((int)(wv.w & 0xFu) - 8),         x_f4[i * 8u + 6u].x, sub);
        sub = fmaf((float)((int)((wv.w >> 4) & 0xFu) - 8),  x_f4[i * 8u + 6u].y, sub);
        sub = fmaf((float)((int)((wv.w >> 8) & 0xFu) - 8),  x_f4[i * 8u + 6u].z, sub);
        sub = fmaf((float)((int)((wv.w >> 12) & 0xFu) - 8), x_f4[i * 8u + 6u].w, sub);
        sub = fmaf((float)((int)((wv.w >> 16) & 0xFu) - 8), x_f4[i * 8u + 7u].x, sub);
        sub = fmaf((float)((int)((wv.w >> 20) & 0xFu) - 8), x_f4[i * 8u + 7u].y, sub);
        sub = fmaf((float)((int)((wv.w >> 24) & 0xFu) - 8), x_f4[i * 8u + 7u].z, sub);
        sub = fmaf((float)((int)((wv.w >> 28) & 0xFu) - 8), x_f4[i * 8u + 7u].w, sub);

        acc = fmaf(sub, scale, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0u) {
        out_streams[(uint64_t)s * hidden + row] = acc + e_proj[row];
    }
}

// Batch-2 Grouped RMSNorm with per-group BF16 weights shared across the 2 tokens.
// x: [2, num_groups, group_size], weight: [num_groups, group_size], out: [2, num_groups, group_size].
// Grid: (num_groups, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void rmsnorm_grouped2_f32_bf16w(
    const float* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    float weight_offset
) {
    uint32_t g = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (g >= num_groups || tok >= 2u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    uint64_t offset = ((uint64_t)tok * num_groups + g) * group_size;
    const float* x_g = x + offset;
    float* o_g = out + offset;
    const uint16_t* w_g = weight_bf16 + (uint64_t)g * group_size;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        float v = x_g[i];
        sum_sq += v * v;
    }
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

// Batch-2 PLE gated value:
// key_normed/query_normed/out: [2, hc_count, hidden], value: [2, hidden].
// Grid: (hc_count, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void ple_gated_value2_f32(
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    float* __restrict__ out,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (s >= hc_count || tok >= 2u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    uint64_t off = ((uint64_t)tok * hc_count + s) * hidden;
    const float* k_s = key_normed + off;
    const float* q_s = query_normed + off;
    const float* v_t = value + (uint64_t)tok * hidden;
    float* o_s = out + off;

    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        dot = fmaf(k_s[d], q_s[d], dot);
    }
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
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        o_s[d] = gate_s * v_t[d];
    }
}

// Batch-2 HC gated mean (fallback when up_proj is not Q4_G64):
// h_norm/up_logits: [2, hc_count, hidden], mixed_out: [2, hidden].
// Grid: ((hidden + 255)/256, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void hc_gated_mean2_f32(
    const float* __restrict__ h_norm,
    const float* __restrict__ up_logits,
    float* __restrict__ mixed_out,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (d >= hidden || tok >= 2u) return;
    uint64_t base = (uint64_t)tok * hc_count * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t idx = base + (uint64_t)s * hidden + d;
        acc = fmaf(sigmoid_f32(up_logits[idx]), h_norm[idx], acc);
    }
    mixed_out[(uint64_t)tok * hidden + d] = acc / (float)hc_count;
}

// ==================== Batch-3 Speculative Verify (Multi-Step MTP K=2) ====================

// Batch-3 causal Conv1d (kernel_dim=4) with 2-level state snapshot:
//   conv_backup0 = state after tok0
//   conv_backup1 = state after tok1
//   conv_state   = state after tok2
extern "C" __global__ void causal_conv1d_step3_spec_f32_bf16w(
    const float* __restrict__ x_new,        // [3, channels]
    float* __restrict__ conv_state,         // [channels, 3]
    float* __restrict__ conv_backup0,       // [channels, 3]
    float* __restrict__ conv_backup1,       // [channels, 3]
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,                // [3, channels]
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = conv_state + (uint64_t)c * 3u;
    float* b0 = conv_backup0 + (uint64_t)c * 3u;
    float* b1 = conv_backup1 + (uint64_t)c * 3u;
    const uint16_t* w = weight_bf16 + (uint64_t)c * 4u;
    float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x0 = x_new[c], x1 = x_new[channels + c], x2 = x_new[channels * 2u + c];

    out[c] = silu_f32(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x0 * w3))));
    b0[0] = s1; b0[1] = s2; b0[2] = x0;

    out[channels + c] = silu_f32(fmaf(s1, w0, fmaf(s2, w1, fmaf(x0, w2, x1 * w3))));
    b1[0] = s2; b1[1] = x0; b1[2] = x1;

    out[channels * 2u + c] = silu_f32(fmaf(s2, w0, fmaf(x0, w1, fmaf(x1, w2, x2 * w3))));
    st[0] = x0; st[1] = x1; st[2] = x2;
}

// Zero-Spill 512-thread (4 i-chunks x 128 j-cols) Batch-3 Gated DeltaNet + 2-level snapshot + Fused RMSNorm!
// 32-element fully unrolled `s_reg[32]` -> 100% VGPR, ZERO scratch DRAM spill, single DRAM read of state_s!
// Grid: (num_v_heads, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void gated_deltanet_rmsnorm_step3_spec_f32(
    const float* __restrict__ mixed_qkv,   // [3, 2*key_dim + value_dim]
    const float* __restrict__ decay_all,   // [3, num_v_heads]
    const float* __restrict__ beta_all,    // [3, num_v_heads]
    const float* __restrict__ gate_z,      // [3, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ state_backup0,     // [num_v_heads, 128, 128]
    float* __restrict__ state_backup1,     // [num_v_heads, 128, 128]
    float* __restrict__ out_normed,        // [3, num_v_heads, 128]
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 127u;
    uint32_t i_chunk = tid >> 7;
    uint32_t i_base = i_chunk << 5;
    uint32_t lane = tid & 31u;
    uint32_t j_wave = (tid >> 5) & 3u;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q[3][128];
    __shared__ float s_k[3][128];
    __shared__ float s_w[4];
    __shared__ float s_wk[4];
    __shared__ float s_vp0[4][128], s_vp1[4][128], s_vp2[4][128];
    __shared__ float s_out0[4][128], s_out1[4][128], s_out2[4][128];

    float q_scale = rsqrtf(128.0f);
    for (uint32_t t = 0; t < 3u; ++t) {
        float qv = (i_chunk == 0u) ? mixed_qkv[t * qkv_stride + (uint64_t)kh * 128u + j] : 0.0f;
        float kv = (i_chunk == 0u) ? mixed_qkv[t * qkv_stride + key_dim + (uint64_t)kh * 128u + j] : 0.0f;
        float rq = wave_reduce_sum(qv * qv);
        float rk = wave_reduce_sum(kv * kv);
        if (i_chunk == 0u && lane == 0u) { s_w[j_wave] = rq; s_wk[j_wave] = rk; }
        __syncthreads();
        if (i_chunk == 0u) {
            s_q[t][j] = qv * rsqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + eps) * q_scale;
            s_k[t][j] = kv * rsqrtf(s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + eps);
        }
        __syncthreads();
    }

    float d0 = decay_all[vh], b0 = beta_all[vh];
    float d1 = decay_all[num_v_heads + vh], b1 = beta_all[num_v_heads + vh];
    float d2 = decay_all[num_v_heads * 2u + vh], b2 = beta_all[num_v_heads * 2u + vh];
    float v0 = mixed_qkv[key_dim * 2u + (uint64_t)vh * 128u + j];
    float v1 = mixed_qkv[qkv_stride + key_dim * 2u + (uint64_t)vh * 128u + j];
    float v2 = mixed_qkv[qkv_stride * 2u + key_dim * 2u + (uint64_t)vh * 128u + j];

    float* s_head  = state_s       + (uint64_t)vh * 128u * 128u;
    float* b0_head = state_backup0 + (uint64_t)vh * 128u * 128u;
    float* b1_head = state_backup1 + (uint64_t)vh * 128u * 128u;

    // 32-element fully unrolled register cache (ZERO scratch DRAM spill!)
    float s_reg[32];
    float vp0_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float sd0 = s_head[i * 128u + j] * d0;
        s_reg[ii] = sd0;
        vp0_p = fmaf(sd0, s_k[0][i], vp0_p);
    }
    s_vp0[i_chunk][j] = vp0_p;
    __syncthreads();
    float vp0 = (s_vp0[0][j] + s_vp0[1][j]) + (s_vp0[2][j] + s_vp0[3][j]);
    float delta0 = b0 * (v0 - vp0);

    // Step 0: write b0_head + out0 + vp1 from VGPRs
    float out0_p = 0.0f, vp1_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_m0 = fmaf(s_k[0][i], delta0, s_reg[ii]);
        b0_head[i * 128u + j] = s_m0;
        float sd1 = s_m0 * d1;
        s_reg[ii] = sd1;
        out0_p = fmaf(s_m0, s_q[0][i], out0_p);
        vp1_p = fmaf(sd1, s_k[1][i], vp1_p);
    }
    s_out0[i_chunk][j] = out0_p;
    s_vp1[i_chunk][j] = vp1_p;
    __syncthreads();
    float vp1 = (s_vp1[0][j] + s_vp1[1][j]) + (s_vp1[2][j] + s_vp1[3][j]);
    float delta1 = b1 * (v1 - vp1);

    // Step 1: write b1_head + out1 + vp2 from VGPRs
    float out1_p = 0.0f, vp2_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_m1 = fmaf(s_k[1][i], delta1, s_reg[ii]);
        b1_head[i * 128u + j] = s_m1;
        float sd2 = s_m1 * d2;
        s_reg[ii] = sd2;
        out1_p = fmaf(s_m1, s_q[1][i], out1_p);
        vp2_p = fmaf(sd2, s_k[2][i], vp2_p);
    }
    s_out1[i_chunk][j] = out1_p;
    s_vp2[i_chunk][j] = vp2_p;
    __syncthreads();
    float vp2 = (s_vp2[0][j] + s_vp2[1][j]) + (s_vp2[2][j] + s_vp2[3][j]);
    float delta2 = b2 * (v2 - vp2);

    // Step 2: write final s_head + out2 from VGPRs
    float out2_p = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_fin = fmaf(s_k[2][i], delta2, s_reg[ii]);
        s_head[i * 128u + j] = s_fin;
        out2_p = fmaf(s_fin, s_q[2][i], out2_p);
    }
    s_out2[i_chunk][j] = out2_p;
    __syncthreads();

    float nw = (i_chunk == 0u) ? bf16_to_f32(norm_w[j]) : 0.0f;
    float o0 = (i_chunk == 0u) ? ((s_out0[0][j] + s_out0[1][j]) + (s_out0[2][j] + s_out0[3][j])) : 0.0f;
    float o1 = (i_chunk == 0u) ? ((s_out1[0][j] + s_out1[1][j]) + (s_out1[2][j] + s_out1[3][j])) : 0.0f;
    float o2 = (i_chunk == 0u) ? ((s_out2[0][j] + s_out2[1][j]) + (s_out2[2][j] + s_out2[3][j])) : 0.0f;

    float sq0 = wave_reduce_sum(o0 * o0);
    if (i_chunk == 0u && lane == 0u) s_w[j_wave] = sq0;
    __syncthreads();
    if (i_chunk == 0u) {
        float irms = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
        out_normed[(uint64_t)vh * 128u + j] = o0 * irms * nw * sigmoid_f32(gate_z[(uint64_t)vh * 128u + j]);
    }
    __syncthreads();

    float sq1 = wave_reduce_sum(o1 * o1);
    if (i_chunk == 0u && lane == 0u) s_w[j_wave] = sq1;
    __syncthreads();
    if (i_chunk == 0u) {
        float irms = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
        out_normed[val_dim + (uint64_t)vh * 128u + j] = o1 * irms * nw * sigmoid_f32(gate_z[val_dim + (uint64_t)vh * 128u + j]);
    }
    __syncthreads();

    float sq2 = wave_reduce_sum(o2 * o2);
    if (i_chunk == 0u && lane == 0u) s_w[j_wave] = sq2;
    __syncthreads();
    if (i_chunk == 0u) {
        float irms = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
        out_normed[2u * val_dim + (uint64_t)vh * 128u + j] = o2 * irms * nw * sigmoid_f32(gate_z[2u * val_dim + (uint64_t)vh * 128u + j]);
    }
}

// Batch-3 PLE dilated Conv1d with 2-level state snapshot (backup0, backup1).
extern "C" __global__ void dilated_conv1d_step3_spec_f32_bf16w(
    const float* __restrict__ x_new,      // [3, channels]
    float* __restrict__ conv_state,
    float* __restrict__ conv_backup0,
    float* __restrict__ conv_backup1,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,              // [3, channels]
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;
    uint32_t state_len = (kernel_dim - 1u) * dilation;
    float* st = conv_state + (uint64_t)c * state_len;
    float* b0 = conv_backup0 + (uint64_t)c * state_len;
    float* b1 = conv_backup1 + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    // Step 0
    float acc0 = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) acc0 = fmaf(st[k * dilation], bf16_to_f32(w[k]), acc0);
    float x0 = x_new[c];
    out[c] = silu_f32(fmaf(x0, bf16_to_f32(w[kernel_dim - 1u]), acc0));
    for (uint32_t i = 0; i + 1u < state_len; ++i) b0[i] = st[i + 1u];
    if (state_len > 0u) b0[state_len - 1u] = x0;

    // Step 1
    float acc1 = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) acc1 = fmaf(b0[k * dilation], bf16_to_f32(w[k]), acc1);
    float x1 = x_new[channels + c];
    out[channels + c] = silu_f32(fmaf(x1, bf16_to_f32(w[kernel_dim - 1u]), acc1));
    for (uint32_t i = 0; i + 1u < state_len; ++i) b1[i] = b0[i + 1u];
    if (state_len > 0u) b1[state_len - 1u] = x1;

    // Step 2
    float acc2 = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) acc2 = fmaf(b1[k * dilation], bf16_to_f32(w[k]), acc2);
    float x2 = x_new[channels * 2u + c];
    out[channels * 2u + c] = silu_f32(fmaf(x2, bf16_to_f32(w[kernel_dim - 1u]), acc2));
    for (uint32_t i = 0; i + 1u < state_len; ++i) st[i] = b1[i + 1u];
    if (state_len > 0u) st[state_len - 1u] = x2;
}

// Batch-3 causal KV append at pos, pos+1, pos+2 (reads pos from pos_ptr[0]).
extern "C" __global__ void kv_cache_append3_posptr_f32(
    const float* __restrict__ k_new, // [3, kv_dim]
    const float* __restrict__ v_new, // [3, kv_dim]
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ pos_ptr,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    uint32_t pos = (uint32_t)pos_ptr[0];
    for (uint32_t t = 0; t < 3u; ++t) {
        uint64_t dst = (uint64_t)(pos + t) * kv_dim + i;
        k_cache[dst] = spec_f32_to_bf16_rn(k_new[(uint64_t)t * kv_dim + i]);
        v_cache[dst] = spec_f32_to_bf16_rn(v_new[(uint64_t)t * kv_dim + i]);
    }
}

// Batch-3 causal BF16-KV GQA Decode Attention: tok t attends to [0 ..= pos + t].
extern "C" __global__ void gqa_decode_attn3_posptr_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_ptr,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y; // 0, 1, 2
    if (qh >= num_q_heads || tok >= 3u || num_kv_heads == 0u) return;

    uint32_t seq_len = (uint32_t)(pos_ptr[0] + 1 + (int32_t)tok);
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t q_stride = (uint64_t)num_q_heads * head_dim;
    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;

    if (blockDim.x == 32u && head_dim == 256u) {
        spec_gqa_wave32_bf16_hd256(
            q + tok * q_stride + (uint64_t)qh * 256u,
            k_cache,
            v_cache,
            out + tok * q_stride + (uint64_t)qh * 256u,
            seq_len,
            kv_stride,
            (uint64_t)kvh * 256u,
            attn_scale
        );
        return;
    }

    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31u, wave = d >> 5, num_waves = blockDim.x >> 5;
    float q_val = (d < head_dim) ? q[tok * q_stride + (uint64_t)qh * head_dim + d] : 0.0f;

    __shared__ float s_wave[8];
    __shared__ float s_score;
    float m_run = -1e30f, l_run = 0.0f, acc_v = 0.0f;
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

// Batch-3 GPU Argmax over logits[3, n] -> out_idx[3]. Grid: (3, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void argmax3_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_idx,
    uint32_t n
) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const float* row = logits + (uint64_t)tok * n;
    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset, 32);
        uint32_t oi = __shfl_xor(best_i, offset, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0u) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    if (wave == 0u) {
        float v = (lane < 8u) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < 8u) ? s_idx[lane] : 0u;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(v, offset, 32);
            uint32_t oi = __shfl_xor(idx, offset, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) out_idx[tok] = idx;
    }
}

// ==================== Arbitrary-Batch (B <= 8) VerifyN Speculative Kernels ====================
// Pre-Step Snapshot + Zero-Spill VGPR Loop + Fast Recurrent State Replay on Partial Accept!

// Zero-Spill 512-thread Batch-N Gated DeltaNet + Pre-Step Snapshot (`S_before` -> `state_backup0`) + Fused RMSNorm!
// Reads `state_s` ONCE, saves `S_before` ONCE, executes all B steps in 32-float VGPR cache, writes `S_final` ONCE!
// Grid: (num_v_heads, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void gated_deltanet_rmsnorm_stepn_spec_f32(
    const float* __restrict__ mixed_qkv,   // [B, 2*key_dim + value_dim]
    const float* __restrict__ decay_all,   // [B, num_v_heads]
    const float* __restrict__ beta_all,    // [B, num_v_heads]
    const float* __restrict__ gate_z,      // [B, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ state_backup0,     // [num_v_heads, 128, 128] receives S_before!
    float* __restrict__ out_normed,        // [B, num_v_heads, 128]
    uint32_t batch,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 127u;
    uint32_t i_chunk = tid >> 7;
    uint32_t i_base = i_chunk << 5;
    uint32_t lane = tid & 31u;
    uint32_t j_wave = (tid >> 5) & 3u;
    if (vh >= num_v_heads || num_k_heads == 0u || batch == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_w[4];
    __shared__ float s_wk[4];
    __shared__ float s_vp[4][128];
    __shared__ float s_out[4][128];

    float* s_head  = state_s       + (uint64_t)vh * 128u * 128u;
    float* b0_head = state_backup0 + (uint64_t)vh * 128u * 128u;
    float nw = (i_chunk == 0u) ? bf16_to_f32(norm_w[j]) : 0.0f;
    float q_scale = rsqrtf(128.0f);

    // Load S_before into 32-float VGPR cache AND save S_before to state_backup0 in 1 pass!
    float s_reg[32];
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float sv = s_head[i * 128u + j];
        s_reg[ii] = sv;
        b0_head[i * 128u + j] = sv;
    }

    for (uint32_t t = 0; t < batch; ++t) {
        float qv = (i_chunk == 0u) ? mixed_qkv[t * qkv_stride + (uint64_t)kh * 128u + j] : 0.0f;
        float kv = (i_chunk == 0u) ? mixed_qkv[t * qkv_stride + key_dim + (uint64_t)kh * 128u + j] : 0.0f;
        float rq = wave_reduce_sum(qv * qv);
        float rk = wave_reduce_sum(kv * kv);
        if (i_chunk == 0u && lane == 0u) { s_w[j_wave] = rq; s_wk[j_wave] = rk; }
        __syncthreads();
        if (i_chunk == 0u) {
            s_q[j] = qv * rsqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + eps) * q_scale;
            s_k[j] = kv * rsqrtf(s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + eps);
        }
        __syncthreads();

        float dt = decay_all[t * num_v_heads + vh];
        float bt = beta_all[t * num_v_heads + vh];
        float vt = mixed_qkv[t * qkv_stride + key_dim * 2u + (uint64_t)vh * 128u + j];

        float vp_p = 0.0f;
        #pragma unroll
        for (uint32_t ii = 0; ii < 32u; ++ii) {
            uint32_t i = i_base + ii;
            float sd = s_reg[ii] * dt;
            s_reg[ii] = sd;
            vp_p = fmaf(sd, s_k[i], vp_p);
        }
        s_vp[i_chunk][j] = vp_p;
        __syncthreads();
        float vp = (s_vp[0][j] + s_vp[1][j]) + (s_vp[2][j] + s_vp[3][j]);
        float delta = bt * (vt - vp);

        float out_p = 0.0f;
        #pragma unroll
        for (uint32_t ii = 0; ii < 32u; ++ii) {
            uint32_t i = i_base + ii;
            float sn = fmaf(s_k[i], delta, s_reg[ii]);
            s_reg[ii] = sn;
            out_p = fmaf(sn, s_q[i], out_p);
        }
        s_out[i_chunk][j] = out_p;
        __syncthreads();

        float ot = (i_chunk == 0u) ? ((s_out[0][j] + s_out[1][j]) + (s_out[2][j] + s_out[3][j])) : 0.0f;
        float sq = wave_reduce_sum(ot * ot);
        if (i_chunk == 0u && lane == 0u) s_w[j_wave] = sq;
        __syncthreads();
        if (i_chunk == 0u) {
            float irms = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
            float zt = gate_z[t * val_dim + (uint64_t)vh * 128u + j];
            out_normed[t * val_dim + (uint64_t)vh * 128u + j] = ot * irms * nw * sigmoid_f32(zt);
        }
        __syncthreads();
    }

    // Write final S_after_{batch-1} to state_s ONCE!
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        s_head[i * 128u + j] = s_reg[ii];
    }
}

// Fast Zero-Spill State-Only Replay on Partial Speculative Accept (1.1 ms for all 30 layers!).
// Reads `state_backup0` (`S_before`) ONCE, replays `n_steps` updates in VGPRs, writes exact `state_s` ONCE!
// Grid: (num_v_heads, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void gated_deltanet_state_replay_f32(
    const float* __restrict__ mixed_qkv,   // [>= n_steps, 2*key_dim + value_dim]
    const float* __restrict__ decay_all,   // [>= n_steps, num_v_heads]
    const float* __restrict__ beta_all,    // [>= n_steps, num_v_heads]
    const float* __restrict__ state_backup0, // [num_v_heads, 128, 128] S_before
    float* __restrict__ state_s,           // [num_v_heads, 128, 128] receives S_after_{n_steps-1}
    uint32_t n_steps,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 127u;
    uint32_t i_chunk = tid >> 7;
    uint32_t i_base = i_chunk << 5;
    uint32_t lane = tid & 31u;
    uint32_t j_wave = (tid >> 5) & 3u;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_k[128];
    __shared__ float s_wk[4];
    __shared__ float s_vp[4][128];

    const float* b0_head = state_backup0 + (uint64_t)vh * 128u * 128u;
    float* s_head = state_s + (uint64_t)vh * 128u * 128u;

    float s_reg[32];
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        s_reg[ii] = b0_head[(i_base + ii) * 128u + j];
    }

    for (uint32_t t = 0; t < n_steps; ++t) {
        float kv = (i_chunk == 0u) ? mixed_qkv[t * qkv_stride + key_dim + (uint64_t)kh * 128u + j] : 0.0f;
        float rk = wave_reduce_sum(kv * kv);
        if (i_chunk == 0u && lane == 0u) s_wk[j_wave] = rk;
        __syncthreads();
        if (i_chunk == 0u) {
            s_k[j] = kv * rsqrtf(s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + eps);
        }
        __syncthreads();

        float dt = decay_all[t * num_v_heads + vh];
        float bt = beta_all[t * num_v_heads + vh];
        float vt = mixed_qkv[t * qkv_stride + key_dim * 2u + (uint64_t)vh * 128u + j];

        float vp_p = 0.0f;
        #pragma unroll
        for (uint32_t ii = 0; ii < 32u; ++ii) {
            uint32_t i = i_base + ii;
            float sd = s_reg[ii] * dt;
            s_reg[ii] = sd;
            vp_p = fmaf(sd, s_k[i], vp_p);
        }
        s_vp[i_chunk][j] = vp_p;
        __syncthreads();
        float vp = (s_vp[0][j] + s_vp[1][j]) + (s_vp[2][j] + s_vp[3][j]);
        float delta = bt * (vt - vp);

        #pragma unroll
        for (uint32_t ii = 0; ii < 32u; ++ii) {
            uint32_t i = i_base + ii;
            s_reg[ii] = fmaf(s_k[i], delta, s_reg[ii]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        s_head[(i_base + ii) * 128u + j] = s_reg[ii];
    }
}

// Batch-N Causal Conv1d (kernel_dim=4) with Pre-Step Snapshot (`conv_state` -> `conv_backup0`).
extern "C" __global__ void causal_conv1d_stepn_spec_f32_bf16w(
    const float* __restrict__ x_new,        // [B, channels]
    float* __restrict__ conv_state,         // [channels, 3]
    float* __restrict__ conv_backup0,       // [channels, 3] receives pre-step state!
    const uint16_t* __restrict__ weight_bf16, // [channels, 4]
    float* __restrict__ out,                // [B, channels]
    uint32_t batch,
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = conv_state + (uint64_t)c * 3u;
    float* b0 = conv_backup0 + (uint64_t)c * 3u;
    const uint16_t* w = weight_bf16 + (uint64_t)c * 4u;
    float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
    float s0 = st[0], s1 = st[1], s2 = st[2];
    b0[0] = s0; b0[1] = s1; b0[2] = s2;

    for (uint32_t t = 0; t < batch; ++t) {
        float x = x_new[(uint64_t)t * channels + c];
        out[(uint64_t)t * channels + c] = silu_f32(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// Fast Causal Conv1d State Replay on Partial Accept: reads `conv_backup0`, shifts `n_steps` inputs, writes `conv_state`.
extern "C" __global__ void causal_conv1d_state_replay_f32(
    const float* __restrict__ x_new,
    const float* __restrict__ conv_backup0,
    float* __restrict__ conv_state,
    uint32_t n_steps,
    uint32_t channels
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* b0 = conv_backup0 + (uint64_t)c * 3u;
    float* st = conv_state + (uint64_t)c * 3u;
    float s0 = b0[0], s1 = b0[1], s2 = b0[2];
    for (uint32_t t = 0; t < n_steps; ++t) {
        float x = x_new[(uint64_t)t * channels + c];
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// Batch-N PLE Dilated Conv1d with Pre-Step Snapshot (`conv_state` -> `conv_backup0`).
extern "C" __global__ void dilated_conv1d_stepn_spec_f32_bf16w(
    const float* __restrict__ x_new,        // [B, channels]
    float* __restrict__ conv_state,         // [channels, state_len]
    float* __restrict__ conv_backup0,       // [channels, state_len] receives pre-step state!
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,                // [B, channels]
    uint32_t batch,
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;
    uint32_t state_len = (kernel_dim - 1u) * dilation;
    float* st = conv_state + (uint64_t)c * state_len;
    float* b0 = conv_backup0 + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    for (uint32_t i = 0; i < state_len; ++i) b0[i] = st[i];

    for (uint32_t t = 0; t < batch; ++t) {
        float acc = 0.0f;
        for (uint32_t k = 0; k + 1u < kernel_dim; ++k) {
            acc = fmaf(st[k * dilation], bf16_to_f32(w[k]), acc);
        }
        float xt = x_new[(uint64_t)t * channels + c];
        out[(uint64_t)t * channels + c] = silu_f32(fmaf(xt, bf16_to_f32(w[kernel_dim - 1u]), acc));
        for (uint32_t i = 0; i + 1u < state_len; ++i) st[i] = st[i + 1u];
        if (state_len > 0u) st[state_len - 1u] = xt;
    }
}

// Fast PLE Dilated Conv1d State Replay on Partial Accept.
extern "C" __global__ void dilated_conv1d_state_replay_f32(
    const float* __restrict__ x_new,
    const float* __restrict__ conv_backup0,
    float* __restrict__ conv_state,
    uint32_t n_steps,
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;
    uint32_t state_len = (kernel_dim - 1u) * dilation;
    const float* b0 = conv_backup0 + (uint64_t)c * state_len;
    float* st = conv_state + (uint64_t)c * state_len;
    for (uint32_t i = 0; i < state_len; ++i) st[i] = b0[i];
    for (uint32_t t = 0; t < n_steps; ++t) {
        float xt = x_new[(uint64_t)t * channels + c];
        for (uint32_t i = 0; i + 1u < state_len; ++i) st[i] = st[i + 1u];
        if (state_len > 0u) st[state_len - 1u] = xt;
    }
}
