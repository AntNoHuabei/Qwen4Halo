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

// Fast Zero-Sync Wave32 BF16-KV GQA Decode Attention for head_dim == 256:
// 1 Wave32 per Q-head, 8 dims per lane (128-bit uint4 coalesced BF16 loads, ZERO __syncthreads()!).
__device__ __forceinline__ void gqa_decode_wave32_bf16_hd256(
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_head,
    uint32_t seq_len,
    uint64_t kv_stride,
    uint64_t kvh_off,
    float attn_scale
) {
    uint32_t lane = threadIdx.x; // 0..31
    uint32_t d8 = lane * 8u;
    const float4* q4 = reinterpret_cast<const float4*>(q_head + d8);
    float4 qa = q4[0];
    float4 qb = q4[1];

    float m_run = -1e30f;
    float l_run = 0.0f;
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
            m_run = score;
            l_run = 1.0f;
            a0 = v0; a1 = v1; a2 = v2; a3 = v3;
            a4 = v4; a5 = v5; a6 = v6; a7 = v7;
        } else {
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float p = expf(score - m_new);
            l_run = l_run * alpha + p;
            a0 = fmaf(p, v0, a0 * alpha);
            a1 = fmaf(p, v1, a1 * alpha);
            a2 = fmaf(p, v2, a2 * alpha);
            a3 = fmaf(p, v3, a3 * alpha);
            a4 = fmaf(p, v4, a4 * alpha);
            a5 = fmaf(p, v5, a5 * alpha);
            a6 = fmaf(p, v6, a6 * alpha);
            a7 = fmaf(p, v7, a7 * alpha);
            m_run = m_new;
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4* o4 = reinterpret_cast<float4*>(out_head + d8);
    o4[0] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    o4[1] = make_float4(a4 * inv_l, a5 * inv_l, a6 * inv_l, a7 * inv_l);
}

// Decode-stage GQA Full Attention with Online Softmax on BF16 KV Cache.
// Grid: (num_q_heads, 1, 1), Block: (32, 1, 1) for head_dim==256 else (head_dim, 1, 1).
extern "C" __global__ void gqa_decode_attn_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    if (qh >= num_q_heads || num_kv_heads == 0u) return;
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;

    if (blockDim.x == 32u && head_dim == 256u) {
        gqa_decode_wave32_bf16_hd256(
            q + (uint64_t)qh * 256u,
            k_cache,
            v_cache,
            out + (uint64_t)qh * 256u,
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
    float q_val = (d < head_dim) ? q[(uint64_t)qh * head_dim + d] : 0.0f;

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
        out[(uint64_t)qh * head_dim + d] = (l_running > 0.0f) ? (acc_v / l_running) : 0.0f;
    }
}

// HIP-Graph friendly variant reading `seq_len = pos_ptr[0] + 1` from device memory.
extern "C" __global__ void gqa_decode_attn_posptr_f32(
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
    if (qh >= num_q_heads || num_kv_heads == 0u) return;
    uint32_t seq_len = (uint32_t)(pos_ptr[0] + 1);
    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;

    if (blockDim.x == 32u && head_dim == 256u) {
        gqa_decode_wave32_bf16_hd256(
            q + (uint64_t)qh * 256u,
            k_cache,
            v_cache,
            out + (uint64_t)qh * 256u,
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
    float q_val = (d < head_dim) ? q[(uint64_t)qh * head_dim + d] : 0.0f;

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
        out[(uint64_t)qh * head_dim + d] = (l_running > 0.0f) ? (acc_v / l_running) : 0.0f;
    }
}
