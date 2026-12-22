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

// Decode-stage GQA Full Attention with Online Softmax (FlashDecoding style).
// Qwen4 config: num_q_heads = 16, num_kv_heads = 2, head_dim = 256.
//
// K/V cache layout: [max_seq_len, num_kv_heads, head_dim] in FP32 (for BF16 reference path;
// quantized KV cache kernel will be added in M3).
// Each Block handles 1 Q-head with 256 threads (8 waves), 1 thread per head_dim element.
// Grid: (num_q_heads, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void gqa_decode_attn_f32(
    const float* __restrict__ q,        // [num_q_heads, head_dim]
    const float* __restrict__ k_cache,  // [seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_cache,  // [seq_len, num_kv_heads, head_dim]
    float* __restrict__ out,            // [num_q_heads, head_dim]
    uint32_t seq_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || num_kv_heads == 0u) return;

    uint32_t lane = d & 31u;
    uint32_t wave = d >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    float q_val = (d < head_dim) ? q[(uint64_t)qh * head_dim + d] : 0.0f;

    __shared__ float s_wave[8];
    __shared__ float s_score;

    float m_running = -1e30f;
    float l_running = 0.0f;
    float acc_v = 0.0f;

    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;
    uint64_t head_off = (uint64_t)kvh * head_dim + d;

    for (uint32_t t = 0; t < seq_len; ++t) {
        uint64_t idx = (uint64_t)t * kv_stride + head_off;
        float k_val = (d < head_dim) ? k_cache[idx] : 0.0f;
        float prod = q_val * k_val;

        float wsum = wave_reduce_sum(prod);
        if (lane == 0) s_wave[wave] = wsum;
        __syncthreads();

        if (wave == 0) {
            float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0) {
                s_score = tot * attn_scale;
            }
        }
        __syncthreads();

        float score = s_score;
        float v_val = (d < head_dim) ? v_cache[idx] : 0.0f;
        if (t == 0u) {
            m_running = score;
            l_running = 1.0f;
            acc_v = v_val;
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
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_ptr,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || num_kv_heads == 0u) return;

    uint32_t seq_len = (uint32_t)(pos_ptr[0] + 1);
    uint32_t lane = d & 31u;
    uint32_t wave = d >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    float q_val = (d < head_dim) ? q[(uint64_t)qh * head_dim + d] : 0.0f;

    __shared__ float s_wave[8];
    __shared__ float s_score;

    float m_running = -1e30f;
    float l_running = 0.0f;
    float acc_v = 0.0f;

    uint64_t kv_stride = (uint64_t)num_kv_heads * head_dim;
    uint64_t head_off = (uint64_t)kvh * head_dim + d;

    for (uint32_t t = 0; t < seq_len; ++t) {
        uint64_t idx = (uint64_t)t * kv_stride + head_off;
        float k_val = (d < head_dim) ? k_cache[idx] : 0.0f;
        float prod = q_val * k_val;

        float wsum = wave_reduce_sum(prod);
        if (lane == 0) s_wave[wave] = wsum;
        __syncthreads();

        if (wave == 0) {
            float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0) {
                s_score = tot * attn_scale;
            }
        }
        __syncthreads();

        float score = s_score;
        float v_val = (d < head_dim) ? v_cache[idx] : 0.0f;
        if (t == 0u) {
            m_running = score;
            l_running = 1.0f;
            acc_v = v_val;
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
