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

// ============================================================================
// Production Split-KV GQA FlashDecoding (head_dim == 256, BF16 KV Cache)
// ============================================================================
// Solves the 40-CU under-utilization & 8x redundant KV read bottleneck of single-wave
// decode attention at long context (10K..1M tokens):
//   - Grid: (num_kv_heads, num_splits, batch_tokens), Block: (256, 1, 1) = 8 Wave32s.
//   - Each block handles ONE KV head and ALL gqa_ratio (<= 8) Q-heads sharing it!
//   - All 256 threads cooperatively load BT=8 BF16 K & V tokens into 8 KB LDS via coalesced
//     128-bit uint4 loads -> 8x LESS DRAM traffic & 100% CU saturation across all 40 CUs!
//   - Fully HIP-Graph compatible via `pos_ptr` (works for B=1, B=2 MTP K=1, B=3 MTP K=2).
// ============================================================================
extern "C" __global__ void gqa_flash_decode_splitkv_f32(
    const float* __restrict__ q,          // [batch_tokens, num_q_heads, 256]
    const uint16_t* __restrict__ k_cache, // [max_seq, num_kv_heads, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_seq, num_kv_heads, 256] BF16
    float* __restrict__ partial_o,        // [batch_tokens, num_q_heads, num_splits, 256]
    float* __restrict__ partial_m,        // [batch_tokens, num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [batch_tokens, num_q_heads, num_splits]
    const int32_t* __restrict__ pos_ptr,  // optional device pos; if null uses fixed_seq_len
    uint32_t fixed_seq_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_splits,
    float attn_scale
) {
    uint32_t kvh = blockIdx.x;
    uint32_t split_id = blockIdx.y;
    uint32_t tok = blockIdx.z;
    if (kvh >= num_kv_heads || split_id >= num_splits || num_kv_heads == 0u) return;

    uint32_t gqa = num_q_heads / num_kv_heads;
    if (gqa == 0u || gqa > 8u) return;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;  // 0..7 -> local Q-head index within this KV group
    uint32_t lane = tid & 31u; // 0..31 -> 8 dims/lane (256 total)
    uint32_t d8 = lane * 8u;

    uint32_t seq_len = (pos_ptr != nullptr)
        ? (uint32_t)(pos_ptr[0] + 1 + (int32_t)tok)
        : (fixed_seq_len + tok);

    // Align split chunk to BT=8 for crisp coalescing & early exit of idle splits on short seqs.
    uint32_t chunk = (seq_len + num_splits - 1u) / num_splits;
    chunk = (chunk + 7u) & ~7u;
    if (chunk == 0u) chunk = 8u;

    uint32_t t_start = split_id * chunk;
    uint32_t t_end = t_start + chunk;
    if (t_end > seq_len) t_end = seq_len;

    uint32_t qh = kvh * gqa + wave;
    uint64_t meta_idx = ((uint64_t)tok * num_q_heads + qh) * num_splits + split_id;

    if (t_start >= t_end) {
        if (wave < gqa && lane == 0u) {
            partial_m[meta_idx] = -1e30f;
            partial_l[meta_idx] = 0.0f;
        }
        return;
    }

    // Load Q[tok, qh, 0..255] into registers once per wave
    float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (wave < gqa) {
        uint64_t q_off = ((uint64_t)tok * num_q_heads + qh) * 256u + d8;
        const float4* q4 = reinterpret_cast<const float4*>(q + q_off);
        qa = q4[0];
        qb = q4[1];
    }

    // 8 KB total LDS -> up to 4 blocks/CU on gfx1151 (100% occupancy!)
    __shared__ uint16_t s_k[8][256];
    __shared__ uint16_t s_v[8][256];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    uint64_t kv_stride = (uint64_t)num_kv_heads * 256u;
    uint64_t kvh_off = (uint64_t)kvh * 256u;

    for (uint32_t t0 = t_start; t0 < t_end; t0 += 8u) {
        uint32_t tile_n = t_end - t0;
        if (tile_n > 8u) tile_n = 8u;

        // Cooperative coalesced 128-bit load: wave selects token j in 0..7, lane selects d8
        if (wave < tile_n) {
            uint64_t off = (uint64_t)(t0 + wave) * kv_stride + kvh_off + d8;
            *reinterpret_cast<uint4*>(&s_k[wave][d8]) =
                *reinterpret_cast<const uint4*>(k_cache + off);
            *reinterpret_cast<uint4*>(&s_v[wave][d8]) =
                *reinterpret_cast<const uint4*>(v_cache + off);
        }
        __syncthreads();

        if (wave < gqa) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j >= tile_n) break;
                uint4 kp = *reinterpret_cast<const uint4*>(&s_k[j][d8]);
                float dot = qa.x * bf16_to_f32((uint16_t)(kp.x & 0xFFFFu))
                          + qa.y * bf16_to_f32((uint16_t)(kp.x >> 16))
                          + qa.z * bf16_to_f32((uint16_t)(kp.y & 0xFFFFu))
                          + qa.w * bf16_to_f32((uint16_t)(kp.y >> 16))
                          + qb.x * bf16_to_f32((uint16_t)(kp.z & 0xFFFFu))
                          + qb.y * bf16_to_f32((uint16_t)(kp.z >> 16))
                          + qb.z * bf16_to_f32((uint16_t)(kp.w & 0xFFFFu))
                          + qb.w * bf16_to_f32((uint16_t)(kp.w >> 16));
                float score = wave_reduce_sum(dot) * attn_scale;

                uint4 vp = *reinterpret_cast<const uint4*>(&s_v[j][d8]);
                float v0 = bf16_to_f32((uint16_t)(vp.x & 0xFFFFu));
                float v1 = bf16_to_f32((uint16_t)(vp.x >> 16));
                float v2 = bf16_to_f32((uint16_t)(vp.y & 0xFFFFu));
                float v3 = bf16_to_f32((uint16_t)(vp.y >> 16));
                float v4 = bf16_to_f32((uint16_t)(vp.z & 0xFFFFu));
                float v5 = bf16_to_f32((uint16_t)(vp.z >> 16));
                float v6 = bf16_to_f32((uint16_t)(vp.w & 0xFFFFu));
                float v7 = bf16_to_f32((uint16_t)(vp.w >> 16));

                if (l_run == 0.0f) {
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
        }
        __syncthreads();
    }

    if (wave < gqa) {
        if (lane == 0u) {
            partial_m[meta_idx] = m_run;
            partial_l[meta_idx] = l_run;
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float4* po4 = reinterpret_cast<float4*>(partial_o + meta_idx * 256u + d8);
        po4[0] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
        po4[1] = make_float4(a4 * inv_l, a5 * inv_l, a6 * inv_l, a7 * inv_l);
    }
}

// Stage 2 LSE Combine for Split-KV FlashDecoding.
// Grid: (num_q_heads, batch_tokens, 1), Block: (256, 1, 1) — 1 thread per head_dim element.
extern "C" __global__ void gqa_flash_decode_reduce_f32(
    const float* __restrict__ partial_o, // [batch_tokens, num_q_heads, num_splits, 256]
    const float* __restrict__ partial_m, // [batch_tokens, num_q_heads, num_splits]
    const float* __restrict__ partial_l, // [batch_tokens, num_q_heads, num_splits]
    float* __restrict__ out,             // [batch_tokens, num_q_heads, 256]
    uint32_t num_q_heads,
    uint32_t num_splits
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t d = threadIdx.x; // 0..255
    if (qh >= num_q_heads || d >= 256u) return;

    __shared__ float s_m[128];
    __shared__ float s_l[128];
    __shared__ float s_w[128];
    __shared__ float s_inv_l;

    uint64_t base_meta = ((uint64_t)tok * num_q_heads + qh) * num_splits;
    if (d < num_splits) {
        s_m[d] = partial_m[base_meta + d];
        s_l[d] = partial_l[base_meta + d];
    }
    __syncthreads();

    if (d == 0u) {
        float m_max = -1e30f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (s_l[s] > 0.0f && s_m[s] > m_max) m_max = s_m[s];
        }
        float l_tot = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            float ls = s_l[s];
            float w = (ls > 0.0f) ? (ls * expf(s_m[s] - m_max)) : 0.0f;
            s_w[s] = w;
            l_tot += w;
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    const float* po_base = partial_o + base_meta * 256u + d;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float w = s_w[s];
        if (w > 0.0f) {
            acc = fmaf(w, po_base[(uint64_t)s * 256u], acc);
        }
    }
    out[((uint64_t)tok * num_q_heads + qh) * 256u + d] = acc * s_inv_l;
}
