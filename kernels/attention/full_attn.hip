#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_attn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_attn(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float halfwave_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float halfwave_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Fast Zero-Sync Wave32 BF16-KV GQA Decode Attention for head_dim == 256 (legacy reference).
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
    uint32_t lane = threadIdx.x;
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
            q + (uint64_t)qh * 256u, k_cache, v_cache, out + (uint64_t)qh * 256u,
            seq_len, kv_stride, (uint64_t)kvh * 256u, attn_scale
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
            q + (uint64_t)qh * 256u, k_cache, v_cache, out + (uint64_t)qh * 256u,
            seq_len, kv_stride, (uint64_t)kvh * 256u, attn_scale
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
// 8-Stage Wave32 Fast Walsh-Hadamard Transform & Quantized KV Append
// ============================================================================
__device__ __forceinline__ void wave32_fwht_256(float v[8], uint32_t lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i],     b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0;     v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        bool upper = (lane & (uint32_t)s) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor(v[i], s, 32);
            v[i] = upper ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

__device__ __forceinline__ float group4_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void quantize_store_head_q8(
    const float v[8], int8_t* __restrict__ dst_data, uint16_t* __restrict__ dst_scales, uint32_t lane
) {
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
    );
    amax = group4_reduce_max(amax);
    uint16_t sc_bf16 = f32_to_bf16_rn_attn(fmaxf(amax, 1e-8f) * (1.0f / 127.0f));
    float sc = bf16_to_f32(sc_bf16);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if ((lane & 3u) == 0u) dst_scales[lane >> 2] = sc_bf16;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        int q1 = max(-127, min(127, __float2int_rn(v[i + 4] * inv_sc)));
        p0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (i * 8);
        p1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_data)[lane] = make_uint2(p0, p1);
}

__device__ __forceinline__ void quantize_store_head_q4(
    const float v[8], uint32_t* __restrict__ dst_data, uint16_t* __restrict__ dst_scales, uint32_t lane
) {
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
    );
    amax = group4_reduce_max(amax);
    uint16_t sc_bf16 = f32_to_bf16_rn_attn(fmaxf(amax, 1e-8f) * (1.0f / 7.0f));
    float sc = bf16_to_f32(sc_bf16);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if ((lane & 3u) == 0u) dst_scales[lane >> 2] = sc_bf16;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = max(-7, min(7, __float2int_rn(v[i] * inv_sc))) + 8;
        pk |= ((uint32_t)q) << (i * 4);
    }
    dst_data[lane] = pk;
}

// Unified Quantized KV Append (Q8_G32 or FWHT+Q4_G32), ZERO LDS, ZERO sync!
// Grid: (num_kv_heads, batch, 1), Block: (32, 1, 1).
extern "C" __global__ void kv_cache_append_quant_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    uint8_t* __restrict__ k_data,
    uint16_t* __restrict__ k_scales,
    uint8_t* __restrict__ v_data,
    uint16_t* __restrict__ v_scales,
    const int32_t* __restrict__ pos_ptr,
    uint32_t fixed_base_pos,
    uint32_t num_kv_heads,
    uint32_t quant_mode
) {
    uint32_t kvh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (kvh >= num_kv_heads) return;

    uint32_t dst_pos = (pos_ptr != nullptr)
        ? (uint32_t)(pos_ptr[0] + (int32_t)tok)
        : (fixed_base_pos + tok);

    uint64_t src_off = (((uint64_t)tok * num_kv_heads + kvh) * 256u) + (uint64_t)lane * 8u;
    const float4* kp4 = reinterpret_cast<const float4*>(k_new + src_off);
    const float4* vp4 = reinterpret_cast<const float4*>(v_new + src_off);
    float4 ka = kp4[0], kb = kp4[1];
    float4 va = vp4[0], vb = vp4[1];
    float kv[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
    float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};

    uint64_t head_slot = (uint64_t)dst_pos * num_kv_heads + kvh;
    uint16_t* ks = k_scales + head_slot * 8u;
    uint16_t* vs = v_scales + head_slot * 8u;

    if (quant_mode == 2u) {
        wave32_fwht_256(kv, lane);
        wave32_fwht_256(vv, lane);
        quantize_store_head_q4(kv, reinterpret_cast<uint32_t*>(k_data + head_slot * 128u), ks, lane);
        quantize_store_head_q4(vv, reinterpret_cast<uint32_t*>(v_data + head_slot * 128u), vs, lane);
    } else {
        quantize_store_head_q8(kv, reinterpret_cast<int8_t*>(k_data + head_slot * 256u), ks, lane);
        quantize_store_head_q8(vv, reinterpret_cast<int8_t*>(v_data + head_slot * 256u), vs, lane);
    }
}

// ============================================================================
// Hardware WMMA 16x16x16 Shared-KV Split-KV FlashDecoding (head_dim == 256)
// ============================================================================
// Eliminates the scalar VALU/SFU compute wall on gfx1151 so Q8 (1.88x) and
// FWHT+Q4_G32 (3.56x) KV formats run at FULL ~200 GB/s memory bandwidth even
// for B=2 and B=3 MTP Verify at 100K..1M context (~3 ms for 10 layers @ 100K)!
//   - Packs B tokens x gqa(<=8) Q-heads into M_ROWS = 16 (B<=2) or 32 (B==3).
//   - Bc = 16 KV tokens loaded ONCE per tile and shared across all B tokens & 8 Q-heads.
//   - Parallel K-sliced WMMA for S = Q*K^T (4 WMMA ops/wave), exp2f online softmax,
//     and all-8-wave WMMA for O += P*V (2-4 WMMA ops/wave).
// Grid: (num_kv_heads, num_splits, 1), Block: (256, 1, 1) = 8 Wave32s.
// ============================================================================
template <int B, int QMODE>
__device__ __forceinline__ void gqa_flash_decode_splitkv_wmma_impl(
    const float* __restrict__ q,          // [B, num_q_heads, 256]
    const void* __restrict__ k_data,      // BF16 / Q8 / Q4 packed
    const uint16_t* __restrict__ k_scales,// nullptr for BF16; [max_seq, nkvh, 8] BF16 otherwise
    const void* __restrict__ v_data,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o,        // [B, num_q_heads, num_splits, 256]
    float* __restrict__ partial_m,        // [B, num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [B, num_q_heads, num_splits]
    const int32_t* __restrict__ pos_ptr,
    uint32_t fixed_seq_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_splits,
    float attn_scale
) {
    constexpr int TILES_M = (B <= 2) ? 1 : 2;
    constexpr uint32_t M_ROWS = (uint32_t)(TILES_M * 16);

    uint32_t kvh = blockIdx.x;
    uint32_t split_id = blockIdx.y;
    if (kvh >= num_kv_heads || split_id >= num_splits || num_kv_heads == 0u) return;

    uint32_t gqa = num_q_heads / num_kv_heads;
    if (gqa == 0u || gqa > 8u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;     // 0..7
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1
    uint32_t grp = lane >> 2;     // 0..7
    uint32_t d8 = lane * 8u;

    uint32_t base_seq_len = (pos_ptr != nullptr) ? (uint32_t)(pos_ptr[0] + 1) : fixed_seq_len;
    uint32_t max_seq_len = base_seq_len + (uint32_t)(B - 1);

    // Align chunk to Bc = 16 for optimal WMMA tile utilization
    uint32_t chunk = (max_seq_len + num_splits - 1u) / num_splits;
    chunk = (chunk + 15u) & ~15u;
    if (chunk == 0u) chunk = 16u;

    uint32_t t_start = split_id * chunk;
    uint32_t t_end = t_start + chunk;
    if (t_end > max_seq_len) t_end = max_seq_len;

    if (t_start >= t_end) {
        if (tid < M_ROWS) {
            uint32_t tok_b = tid >> 3;
            uint32_t q_l = tid & 7u;
            if (tok_b < (uint32_t)B && q_l < gqa) {
                uint32_t qh = kvh * gqa + q_l;
                uint64_t mi = ((uint64_t)tok_b * num_q_heads + qh) * num_splits + split_id;
                partial_m[mi] = -1e30f;
                partial_l[mi] = 0.0f;
            }
        }
        return;
    }

    // LDS: 31.3 KB (TILES_M=1 -> <= 32 KB = 2 blocks/CU!) or 45.2 KB (TILES_M=2)
    // s_vt stride = 20 uint16 (40 B = 10 banks) eliminates the 32-way LDS bank conflict!
    __shared__ uint16_t s_q[M_ROWS][264];
    __shared__ uint16_t s_k[16][264];
    __shared__ uint16_t s_vt[256][20];
    __shared__ float    s_qk_part[4][M_ROWS][16];
    __shared__ uint16_t s_p[M_ROWS][20];
    __shared__ float    s_m[M_ROWS];
    __shared__ float    s_l[M_ROWS];
    __shared__ float    s_alpha[M_ROWS];

    // 1. Load Q[B, gqa, 256] into BF16 s_q (with in-register FWHT if QMODE == 2)
    for (uint32_t r = wave; r < M_ROWS; r += 8u) {
        uint32_t tok_b = r >> 3;
        uint32_t q_l = r & 7u;
        if (tok_b < (uint32_t)B && q_l < gqa) {
            uint32_t qh = kvh * gqa + q_l;
            const float4* qp = reinterpret_cast<const float4*>(
                q + ((uint64_t)tok_b * num_q_heads + qh) * 256u + d8
            );
            float4 a = qp[0], b = qp[1];
            float qv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (QMODE == 2) {
                wave32_fwht_256(qv, lane);
            }
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(
                pack_bf16x2_attn(qv[0], qv[1]), pack_bf16x2_attn(qv[2], qv[3]),
                pack_bf16x2_attn(qv[4], qv[5]), pack_bf16x2_attn(qv[6], qv[7])
            );
        } else {
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < M_ROWS) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    float8 o0[TILES_M], o1[TILES_M];
    #pragma unroll
    for (int t = 0; t < TILES_M; ++t) {
        o0[t] = (float8){0,0,0,0,0,0,0,0};
        o1[t] = (float8){0,0,0,0,0,0,0,0};
    }

    union Frag16 { short16 vec; uint4 u[2]; };
    float scale_log2 = attn_scale * 1.4426950408889634f;
    uint32_t half_id = wave * 2u + row_off; // 0..15

    for (uint32_t kv0 = t_start; kv0 < t_end; kv0 += 16u) {
        uint32_t kv_rem = t_end - kv0;
        if (kv_rem > 16u) kv_rem = 16u;

        // 2a. Cooperatively load/dequantize K[16, 256] & V[16, 256] (2 rows/wave, 8 dims/lane)
        #pragma unroll
        for (uint32_t r = wave; r < 16u; r += 8u) {
            if (r < kv_rem) {
                uint64_t slot = (uint64_t)(kv0 + r) * num_kv_heads + kvh;
                if (QMODE == 0) {
                    const uint16_t* kb = reinterpret_cast<const uint16_t*>(k_data) + slot * 256u + d8;
                    const uint16_t* vb = reinterpret_cast<const uint16_t*>(v_data) + slot * 256u + d8;
                    *reinterpret_cast<uint4*>(&s_k[r][d8]) = *reinterpret_cast<const uint4*>(kb);
                    uint4 vv = *reinterpret_cast<const uint4*>(vb);
                    s_vt[d8 + 0u][r] = (uint16_t)(vv.x & 0xFFFFu);
                    s_vt[d8 + 1u][r] = (uint16_t)(vv.x >> 16);
                    s_vt[d8 + 2u][r] = (uint16_t)(vv.y & 0xFFFFu);
                    s_vt[d8 + 3u][r] = (uint16_t)(vv.y >> 16);
                    s_vt[d8 + 4u][r] = (uint16_t)(vv.z & 0xFFFFu);
                    s_vt[d8 + 5u][r] = (uint16_t)(vv.z >> 16);
                    s_vt[d8 + 6u][r] = (uint16_t)(vv.w & 0xFFFFu);
                    s_vt[d8 + 7u][r] = (uint16_t)(vv.w >> 16);
                } else if (QMODE == 1) {
                    float ksc = bf16_to_f32(k_scales[slot * 8u + grp]);
                    float vsc = bf16_to_f32(v_scales[slot * 8u + grp]);
                    uint2 pk = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const int8_t*>(k_data) + slot * 256u
                    )[lane];
                    uint2 pv = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const int8_t*>(v_data) + slot * 256u
                    )[lane];
                    float k0 = (float)(int8_t)(pk.x & 0xFFu) * ksc;
                    float k1 = (float)(int8_t)((pk.x >> 8) & 0xFFu) * ksc;
                    float k2 = (float)(int8_t)((pk.x >> 16) & 0xFFu) * ksc;
                    float k3 = (float)(int8_t)(pk.x >> 24) * ksc;
                    float k4 = (float)(int8_t)(pk.y & 0xFFu) * ksc;
                    float k5 = (float)(int8_t)((pk.y >> 8) & 0xFFu) * ksc;
                    float k6 = (float)(int8_t)((pk.y >> 16) & 0xFFu) * ksc;
                    float k7 = (float)(int8_t)(pk.y >> 24) * ksc;
                    *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(
                        pack_bf16x2_attn(k0, k1), pack_bf16x2_attn(k2, k3),
                        pack_bf16x2_attn(k4, k5), pack_bf16x2_attn(k6, k7)
                    );
                    s_vt[d8 + 0u][r] = f32_to_bf16_rn_attn((float)(int8_t)(pv.x & 0xFFu) * vsc);
                    s_vt[d8 + 1u][r] = f32_to_bf16_rn_attn((float)(int8_t)((pv.x >> 8) & 0xFFu) * vsc);
                    s_vt[d8 + 2u][r] = f32_to_bf16_rn_attn((float)(int8_t)((pv.x >> 16) & 0xFFu) * vsc);
                    s_vt[d8 + 3u][r] = f32_to_bf16_rn_attn((float)(int8_t)(pv.x >> 24) * vsc);
                    s_vt[d8 + 4u][r] = f32_to_bf16_rn_attn((float)(int8_t)(pv.y & 0xFFu) * vsc);
                    s_vt[d8 + 5u][r] = f32_to_bf16_rn_attn((float)(int8_t)((pv.y >> 8) & 0xFFu) * vsc);
                    s_vt[d8 + 6u][r] = f32_to_bf16_rn_attn((float)(int8_t)((pv.y >> 16) & 0xFFu) * vsc);
                    s_vt[d8 + 7u][r] = f32_to_bf16_rn_attn((float)(int8_t)(pv.y >> 24) * vsc);
                } else {
                    float ksc = bf16_to_f32(k_scales[slot * 8u + grp]);
                    float vsc = bf16_to_f32(v_scales[slot * 8u + grp]);
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_data)[slot * 32u + lane];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(v_data)[slot * 32u + lane];
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kf[i] = ((float)((pk >> (i * 4)) & 0xFu) - 8.0f) * ksc;
                        vf[i] = ((float)((pv >> (i * 4)) & 0xFu) - 8.0f) * vsc;
                    }
                    *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(
                        pack_bf16x2_attn(kf[0], kf[1]), pack_bf16x2_attn(kf[2], kf[3]),
                        pack_bf16x2_attn(kf[4], kf[5]), pack_bf16x2_attn(kf[6], kf[7])
                    );
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s_vt[d8 + (uint32_t)i][r] = f32_to_bf16_rn_attn(vf[i]);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_vt[d8 + (uint32_t)i][r] = (uint16_t)0u;
            }
        }
        __syncthreads();

        // 2b. K-sliced Hardware WMMA for S = Q * K^T (ONLY 4 WMMA ops per wave!)
        uint32_t row_tile = wave >> 2; // 0 (or 1 when TILES_M==2)
        uint32_t k_slice = wave & 3u;  // 0..3 -> 64 dims each
        if (row_tile < (uint32_t)TILES_M) {
            uint32_t r_base = row_tile * 16u;
            uint32_t ks_start = k_slice * 64u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[r_base + lane16][ks_start + ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[lane16][ks_start + ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t row = r_base + row_off + i * 2u;
                s_qk_part[k_slice][row][lane16] = acc[i];
            }
        }
        __syncthreads();

        // 2c. Reduce 4 K-slices + Causal Mask + Online Softmax (16 half-waves in parallel!)
        for (uint32_t r = half_id; r < M_ROWS; r += 16u) {
            uint32_t tok_b = r >> 3;
            uint32_t q_l = r & 7u;
            uint32_t k_pos = kv0 + lane16;
            bool valid = (tok_b < (uint32_t)B) && (q_l < gqa)
                      && (lane16 < kv_rem) && (k_pos < (base_seq_len + tok_b));
            float dot = (s_qk_part[0][r][lane16] + s_qk_part[1][r][lane16])
                      + (s_qk_part[2][r][lane16] + s_qk_part[3][r][lane16]);
            float sc = valid ? (dot * scale_log2) : -1e30f;

            float m_blk = halfwave_reduce_max(sc);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -1e20f) ? exp2f(m_old - m_new) : 0.0f;
            float p = valid ? exp2f(sc - m_new) : 0.0f;
            float l_blk = halfwave_reduce_sum(p);

            s_p[r][lane16] = f32_to_bf16_rn_attn(p);
            if (lane16 == 0u) {
                s_alpha[r] = alpha;
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + l_blk;
            }
        }
        __syncthreads();

        // 2d. Rescale O + Hardware WMMA O += P * V (ALL 8 waves, 2-4 WMMA ops/wave!)
        uint32_t v_row0 = wave * 32u + lane16;
        uint32_t v_row1 = v_row0 + 16u;
        union Frag16U2 { short16 vec; uint2 u2[4]; };
        Frag16U2 vf0, vf1;
        const uint2* sv0 = reinterpret_cast<const uint2*>(&s_vt[v_row0][0]);
        const uint2* sv1 = reinterpret_cast<const uint2*>(&s_vt[v_row1][0]);
        vf0.u2[0] = sv0[0]; vf0.u2[1] = sv0[1]; vf0.u2[2] = sv0[2]; vf0.u2[3] = sv0[3];
        vf1.u2[0] = sv1[0]; vf1.u2[1] = sv1[1]; vf1.u2[2] = sv1[2]; vf1.u2[3] = sv1[3];

        #pragma unroll
        for (int t = 0; t < TILES_M; ++t) {
            uint32_t r_base = (uint32_t)t * 16u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float a = s_alpha[r_base + row_off + i * 2u];
                o0[t][i] *= a;
                o1[t][i] *= a;
            }
            Frag16U2 pf;
            const uint2* sp = reinterpret_cast<const uint2*>(&s_p[r_base + lane16][0]);
            pf.u2[0] = sp[0]; pf.u2[1] = sp[1]; pf.u2[2] = sp[2]; pf.u2[3] = sp[3];
            o0[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o0[t]);
            o1[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o1[t]);
        }
        __syncthreads();
    }

    // 3. Finalize split outputs -> partial_o / partial_m / partial_l
    uint32_t col0 = wave * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    #pragma unroll
    for (int t = 0; t < TILES_M; ++t) {
        uint32_t r_base = (uint32_t)t * 16u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = r_base + row_off + i * 2u;
            uint32_t tok_b = r >> 3;
            uint32_t q_l = r & 7u;
            if (tok_b < (uint32_t)B && q_l < gqa) {
                uint32_t qh = kvh * gqa + q_l;
                uint64_t mi = ((uint64_t)tok_b * num_q_heads + qh) * num_splits + split_id;
                float ls = s_l[r];
                float il = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                partial_o[mi * 256u + col0] = o0[t][i] * il;
                partial_o[mi * 256u + col1] = o1[t][i] * il;
                if (wave == 0u && lane16 == 0u) {
                    partial_m[mi] = (ls > 0.0f) ? (s_m[r] * 0.6931471805599453f) : -1e30f;
                    partial_l[mi] = ls;
                }
            }
        }
    }
}

extern "C" __global__ void gqa_flash_decode_splitkv_b1_f32(
    const float* __restrict__ q, const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<1, 0>(
        q, k_cache, nullptr, v_cache, nullptr, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_b2_f32(
    const float* __restrict__ q, const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<2, 0>(
        q, k_cache, nullptr, v_cache, nullptr, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_b3_f32(
    const float* __restrict__ q, const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<3, 0>(
        q, k_cache, nullptr, v_cache, nullptr, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q8_b1_f32(
    const float* __restrict__ q, const int8_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const int8_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<1, 1>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q8_b2_f32(
    const float* __restrict__ q, const int8_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const int8_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<2, 1>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q8_b3_f32(
    const float* __restrict__ q, const int8_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const int8_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<3, 1>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q4wht_b1_f32(
    const float* __restrict__ q, const uint32_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const uint32_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<1, 2>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q4wht_b2_f32(
    const float* __restrict__ q, const uint32_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const uint32_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<2, 2>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

extern "C" __global__ void gqa_flash_decode_splitkv_q4wht_b3_f32(
    const float* __restrict__ q, const uint32_t* __restrict__ k_data, const uint16_t* __restrict__ k_scales,
    const uint32_t* __restrict__ v_data, const uint16_t* __restrict__ v_scales,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l,
    const int32_t* __restrict__ pos_ptr, uint32_t fixed_seq_len,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_splits, float attn_scale
) {
    gqa_flash_decode_splitkv_wmma_impl<3, 2>(
        q, k_data, k_scales, v_data, v_scales, partial_o, partial_m, partial_l,
        pos_ptr, fixed_seq_len, num_q_heads, num_kv_heads, num_splits, attn_scale
    );
}

// Stage 2 LSE Combine for Split-KV FlashDecoding (optionally applies inverse FWHT when apply_wht != 0).
// Grid: (num_q_heads, batch_tokens, 1), Block: (256, 1, 1) — 1 thread per head_dim element.
extern "C" __global__ void gqa_flash_decode_reduce_f32(
    const float* __restrict__ partial_o, // [batch_tokens, num_q_heads, num_splits, 256]
    const float* __restrict__ partial_m, // [batch_tokens, num_q_heads, num_splits]
    const float* __restrict__ partial_l, // [batch_tokens, num_q_heads, num_splits]
    float* __restrict__ out,             // [batch_tokens, num_q_heads, 256]
    uint32_t num_q_heads,
    uint32_t num_splits,
    uint32_t apply_wht
) {
    uint32_t qh = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || d >= 256u) return;

    __shared__ float s_m[128];
    __shared__ float s_l[128];
    __shared__ float s_w[128];
    __shared__ float s_inv_l;
    __shared__ float s_out[256];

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
    float val = acc * s_inv_l;
    uint64_t out_base = ((uint64_t)tok * num_q_heads + qh) * 256u;
    if (apply_wht == 0u) {
        out[out_base + d] = val;
        return;
    }
    s_out[d] = val;
    __syncthreads();
    if (d < 32u) {
        uint32_t lane = d;
        float ov[8];
        const float4* sp4 = reinterpret_cast<const float4*>(&s_out[lane * 8u]);
        float4 a = sp4[0], b = sp4[1];
        ov[0] = a.x; ov[1] = a.y; ov[2] = a.z; ov[3] = a.w;
        ov[4] = b.x; ov[5] = b.y; ov[6] = b.z; ov[7] = b.w;
        wave32_fwht_256(ov, lane);
        float4* dst4 = reinterpret_cast<float4*>(out + out_base + lane * 8u);
        dst4[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
        dst4[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
    }
}
