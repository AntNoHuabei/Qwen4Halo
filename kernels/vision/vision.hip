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

// Batched 4-token weight-sharing Linear with BF16 weights + optional BF16 bias:
// Reads each BF16 weight ONCE and computes up to 4 sequence tokens simultaneously (4x less weight bandwidth!).
// Grid: ((m + 7) / 8, (seq_len + 3) / 4, 1), Block: (256, 1, 1).
extern "C" __global__ void vision_linear_bf16_f32(
    const float* __restrict__ x,          // [seq_len, k]
    const uint16_t* __restrict__ w_bf16,  // [m, k]
    const uint16_t* __restrict__ b_bf16,  // [m] or nullptr
    float* __restrict__ y,                // [seq_len, m]
    uint32_t seq_len,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8u + wave_in_block;
    uint32_t s0 = blockIdx.y * 4u;
    if (row >= m || s0 >= seq_len) return;

    uint32_t valid = (seq_len - s0 < 4u) ? (seq_len - s0) : 4u;
    const float* x0 = x + (uint64_t)(s0 + 0u) * k;
    const float* x1 = (valid > 1u) ? (x + (uint64_t)(s0 + 1u) * k) : x0;
    const float* x2 = (valid > 2u) ? (x + (uint64_t)(s0 + 2u) * k) : x0;
    const float* x3 = (valid > 3u) ? (x + (uint64_t)(s0 + 3u) * k) : x0;

    const uint16_t* w_row = w_bf16 + (uint64_t)row * k;
    uint32_t k_u4 = k >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x0);
    const float4* x1_f4 = reinterpret_cast<const float4*>(x1);
    const float4* x2_f4 = reinterpret_cast<const float4*>(x2);
    const float4* x3_f4 = reinterpret_cast<const float4*>(x3);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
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

        #define ACC_TOK(ACC, XF4) do { \
            float4 a0 = XF4[i * 2u], a1 = XF4[i * 2u + 1u]; \
            ACC = fmaf(w0, a0.x, ACC); ACC = fmaf(w1, a0.y, ACC); \
            ACC = fmaf(w2, a0.z, ACC); ACC = fmaf(w3, a0.w, ACC); \
            ACC = fmaf(w4, a1.x, ACC); ACC = fmaf(w5, a1.y, ACC); \
            ACC = fmaf(w6, a1.z, ACC); ACC = fmaf(w7, a1.w, ACC); \
        } while (0)

        ACC_TOK(acc0, x0_f4);
        ACC_TOK(acc1, x1_f4);
        ACC_TOK(acc2, x2_f4);
        ACC_TOK(acc3, x3_f4);
        #undef ACC_TOK
    }
    for (uint32_t i = (k_u4 << 3) + lane; i < k; i += 32u) {
        float w = bf16_to_f32(w_row[i]);
        acc0 = fmaf(w, x0[i], acc0);
        acc1 = fmaf(w, x1[i], acc1);
        acc2 = fmaf(w, x2[i], acc2);
        acc3 = fmaf(w, x3[i], acc3);
    }

    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    acc2 = wave_reduce_sum(acc2);
    acc3 = wave_reduce_sum(acc3);
    if (lane == 0u) {
        float bias = (b_bf16 != nullptr) ? bf16_to_f32(b_bf16[row]) : 0.0f;
        y[(uint64_t)(s0 + 0u) * m + row] = acc0 + bias;
        if (valid > 1u) y[(uint64_t)(s0 + 1u) * m + row] = acc1 + bias;
        if (valid > 2u) y[(uint64_t)(s0 + 2u) * m + row] = acc2 + bias;
        if (valid > 3u) y[(uint64_t)(s0 + 3u) * m + row] = acc3 + bias;
    }
}

// Standard LayerNorm over last dim with BF16 weight & bias:
//   out[r, i] = ((x[r, i] - mean) * rsqrt(var + eps)) * w[i] + b[i]
// Grid: (num_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void layernorm_f32_bf16wb(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ out,
    uint32_t num_rows,
    uint32_t dim,
    float eps
) {
    uint32_t r = blockIdx.x;
    if (r >= num_rows || dim == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    const float* xr = x + (uint64_t)r * dim;
    float* orow = out + (uint64_t)r * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        sum += xr[i];
    }
    sum = wave_reduce_sum(sum);

    __shared__ float s_wave[8];
    if (lane == 0u) s_wave[wave] = sum;
    __syncthreads();

    if (wave == 0u) {
        float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0u) s_wave[0] = tot / (float)dim;
    }
    __syncthreads();
    float mean = s_wave[0];
    __syncthreads();

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float diff = xr[i] - mean;
        var = fmaf(diff, diff, var);
    }
    var = wave_reduce_sum(var);
    if (lane == 0u) s_wave[wave] = var;
    __syncthreads();

    if (wave == 0u) {
        float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0u) s_wave[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv_std = s_wave[0];

    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float norm = (xr[i] - mean) * inv_std;
        orow[i] = fmaf(norm, bf16_to_f32(w_bf16[i]), bf16_to_f32(b_bf16[i]));
    }
}

// Bilinear interpolated 2D positional embedding addition (align_corners=True):
//   indices: [seq_len, 4] (i32), weights: [seq_len, 4] (f32), pos_embed: [num_pos, hidden] (BF16).
//   x[s, d] += sum_{k=0..3} weights[s, k] * bf16(pos_embed[indices[s, k], d]).
// Grid: (seq_len, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vision_add_pos_embed_f32(
    float* __restrict__ x,
    const uint16_t* __restrict__ pos_embed_bf16,
    const int32_t* __restrict__ interp_indices,
    const float* __restrict__ interp_weights,
    uint32_t seq_len,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    if (s >= seq_len) return;

    int32_t i0 = interp_indices[s * 4u + 0u];
    int32_t i1 = interp_indices[s * 4u + 1u];
    int32_t i2 = interp_indices[s * 4u + 2u];
    int32_t i3 = interp_indices[s * 4u + 3u];
    float w0 = interp_weights[s * 4u + 0u];
    float w1 = interp_weights[s * 4u + 1u];
    float w2 = interp_weights[s * 4u + 2u];
    float w3 = interp_weights[s * 4u + 3u];

    float* xs = x + (uint64_t)s * hidden;
    const uint16_t* p0 = pos_embed_bf16 + (uint64_t)i0 * hidden;
    const uint16_t* p1 = pos_embed_bf16 + (uint64_t)i1 * hidden;
    const uint16_t* p2 = pos_embed_bf16 + (uint64_t)i2 * hidden;
    const uint16_t* p3 = pos_embed_bf16 + (uint64_t)i3 * hidden;

    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float pe = w0 * bf16_to_f32(p0[d])
                 + w1 * bf16_to_f32(p1[d])
                 + w2 * bf16_to_f32(p2[d])
                 + w3 * bf16_to_f32(p3[d]);
        xs[d] += pe;
    }
}

// 2D Axial Vision RoPE applied in-place to Q and K inside packed `qkv[seq_len, 3, num_heads, head_dim]`:
//   cos/sin: [seq_len, head_dim] (precomputed as [freq_h, freq_w, freq_h, freq_w]).
//   rotate_half(x)[j] = -x[j + half], rotate_half(x)[j + half] = x[j].
// Grid: (seq_len, num_heads, 1), Block: (head_dim / 2, 1, 1).
extern "C" __global__ void vision_rope_2d_qkv_f32(
    float* __restrict__ qkv,
    const float* __restrict__ cos_table, // [seq_len, head_dim]
    const float* __restrict__ sin_table, // [seq_len, head_dim]
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim
) {
    uint32_t s = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t j = threadIdx.x;
    uint32_t half = head_dim >> 1;
    if (s >= seq_len || h >= num_heads || j >= half) return;

    float c0 = cos_table[(uint64_t)s * head_dim + j];
    float s0 = sin_table[(uint64_t)s * head_dim + j];
    float c1 = cos_table[(uint64_t)s * head_dim + j + half];
    float s1 = sin_table[(uint64_t)s * head_dim + j + half];

    uint64_t stride_qkv = (uint64_t)3u * num_heads * head_dim;
    uint64_t q_base = (uint64_t)s * stride_qkv + (uint64_t)h * head_dim;
    uint64_t k_base = q_base + (uint64_t)num_heads * head_dim;

    float q0 = qkv[q_base + j];
    float q1 = qkv[q_base + j + half];
    qkv[q_base + j]        = q0 * c0 - q1 * s0;
    qkv[q_base + j + half] = q1 * c1 + q0 * s1;

    float k0 = qkv[k_base + j];
    float k1 = qkv[k_base + j + half];
    qkv[k_base + j]        = k0 * c0 - k1 * s0;
    qkv[k_base + j + half] = k1 * c1 + k0 * s1;
}

// Non-causal Bidirectional Multi-Head Self-Attention for Vision Tower (Online Softmax).
// qkv layout: [seq_len, 3, num_heads, head_dim]
// out layout: [seq_len, num_heads, head_dim]
// Supports arbitrary head_dim <= 128 (Qwen4 Vision: num_heads=16, head_dim=72).
// Grid: (seq_len, num_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void vision_full_attn_f32(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    float attn_scale
) {
    uint32_t sq = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (sq >= seq_len || h >= num_heads) return;

    uint32_t lane = d & 31u;
    uint32_t wave = d >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    uint64_t stride_qkv = (uint64_t)3u * num_heads * head_dim;
    uint64_t nh_hd = (uint64_t)num_heads * head_dim;
    uint64_t q_base = (uint64_t)sq * stride_qkv + (uint64_t)h * head_dim;

    float q_val = (d < head_dim) ? qkv[q_base + d] : 0.0f;

    __shared__ float s_wave[4];
    __shared__ float s_score;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_v = 0.0f;

    for (uint32_t sk = 0; sk < seq_len; ++sk) {
        uint64_t k_base = (uint64_t)sk * stride_qkv + nh_hd + (uint64_t)h * head_dim;
        uint64_t v_base = k_base + nh_hd;

        float k_val = (d < head_dim) ? qkv[k_base + d] : 0.0f;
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
        float v_val = (d < head_dim) ? qkv[v_base + d] : 0.0f;
        if (sk == 0u) {
            m_run = score;
            l_run = 1.0f;
            acc_v = v_val;
        } else {
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float p = expf(score - m_new);
            l_run = l_run * alpha + p;
            acc_v = fmaf(p, v_val, acc_v * alpha);
            m_run = m_new;
        }
        __syncthreads();
    }

    if (d < head_dim) {
        out[(uint64_t)sq * nh_hd + (uint64_t)h * head_dim + d] =
            (l_run > 0.0f) ? (acc_v / l_run) : 0.0f;
    }
}

extern "C" __global__ void vision_add_bias_bf16_f32(
    float* __restrict__ y,              // [seq_len, m]
    const uint16_t* __restrict__ bias,  // [m] BF16
    uint32_t seq_len,
    uint32_t m
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (col < m && row < seq_len) {
        y[(uint64_t)row * m + col] += bf16_to_f32(bias[col]);
    }
}

// GELU activations in-place:
//   tanh_approx != 0 -> gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//   tanh_approx == 0 -> exact GELU:        0.5 * x * (1 + erf(x / sqrt(2)))
extern "C" __global__ void gelu_inplace_f32(
    float* __restrict__ x,
    uint32_t n,
    uint32_t tanh_approx
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (tanh_approx != 0u) {
        const float k = 0.7978845608028654f; // sqrt(2 / pi)
        float inner = k * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(inner));
    } else {
        const float inv_sqrt2 = 0.7071067811865475f;
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}
