#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Decode-step depthwise causal Conv1d with in-place rolling conv_state update and optional SiLU.
// Qwen4 config: linear_conv_kernel_dim = 4, conv_state shape = [channels, kernel_dim - 1] (last 3 steps).
// Weight shape: [channels, kernel_dim] in BF16 (or F32 via separate overload; here BF16 matching checkpoint).
// Grid: ((channels + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void causal_conv1d_step_f32_bf16w(
    const float* __restrict__ x_new,        // [channels]
    float* __restrict__ conv_state,         // [channels, kernel_dim - 1] (oldest -> newest)
    const uint16_t* __restrict__ weight_bf16, // [channels, kernel_dim]
    float* __restrict__ out,                // [channels]
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t apply_silu
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u) return;

    uint32_t state_len = kernel_dim - 1u;
    float* st = conv_state + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    float acc = 0.0f;
    for (uint32_t k = 0; k < state_len; ++k) {
        acc = fmaf(st[k], bf16_to_f32(w[k]), acc);
    }
    float cur = x_new[c];
    acc = fmaf(cur, bf16_to_f32(w[state_len]), acc);

    // Shift rolling state left by 1 and append x_new
    for (uint32_t k = 0; k + 1u < state_len; ++k) {
        st[k] = st[k + 1u];
    }
    if (state_len > 0) {
        st[state_len - 1u] = cur;
    }

    out[c] = (apply_silu != 0) ? silu_f32(acc) : acc;
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

// Decode-step Gated DeltaNet FP32 recurrent state update & output (High-Occupancy 4-tile version).
// Grid: (num_v_heads, v_tiles, 1) where v_tiles = (v_dim + 31) / 32 (= 4 for v_dim=128 -> 128 blocks across 20 WGPs!).
// Block: (32, 1, 1) -> 1 Wave32 per block, zero __syncthreads() needed inside the wave!
extern "C" __global__ void gated_deltanet_step_f32(
    const float* __restrict__ q_all,    // [num_k_heads, k_dim]
    const float* __restrict__ k_all,    // [num_k_heads, k_dim]
    const float* __restrict__ v_all,    // [num_v_heads, v_dim]
    const float* __restrict__ decay_all,// [num_v_heads] (exp(g) in (0, 1])
    const float* __restrict__ beta_all, // [num_v_heads] (sigmoid(b) in (0, 1))
    float* __restrict__ state_s,        // [num_v_heads, k_dim, v_dim] FP32
    float* __restrict__ out_all,        // [num_v_heads, v_dim]
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t k_dim,
    uint32_t v_dim,
    uint32_t l2_norm_qk,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t v_tile = blockIdx.y;
    uint32_t lane = threadIdx.x; // 0..31
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t group_size = num_v_heads / num_k_heads;
    uint32_t kh = vh / group_size;

    const float* q_ptr = q_all + (uint64_t)kh * k_dim;
    const float* k_ptr = k_all + (uint64_t)kh * k_dim;
    const float* v_ptr = v_all + (uint64_t)vh * v_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];

    // Cooperative load & optional L2-norm of q, k using the single Wave32 (no __syncthreads needed!)
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint32_t i = lane; i < k_dim; i += 32u) {
        float qv = q_ptr[i];
        float kv = k_ptr[i];
        s_q[i] = qv;
        s_k[i] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    float q_scale = rsqrtf((float)k_dim);
    if (l2_norm_qk != 0u) {
        float inv_qn = rsqrtf(wave_reduce_sum(q_sq) + eps) * q_scale;
        float inv_kn = rsqrtf(wave_reduce_sum(k_sq) + eps);
        for (uint32_t i = lane; i < k_dim; i += 32u) {
            s_q[i] *= inv_qn;
            s_k[i] *= inv_kn;
        }
    } else {
        for (uint32_t i = lane; i < k_dim; i += 32u) {
            s_q[i] *= q_scale;
        }
    }

    uint32_t j = v_tile * 32u + lane;
    if (j >= v_dim) return;

    float decay = decay_all[vh];
    float beta = beta_all[vh];
    float v_val = v_ptr[j];

    float* s_head = state_s + (uint64_t)vh * k_dim * v_dim;

    // Pass 1: compute v_pred[j] = sum_i (decay * S[i, j]) * k[i]
    float v_pred = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < k_dim; ++i) {
        float s_ij = s_head[(uint64_t)i * v_dim + j] * decay;
        v_pred = fmaf(s_ij, s_k[i], v_pred);
    }

    float delta = beta * (v_val - v_pred);

    // Pass 2: update S[i, j] and fuse output o[j] = sum_i S_new[i, j] * q[i]
    float out_j = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < k_dim; ++i) {
        uint64_t idx = (uint64_t)i * v_dim + j;
        float s_new = fmaf(s_k[i], delta, s_head[idx] * decay);
        s_head[idx] = s_new;
        out_j = fmaf(s_new, s_q[i], out_j);
    }

    out_all[(uint64_t)vh * v_dim + j] = out_j;
}

// Fused float4-vectorized Gated DeltaNet + Sigmoid-Gated RMSNorm in ONE Wave32 per v_head!
// Uses 128-bit `float4` loads/stores on `state_s` (v_dim = 128 = 32 * float4 -> 100% coalesced!)
// and computes the 128-dim RMSNorm + weight * sigmoid(z) directly in registers (zero global round-trip!).
// Grid: (num_v_heads, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void gated_deltanet_rmsnorm_step_f32(
    const float* __restrict__ mixed_qkv,   // [2*key_dim + val_dim]
    const float* __restrict__ decay_all,   // [num_v_heads]
    const float* __restrict__ beta_all,    // [num_v_heads]
    const float* __restrict__ gate_z,      // [num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128] FP32
    float* __restrict__ out_normed,        // [num_v_heads, 128]
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t lane = threadIdx.x; // 0..31 -> handles 4 consecutive v dims: [lane*4 .. lane*4+3]
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    const float* q_ptr = mixed_qkv + (uint64_t)kh * 128u;
    const float* k_ptr = mixed_qkv + key_dim + (uint64_t)kh * 128u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];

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

    float decay = decay_all[vh];
    float beta = beta_all[vh];
    const float4* v_f4 = reinterpret_cast<const float4*>(mixed_qkv + key_dim * 2u + (uint64_t)vh * 128u);
    float4 v_val = v_f4[lane];

    float4* s_head = reinterpret_cast<float4*>(state_s + (uint64_t)vh * 128u * 128u);

    // Pass 1: v_pred (4 floats per lane, 128-bit float4 coalesced loads!)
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

    // Pass 2: update S and accumulate output
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll 4
    for (uint32_t i = 0; i < 128u; ++i) {
        uint32_t idx = i * 32u + lane;
        float4 sv = s_head[idx];
        float ki = s_k[i];
        float qi = s_q[i];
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

    // Fused 128-dim RMSNorm + BF16 weight + sigmoid(z) directly in registers!
    float sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
    float inv_rms = rsqrtf(wave_reduce_sum(sq) * (1.0f / 128.0f) + eps);

    uint32_t base_j = lane * 4u;
    const float4* z_f4 = reinterpret_cast<const float4*>(gate_z + (uint64_t)vh * 128u);
    float4 zv = z_f4[lane];
    float4 out4;
    out4.x = o0 * inv_rms * bf16_to_f32(norm_w[base_j + 0u]) / (1.0f + expf(-zv.x));
    out4.y = o1 * inv_rms * bf16_to_f32(norm_w[base_j + 1u]) / (1.0f + expf(-zv.y));
    out4.z = o2 * inv_rms * bf16_to_f32(norm_w[base_j + 2u]) / (1.0f + expf(-zv.z));
    out4.w = o3 * inv_rms * bf16_to_f32(norm_w[base_j + 3u]) / (1.0f + expf(-zv.w));

    float4* dst_f4 = reinterpret_cast<float4*>(out_normed + (uint64_t)vh * 128u);
    dst_f4[lane] = out4;
}
