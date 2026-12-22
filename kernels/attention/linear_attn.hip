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

// Decode-step Gated DeltaNet FP32 recurrent state update & output.
// Qwen4 config:
//   linear_num_key_heads = 16, linear_key_head_dim = 128
//   linear_num_value_heads = 32, linear_value_head_dim = 128
//   mamba_ssm_dtype = "float32"
// State S layout: [num_v_heads, k_dim, v_dim] in FP32 (coalesced across v_dim!).
// Grid: (num_v_heads, 1, 1), Block: (128, 1, 1) -> each thread owns 1 column j in [0, v_dim).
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
    uint32_t j = threadIdx.x; // column in [0, v_dim)
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t group_size = num_v_heads / num_k_heads;
    uint32_t kh = vh / group_size;

    const float* q_ptr = q_all + (uint64_t)kh * k_dim;
    const float* k_ptr = k_all + (uint64_t)kh * k_dim;
    const float* v_ptr = v_all + (uint64_t)vh * v_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wave[4];

    float qv = (j < k_dim) ? q_ptr[j] : 0.0f;
    float kv = (j < k_dim) ? k_ptr[j] : 0.0f;

    if (l2_norm_qk != 0) {
        uint32_t lane = j & 31u;
        uint32_t wave = j >> 5;

        float q_sq = wave_reduce_sum(qv * qv);
        if (lane == 0) s_wave[wave] = q_sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 4) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0) s_wave[0] = rsqrtf(tot + eps);
        }
        __syncthreads();
        qv *= s_wave[0];

        float k_sq = wave_reduce_sum(kv * kv);
        if (lane == 0) s_wave[wave] = k_sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 4) ? s_wave[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0) s_wave[0] = rsqrtf(tot + eps);
        }
        __syncthreads();
        kv *= s_wave[0];
    }

    // Scale q by 1/sqrt(k_dim) per standard Gated DeltaNet
    float q_scale = rsqrtf((float)k_dim);
    if (j < k_dim) {
        s_q[j] = qv * q_scale;
        s_k[j] = kv;
    }
    __syncthreads();

    float decay = decay_all[vh];
    float beta = beta_all[vh];
    if (j >= v_dim) return;
    float v_val = v_ptr[j];

    float* s_head = state_s + (uint64_t)vh * k_dim * v_dim;

    // Pass 1: decay S and compute v_pred[j] = sum_i (decay * S[i, j]) * k[i]
    float v_pred = 0.0f;
    for (uint32_t i = 0; i < k_dim; ++i) {
        float s_ij = s_head[(uint64_t)i * v_dim + j] * decay;
        v_pred = fmaf(s_ij, s_k[i], v_pred);
    }

    float delta = beta * (v_val - v_pred);

    // Pass 2: update S[i, j] = decay * S[i, j] + k[i] * delta and fuse output o[j] = sum_i S_new[i, j] * q[i]
    float out_j = 0.0f;
    for (uint32_t i = 0; i < k_dim; ++i) {
        uint64_t idx = (uint64_t)i * v_dim + j;
        float s_new = fmaf(s_k[i], delta, s_head[idx] * decay);
        s_head[idx] = s_new;
        out_j = fmaf(s_new, s_q[i], out_j);
    }

    out_all[(uint64_t)vh * v_dim + j] = out_j;
}
