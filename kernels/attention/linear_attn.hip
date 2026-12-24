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

// Zero-Spill 512-thread (4 i-chunks x 128 j-cols) Fused Gated DeltaNet + Sigmoid-Gated RMSNorm!
// Each thread holds ONLY 32 floats (`s_reg[32]`, #pragma unroll -> 100% VGPR, ZERO scratch DRAM spill!)
// and reads/writes `state_s` ONCE with 100% coalesced 512-byte transactions!
// Grid: (num_v_heads, 1, 1), Block: (512, 1, 1).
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
    uint32_t tid = threadIdx.x;       // 0..511
    uint32_t j = tid & 127u;          // 0..127 (v_dim column)
    uint32_t i_chunk = tid >> 7;      // 0..3   (i_base = i_chunk * 32)
    uint32_t i_base = i_chunk << 5;
    uint32_t lane = tid & 31u;
    uint32_t j_wave = (tid >> 5) & 3u;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    const float* q_ptr = mixed_qkv + (uint64_t)kh * 128u;
    const float* k_ptr = mixed_qkv + key_dim + (uint64_t)kh * 128u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wave[4];
    __shared__ float s_wave_k[4];
    __shared__ float s_vp[4][128];
    __shared__ float s_out[4][128];

    float qv = (i_chunk == 0u) ? q_ptr[j] : 0.0f;
    float kv = (i_chunk == 0u) ? k_ptr[j] : 0.0f;
    float q_sq = wave_reduce_sum(qv * qv);
    float k_sq = wave_reduce_sum(kv * kv);
    if (i_chunk == 0u && lane == 0u) {
        s_wave[j_wave] = q_sq;
        s_wave_k[j_wave] = k_sq;
    }
    __syncthreads();
    if (i_chunk == 0u) {
        float tot_q = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
        float tot_k = s_wave_k[0] + s_wave_k[1] + s_wave_k[2] + s_wave_k[3];
        s_q[j] = qv * rsqrtf(tot_q + eps) * rsqrtf(128.0f);
        s_k[j] = kv * rsqrtf(tot_k + eps);
    }
    __syncthreads();

    float decay = decay_all[vh];
    float beta = beta_all[vh];
    float v_val = mixed_qkv[key_dim * 2u + (uint64_t)vh * 128u + j];
    float* s_head = state_s + (uint64_t)vh * 128u * 128u;

    // 32-element fully unrolled register cache (ZERO scratch DRAM spill!)
    float s_reg[32];
    float vp_part = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float sd = s_head[i * 128u + j] * decay;
        s_reg[ii] = sd;
        vp_part = fmaf(sd, s_k[i], vp_part);
    }
    s_vp[i_chunk][j] = vp_part;
    __syncthreads();

    float vp = (s_vp[0][j] + s_vp[1][j]) + (s_vp[2][j] + s_vp[3][j]);
    float delta = beta * (v_val - vp);

    float out_part = 0.0f;
    #pragma unroll
    for (uint32_t ii = 0; ii < 32u; ++ii) {
        uint32_t i = i_base + ii;
        float s_new = fmaf(s_k[i], delta, s_reg[ii]);
        s_head[i * 128u + j] = s_new;
        out_part = fmaf(s_new, s_q[i], out_part);
    }
    s_out[i_chunk][j] = out_part;
    __syncthreads();

    // Fused 128-dim RMSNorm + BF16 weight + sigmoid(z) (executed by i_chunk==0, all threads hit syncthreads)
    float out_j = (i_chunk == 0u) ? ((s_out[0][j] + s_out[1][j]) + (s_out[2][j] + s_out[3][j])) : 0.0f;
    float w_sq = wave_reduce_sum(out_j * out_j);
    if (i_chunk == 0u && lane == 0u) s_wave[j_wave] = w_sq;
    __syncthreads();
    if (i_chunk == 0u) {
        float inv_rms = rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) * (1.0f / 128.0f) + eps);
        float zv = gate_z[(uint64_t)vh * 128u + j];
        out_normed[(uint64_t)vh * 128u + j] =
            out_j * inv_rms * bf16_to_f32(norm_w[j]) / (1.0f + expf(-zv));
    }
}
