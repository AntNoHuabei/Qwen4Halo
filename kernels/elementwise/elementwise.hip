#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float wave_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 32));
    val = fmaxf(val, __shfl_xor(val, 8, 32));
    val = fmaxf(val, __shfl_xor(val, 4, 32));
    val = fmaxf(val, __shfl_xor(val, 2, 32));
    val = fmaxf(val, __shfl_xor(val, 1, 32));
    return val;
}

// RMSNorm: out[row, i] = (x[row, i] * rsqrt(mean(x^2) + eps)) * (weight_offset + bf16_to_f32(w[i]))
// Grid: (num_rows, 1, 1), Block: (256, 1, 1) -> 8 waves of 32 threads.
extern "C" __global__ void rmsnorm_f32_bf16w(
    const float* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t dim,
    float eps,
    float weight_offset
) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    const float* x_row = x + (uint64_t)row * dim;
    float* out_row = out + (uint64_t)row * dim;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);

    __shared__ float shared_sum[8];
    if (lane == 0) {
        shared_sum[wave] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    if (wave == 0) {
        total = (lane < (blockDim.x >> 5)) ? shared_sum[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) {
            shared_sum[0] = rsqrtf(total / (float)dim + eps);
        }
    }
    __syncthreads();

    float inv_rms = shared_sum[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float w = weight_offset + bf16_to_f32(weight_bf16[i]);
        out_row[i] = x_row[i] * inv_rms * w;
    }
}

// SwiGLU for packed gate_up layout: input is [num_rows, 2 * inter_dim] where
// first `inter_dim` is gate and second `inter_dim` is up.
// out[row, i] = silu(gate[i]) * up[i]
extern "C" __global__ void swiglu_packed_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    uint32_t num_rows,
    uint32_t inter_dim
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)num_rows * inter_dim;
    if (idx >= total) return;

    uint32_t row = (uint32_t)(idx / inter_dim);
    uint32_t col = (uint32_t)(idx % inter_dim);
    const float* row_ptr = gate_up + (uint64_t)row * (2u * inter_dim);
    float g = row_ptr[col];
    float u = row_ptr[col + inter_dim];
    float silu = g / (1.0f + expf(-g));
    out[idx] = silu * u;
}

// Fused MoE Router: Softmax + Top-K selection + optional weight renormalization.
// Specialized for Qwen4-35B-A3B (num_experts = 256, top_k = 8).
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_router_softmax_topk_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t renormalize
) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    const float* row = logits + (uint64_t)tok * num_experts;

    __shared__ float s_wave_buf[8];
    __shared__ int32_t s_wave_idx[8];
    __shared__ int32_t s_best_i;
    __shared__ int32_t s_out_idx[16];
    __shared__ float s_out_w[16];

    float val = (tid < num_experts) ? row[tid] : -1e30f;
    float wmax = wave_reduce_max(val);
    if (lane == 0) s_wave_buf[wave] = wmax;
    __syncthreads();

    if (wave == 0) {
        float m = (lane < 8) ? s_wave_buf[lane] : -1e30f;
        m = wave_reduce_max(m);
        if (lane == 0) s_wave_buf[0] = m;
    }
    __syncthreads();
    float max_val = s_wave_buf[0];
    __syncthreads();

    float exp_v = (tid < num_experts) ? expf(val - max_val) : 0.0f;
    float wsum = wave_reduce_sum(exp_v);
    if (lane == 0) s_wave_buf[wave] = wsum;
    __syncthreads();

    if (wave == 0) {
        float s = (lane < 8) ? s_wave_buf[lane] : 0.0f;
        s = wave_reduce_sum(s);
        if (lane == 0) s_wave_buf[0] = s;
    }
    __syncthreads();

    float p = (tid < num_experts) ? (exp_v / s_wave_buf[0]) : -2.0f;
    __syncthreads();
    int32_t my_idx = (int32_t)tid;

    // Parallel 256-thread deterministic top-k extraction (32x faster than serial tid==0 loop!)
    for (uint32_t k = 0; k < top_k; ++k) {
        float mv = p;
        int32_t mi = my_idx;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor(mv, off, 32);
            int32_t oi = __shfl_xor(mi, off, 32);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            s_wave_buf[wave] = mv;
            s_wave_idx[wave] = mi;
        }
        __syncthreads();

        if (wave == 0) {
            float bv = (lane < 8) ? s_wave_buf[lane] : -2.0f;
            int32_t bi = (lane < 8) ? s_wave_idx[lane] : 1000000;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_out_idx[k] = bi;
                s_out_w[k] = bv;
                s_best_i = bi;
            }
        }
        __syncthreads();
        if (my_idx == s_best_i) p = -2.0f;
        __syncthreads();
    }

    if (tid == 0) {
        int32_t* out_idx = topk_indices + (uint64_t)tok * top_k;
        float* out_w = topk_weights + (uint64_t)tok * top_k;
        float sum_top = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            out_idx[k] = s_out_idx[k];
            out_w[k] = s_out_w[k];
            sum_top += s_out_w[k];
        }
        if (renormalize != 0 && sum_top > 0.0f) {
            float inv = 1.0f / sum_top;
            for (uint32_t k = 0; k < top_k; ++k) {
                out_w[k] *= inv;
            }
        }
    }
}
