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

// Fused Decode Top-K MoE Gate+Up+SwiGLU over packed 3D BF16 expert tensor.
// Qwen4 config:
//   w_gate_up: [num_experts=256, 2 * inter_dim=1024, hidden_size=2048] BF16
//   x:         [hidden_size] FP32
//   out_h:     [top_k, inter_dim] FP32  (directly stores silu(gate) * up)
//
// Each Wave32 computes 1 output element (gate & up dot products simultaneously in registers)
// for a given (k_slot, inter_idx).
// Grid: ((inter_dim + waves_per_block - 1) / waves_per_block, top_k, 1)
// Block: (waves_per_block * 32, 1, 1)  (e.g. waves_per_block = 4 -> 128 threads).
extern "C" __global__ void moe_topk_gate_up_swiglu_bf16(
    const uint16_t* __restrict__ w_gate_up, // [num_experts, 2 * inter_dim, hidden]
    const float* __restrict__ x,            // [hidden]
    const int32_t* __restrict__ topk_idx,   // [top_k]
    float* __restrict__ out_h,              // [top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;

    uint32_t col = blockIdx.x * waves_per_block + wave_in_block;
    uint32_t slot = blockIdx.y;
    if (col >= inter_dim || slot >= top_k) return;

    int32_t expert = topk_idx[slot];
    uint64_t expert_stride = (uint64_t)(2u * inter_dim) * hidden;
    const uint16_t* w_exp = w_gate_up + (uint64_t)expert * expert_stride;

    const uint4* w_gate_u4 = reinterpret_cast<const uint4*>(w_exp + (uint64_t)col * hidden);
    const uint4* w_up_u4 = reinterpret_cast<const uint4*>(w_exp + (uint64_t)(col + inter_dim) * hidden);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);

    uint32_t k_u4 = hidden >> 3;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t i = lane; i < k_u4; i += 32u) {
        uint4 wg = w_gate_u4[i];
        uint4 wu = w_up_u4[i];
        float4 x0 = x_f4[i * 2u];
        float4 x1 = x_f4[i * 2u + 1u];

        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.x & 0xFFFFu)), x0.x, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.x >> 16)),      x0.y, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.y & 0xFFFFu)), x0.z, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.y >> 16)),      x0.w, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.z & 0xFFFFu)), x1.x, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.z >> 16)),      x1.y, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.w & 0xFFFFu)), x1.z, acc_g);
        acc_g = fmaf(bf16_to_f32((uint16_t)(wg.w >> 16)),      x1.w, acc_g);

        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.x & 0xFFFFu)), x0.x, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.x >> 16)),      x0.y, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.y & 0xFFFFu)), x0.z, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.y >> 16)),      x0.w, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.z & 0xFFFFu)), x1.x, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.z >> 16)),      x1.y, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.w & 0xFFFFu)), x1.z, acc_u);
        acc_u = fmaf(bf16_to_f32((uint16_t)(wu.w >> 16)),      x1.w, acc_u);
    }

    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);

    if (lane == 0) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out_h[(uint64_t)slot * inter_dim + col] = silu * acc_u;
    }
}

// Fused Decode Top-K MoE Down Projection + Router-Weighted Accumulation.
// Qwen4 config:
//   w_down: [num_experts=256, hidden_size=2048, inter_dim=512] BF16
//   h:      [top_k, inter_dim] FP32
//   out_y:  [hidden_size] FP32 = sum_{slot=0..top_k-1} topk_w[slot] * (W_down[idx[slot]] * h[slot])
//
// Each Wave32 computes 1 output row across all `top_k` experts with zero atomic contention!
// Grid: ((hidden + waves_per_block - 1) / waves_per_block, 1, 1)
// Block: (waves_per_block * 32, 1, 1).
extern "C" __global__ void moe_topk_down_accum_bf16(
    const uint16_t* __restrict__ w_down,   // [num_experts, hidden, inter_dim]
    const float* __restrict__ h,           // [top_k, inter_dim]
    const int32_t* __restrict__ topk_idx,  // [top_k]
    const float* __restrict__ topk_w,      // [top_k]
    float* __restrict__ out_y,             // [hidden]
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= hidden) return;

    uint64_t expert_stride = (uint64_t)hidden * inter_dim;
    uint32_t k_u4 = inter_dim >> 3;

    float total = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        int32_t expert = topk_idx[slot];
        float router_w = topk_w[slot];
        const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
            w_down + (uint64_t)expert * expert_stride + (uint64_t)row * inter_dim
        );
        const float4* h_f4 = reinterpret_cast<const float4*>(h + (uint64_t)slot * inter_dim);

        float acc = 0.0f;
        for (uint32_t i = lane; i < k_u4; i += 32u) {
            uint4 w_pack = w_row_u4[i];
            float4 x0 = h_f4[i * 2u];
            float4 x1 = h_f4[i * 2u + 1u];

            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.x & 0xFFFFu)), x0.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.x >> 16)),      x0.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.y & 0xFFFFu)), x0.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.y >> 16)),      x0.w, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.z & 0xFFFFu)), x1.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.z >> 16)),      x1.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.w & 0xFFFFu)), x1.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w_pack.w >> 16)),      x1.w, acc);
        }
        acc = wave_reduce_sum(acc);
        total = fmaf(router_w, acc, total);
    }

    if (lane == 0) {
        out_y[row] = total;
    }
}
