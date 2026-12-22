#include <hip/hip_runtime.h>
#include <stdint.h>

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

// Decode-oriented BF16 Matrix-Vector multiply: y[M] = W[M, K] * x[K]
// W is row-major BF16 (uint16_t), x and y are FP32.
// Each Wave32 computes 1 output row using 128-bit (uint4 = 8x BF16) vectorized loads.
// Requires K % 8 == 0 (all Qwen4-35B-A3B dimensions: 2048, 512, 1024, 4096, etc. satisfy K % 8 == 0).
// Grid: ((M + waves_per_block - 1) / waves_per_block, 1, 1), Block: (waves_per_block * 32, 1, 1).
extern "C" __global__ void gemv_bf16_f32(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t m,
    uint32_t k
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave_in_block = threadIdx.x >> 5;
    uint32_t waves_per_block = blockDim.x >> 5;
    uint32_t row = blockIdx.x * waves_per_block + wave_in_block;
    if (row >= m) return;

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(w_bf16 + (uint64_t)row * k);
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    uint32_t k_u4 = k >> 3; // 8 bf16 elements per uint4

    float acc = 0.0f;
    for (uint32_t i = lane; i < k_u4; i += 32u) {
        uint4 w_pack = w_row_u4[i];
        float4 x0 = x_f4[i * 2u];
        float4 x1 = x_f4[i * 2u + 1u];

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
    if (lane == 0) {
        y[row] = acc;
    }
}
