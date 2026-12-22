#include <hip/hip_runtime.h>
#include <stdint.h>

// 128-bit (uint4 = 16 bytes) vectorized streaming copy kernel for measuring
// peak effective memory bandwidth on Strix Halo (gfx1151, Wave32).
extern "C" __global__ void bench_copy_u4(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    uint64_t num_u4
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < num_u4; i += stride) {
        dst[i] = src[i];
    }
}

// 128-bit vectorized read-only reduction kernel (closer to Decode GEMV memory traffic:
// read weights, minimal writes).
extern "C" __global__ void bench_read_u4(
    const uint4* __restrict__ src,
    uint32_t* __restrict__ out,
    uint64_t num_u4
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (uint64_t i = tid; i < num_u4; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Prevent dead-code elimination without heavy global write traffic
    if ((acc & 0xFFFFFFFFu) == 0xDEADBEEFu) {
        out[0] = acc;
    }
}

// Empty kernel to measure WDDM direct launch overhead vs HIP Graph replay overhead.
extern "C" __global__ void bench_noop(uint32_t* __restrict__ sink) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && sink != nullptr) {
        // single cheap write to ensure kernel isn't elided
        *sink = 1;
    }
}
