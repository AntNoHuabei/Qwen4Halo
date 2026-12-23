#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));
typedef int   int4_v  __attribute__((ext_vector_type(4)));
typedef int   int8_v  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint2 unpack_q4x8_to_i8x8(uint32_t p) {
    // SWAR 4-way parallel Q4 -> signed int8 (-8..+7):
    // For each byte b in 0..15: ((b + 0x78) ^ 0x80) == (int8_t)(b - 8) with zero cross-byte carry!
    uint32_t lo16 = p & 0xFFFFu;
    uint32_t hi16 = p >> 16;
    uint32_t v0 = (lo16 & 0x000Fu) | ((lo16 & 0x00F0u) << 4)
                | ((lo16 & 0x0F00u) << 8) | ((lo16 & 0xF000u) << 12);
    uint32_t v1 = (hi16 & 0x000Fu) | ((hi16 & 0x00F0u) << 4)
                | ((hi16 & 0x0F00u) << 8) | ((hi16 & 0xF000u) << 12);
    return make_uint2(
        (v0 + 0x78787878u) ^ 0x80808080u,
        (v1 + 0x78787878u) ^ 0x80808080u
    );
}

__device__ __forceinline__ uint4 unpack_q4x16_to_i8x16(uint2 pk) {
    uint2 lo = unpack_q4x8_to_i8x8(pk.x);
    uint2 hi = unpack_q4x8_to_i8x8(pk.y);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float wave_reduce_max_f32(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 32));
    val = fmaxf(val, __shfl_xor(val, 8, 32));
    val = fmaxf(val, __shfl_xor(val, 4, 32));
    val = fmaxf(val, __shfl_xor(val, 2, 32));
    val = fmaxf(val, __shfl_xor(val, 1, 32));
    return val;
}

// Per-row dynamic symmetric INT8 quantization: x_f32[rows, k] -> x_i8[rows, k], scales[rows]
// Grid: (rows, 1, 1), Block: (256, 1, 1). Requires k % 4 == 0.
extern "C" __global__ void quantize_f32_to_i8_per_row(
    const float* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scales,
    uint32_t rows,
    uint32_t k
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    const float4* sp = reinterpret_cast<const float4*>(src + (uint64_t)row * k);
    uint32_t k4 = k >> 2;

    float amax = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 v = sp[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = wave_reduce_max_f32(amax);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[wave] = amax;
    __syncthreads();
    if (wave == 0u) {
        float m = (lane < 8u) ? s_w[lane] : 0.0f;
        m = wave_reduce_max_f32(m);
        if (lane == 0u) {
            float sc = (m > 1e-12f) ? (m / 127.0f) : 1.0f;
            scales[row] = sc;
            s_w[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    float inv_sc = s_w[0];
    uint32_t* dp = reinterpret_cast<uint32_t*>(dst + (uint64_t)row * k);
    for (uint32_t i = tid; i < k4; i += 256u) {
        float4 v = sp[i];
        int q0 = __float2int_rn(v.x * inv_sc);
        int q1 = __float2int_rn(v.y * inv_sc);
        int q2 = __float2int_rn(v.z * inv_sc);
        int q3 = __float2int_rn(v.w * inv_sc);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        dp[i] = (uint32_t)(uint8_t)(int8_t)q0
              | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
              | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
              | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
}

// ============================================================================
// [0] RDNA 3.5 Hardware INT8 WMMA (2x BF16 throughput!) W4A8 Q4_G64 GEMM:
//     Y_f32[B, M] = (X_i8[B, K] * X_scale[B]) * dequant(W_q4[M, K])^T
// Block tile: 128 x 64 (B x M), K tile = 64 (= EXACTLY 1 Q4_G64 scale group!),
// 256 threads (4x2 Wave32 grid, 2x2 WMMA register tiles = 4x int8_v / float8).
// Double-buffered LDS = 27.6 KB (>=2 blocks/WGP residency on gfx1151).
// Grid: ((M + 63) / 64, (B + 127) / 128, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_i8_gemm_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 32 rows each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols each
    uint32_t block_m = blockIdx.y * 128u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ int8_t s_a[2][128][80]; // 20.48 KB (16-byte aligned!)
    __shared__ int8_t s_b[2][64][80];  // 10.24 KB (16-byte aligned!)

    float8 c00 = {0,0,0,0,0,0,0,0};
    float8 c01 = {0,0,0,0,0,0,0,0};
    float8 c10 = {0,0,0,0,0,0,0,0};
    float8 c11 = {0,0,0,0,0,0,0,0};

    uint32_t ld_row0 = tid >> 2;        // 0..63
    uint32_t ld_row1 = ld_row0 + 64u;   // 64..127
    uint32_t ld_col = (tid & 3u) << 4;  // 0, 16, 32, 48 (16 bytes each)
    uint64_t row_q_bytes = k >> 1;
    uint64_t row_s_elems = k >> 6;

    auto load_a16 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < batch) {
            return *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)row * k + kt + ld_col);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_w16_i8 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < m) {
            uint2 pk = *reinterpret_cast<const uint2*>(
                w_qs + (uint64_t)row * row_q_bytes + ((kt + ld_col) >> 1)
            );
            return unpack_q4x16_to_i8x16(pk);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    // Prologue kt = 0
    {
        uint4 a0 = load_a16(block_m + ld_row0, 0u);
        uint4 a1 = load_a16(block_m + ld_row1, 0u);
        uint4 b0 = load_w16_i8(block_n + ld_row0, 0u);
        *reinterpret_cast<uint4*>(&s_a[0][ld_row0][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_a[0][ld_row1][ld_col]) = a1;
        *reinterpret_cast<uint4*>(&s_b[0][ld_row0][ld_col]) = b0;
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 32u + lane16;
    uint32_t a_r1 = a_r0 + 16u;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 64u) {
        uint32_t next_kt = kt + 64u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pa1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa0 = load_a16(block_m + ld_row0, next_kt);
            pa1 = load_a16(block_m + ld_row1, next_kt);
            pb0 = load_w16_i8(block_n + ld_row0, next_kt);
        }

        int8_v i00 = {0,0,0,0,0,0,0,0};
        int8_v i01 = {0,0,0,0,0,0,0,0};
        int8_v i10 = {0,0,0,0,0,0,0,0};
        int8_v i11 = {0,0,0,0,0,0,0,0};

        union FragI8 { int4_v vec; uint4 u; };
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            FragI8 af0, af1, bf0, bf1;
            af0.u = *reinterpret_cast<const uint4*>(&s_a[buf][a_r0][ks]);
            af1.u = *reinterpret_cast<const uint4*>(&s_a[buf][a_r1][ks]);
            bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks]);
            bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks]);
            i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0.vec, true, bf0.vec, i00, false);
            i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0.vec, true, bf1.vec, i01, false);
            i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1.vec, true, bf0.vec, i10, false);
            i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1.vec, true, bf1.vec, i11, false);
        }

        // Apply Q4_G64 group scale ONCE per 64 weights!
        uint32_t grp = kt >> 6;
        float ws0 = (col0 < m) ? w_scales[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
        float ws1 = (col1 < m) ? w_scales[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            c00[j] = fmaf((float)i00[j], ws0, c00[j]);
            c10[j] = fmaf((float)i10[j], ws0, c10[j]);
            c01[j] = fmaf((float)i01[j], ws1, c01[j]);
            c11[j] = fmaf((float)i11[j], ws1, c11[j]);
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row0][ld_col]) = pa0;
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row1][ld_col]) = pa1;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_row0][ld_col]) = pb0;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t row0_base = block_m + wave_m * 32u + (lane >> 4);
    uint32_t row1_base = row0_base + 16u;

    if (col0 < m) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = row0_base + j * 2u;
            if (r0 < batch) y[(uint64_t)r0 * m + col0] = c00[j] * x_scales[r0];
            uint32_t r1 = row1_base + j * 2u;
            if (r1 < batch) y[(uint64_t)r1 * m + col0] = c10[j] * x_scales[r1];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = row0_base + j * 2u;
            if (r0 < batch) y[(uint64_t)r0 * m + col1] = c01[j] * x_scales[r0];
            uint32_t r1 = row1_base + j * 2u;
            if (r1 < batch) y[(uint64_t)r1 * m + col1] = c11[j] * x_scales[r1];
        }
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xFFFF0000u);
}

// Fast vectorized FP32 -> BF16 conversion (4 floats/thread, 128-bit reads, 64-bit writes).
extern "C" __global__ void f32_to_bf16_vec4(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t n
) {
    uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = i4 * 4u;
    if (idx + 3u < n) {
        float4 v = reinterpret_cast<const float4*>(src)[i4];
        reinterpret_cast<uint2*>(dst)[i4] = make_uint2(
            pack_bf16x2(v.x, v.y),
            pack_bf16x2(v.z, v.w)
        );
    } else {
        for (uint32_t i = idx; i < n && i < idx + 4u; ++i) {
            dst[i] = (uint16_t)(__float_as_uint(src[i]) >> 16);
        }
    }
}

// Ultra-fast Q4_G64 -> BF16 full-matrix dequantizer (8 weights/thread, coalesced uint4 stores).
// Grid: (((m * k / 8) + 255) / 256, 1, 1), Block: (256, 1, 1). Requires k % 64 == 0.
extern "C" __global__ void dequant_q4g64_to_bf16(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    uint16_t* __restrict__ dst_bf16,
    uint32_t m,
    uint32_t k
) {
    uint64_t g8 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total8 = ((uint64_t)m * k) >> 3;
    if (g8 >= total8) return;

    uint32_t p = reinterpret_cast<const uint32_t*>(w_qs)[g8];
    float sc = w_scales[g8 >> 3]; // 8 groups of 8 weights = 64 weights per scale!
    uint4 out = make_uint4(
        pack_bf16x2(((float)(p & 0xFu) - 8.0f) * sc, ((float)((p >> 4) & 0xFu) - 8.0f) * sc),
        pack_bf16x2(((float)((p >> 8) & 0xFu) - 8.0f) * sc, ((float)((p >> 12) & 0xFu) - 8.0f) * sc),
        pack_bf16x2(((float)((p >> 16) & 0xFu) - 8.0f) * sc, ((float)((p >> 20) & 0xFu) - 8.0f) * sc),
        pack_bf16x2(((float)((p >> 24) & 0xFu) - 8.0f) * sc, ((float)((p >> 28) & 0xFu) - 8.0f) * sc)
    );
    reinterpret_cast<uint4*>(dst_bf16)[g8] = out;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float half_wave_reduce_sum(float val) {
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float dot_q4x8_f4x2(uint32_t p, float4 x0, float4 x1) {
    float a0 = (float)(p & 0xFu) * x0.x;
    float a1 = (float)((p >> 4) & 0xFu) * x0.y;
    a0 = fmaf((float)((p >> 8)  & 0xFu), x0.z, a0);
    a1 = fmaf((float)((p >> 12) & 0xFu), x0.w, a1);
    a0 = fmaf((float)((p >> 16) & 0xFu), x1.x, a0);
    a1 = fmaf((float)((p >> 20) & 0xFu), x1.y, a1);
    a0 = fmaf((float)((p >> 24) & 0xFu), x1.z, a0);
    a1 = fmaf((float)((p >> 28) & 0xFu), x1.w, a1);
    float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    return fmaf(-8.0f, sx, a0 + a1);
}

__device__ __forceinline__ uint4 load_x_f32_to_bf16x8(
    const float* __restrict__ x,
    uint32_t row,
    uint32_t batch,
    uint32_t k,
    uint32_t col
) {
    if (row < batch && col < k) {
        const float4* p = reinterpret_cast<const float4*>(x + (uint64_t)row * k + col);
        float4 v0 = p[0];
        float4 v1 = p[1];
        return make_uint4(
            pack_bf16x2(v0.x, v0.y),
            pack_bf16x2(v0.z, v0.w),
            pack_bf16x2(v1.x, v1.y),
            pack_bf16x2(v1.z, v1.w)
        );
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint4 load_wq4_to_bf16x8(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    uint32_t row,
    uint32_t m,
    uint32_t k,
    uint32_t col
) {
    if (row < m) {
        uint32_t p = *reinterpret_cast<const uint32_t*>(
            w_qs + (uint64_t)row * (k >> 1) + (col >> 1)
        );
        float sc = w_scales[(uint64_t)row * (k >> 6) + (col >> 6)];
        float f0 = ((float)(p & 0xFu) - 8.0f) * sc;
        float f1 = ((float)((p >> 4) & 0xFu) - 8.0f) * sc;
        float f2 = ((float)((p >> 8) & 0xFu) - 8.0f) * sc;
        float f3 = ((float)((p >> 12) & 0xFu) - 8.0f) * sc;
        float f4 = ((float)((p >> 16) & 0xFu) - 8.0f) * sc;
        float f5 = ((float)((p >> 20) & 0xFu) - 8.0f) * sc;
        float f6 = ((float)((p >> 24) & 0xFu) - 8.0f) * sc;
        float f7 = ((float)((p >> 28) & 0xFu) - 8.0f) * sc;
        return make_uint4(
            pack_bf16x2(f0, f1),
            pack_bf16x2(f2, f3),
            pack_bf16x2(f4, f5),
            pack_bf16x2(f6, f7)
        );
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

// ============================================================================
// [1] RDNA 3.5 Hardware WMMA 16x16x16 Q4_G64 Prefill GEMM:
//     Y[B, M] = X[B, K] * dequant(W_q4[M, K])^T
// Block tile: 64 x 64 (B x M), K tile = 32, 256 threads (4x2 Wave32 grid).
// Double-buffered LDS = 20 KB (>=3 blocks/WGP residency on gfx1151).
// Requires K % 64 == 0 (all Qwen4-35B-A3B text linear dims satisfy K % 64 == 0).
// Grid: ((M + 63) / 64, (B + 63) / 64, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_gemm_q4g64_f32(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 16 rows of X each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols of W each

    uint32_t block_m = blockIdx.y * 64u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ uint16_t s_a[2][64][40];
    __shared__ uint16_t s_b[2][64][40];

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t ld_row = tid >> 2;         // 0..63
    uint32_t ld_col = (tid & 3u) << 3;  // 0, 8, 16, 24

    // Prologue: load kt = 0 into buffer 0
    {
        uint4 a0 = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, ld_col);
        uint4 b0 = load_wq4_to_bf16x8(w_qs, w_scales, block_n + ld_row, m, k, ld_col);
        *reinterpret_cast<uint4*>(&s_a[0][ld_row][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_b[0][ld_row][ld_col]) = b0;
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 32u) {
        uint32_t next_kt = kt + 32u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, next_kt + ld_col);
            pb = load_wq4_to_bf16x8(w_qs, w_scales, block_n + ld_row, m, k, next_kt + ld_col);
        }

        union Frag16 {
            short16 vec;
            uint4 u[2];
        };

        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 32u; k_sub += 16u) {
            Frag16 af0, bf0, bf1;
            const uint4* sa0 = reinterpret_cast<const uint4*>(&s_a[buf][a_r0][k_sub]);
            const uint4* sb0 = reinterpret_cast<const uint4*>(&s_b[buf][b_r0][k_sub]);
            const uint4* sb1 = reinterpret_cast<const uint4*>(&s_b[buf][b_r1][k_sub]);
            af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
            bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
            bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];

            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, c1);
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row][ld_col]) = pa;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_row][ld_col]) = pb;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t col0 = block_n + wave_n * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    uint32_t row_base = block_m + wave_m * 16u + (lane >> 4);

    if (col0 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col0] = c0[i];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col1] = c1[i];
        }
    }
}

// ============================================================================
// [2] RDNA 3.5 Hardware WMMA 16x16x16 BF16-Weight Prefill GEMM:
//     Y[B, M] = X_f32[B, K] * W_bf16[M, K]^T
// Grid: ((M + 63) / 64, (B + 63) / 64, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_gemm_bf16_f32in_f32out(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;

    uint32_t block_m = blockIdx.y * 64u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ uint16_t s_a[2][64][40];
    __shared__ uint16_t s_b[2][64][40];

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t ld_row = tid >> 2;
    uint32_t ld_col = (tid & 3u) << 3;

    auto load_w_bf16_u4 = [&](uint32_t row, uint32_t col) -> uint4 {
        if (row < m && col < k) {
            return *reinterpret_cast<const uint4*>(w_bf16 + (uint64_t)row * k + col);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    {
        uint4 a0 = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, ld_col);
        uint4 b0 = load_w_bf16_u4(block_n + ld_row, ld_col);
        *reinterpret_cast<uint4*>(&s_a[0][ld_row][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_b[0][ld_row][ld_col]) = b0;
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 32u) {
        uint32_t next_kt = kt + 32u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa = load_x_f32_to_bf16x8(x, block_m + ld_row, batch, k, next_kt + ld_col);
            pb = load_w_bf16_u4(block_n + ld_row, next_kt + ld_col);
        }

        union Frag16 {
            short16 vec;
            uint4 u[2];
        };

        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 32u; k_sub += 16u) {
            Frag16 af0, bf0, bf1;
            const uint4* sa0 = reinterpret_cast<const uint4*>(&s_a[buf][a_r0][k_sub]);
            const uint4* sb0 = reinterpret_cast<const uint4*>(&s_b[buf][b_r0][k_sub]);
            const uint4* sb1 = reinterpret_cast<const uint4*>(&s_b[buf][b_r1][k_sub]);
            af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
            bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
            bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];

            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, c1);
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_row][ld_col]) = pa;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_row][ld_col]) = pb;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t col0 = block_n + wave_n * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    uint32_t row_base = block_m + wave_m * 16u + (lane >> 4);

    if (col0 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col0] = c0[i];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r = row_base + i * 2u;
            if (r < batch) y[(uint64_t)r * m + col1] = c1[i];
        }
    }
}

// ============================================================================
// [3] Batch-2048 Grouped MoE: Expert Grouping (Zero-Atomic Shared-Memory Scan)
// Grid: (1, 1, 1), Block: (256, 1, 1). Requires batch * top_k <= 16384, num_experts <= 256.
// ============================================================================
extern "C" __global__ void moe_build_expert_groups_f32(
    const int32_t* __restrict__ topk_idx,   // [B, top_k]
    const float* __restrict__ topk_w,       // [B, top_k]
    uint32_t* __restrict__ exp_counts,      // [num_experts]
    uint32_t* __restrict__ exp_tokens,      // [num_experts, max_b]
    uint32_t* __restrict__ exp_slots,       // [num_experts, max_b]
    float* __restrict__ exp_weights,        // [num_experts, max_b]
    uint32_t batch,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t max_b
) {
    __shared__ int16_t s_idx[16384]; // 32 KB (supports up to Batch-2048 x top-8!)

    uint32_t tid = threadIdx.x;
    uint32_t total = batch * top_k;
    for (uint32_t i = tid; i < total; i += blockDim.x) {
        s_idx[i] = (int16_t)topk_idx[i];
    }
    __syncthreads();

    if (tid >= num_experts) return;
    int16_t e = (int16_t)tid;
    uint32_t cnt = 0u;
    uint32_t base = tid * max_b;
    for (uint32_t i = 0u; i < total; ++i) {
        if (s_idx[i] == e) {
            exp_tokens[base + cnt] = i / top_k;
            exp_slots[base + cnt] = i % top_k;
            exp_weights[base + cnt] = topk_w[i];
            cnt++;
        }
    }
    exp_counts[tid] = cnt;
}

// ============================================================================
// [4] Hardware INT8 WMMA (2x BF16 rate!) W4A8 Grouped MoE Gate+Up+SwiGLU for Q4_G64!
// Block tile: 64 tokens x 64 output cols, K tile = 64 (= 1 Q4_G64 group!), 256 threads.
// Wave grid: 4x2 (each wave computes 16x32 = 2x gate + 2x up = 4x WMMA per K=16!).
// 99%+ of experts at Batch-1024 finish in ONE SINGLE PASS over W_gate & W_up!
// Grid: ((inter_dim + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_gate_up_swiglu_i8_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ x_i8,        // [B, hidden]
    const float* __restrict__ x_scales,     // [B]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 16 tokens each (64 total)
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols each (64 total)
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= inter_dim) return;

    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;
    const uint8_t* wg_qs = w_qs + exp_q_off;
    const uint8_t* wu_qs = w_qs + exp_q_off + (uint64_t)inter_dim * row_q_bytes;
    const float* wg_sc = w_scales + exp_s_off;
    const float* wu_sc = w_scales + exp_s_off + (uint64_t)inter_dim * row_s_elems;
    uint32_t e_base = expert * max_b;

    __shared__ int8_t s_a[2][64][80];   // 10.24 KB (16-byte aligned)
    __shared__ int8_t s_bg[2][64][80];  // 10.24 KB
    __shared__ int8_t s_bu[2][64][80];  // 10.24 KB
    __shared__ uint32_t s_tk[64];
    __shared__ uint32_t s_sl[64];
    __shared__ float s_xsc[64];

    // 256 threads: 64 rows * 4 threads/row -> 16 bytes (uint4) each for s_a, s_bg, s_bu!
    uint32_t ld_r = tid >> 2;         // 0..63
    uint32_t ld_c = (tid & 3u) << 4;  // 0, 16, 32, 48
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    auto load_a16 = [&](uint32_t rem, uint32_t kt) -> uint4 {
        if (ld_r < rem) {
            return *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)s_tk[ld_r] * hidden + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_w16 = [&](const uint8_t* qs, uint32_t row, uint32_t kt) -> uint4 {
        if (row < inter_dim) {
            uint2 pk = *reinterpret_cast<const uint2*>(qs + (uint64_t)row * row_q_bytes + ((kt + ld_c) >> 1));
            return unpack_q4x16_to_i8x16(pk);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 64u) {
        uint32_t rem = cnt - t0;
        if (rem > 64u) rem = 64u;
        if (tid < rem) {
            uint32_t tk = exp_tokens[e_base + t0 + tid];
            s_tk[tid] = tk;
            s_sl[tid] = exp_slots[e_base + t0 + tid];
            s_xsc[tid] = x_scales[tk];
        }
        __syncthreads();

        float8 cg0 = {0,0,0,0,0,0,0,0}, cg1 = {0,0,0,0,0,0,0,0};
        float8 cu0 = {0,0,0,0,0,0,0,0}, cu1 = {0,0,0,0,0,0,0,0};

        {
            uint4 a = load_a16(rem, 0u);
            uint4 g = load_w16(wg_qs, block_n + ld_r, 0u);
            uint4 u = load_w16(wu_qs, block_n + ld_r, 0u);
            *reinterpret_cast<uint4*>(&s_a[0][ld_r][ld_c]) = a;
            *reinterpret_cast<uint4*>(&s_bg[0][ld_r][ld_c]) = g;
            *reinterpret_cast<uint4*>(&s_bu[0][ld_r][ld_c]) = u;
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < hidden; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;

            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            uint4 pg = make_uint4(0u, 0u, 0u, 0u);
            uint4 pu = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < hidden) {
                pa = load_a16(rem, next_kt);
                pg = load_w16(wg_qs, block_n + ld_r, next_kt);
                pu = load_w16(wu_qs, block_n + ld_r, next_kt);
            }

            int8_v ig0 = {0,0,0,0,0,0,0,0}, ig1 = {0,0,0,0,0,0,0,0};
            int8_v iu0 = {0,0,0,0,0,0,0,0}, iu1 = {0,0,0,0,0,0,0,0};
            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                FragI8 af, bfg0, bfg1, bfu0, bfu1;
                af.u   = *reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks]);
                bfg0.u = *reinterpret_cast<const uint4*>(&s_bg[buf][b_r0][ks]);
                bfg1.u = *reinterpret_cast<const uint4*>(&s_bg[buf][b_r1][ks]);
                bfu0.u = *reinterpret_cast<const uint4*>(&s_bu[buf][b_r0][ks]);
                bfu1.u = *reinterpret_cast<const uint4*>(&s_bu[buf][b_r1][ks]);
                ig0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfg0.vec, ig0, false);
                ig1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfg1.vec, ig1, false);
                iu0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfu0.vec, iu0, false);
                iu1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfu1.vec, iu1, false);
            }

            uint32_t grp = kt >> 6;
            float sg0 = (col0 < inter_dim) ? wg_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
            float sg1 = (col1 < inter_dim) ? wg_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
            float su0 = (col0 < inter_dim) ? wu_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
            float su1 = (col1 < inter_dim) ? wu_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                cg0[j] = fmaf((float)ig0[j], sg0, cg0[j]);
                cg1[j] = fmaf((float)ig1[j], sg1, cg1[j]);
                cu0[j] = fmaf((float)iu0[j], su0, cu0[j]);
                cu1[j] = fmaf((float)iu1[j], su1, cu1[j]);
            }

            if (next_kt < hidden) {
                *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r][ld_c]) = pa;
                *reinterpret_cast<uint4*>(&s_bg[next_buf][ld_r][ld_c]) = pg;
                *reinterpret_cast<uint4*>(&s_bu[next_buf][ld_r][ld_c]) = pu;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col0 < inter_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    float xs = s_xsc[r];
                    out_h[((uint64_t)s_tk[r] * top_k + s_sl[r]) * inter_dim + col0] =
                        silu_f32(cg0[j] * xs) * (cu0[j] * xs);
                }
            }
        }
        if (col1 < inter_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    float xs = s_xsc[r];
                    out_h[((uint64_t)s_tk[r] * top_k + s_sl[r]) * inter_dim + col1] =
                        silu_f32(cg1[j] * xs) * (cu1[j] * xs);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [5] Hardware INT8 WMMA (2x BF16 rate!) W4A8 Grouped MoE Down + Scatter-Add!
// Block tile: 64 tokens x 64 hidden rows, K tile = 64 (= 1 Q4_G64 group!), 256 threads.
// Wave grid: 4x2 (each wave computes 16x32 = 2x WMMA per K=16!).
// Double-buffered LDS = 20.48 KB (>=3 blocks/WGP residency on gfx1151!).
// Grid: ((hidden + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_down_accum_i8_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ h_i8,        // [B * top_k, inter_dim]
    const float* __restrict__ h_scales,     // [B * top_k]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out_y,              // [B, hidden] (pre-zeroed)
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1; // 0..3 -> 16 tokens each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols each
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= hidden) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    const uint8_t* wd_qs = w_qs + (uint64_t)expert * hidden * row_q_bytes;
    const float* wd_sc = w_scales + (uint64_t)expert * hidden * row_s_elems;
    uint32_t e_base = expert * max_b;

    __shared__ int8_t s_a[2][64][80];   // 10.24 KB (16-byte aligned)
    __shared__ int8_t s_b[2][64][80];   // 10.24 KB
    __shared__ uint32_t s_tk[64];
    __shared__ uint32_t s_row_h[64];
    __shared__ float s_rw_hs[64];

    uint32_t ld_r = tid >> 2;
    uint32_t ld_c = (tid & 3u) << 4;
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    auto load_h16 = [&](uint32_t rem, uint32_t kt) -> uint4 {
        if (ld_r < rem) {
            return *reinterpret_cast<const uint4*>(
                h_i8 + (uint64_t)s_row_h[ld_r] * inter_dim + kt + ld_c
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_w16 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < hidden) {
            uint2 pk = *reinterpret_cast<const uint2*>(wd_qs + (uint64_t)row * row_q_bytes + ((kt + ld_c) >> 1));
            return unpack_q4x16_to_i8x16(pk);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 64u) {
        uint32_t rem = cnt - t0;
        if (rem > 64u) rem = 64u;
        if (tid < rem) {
            uint32_t tk = exp_tokens[e_base + t0 + tid];
            uint32_t sl = exp_slots[e_base + t0 + tid];
            uint32_t rh = tk * top_k + sl;
            s_tk[tid] = tk;
            s_row_h[tid] = rh;
            s_rw_hs[tid] = exp_weights[e_base + t0 + tid] * h_scales[rh];
        }
        __syncthreads();

        float8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};

        {
            uint4 a = load_h16(rem, 0u);
            uint4 w = load_w16(block_n + ld_r, 0u);
            *reinterpret_cast<uint4*>(&s_a[0][ld_r][ld_c]) = a;
            *reinterpret_cast<uint4*>(&s_b[0][ld_r][ld_c]) = w;
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < inter_dim; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;

            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            uint4 pw = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < inter_dim) {
                pa = load_h16(rem, next_kt);
                pw = load_w16(block_n + ld_r, next_kt);
            }

            int8_v i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                FragI8 af, bf0, bf1;
                af.u  = *reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks]);
                bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks]);
                bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks]);
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf0.vec, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf1.vec, i1, false);
            }

            uint32_t grp = kt >> 6;
            float sw0 = (col0 < hidden) ? wd_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
            float sw1 = (col1 < hidden) ? wd_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                c0[j] = fmaf((float)i0[j], sw0, c0[j]);
                c1[j] = fmaf((float)i1[j], sw1, c1[j]);
            }

            if (next_kt < inter_dim) {
                *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r][ld_c]) = pa;
                *reinterpret_cast<uint4*>(&s_b[next_buf][ld_r][ld_c]) = pw;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col0 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    atomicAdd(&out_y[(uint64_t)s_tk[r] * hidden + col0], s_rw_hs[r] * c0[j]);
                }
            }
        }
        if (col1 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    atomicAdd(&out_y[(uint64_t)s_tk[r] * hidden + col1], s_rw_hs[r] * c1[j]);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [4] Hardware WMMA 16x16x16 Grouped MoE Gate+Up+SwiGLU for Q4_G64!
// Block tile: 32 tokens x 64 output cols, K tile = 32, 256 threads (2x4 Wave32 grid).
// 95%+ of experts at Batch-512 finish in ONE SINGLE PASS over W_gate & W_up!
// Grid: ((inter_dim + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_gate_up_swiglu_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,            // [B, hidden]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 2; // 0..1 -> 16 tokens each (32 total)
    uint32_t wave_n = wave & 3u; // 0..3 -> 16 cols each (64 total)
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= inter_dim) return;

    uint64_t row_q_bytes = hidden >> 1;
    uint64_t row_s_elems = hidden >> 6;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;
    const uint8_t* wg_qs = w_qs + exp_q_off;
    const uint8_t* wu_qs = w_qs + exp_q_off + (uint64_t)inter_dim * row_q_bytes;
    const float* wg_sc = w_scales + exp_s_off;
    const float* wu_sc = w_scales + exp_s_off + (uint64_t)inter_dim * row_s_elems;

    uint32_t e_base = expert * max_b;

    __shared__ uint16_t s_a[2][32][40];   // 5.12 KB
    __shared__ uint16_t s_bg[2][64][40];  // 10.24 KB
    __shared__ uint16_t s_bu[2][64][40];  // 10.24 KB
    __shared__ uint32_t s_tk[32];
    __shared__ uint32_t s_sl[32];

    // 256 threads:
    // - s_a[32][32]: 32 rows * 8 threads/row -> ld_ar = tid >> 3 (0..31), ld_ac = (tid & 7) << 2 (0..28, 4 floats)
    // - s_bg/s_bu[64][32]: 64 rows * 4 threads/row -> ld_br = tid >> 2 (0..63), ld_bc = (tid & 3) << 3 (0..24, 8 Q4s)
    uint32_t ld_ar = tid >> 3;
    uint32_t ld_ac = (tid & 7u) << 2;
    uint32_t ld_br = tid >> 2;
    uint32_t ld_bc = (tid & 3u) << 3;
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_row = wave_n * 16u + lane16;

    auto load_a4 = [&](uint32_t rem, uint32_t kt) -> uint2 {
        if (ld_ar < rem) {
            uint32_t tk = s_tk[ld_ar];
            float4 v = *reinterpret_cast<const float4*>(x + (uint64_t)tk * hidden + kt + ld_ac);
            return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
        }
        return make_uint2(0u, 0u);
    };

    auto load_w8 = [&](const uint8_t* qs, const float* sc_base, uint32_t row, uint32_t kt) -> uint4 {
        if (row < inter_dim) {
            uint32_t col0 = kt + ld_bc;
            uint32_t p = *reinterpret_cast<const uint32_t*>(qs + (uint64_t)row * row_q_bytes + (col0 >> 1));
            float sc = sc_base[(uint64_t)row * row_s_elems + (col0 >> 6)];
            return make_uint4(
                pack_bf16x2(((float)(p & 0xFu) - 8.0f) * sc, ((float)((p >> 4) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 8) & 0xFu) - 8.0f) * sc, ((float)((p >> 12) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 16) & 0xFu) - 8.0f) * sc, ((float)((p >> 20) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 24) & 0xFu) - 8.0f) * sc, ((float)((p >> 28) & 0xFu) - 8.0f) * sc)
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        uint32_t rem = cnt - t0;
        if (rem > 32u) rem = 32u;
        if (tid < rem) {
            s_tk[tid] = exp_tokens[e_base + t0 + tid];
            s_sl[tid] = exp_slots[e_base + t0 + tid];
        }
        __syncthreads();

        float8 cg = {0, 0, 0, 0, 0, 0, 0, 0};
        float8 cu = {0, 0, 0, 0, 0, 0, 0, 0};

        {
            uint2 a = load_a4(rem, 0u);
            uint4 g = load_w8(wg_qs, wg_sc, block_n + ld_br, 0u);
            uint4 u = load_w8(wu_qs, wu_sc, block_n + ld_br, 0u);
            *reinterpret_cast<uint2*>(&s_a[0][ld_ar][ld_ac]) = a;
            *reinterpret_cast<uint4*>(&s_bg[0][ld_br][ld_bc]) = g;
            *reinterpret_cast<uint4*>(&s_bu[0][ld_br][ld_bc]) = u;
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < hidden; kt += 32u) {
            uint32_t next_kt = kt + 32u;
            uint32_t next_buf = buf ^ 1u;

            uint2 pa = make_uint2(0u, 0u);
            uint4 pg = make_uint4(0u, 0u, 0u, 0u);
            uint4 pu = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < hidden) {
                pa = load_a4(rem, next_kt);
                pg = load_w8(wg_qs, wg_sc, block_n + ld_br, next_kt);
                pu = load_w8(wu_qs, wu_sc, block_n + ld_br, next_kt);
            }

            union Frag16 { short16 vec; uint4 u[2]; };
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 af, bfg, bfu;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks]);
                const uint4* sg = reinterpret_cast<const uint4*>(&s_bg[buf][b_row][ks]);
                const uint4* su = reinterpret_cast<const uint4*>(&s_bu[buf][b_row][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bfg.u[0] = sg[0]; bfg.u[1] = sg[1];
                bfu.u[0] = su[0]; bfu.u[1] = su[1];
                cg = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bfg.vec, cg);
                cu = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bfu.vec, cu);
            }

            if (next_kt < hidden) {
                *reinterpret_cast<uint2*>(&s_a[next_buf][ld_ar][ld_ac]) = pa;
                *reinterpret_cast<uint4*>(&s_bg[next_buf][ld_br][ld_bc]) = pg;
                *reinterpret_cast<uint4*>(&s_bu[next_buf][ld_br][ld_bc]) = pu;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t col = block_n + wave_n * 16u + lane16;
        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col < inter_dim) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t r = row_base + i * 2u;
                if (r < rem) {
                    uint32_t tk = s_tk[r];
                    uint32_t sl = s_sl[r];
                    out_h[((uint64_t)tk * top_k + sl) * inter_dim + col] = silu_f32(cg[i]) * cu[i];
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [5] Hardware WMMA 16x16x16 Grouped MoE Down + Weighted Scatter-Add for Q4_G64!
// Block tile: 32 tokens x 64 hidden rows, K tile = 32, 256 threads (2x4 Wave32 grid).
// Double-buffered LDS = 15.36 KB (>=3 blocks/WGP residency on gfx1151!).
// Grid: ((hidden + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_down_accum_q4g64(
    const uint8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const float* __restrict__ h,            // [B, top_k, inter_dim]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out_y,              // [B, hidden] (pre-zeroed)
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 2;
    uint32_t wave_n = wave & 3u;
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= hidden) return;

    uint64_t row_q_bytes = inter_dim >> 1;
    uint64_t row_s_elems = inter_dim >> 6;
    const uint8_t* wd_qs = w_qs + (uint64_t)expert * hidden * row_q_bytes;
    const float* wd_sc = w_scales + (uint64_t)expert * hidden * row_s_elems;
    uint32_t e_base = expert * max_b;

    __shared__ uint16_t s_a[2][32][40];   // 5.12 KB
    __shared__ uint16_t s_b[2][64][40];   // 10.24 KB
    __shared__ uint32_t s_tk[32];
    __shared__ uint32_t s_sl[32];
    __shared__ float s_rw[32];

    uint32_t ld_ar = tid >> 3;
    uint32_t ld_ac = (tid & 7u) << 2;
    uint32_t ld_br = tid >> 2;
    uint32_t ld_bc = (tid & 3u) << 3;
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_row = wave_n * 16u + lane16;

    auto load_h4 = [&](uint32_t rem, uint32_t kt) -> uint2 {
        if (ld_ar < rem) {
            uint32_t tk = s_tk[ld_ar];
            uint32_t sl = s_sl[ld_ar];
            float4 v = *reinterpret_cast<const float4*>(
                h + ((uint64_t)tk * top_k + sl) * inter_dim + kt + ld_ac
            );
            return make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
        }
        return make_uint2(0u, 0u);
    };

    auto load_w8 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < hidden) {
            uint32_t col0 = kt + ld_bc;
            uint32_t p = *reinterpret_cast<const uint32_t*>(wd_qs + (uint64_t)row * row_q_bytes + (col0 >> 1));
            float sc = wd_sc[(uint64_t)row * row_s_elems + (col0 >> 6)];
            return make_uint4(
                pack_bf16x2(((float)(p & 0xFu) - 8.0f) * sc, ((float)((p >> 4) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 8) & 0xFu) - 8.0f) * sc, ((float)((p >> 12) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 16) & 0xFu) - 8.0f) * sc, ((float)((p >> 20) & 0xFu) - 8.0f) * sc),
                pack_bf16x2(((float)((p >> 24) & 0xFu) - 8.0f) * sc, ((float)((p >> 28) & 0xFu) - 8.0f) * sc)
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        uint32_t rem = cnt - t0;
        if (rem > 32u) rem = 32u;
        if (tid < rem) {
            s_tk[tid] = exp_tokens[e_base + t0 + tid];
            s_sl[tid] = exp_slots[e_base + t0 + tid];
            s_rw[tid] = exp_weights[e_base + t0 + tid];
        }
        __syncthreads();

        float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};

        {
            uint2 a = load_h4(rem, 0u);
            uint4 w = load_w8(block_n + ld_br, 0u);
            *reinterpret_cast<uint2*>(&s_a[0][ld_ar][ld_ac]) = a;
            *reinterpret_cast<uint4*>(&s_b[0][ld_br][ld_bc]) = w;
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < inter_dim; kt += 32u) {
            uint32_t next_kt = kt + 32u;
            uint32_t next_buf = buf ^ 1u;

            uint2 pa = make_uint2(0u, 0u);
            uint4 pw = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < inter_dim) {
                pa = load_h4(rem, next_kt);
                pw = load_w8(block_n + ld_br, next_kt);
            }

            union Frag16 { short16 vec; uint4 u[2]; };
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_b[buf][b_row][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, c0);
            }

            if (next_kt < inter_dim) {
                *reinterpret_cast<uint2*>(&s_a[next_buf][ld_ar][ld_ac]) = pa;
                *reinterpret_cast<uint4*>(&s_b[next_buf][ld_br][ld_bc]) = pw;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t col = block_n + wave_n * 16u + lane16;
        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col < hidden) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t r = row_base + i * 2u;
                if (r < rem) {
                    atomicAdd(&out_y[(uint64_t)s_tk[r] * hidden + col], s_rw[r] * c0[i]);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [6] High-Occupancy 128-thread Batch-B Gated DeltaNet + Sigmoid-Gated RMSNorm
// Keeps 64 KB state_s hot in L2 across all B tokens (up to B=64)!
// Grid: (num_v_heads, 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ void gated_deltanet_rmsnorm_batch128_f32(
    const float* __restrict__ mixed_qkv,   // [B, 2*key_dim + val_dim]
    const float* __restrict__ decay_all,   // [B, num_v_heads]
    const float* __restrict__ beta_all,    // [B, num_v_heads]
    const float* __restrict__ gate_z,      // [B, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ out_normed,        // [B, num_v_heads, 128]
    uint32_t batch,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t j = threadIdx.x; // 0..127
    uint32_t lane = j & 31u;
    uint32_t wave = j >> 5;
    if (vh >= num_v_heads || num_k_heads == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wq[4];
    __shared__ float s_wk[4];

    float* s_head = state_s + (uint64_t)vh * 128u * 128u;
    float nw = bf16_to_f32(norm_w[j]);
    float q_scale = rsqrtf(128.0f);

    for (uint32_t b = 0u; b < batch; ++b) {
        const float* qkv_b = mixed_qkv + (uint64_t)b * qkv_stride;
        float qv = qkv_b[(uint64_t)kh * 128u + j];
        float kv = qkv_b[key_dim + (uint64_t)kh * 128u + j];

        float rq = wave_reduce_sum(qv * qv);
        float rk = wave_reduce_sum(kv * kv);
        if (lane == 0u) { s_wq[wave] = rq; s_wk[wave] = rk; }
        __syncthreads();

        s_q[j] = qv * rsqrtf(s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3] + eps) * q_scale;
        s_k[j] = kv * rsqrtf(s_wk[0] + s_wk[1] + s_wk[2] + s_wk[3] + eps);
        __syncthreads();

        float decay = decay_all[(uint64_t)b * num_v_heads + vh];
        float beta  = beta_all[(uint64_t)b * num_v_heads + vh];
        float vj    = qkv_b[key_dim * 2u + (uint64_t)vh * 128u + j];

        float vp = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0u; i < 128u; ++i) {
            vp = fmaf(s_head[i * 128u + j] * decay, s_k[i], vp);
        }
        float delta = beta * (vj - vp);

        float out_j = 0.0f;
        #pragma unroll 4
        for (uint32_t i = 0u; i < 128u; ++i) {
            uint32_t idx = i * 128u + j;
            float sn = fmaf(s_k[i], delta, s_head[idx] * decay);
            s_head[idx] = sn;
            out_j = fmaf(sn, s_q[i], out_j);
        }

        float sq = wave_reduce_sum(out_j * out_j);
        if (lane == 0u) s_wq[wave] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_wq[0] + s_wq[1] + s_wq[2] + s_wq[3]) * (1.0f / 128.0f) + eps);
        float zj = gate_z[(uint64_t)b * val_dim + (uint64_t)vh * 128u + j];
        out_normed[(uint64_t)b * val_dim + (uint64_t)vh * 128u + j] =
            out_j * inv_rms * nw * sigmoid_f32(zj);
        __syncthreads();
    }
}

// ============================================================================
// [7] Epilogue helpers for Batch-64 WMMA HC & Shared Expert
// ============================================================================
extern "C" __global__ void hc_gated_mean_batch_f32(
    const float* __restrict__ h_norm,    // [B, hc_count, hidden]
    const float* __restrict__ up_logits, // [B, hc_count, hidden]
    float* __restrict__ mixed_out,       // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= hidden || b >= batch) return;
    uint64_t base = (uint64_t)b * hc_count * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint64_t idx = base + (uint64_t)s * hidden + d;
        acc = fmaf(sigmoid_f32(up_logits[idx]), h_norm[idx], acc);
    }
    mixed_out[(uint64_t)b * hidden + d] = acc / (float)hc_count;
}

extern "C" __global__ void swiglu_mul_batch_f32(
    float* __restrict__ gate,      // [N] -> silu(gate) * up
    const float* __restrict__ up,  // [N]
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }
}

extern "C" __global__ void add_gated_residual_batch_f32(
    float* __restrict__ dst,               // [B, hidden]
    const float* __restrict__ src,         // [B, hidden]
    const float* __restrict__ gate_scalar, // [B]
    uint32_t batch,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (d >= hidden || b >= batch) return;
    float g = sigmoid_f32(gate_scalar[b]);
    uint64_t idx = (uint64_t)b * hidden + d;
    dst[idx] = fmaf(g, src[idx], dst[idx]);
}

extern "C" __global__ void zero_f32(float* __restrict__ dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// ============================================================================
// [8] Chunkwise Parallel Gated DeltaNet (chunk_size = 32, WY/UT + RDNA 3.5 WMMA!)
// Exact mathematical equivalence to sequential Gated DeltaNet, reducing state_s
// global/L2 traffic by 48x and executing W*S, Q*S, K*K^T, Q*K^T, K^T*U on WMMA!
// Grid: (num_v_heads, 1, 1), Block: (256, 1, 1) (8 Wave32).
// ============================================================================
extern "C" __global__ void gated_deltanet_chunk32_wmma_f32(
    const float* __restrict__ mixed_qkv,   // [B, 2*key_dim + val_dim]
    const float* __restrict__ decay_all,   // [B, num_v_heads]
    const float* __restrict__ beta_all,    // [B, num_v_heads]
    const float* __restrict__ gate_z,      // [B, num_v_heads, 128]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ state_s,           // [num_v_heads, 128, 128]
    float* __restrict__ out_normed,        // [B, num_v_heads, 128]
    uint32_t batch,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    float eps
) {
    uint32_t vh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5; // 0..7
    if (vh >= num_v_heads || num_k_heads == 0u || batch == 0u) return;

    uint32_t kh = vh / (num_v_heads / num_k_heads);
    uint64_t key_dim = (uint64_t)num_k_heads * 128u;
    uint64_t val_dim = (uint64_t)num_v_heads * 128u;
    uint64_t qkv_stride = key_dim * 2u + val_dim;
    float* s_head = state_s + (uint64_t)vh * 128u * 128u;
    float q_scale = rsqrtf(128.0f);

    // Total LDS: ~52.5 KB (< 64 KB/block on gfx1151)
    __shared__ uint16_t s_q[32][136];    // 8.7 KB
    __shared__ uint16_t s_k[32][136];    // 8.7 KB
    __shared__ uint16_t s_w[32][136];    // 8.7 KB (also reused for V_scaled, O_inter, O)
    __shared__ uint16_t s_u[32][136];    // 8.7 KB (U -> U_new)
    __shared__ uint16_t s_st[128][40];   // 10.2 KB (S^T tile [128, 16] or transposed [128, 32])
    __shared__ uint16_t s_t16[32][40];   // 2.56 KB (BF16 T or M for WMMA!)
    __shared__ float    s_t[32][36];     // 4.6 KB (A -> T = (I+A)^-1 -> M = causal QK^T)
    __shared__ float    s_gamma[32];     // cumulative log(decay)
    __shared__ float    s_exp_g[32];     // exp(gamma[t])
    __shared__ float    s_bexp[32];      // beta[t] * exp(gamma[t])
    __shared__ float    s_dec_t[32];     // exp(gamma[len-1] - gamma[t])
    __shared__ float    s_beta[32];
    __shared__ float    s_arow[32];
    __shared__ float    s_nw[128];

    if (tid < 128u) s_nw[tid] = bf16_to_f32(norm_w[tid]);
    __syncthreads();

    union Frag16 { short16 vec; uint4 u[2]; };
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1

    for (uint32_t c0 = 0u; c0 < batch; c0 += 32u) {
        uint32_t len = batch - c0;
        if (len > 32u) len = 32u;

        // --------------------------------------------------------------------
        // Step A: Load & L2-normalize Q, K; load beta*V into s_w; compute gamma
        // --------------------------------------------------------------------
        if (tid == 0u) {
            float g_acc = 0.0f;
            for (uint32_t t = 0u; t < 32u; ++t) {
                if (t < len) {
                    float dec = decay_all[(uint64_t)(c0 + t) * num_v_heads + vh];
                    float bt = beta_all[(uint64_t)(c0 + t) * num_v_heads + vh];
                    g_acc += logf(fmaxf(dec, 1e-30f));
                    float eg = expf(g_acc);
                    s_gamma[t] = g_acc;
                    s_exp_g[t] = eg;
                    s_beta[t] = bt;
                    s_bexp[t] = bt * eg;
                } else {
                    s_gamma[t] = g_acc;
                    s_exp_g[t] = 0.0f;
                    s_beta[t] = 0.0f;
                    s_bexp[t] = 0.0f;
                }
            }
        }
        __syncthreads();

        for (uint32_t t = wave; t < 32u; t += 8u) {
            if (t < len) {
                const float* qkv_t = mixed_qkv + (uint64_t)(c0 + t) * qkv_stride;
                const float4* q4p = reinterpret_cast<const float4*>(qkv_t + (uint64_t)kh * 128u);
                const float4* k4p = reinterpret_cast<const float4*>(qkv_t + key_dim + (uint64_t)kh * 128u);
                const float4* v4p = reinterpret_cast<const float4*>(qkv_t + key_dim * 2u + (uint64_t)vh * 128u);
                float4 qv = q4p[lane];
                float4 kv = k4p[lane];
                float4 vv = v4p[lane];

                float qsq = wave_reduce_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
                float ksq = wave_reduce_sum(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w);
                float iq = rsqrtf(qsq + eps) * q_scale;
                float ik = rsqrtf(ksq + eps);
                float bt = s_beta[t];

                uint32_t d = lane * 4u;
                *reinterpret_cast<uint2*>(&s_q[t][d]) = make_uint2(
                    pack_bf16x2(qv.x * iq, qv.y * iq), pack_bf16x2(qv.z * iq, qv.w * iq)
                );
                *reinterpret_cast<uint2*>(&s_k[t][d]) = make_uint2(
                    pack_bf16x2(kv.x * ik, kv.y * ik), pack_bf16x2(kv.z * ik, kv.w * ik)
                );
                *reinterpret_cast<uint2*>(&s_w[t][d]) = make_uint2(
                    pack_bf16x2(vv.x * bt, vv.y * bt), pack_bf16x2(vv.z * bt, vv.w * bt)
                );
            } else {
                uint32_t d = lane * 4u;
                *reinterpret_cast<uint2*>(&s_q[t][d]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_k[t][d]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_w[t][d]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step B: A[i,j] = beta[i]*exp(gamma[i]-gamma[j])*(K_i . K_j) via WMMA,
        //         then T = (I + A)^-1 in-place in s_t[32][36]
        // --------------------------------------------------------------------
        if (wave < 4u) {
            uint32_t wm = wave >> 1; // 0..1
            uint32_t wn = wave & 1u; // 0..1
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb = wn * 16u + lane16;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_k[ra][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[rb][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            uint32_t col = wn * 16u + lane16;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                float val = 0.0f;
                if (row == col) {
                    val = 1.0f;
                } else if (row > col && row < len) {
                    val = s_beta[row] * expf(s_gamma[row] - s_gamma[col]) * acc[k];
                }
                s_t[row][col] = val;
            }
        }
        __syncthreads();

        // Exact forward substitution in Wave 0 via Wave32 register shuffle (zero LDS WAR/RAW hazard!)
        if (wave == 0u) {
            for (uint32_t i = 1u; i < len; ++i) {
                float ai_lane = s_t[i][lane];
                float sum = 0.0f;
                for (uint32_t r = 0u; r < i; ++r) {
                    float a_ir = __shfl(ai_lane, r, 32);
                    if (lane <= r && lane < i) {
                        sum = fmaf(-a_ir, s_t[r][lane], sum);
                    }
                }
                if (lane < i) {
                    s_t[i][lane] = sum;
                }
            }
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step C: U = T * (beta * V) -> s_u;  W = T * (beta * exp(gamma) * K) -> s_w
        // 100% Hardware BF16 WMMA (replaces two scalar triangular loops + 4096 expf calls!)
        // --------------------------------------------------------------------
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            uint32_t r = idx >> 5;
            uint32_t c = idx & 31u;
            s_t16[r][c] = (c <= r && r < len) ? f32_to_bf16_rn(s_t[r][c]) : 0u;
        }
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            uint32_t t = idx >> 7;
            uint32_t d = idx & 127u;
            s_st[d][t] = s_w[t][d];
        }
        __syncthreads();
        {
            uint32_t wm = wave >> 2;  // 0..1
            uint32_t wn = wave & 3u;  // 0..3
            float8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb0 = wn * 32u + lane16;
            uint32_t rb1 = rb0 + 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 tf, vf0, vf1;
                const uint4* stp = reinterpret_cast<const uint4*>(&s_t16[ra][ks]);
                const uint4* sv0 = reinterpret_cast<const uint4*>(&s_st[rb0][ks]);
                const uint4* sv1 = reinterpret_cast<const uint4*>(&s_st[rb1][ks]);
                tf.u[0] = stp[0]; tf.u[1] = stp[1];
                vf0.u[0] = sv0[0]; vf0.u[1] = sv0[1];
                vf1.u[0] = sv1[0]; vf1.u[1] = sv1[1];
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(tf.vec, vf0.vec, u0);
                u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(tf.vec, vf1.vec, u1);
            }
            uint32_t col0 = wn * 32u + lane16;
            uint32_t col1 = col0 + 16u;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                s_u[row][col0] = f32_to_bf16_rn(u0[k]);
                s_u[row][col1] = f32_to_bf16_rn(u1[k]);
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            uint32_t t = idx >> 7;
            uint32_t d = idx & 127u;
            s_st[d][t] = f32_to_bf16_rn(s_bexp[t] * bf16_to_f32(s_k[t][d]));
        }
        __syncthreads();
        {
            uint32_t wm = wave >> 2;
            uint32_t wn = wave & 3u;
            float8 w0 = {0,0,0,0,0,0,0,0}, w1 = {0,0,0,0,0,0,0,0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb0 = wn * 32u + lane16;
            uint32_t rb1 = rb0 + 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 tf, kf0, kf1;
                const uint4* stp = reinterpret_cast<const uint4*>(&s_t16[ra][ks]);
                const uint4* sk0 = reinterpret_cast<const uint4*>(&s_st[rb0][ks]);
                const uint4* sk1 = reinterpret_cast<const uint4*>(&s_st[rb1][ks]);
                tf.u[0] = stp[0]; tf.u[1] = stp[1];
                kf0.u[0] = sk0[0]; kf0.u[1] = sk0[1];
                kf1.u[0] = sk1[0]; kf1.u[1] = sk1[1];
                w0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(tf.vec, kf0.vec, w0);
                w1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(tf.vec, kf1.vec, w1);
            }
            uint32_t col0 = wn * 32u + lane16;
            uint32_t col1 = col0 + 16u;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                s_w[row][col0] = f32_to_bf16_rn(w0[k]);
                s_w[row][col1] = f32_to_bf16_rn(w1[k]);
            }
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step D: Compute WS = W * S_prev and QS = Q * S_prev in ONE pass over S_prev!
        // 8 waves = 2x4 grid: wave_m (0..1) -> 16 tokens, wave_n (0..3) -> 32 V-cols (2 WMMA)
        // --------------------------------------------------------------------
        {
            uint32_t wm = wave >> 2;  // 0..1
            uint32_t wn = wave & 3u;  // 0..3
            float8 ws0 = {0,0,0,0,0,0,0,0}, ws1 = {0,0,0,0,0,0,0,0};
            float8 qs0 = {0,0,0,0,0,0,0,0}, qs1 = {0,0,0,0,0,0,0,0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb0 = wn * 32u + lane16;
            uint32_t rb1 = rb0 + 16u;

            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                // 256 threads load 16 rows x 128 cols of S_prev -> transpose into s_st[128][16]
                uint32_t sr = tid >> 4;        // 0..15
                uint32_t sc = (tid & 15u) << 3; // 0, 8, ..., 120
                const float4* sp = reinterpret_cast<const float4*>(s_head + (uint64_t)(ks + sr) * 128u + sc);
                float4 v0 = sp[0], v1 = sp[1];
                s_st[sc + 0u][sr] = f32_to_bf16_rn(v0.x);
                s_st[sc + 1u][sr] = f32_to_bf16_rn(v0.y);
                s_st[sc + 2u][sr] = f32_to_bf16_rn(v0.z);
                s_st[sc + 3u][sr] = f32_to_bf16_rn(v0.w);
                s_st[sc + 4u][sr] = f32_to_bf16_rn(v1.x);
                s_st[sc + 5u][sr] = f32_to_bf16_rn(v1.y);
                s_st[sc + 6u][sr] = f32_to_bf16_rn(v1.z);
                s_st[sc + 7u][sr] = f32_to_bf16_rn(v1.w);
                __syncthreads();

                Frag16 wf, qf, sf0, sf1;
                const uint4* swp = reinterpret_cast<const uint4*>(&s_w[ra][ks]);
                const uint4* sqp = reinterpret_cast<const uint4*>(&s_q[ra][ks]);
                const uint4* ssp0 = reinterpret_cast<const uint4*>(&s_st[rb0][0]);
                const uint4* ssp1 = reinterpret_cast<const uint4*>(&s_st[rb1][0]);
                wf.u[0] = swp[0]; wf.u[1] = swp[1];
                qf.u[0] = sqp[0]; qf.u[1] = sqp[1];
                sf0.u[0] = ssp0[0]; sf0.u[1] = ssp0[1];
                sf1.u[0] = ssp1[0]; sf1.u[1] = ssp1[1];

                ws0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wf.vec, sf0.vec, ws0);
                ws1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wf.vec, sf1.vec, ws1);
                qs0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf.vec, sf0.vec, qs0);
                qs1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf.vec, sf1.vec, qs1);
                __syncthreads();
            }

            // Write U_new = U - WS into s_u, and O_inter = exp(gamma) * QS into s_w!
            uint32_t col0 = wn * 32u + lane16;
            uint32_t col1 = col0 + 16u;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                float eg = s_exp_g[row];
                float un0 = (row < len) ? (bf16_to_f32(s_u[row][col0]) - ws0[k]) : 0.0f;
                float un1 = (row < len) ? (bf16_to_f32(s_u[row][col1]) - ws1[k]) : 0.0f;
                s_u[row][col0] = f32_to_bf16_rn(un0);
                s_u[row][col1] = f32_to_bf16_rn(un1);
                s_w[row][col0] = f32_to_bf16_rn(eg * qs0[k]);
                s_w[row][col1] = f32_to_bf16_rn(eg * qs1[k]);
            }
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step E: M[i,j] = (i>=j) * exp(gamma[i]-gamma[j]) * (Q_i . K_j) via WMMA,
        //         then O = O_inter + M * U_new + Fused Sigmoid-Gated RMSNorm!
        // --------------------------------------------------------------------
        if (wave < 4u) {
            uint32_t wm = wave >> 1;
            uint32_t wn = wave & 1u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb = wn * 16u + lane16;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[ra][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[rb][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            uint32_t col = wn * 16u + lane16;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                s_t[row][col] = (row >= col && row < len)
                    ? (expf(s_gamma[row] - s_gamma[col]) * acc[k])
                    : 0.0f;
            }
        }
        __syncthreads();

        // Compute O = O_inter + M * U_new via Hardware BF16 WMMA, then Fused Sigmoid-Gated RMSNorm!
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            uint32_t r = idx >> 5;
            uint32_t c = idx & 31u;
            s_t16[r][c] = (c <= r && r < len) ? f32_to_bf16_rn(s_t[r][c]) : 0u;
        }
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            uint32_t t = idx >> 7;
            uint32_t d = idx & 127u;
            s_st[d][t] = s_u[t][d];
        }
        __syncthreads();
        {
            uint32_t wm = wave >> 2;
            uint32_t wn = wave & 3u;
            float8 m0 = {0,0,0,0,0,0,0,0}, m1 = {0,0,0,0,0,0,0,0};
            uint32_t ra = wm * 16u + lane16;
            uint32_t rb0 = wn * 32u + lane16;
            uint32_t rb1 = rb0 + 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 mf, uf0, uf1;
                const uint4* smp = reinterpret_cast<const uint4*>(&s_t16[ra][ks]);
                const uint4* su0 = reinterpret_cast<const uint4*>(&s_st[rb0][ks]);
                const uint4* su1 = reinterpret_cast<const uint4*>(&s_st[rb1][ks]);
                mf.u[0] = smp[0]; mf.u[1] = smp[1];
                uf0.u[0] = su0[0]; uf0.u[1] = su0[1];
                uf1.u[0] = su1[0]; uf1.u[1] = su1[1];
                m0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(mf.vec, uf0.vec, m0);
                m1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(mf.vec, uf1.vec, m1);
            }
            uint32_t col0 = wn * 32u + lane16;
            uint32_t col1 = col0 + 16u;
            uint32_t rbase = wm * 16u + row_off;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t row = rbase + k * 2u;
                s_w[row][col0] = f32_to_bf16_rn(bf16_to_f32(s_w[row][col0]) + m0[k]);
                s_w[row][col1] = f32_to_bf16_rn(bf16_to_f32(s_w[row][col1]) + m1[k]);
            }
        }
        __syncthreads();

        for (uint32_t t = wave; t < len; t += 8u) {
            uint32_t d = lane * 4u;
            float o0 = bf16_to_f32(s_w[t][d + 0u]);
            float o1 = bf16_to_f32(s_w[t][d + 1u]);
            float o2 = bf16_to_f32(s_w[t][d + 2u]);
            float o3 = bf16_to_f32(s_w[t][d + 3u]);
            float sq = wave_reduce_sum(o0*o0 + o1*o1 + o2*o2 + o3*o3);
            float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
            const float4* z4p = reinterpret_cast<const float4*>(
                gate_z + (uint64_t)(c0 + t) * val_dim + (uint64_t)vh * 128u
            );
            float4 zv = z4p[lane];
            float4 out4;
            out4.x = o0 * inv_rms * s_nw[d + 0u] * sigmoid_f32(zv.x);
            out4.y = o1 * inv_rms * s_nw[d + 1u] * sigmoid_f32(zv.y);
            out4.z = o2 * inv_rms * s_nw[d + 2u] * sigmoid_f32(zv.z);
            out4.w = o3 * inv_rms * s_nw[d + 3u] * sigmoid_f32(zv.w);
            float4* op = reinterpret_cast<float4*>(
                out_normed + (uint64_t)(c0 + t) * val_dim + (uint64_t)vh * 128u
            );
            op[lane] = out4;
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step F: Update state_s[128, 128] ONCE for the entire 32-token chunk via WMMA!
        //   S_next = exp(gamma[len-1]) * S_prev + K_decayed^T * U_new
        // --------------------------------------------------------------------
        float g_end = s_gamma[len - 1u];
        float dec_end = s_exp_g[len - 1u];
        if (tid < 32u) {
            s_dec_t[tid] = (tid < len) ? expf(g_end - s_gamma[tid]) : 0.0f;
        }
        __syncthreads();

        // Transpose K_decayed[32, 128] into s_st[128][40] (128 rows x 32 cols)
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            uint32_t t = idx >> 7;       // 0..31
            uint32_t d = idx & 127u;     // 0..127
            float val = s_dec_t[t] * bf16_to_f32(s_k[t][d]);
            s_st[d][t] = f32_to_bf16_rn(val);
        }
        // Transpose U_new[32, 128] into s_q_flat (cast s_q[0]..s_w[31] or 2 halves of 64 cols into s_q!)
        // s_q has 32*136 = 4352 uint16_t >= 64*40 = 2560 uint16_t!
        uint16_t (*s_ut)[40] = reinterpret_cast<uint16_t (*)[40]>(&s_q[0][0]);

        for (uint32_t n_half = 0u; n_half < 2u; ++n_half) {
            uint32_t col_base = n_half * 64u;
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                uint32_t t = idx >> 6;   // 0..31
                uint32_t c = idx & 63u;  // 0..63
                s_ut[c][t] = (t < len) ? s_u[t][col_base + c] : (uint16_t)0u;
            }
            __syncthreads();

            // 8 waves = 4x2 grid over [128 rows of S] x [64 cols of S]:
            // wave_m (0..3) -> 32 rows (2 WMMA), wave_n (0..1) -> 32 cols (2 WMMA)
            uint32_t wm = wave >> 1; // 0..3
            uint32_t wn = wave & 1u; // 0..1
            float8 d00 = {0,0,0,0,0,0,0,0}, d01 = {0,0,0,0,0,0,0,0};
            float8 d10 = {0,0,0,0,0,0,0,0}, d11 = {0,0,0,0,0,0,0,0};
            uint32_t ra0 = wm * 32u + lane16, ra1 = ra0 + 16u;
            uint32_t rb0 = wn * 32u + lane16, rb1 = rb0 + 16u;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                Frag16 af0, af1, bf0, bf1;
                const uint4* sa0 = reinterpret_cast<const uint4*>(&s_st[ra0][ks]);
                const uint4* sa1 = reinterpret_cast<const uint4*>(&s_st[ra1][ks]);
                const uint4* sb0 = reinterpret_cast<const uint4*>(&s_ut[rb0][ks]);
                const uint4* sb1 = reinterpret_cast<const uint4*>(&s_ut[rb1][ks]);
                af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
                af1.u[0] = sa1[0]; af1.u[1] = sa1[1];
                bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
                bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];
                d00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, d00);
                d01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, d01);
                d10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1.vec, bf0.vec, d10);
                d11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1.vec, bf1.vec, d11);
            }

            uint32_t c0_g = col_base + wn * 32u + lane16;
            uint32_t c1_g = c0_g + 16u;
            uint32_t r0_b = wm * 32u + row_off;
            uint32_t r1_b = r0_b + 16u;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t r0 = r0_b + k * 2u;
                uint32_t r1 = r1_b + k * 2u;
                s_head[r0 * 128u + c0_g] = fmaf(dec_end, s_head[r0 * 128u + c0_g], d00[k]);
                s_head[r0 * 128u + c1_g] = fmaf(dec_end, s_head[r0 * 128u + c1_g], d01[k]);
                s_head[r1 * 128u + c0_g] = fmaf(dec_end, s_head[r1 * 128u + c0_g], d10[k]);
                s_head[r1 * 128u + c1_g] = fmaf(dec_end, s_head[r1 * 128u + c1_g], d11[k]);
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float wave_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 32));
    val = fmaxf(val, __shfl_xor(val, 8, 32));
    val = fmaxf(val, __shfl_xor(val, 4, 32));
    val = fmaxf(val, __shfl_xor(val, 2, 32));
    val = fmaxf(val, __shfl_xor(val, 1, 32));
    return val;
}

// ============================================================================
// [9] Hardware WMMA FlashAttention-2 for Causal GQA Prefill (head_dim == 256)!
// Block tile: Br = 16 query tokens, Bc = 32 KV tokens, 256 threads (8 Wave32).
// Q*K^T and P*V both run on RDNA 3.5 Hardware WMMA 16x16x16 with online softmax.
// Grid: (num_q_heads, (batch + 15) / 16, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void gqa_flash_attn_prefill_wmma_f32(
    const float* __restrict__ q,          // [B, num_q_heads, 256]
    const uint16_t* __restrict__ k_cache, // [max_seq, num_kv_heads, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_seq, num_kv_heads, 256] BF16
    float* __restrict__ out,              // [B, num_q_heads, 256]
    uint32_t base_kv_pos,
    uint32_t batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    float attn_scale
) {
    uint32_t qh = blockIdx.x;
    uint32_t q_block = blockIdx.y * 16u;
    if (qh >= num_q_heads || q_block >= batch || num_kv_heads == 0u) return;

    uint32_t q_rem = batch - q_block;
    if (q_rem > 16u) q_rem = 16u;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5; // 0..7
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1

    uint32_t kvh = qh / (num_q_heads / num_kv_heads);
    uint64_t q_stride = (uint64_t)num_q_heads * 256u;
    uint64_t kv_stride = (uint64_t)num_kv_heads * 256u;

    // Total LDS: ~49.6 KB (< 64 KB/block on gfx1151)
    __shared__ uint16_t s_q[16][264];    // 8.45 KB
    __shared__ uint16_t s_k[32][264];    // 16.90 KB
    __shared__ uint16_t s_vt[256][40];   // 20.48 KB (V transposed: [256, 32])
    __shared__ uint16_t s_p[16][40];     // 1.28 KB
    __shared__ float    s_sc[16][36];    // 2.30 KB
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_alpha[16];

    // Load Q[16, 256] into s_q ONCE
    for (uint32_t idx = tid; idx < 16u * 64u; idx += 256u) {
        uint32_t r = idx >> 6;          // 0..15
        uint32_t c4 = idx & 63u;        // 0..63 (4 floats each)
        uint32_t col = c4 * 4u;
        if (r < q_rem) {
            float4 v = *reinterpret_cast<const float4*>(
                q + (uint64_t)(q_block + r) * q_stride + (uint64_t)qh * 256u + col
            );
            *reinterpret_cast<uint2*>(&s_q[r][col]) = make_uint2(
                pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w)
            );
        } else {
            *reinterpret_cast<uint2*>(&s_q[r][col]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 16u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Each of the 8 waves owns 32 output dims of O[16, 256] (2x 16x16 WMMA tiles)
    float8 o0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 o1 = {0, 0, 0, 0, 0, 0, 0, 0};

    union Frag16 { short16 vec; uint4 u[2]; };

    uint32_t max_kv_len = base_kv_pos + q_block + q_rem;
    for (uint32_t kv0 = 0u; kv0 < max_kv_len; kv0 += 32u) {
        uint32_t kv_rem = max_kv_len - kv0;
        if (kv_rem > 32u) kv_rem = 32u;

        // 1. Load K[32, 256] -> s_k[32][264] and V[32, 256] -> s_vt[256][40]
        for (uint32_t idx = tid; idx < 32u * 64u; idx += 256u) {
            uint32_t r = idx >> 6;   // 0..31
            uint32_t col = (idx & 63u) * 4u;
            if (r < kv_rem) {
                uint64_t off = (uint64_t)(kv0 + r) * kv_stride + (uint64_t)kvh * 256u + col;
                uint2 kv = *reinterpret_cast<const uint2*>(k_cache + off);
                uint2 vv = *reinterpret_cast<const uint2*>(v_cache + off);
                *reinterpret_cast<uint2*>(&s_k[r][col]) = kv;
                s_vt[col + 0u][r] = (uint16_t)(vv.x & 0xFFFFu);
                s_vt[col + 1u][r] = (uint16_t)(vv.x >> 16);
                s_vt[col + 2u][r] = (uint16_t)(vv.y & 0xFFFFu);
                s_vt[col + 3u][r] = (uint16_t)(vv.y >> 16);
            } else {
                *reinterpret_cast<uint2*>(&s_k[r][col]) = make_uint2(0u, 0u);
                s_vt[col + 0u][r] = (uint16_t)0u;
                s_vt[col + 1u][r] = (uint16_t)0u;
                s_vt[col + 2u][r] = (uint16_t)0u;
                s_vt[col + 3u][r] = (uint16_t)0u;
            }
        }
        __syncthreads();

        // 2. S[16, 32] = Q[16, 256] * K[32, 256]^T via Hardware WMMA (Waves 0 & 1)
        if (wave < 2u) {
            uint32_t k_col_base = wave * 16u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t rb = k_col_base + lane16;
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 256u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[lane16][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[rb][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            uint32_t col = k_col_base + lane16;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t row = row_off + i * 2u;
                s_sc[row][col] = acc[i] * attn_scale;
            }
        }
        __syncthreads();

        // 3. Causal Mask + Online Softmax across all 16 rows (8 waves x 2 rows/wave)
        for (uint32_t r = wave; r < 16u; r += 8u) {
            uint32_t q_pos = base_kv_pos + q_block + r;
            uint32_t k_pos = kv0 + lane;
            bool valid = (r < q_rem) && (lane < kv_rem) && (k_pos <= q_pos);
            float sc = valid ? s_sc[r][lane] : -1e30f;

            float m_blk = wave_reduce_max(sc);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
            float p = valid ? expf(sc - m_new) : 0.0f;
            float l_blk = wave_reduce_sum(p);

            s_p[r][lane] = f32_to_bf16_rn(p);
            if (lane == 0u) {
                s_alpha[r] = alpha;
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + l_blk;
            }
        }
        __syncthreads();

        // 4. Rescale O by alpha and accumulate O[16, 256] += P[16, 32] * V[32, 256] (ALL 8 waves!)
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float a = s_alpha[row_off + i * 2u];
            o0[i] *= a;
            o1[i] *= a;
        }
        uint32_t v_row0 = wave * 32u + lane16;
        uint32_t v_row1 = v_row0 + 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            Frag16 pf, vf0, vf1;
            const uint4* sp = reinterpret_cast<const uint4*>(&s_p[lane16][ks]);
            const uint4* sv0 = reinterpret_cast<const uint4*>(&s_vt[v_row0][ks]);
            const uint4* sv1 = reinterpret_cast<const uint4*>(&s_vt[v_row1][ks]);
            pf.u[0] = sp[0]; pf.u[1] = sp[1];
            vf0.u[0] = sv0[0]; vf0.u[1] = sv0[1];
            vf1.u[0] = sv1[0]; vf1.u[1] = sv1[1];
            o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o0);
            o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o1);
        }
        __syncthreads();
    }

    // 5. Finalize: O /= l and write to global memory
    uint32_t col0 = wave * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t r = row_off + i * 2u;
        if (r < q_rem) {
            float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            uint64_t base = (uint64_t)(q_block + r) * q_stride + (uint64_t)qh * 256u;
            out[base + col0] = o0[i] * inv_l;
            out[base + col1] = o1[i] * inv_l;
        }
    }
}

// ============================================================================
// [9b] GQA-8 Shared-KV Hardware WMMA FlashAttention-2 for Long-Context Prefill!
// Packs Br = 8 query tokens x 8 Q-heads sharing 1 KV head = 64 query rows per
// block (Bc = 16 KV tokens) -> 4x LESS KV Cache DRAM traffic than single-head
// Br=16! Fits in 62.0 KB LDS (< 64 KB) with 4x V-fragment register reuse!
// Grid: (num_kv_heads, (batch + 7) / 8, 1), Block: (256, 1, 1) = 8 Wave32s.
// ============================================================================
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

extern "C" __global__ void gqa_flash_attn_prefill_gqa8_wmma_f32(
    const float* __restrict__ q,          // [B, num_q_heads, 256]
    const uint16_t* __restrict__ k_cache, // [max_seq, num_kv_heads, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_seq, num_kv_heads, 256] BF16
    float* __restrict__ out,              // [B, num_q_heads, 256]
    uint32_t base_kv_pos,
    uint32_t batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    float attn_scale
) {
    uint32_t kvh = blockIdx.x;
    uint32_t q_block = blockIdx.y * 8u;
    if (kvh >= num_kv_heads || q_block >= batch || num_kv_heads == 0u) return;
    if (num_q_heads != num_kv_heads * 8u) return;

    uint32_t q_rem = batch - q_block;
    if (q_rem > 8u) q_rem = 8u;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;   // 0..7
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1

    uint64_t q_stride = (uint64_t)num_q_heads * 256u;
    uint64_t kv_stride = (uint64_t)num_kv_heads * 256u;

    // Total LDS = 61,440 B (60.0 KB <= 64 KB on gfx1151); stride 20 eliminates bank conflict!
    __shared__ uint16_t s_q[64][264];    // 33,792 B (row r = tok_local * 8 + q_local)
    __shared__ uint16_t s_k[16][264];    //  8,448 B
    __shared__ uint16_t s_vt[256][20];   // 10,240 B (V transposed: [256, 16], padded 20)
    __shared__ float    s_sc[64][20];    //  5,120 B
    __shared__ uint16_t s_p[64][20];     //  2,560 B
    __shared__ float    s_m[64];
    __shared__ float    s_l[64];
    __shared__ float    s_alpha[64];

    // 1. Load Q[8 tokens x 8 Q-heads = 64 rows, 256] into s_q ONCE
    for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
        uint32_t r = idx >> 6;          // 0..63
        uint32_t col = (idx & 63u) * 4u;
        uint32_t tok_l = r >> 3;        // 0..7
        uint32_t qh = kvh * 8u + (r & 7u);
        if (tok_l < q_rem) {
            float4 v = *reinterpret_cast<const float4*>(
                q + (uint64_t)(q_block + tok_l) * q_stride + (uint64_t)qh * 256u + col
            );
            *reinterpret_cast<uint2*>(&s_q[r][col]) = make_uint2(
                pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w)
            );
        } else {
            *reinterpret_cast<uint2*>(&s_q[r][col]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 64u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Each of the 8 waves owns 4 row-tiles (all 64 rows) x 32 output dims (2x 16x16 WMMA cols)
    float8 o00 = {0,0,0,0,0,0,0,0}, o01 = {0,0,0,0,0,0,0,0};
    float8 o10 = {0,0,0,0,0,0,0,0}, o11 = {0,0,0,0,0,0,0,0};
    float8 o20 = {0,0,0,0,0,0,0,0}, o21 = {0,0,0,0,0,0,0,0};
    float8 o30 = {0,0,0,0,0,0,0,0}, o31 = {0,0,0,0,0,0,0,0};

    union Frag16 { short16 vec; uint4 u[2]; };

    uint32_t max_kv_len = base_kv_pos + q_block + q_rem;
    for (uint32_t kv0 = 0u; kv0 < max_kv_len; kv0 += 16u) {
        uint32_t kv_rem = max_kv_len - kv0;
        if (kv_rem > 16u) kv_rem = 16u;

        // 2a. Cooperatively load K[16, 256] & V[16, 256] ONCE for all 8 Q-heads x 8 tokens!
        for (uint32_t idx = tid; idx < 16u * 64u; idx += 256u) {
            uint32_t r = idx >> 6;   // 0..15
            uint32_t col = (idx & 63u) * 4u;
            if (r < kv_rem) {
                uint64_t off = (uint64_t)(kv0 + r) * kv_stride + (uint64_t)kvh * 256u + col;
                uint2 kv = *reinterpret_cast<const uint2*>(k_cache + off);
                uint2 vv = *reinterpret_cast<const uint2*>(v_cache + off);
                *reinterpret_cast<uint2*>(&s_k[r][col]) = kv;
                s_vt[col + 0u][r] = (uint16_t)(vv.x & 0xFFFFu);
                s_vt[col + 1u][r] = (uint16_t)(vv.x >> 16);
                s_vt[col + 2u][r] = (uint16_t)(vv.y & 0xFFFFu);
                s_vt[col + 3u][r] = (uint16_t)(vv.y >> 16);
            } else {
                *reinterpret_cast<uint2*>(&s_k[r][col]) = make_uint2(0u, 0u);
                s_vt[col + 0u][r] = (uint16_t)0u;
                s_vt[col + 1u][r] = (uint16_t)0u;
                s_vt[col + 2u][r] = (uint16_t)0u;
                s_vt[col + 3u][r] = (uint16_t)0u;
            }
        }
        __syncthreads();

        // 2b. S[64, 16] = Q[64, 256] * K[16, 256]^T via Hardware WMMA (Waves 0..3 -> 4 row tiles)
        if (wave < 4u) {
            uint32_t r_base = wave * 16u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 256u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[r_base + lane16][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[lane16][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t row = r_base + row_off + i * 2u;
                s_sc[row][lane16] = acc[i] * attn_scale;
            }
        }
        __syncthreads();

        // 2c. Causal Mask + Online Softmax across all 64 rows (16 half-waves x 4 rows each!)
        uint32_t half_id = wave * 2u + row_off; // 0..15
        for (uint32_t r = half_id; r < 64u; r += 16u) {
            uint32_t tok_l = r >> 3;
            uint32_t q_pos = base_kv_pos + q_block + tok_l;
            uint32_t k_pos = kv0 + lane16;
            bool valid = (tok_l < q_rem) && (lane16 < kv_rem) && (k_pos <= q_pos);
            float sc = valid ? s_sc[r][lane16] : -1e30f;

            float m_blk = halfwave_reduce_max(sc);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
            float p = valid ? expf(sc - m_new) : 0.0f;
            float l_blk = halfwave_reduce_sum(p);

            s_p[r][lane16] = f32_to_bf16_rn(p);
            if (lane16 == 0u) {
                s_alpha[r] = alpha;
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + l_blk;
            }
        }
        __syncthreads();

        // 2d. Rescale O[64, 256] by alpha and accumulate P[64, 16] * V[16, 256] (ALL 8 waves, 4x V reuse!)
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r_in = row_off + i * 2u;
            float a0 = s_alpha[r_in];
            float a1 = s_alpha[16u + r_in];
            float a2 = s_alpha[32u + r_in];
            float a3 = s_alpha[48u + r_in];
            o00[i] *= a0; o01[i] *= a0;
            o10[i] *= a1; o11[i] *= a1;
            o20[i] *= a2; o21[i] *= a2;
            o30[i] *= a3; o31[i] *= a3;
        }
        uint32_t v_row0 = wave * 32u + lane16;
        uint32_t v_row1 = v_row0 + 16u;
        union Frag16U2 { short16 vec; uint2 u2[4]; };
        Frag16U2 vf0, vf1, pf;
        const uint2* sv0 = reinterpret_cast<const uint2*>(&s_vt[v_row0][0]);
        const uint2* sv1 = reinterpret_cast<const uint2*>(&s_vt[v_row1][0]);
        vf0.u2[0] = sv0[0]; vf0.u2[1] = sv0[1]; vf0.u2[2] = sv0[2]; vf0.u2[3] = sv0[3];
        vf1.u2[0] = sv1[0]; vf1.u2[1] = sv1[1]; vf1.u2[2] = sv1[2]; vf1.u2[3] = sv1[3];

        const uint2* sp0 = reinterpret_cast<const uint2*>(&s_p[lane16][0]);
        pf.u2[0] = sp0[0]; pf.u2[1] = sp0[1]; pf.u2[2] = sp0[2]; pf.u2[3] = sp0[3];
        o00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o00);
        o01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o01);

        const uint2* sp1 = reinterpret_cast<const uint2*>(&s_p[16u + lane16][0]);
        pf.u2[0] = sp1[0]; pf.u2[1] = sp1[1]; pf.u2[2] = sp1[2]; pf.u2[3] = sp1[3];
        o10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o10);
        o11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o11);

        const uint2* sp2 = reinterpret_cast<const uint2*>(&s_p[32u + lane16][0]);
        pf.u2[0] = sp2[0]; pf.u2[1] = sp2[1]; pf.u2[2] = sp2[2]; pf.u2[3] = sp2[3];
        o20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o20);
        o21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o21);

        const uint2* sp3 = reinterpret_cast<const uint2*>(&s_p[48u + lane16][0]);
        pf.u2[0] = sp3[0]; pf.u2[1] = sp3[1]; pf.u2[2] = sp3[2]; pf.u2[3] = sp3[3];
        o30 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o30);
        o31 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o31);

        __syncthreads();
    }

    // 3. Finalize: O /= l and scatter back to [B, num_q_heads, 256]
    uint32_t col0 = wave * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t r0 = row_off + i * 2u;
        uint32_t r1 = 16u + r0;
        uint32_t r2 = 32u + r0;
        uint32_t r3 = 48u + r0;
        if ((r0 >> 3) < q_rem) {
            float inv_l = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
            uint64_t b0 = (uint64_t)(q_block + (r0 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r0 & 7u)) * 256u;
            out[b0 + col0] = o00[i] * inv_l;
            out[b0 + col1] = o01[i] * inv_l;
        }
        if ((r1 >> 3) < q_rem) {
            float inv_l = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
            uint64_t b1 = (uint64_t)(q_block + (r1 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r1 & 7u)) * 256u;
            out[b1 + col0] = o10[i] * inv_l;
            out[b1 + col1] = o11[i] * inv_l;
        }
        if ((r2 >> 3) < q_rem) {
            float inv_l = (s_l[r2] > 0.0f) ? (1.0f / s_l[r2]) : 0.0f;
            uint64_t b2 = (uint64_t)(q_block + (r2 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r2 & 7u)) * 256u;
            out[b2 + col0] = o20[i] * inv_l;
            out[b2 + col1] = o21[i] * inv_l;
        }
        if ((r3 >> 3) < q_rem) {
            float inv_l = (s_l[r3] > 0.0f) ? (1.0f / s_l[r3]) : 0.0f;
            uint64_t b3 = (uint64_t)(q_block + (r3 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r3 & 7u)) * 256u;
            out[b3 + col0] = o30[i] * inv_l;
            out[b3 + col1] = o31[i] * inv_l;
        }
    }
}

// Orthonormal self-inverse 256-dim FWHT across 1 Wave32 (lane 0..31 -> dims 8*lane..8*lane+7)
__device__ __forceinline__ void prefill_wave32_fwht_256(float v[8], uint32_t lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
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

// ============================================================================
// [9c] Quantized-KV GQA-8 Shared-KV Hardware WMMA FlashAttention-2 Prefill!
// Supports quant_mode == 1 (Q8_G32, 1.88x cut) and quant_mode == 2 (FWHT+Q4_G32, 3.56x cut).
// Dequantizes compact KV directly into BF16 LDS tiles for Hardware WMMA; reuses s_q
// for inverse FWHT on output writeback -> ZERO extra LDS (62.0 KB <= 64 KB)!
// Grid: (num_kv_heads, (batch + 7) / 8, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void gqa_flash_attn_prefill_gqa8_quant_wmma_f32(
    const float* __restrict__ q,           // [B, num_q_heads, 256]
    const uint8_t* __restrict__ k_data,    // Q8: [max_seq, nkvh, 256] | Q4: [max_seq, nkvh, 128]
    const uint16_t* __restrict__ k_scales, // [max_seq, nkvh, 8] BF16
    const uint8_t* __restrict__ v_data,    // Q8: [max_seq, nkvh, 256] | Q4: [max_seq, nkvh, 128]
    const uint16_t* __restrict__ v_scales, // [max_seq, nkvh, 8] BF16
    float* __restrict__ out,               // [B, num_q_heads, 256]
    uint32_t base_kv_pos,
    uint32_t batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t quant_mode,
    float attn_scale
) {
    uint32_t kvh = blockIdx.x;
    uint32_t q_block = blockIdx.y * 8u;
    if (kvh >= num_kv_heads || q_block >= batch || num_kv_heads == 0u) return;
    if (num_q_heads != num_kv_heads * 8u) return;

    uint32_t q_rem = batch - q_block;
    if (q_rem > 8u) q_rem = 8u;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;     // 0..7
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1
    uint32_t grp = lane >> 2;     // 0..7
    uint32_t d8 = lane * 8u;

    uint64_t q_stride = (uint64_t)num_q_heads * 256u;

    __shared__ uint16_t s_q[64][264];    // 33,792 B (also reused as f32 staging for WHT out!)
    __shared__ uint16_t s_k[16][264];    //  8,448 B
    __shared__ uint16_t s_vt[256][20];   // 10,240 B (stride 20 eliminates LDS bank conflict!)
    __shared__ float    s_sc[64][20];    //  5,120 B
    __shared__ uint16_t s_p[64][20];     //  2,560 B
    __shared__ float    s_m[64];
    __shared__ float    s_l[64];
    __shared__ float    s_alpha[64];

    // 1. Load Q[64, 256] (8 rows per wave); apply in-register FWHT if quant_mode == 2
    for (uint32_t r = wave; r < 64u; r += 8u) {
        uint32_t tok_l = r >> 3;
        uint32_t qh = kvh * 8u + (r & 7u);
        if (tok_l < q_rem) {
            const float4* qp = reinterpret_cast<const float4*>(
                q + (uint64_t)(q_block + tok_l) * q_stride + (uint64_t)qh * 256u + d8
            );
            float4 a = qp[0], b = qp[1];
            float qv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (quant_mode == 2u) {
                prefill_wave32_fwht_256(qv, lane);
            }
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(
                pack_bf16x2(qv[0], qv[1]), pack_bf16x2(qv[2], qv[3]),
                pack_bf16x2(qv[4], qv[5]), pack_bf16x2(qv[6], qv[7])
            );
        } else {
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 64u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    float8 o00 = {0,0,0,0,0,0,0,0}, o01 = {0,0,0,0,0,0,0,0};
    float8 o10 = {0,0,0,0,0,0,0,0}, o11 = {0,0,0,0,0,0,0,0};
    float8 o20 = {0,0,0,0,0,0,0,0}, o21 = {0,0,0,0,0,0,0,0};
    float8 o30 = {0,0,0,0,0,0,0,0}, o31 = {0,0,0,0,0,0,0,0};
    union Frag16 { short16 vec; uint4 u[2]; };

    uint32_t max_kv_len = base_kv_pos + q_block + q_rem;
    for (uint32_t kv0 = 0u; kv0 < max_kv_len; kv0 += 16u) {
        uint32_t kv_rem = max_kv_len - kv0;
        if (kv_rem > 16u) kv_rem = 16u;

        // 2a. Cooperatively dequantize K[16, 256] & V[16, 256] (2 rows per wave, 8 dims per lane)
        #pragma unroll
        for (uint32_t r = wave; r < 16u; r += 8u) {
            if (r < kv_rem) {
                uint64_t slot = (uint64_t)(kv0 + r) * num_kv_heads + kvh;
                float ksc = bf16_to_f32(k_scales[slot * 8u + grp]);
                float vsc = bf16_to_f32(v_scales[slot * 8u + grp]);
                float kf[8], vf[8];
                if (quant_mode == 2u) {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_data + slot * 128u)[lane];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(v_data + slot * 128u)[lane];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kf[i] = ((float)((pk >> (i * 4)) & 0xFu) - 8.0f) * ksc;
                        vf[i] = ((float)((pv >> (i * 4)) & 0xFu) - 8.0f) * vsc;
                    }
                } else {
                    uint2 pk = reinterpret_cast<const uint2*>(k_data + slot * 256u)[lane];
                    uint2 pv = reinterpret_cast<const uint2*>(v_data + slot * 256u)[lane];
                    kf[0] = (float)(int8_t)(pk.x & 0xFFu) * ksc;
                    kf[1] = (float)(int8_t)((pk.x >> 8) & 0xFFu) * ksc;
                    kf[2] = (float)(int8_t)((pk.x >> 16) & 0xFFu) * ksc;
                    kf[3] = (float)(int8_t)(pk.x >> 24) * ksc;
                    kf[4] = (float)(int8_t)(pk.y & 0xFFu) * ksc;
                    kf[5] = (float)(int8_t)((pk.y >> 8) & 0xFFu) * ksc;
                    kf[6] = (float)(int8_t)((pk.y >> 16) & 0xFFu) * ksc;
                    kf[7] = (float)(int8_t)(pk.y >> 24) * ksc;
                    vf[0] = (float)(int8_t)(pv.x & 0xFFu) * vsc;
                    vf[1] = (float)(int8_t)((pv.x >> 8) & 0xFFu) * vsc;
                    vf[2] = (float)(int8_t)((pv.x >> 16) & 0xFFu) * vsc;
                    vf[3] = (float)(int8_t)(pv.x >> 24) * vsc;
                    vf[4] = (float)(int8_t)(pv.y & 0xFFu) * vsc;
                    vf[5] = (float)(int8_t)((pv.y >> 8) & 0xFFu) * vsc;
                    vf[6] = (float)(int8_t)((pv.y >> 16) & 0xFFu) * vsc;
                    vf[7] = (float)(int8_t)(pv.y >> 24) * vsc;
                }
                *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(
                    pack_bf16x2(kf[0], kf[1]), pack_bf16x2(kf[2], kf[3]),
                    pack_bf16x2(kf[4], kf[5]), pack_bf16x2(kf[6], kf[7])
                );
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_vt[d8 + (uint32_t)i][r] = f32_to_bf16_rn(vf[i]);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_vt[d8 + (uint32_t)i][r] = (uint16_t)0u;
                }
            }
        }
        __syncthreads();

        // 2b. S[64, 16] = Q[64, 256] * K[16, 256]^T via Hardware WMMA
        if (wave < 4u) {
            uint32_t r_base = wave * 16u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 256u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[r_base + lane16][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[lane16][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t row = r_base + row_off + i * 2u;
                s_sc[row][lane16] = acc[i] * attn_scale;
            }
        }
        __syncthreads();

        // 2c. Causal Mask + Online Softmax across all 64 rows
        uint32_t half_id = wave * 2u + row_off;
        for (uint32_t r = half_id; r < 64u; r += 16u) {
            uint32_t tok_l = r >> 3;
            uint32_t q_pos = base_kv_pos + q_block + tok_l;
            uint32_t k_pos = kv0 + lane16;
            bool valid = (tok_l < q_rem) && (lane16 < kv_rem) && (k_pos <= q_pos);
            float sc = valid ? s_sc[r][lane16] : -1e30f;

            float m_blk = halfwave_reduce_max(sc);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
            float p = valid ? expf(sc - m_new) : 0.0f;
            float l_blk = halfwave_reduce_sum(p);

            s_p[r][lane16] = f32_to_bf16_rn(p);
            if (lane16 == 0u) {
                s_alpha[r] = alpha;
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + l_blk;
            }
        }
        __syncthreads();

        // 2d. Rescale O and accumulate P[64, 16] * V[16, 256]
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r_in = row_off + i * 2u;
            float a0 = s_alpha[r_in];
            float a1 = s_alpha[16u + r_in];
            float a2 = s_alpha[32u + r_in];
            float a3 = s_alpha[48u + r_in];
            o00[i] *= a0; o01[i] *= a0;
            o10[i] *= a1; o11[i] *= a1;
            o20[i] *= a2; o21[i] *= a2;
            o30[i] *= a3; o31[i] *= a3;
        }
        uint32_t v_row0 = wave * 32u + lane16;
        uint32_t v_row1 = v_row0 + 16u;
        union Frag16U2 { short16 vec; uint2 u2[4]; };
        Frag16U2 vf0, vf1, pf;
        const uint2* sv0 = reinterpret_cast<const uint2*>(&s_vt[v_row0][0]);
        const uint2* sv1 = reinterpret_cast<const uint2*>(&s_vt[v_row1][0]);
        vf0.u2[0] = sv0[0]; vf0.u2[1] = sv0[1]; vf0.u2[2] = sv0[2]; vf0.u2[3] = sv0[3];
        vf1.u2[0] = sv1[0]; vf1.u2[1] = sv1[1]; vf1.u2[2] = sv1[2]; vf1.u2[3] = sv1[3];

        const uint2* sp0 = reinterpret_cast<const uint2*>(&s_p[lane16][0]);
        pf.u2[0] = sp0[0]; pf.u2[1] = sp0[1]; pf.u2[2] = sp0[2]; pf.u2[3] = sp0[3];
        o00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o00);
        o01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o01);

        const uint2* sp1 = reinterpret_cast<const uint2*>(&s_p[16u + lane16][0]);
        pf.u2[0] = sp1[0]; pf.u2[1] = sp1[1]; pf.u2[2] = sp1[2]; pf.u2[3] = sp1[3];
        o10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o10);
        o11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o11);

        const uint2* sp2 = reinterpret_cast<const uint2*>(&s_p[32u + lane16][0]);
        pf.u2[0] = sp2[0]; pf.u2[1] = sp2[1]; pf.u2[2] = sp2[2]; pf.u2[3] = sp2[3];
        o20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o20);
        o21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o21);

        const uint2* sp3 = reinterpret_cast<const uint2*>(&s_p[48u + lane16][0]);
        pf.u2[0] = sp3[0]; pf.u2[1] = sp3[1]; pf.u2[2] = sp3[2]; pf.u2[3] = sp3[3];
        o30 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o30);
        o31 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o31);

        __syncthreads();
    }

    // 3. Finalize: O /= l; if quant_mode == 2, stage in s_q (32 rows at a time in f32) for inverse FWHT!
    uint32_t col0 = wave * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    if (quant_mode != 2u) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r0 = row_off + i * 2u;
            uint32_t r1 = 16u + r0;
            uint32_t r2 = 32u + r0;
            uint32_t r3 = 48u + r0;
            if ((r0 >> 3) < q_rem) {
                float inv_l = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
                uint64_t b0 = (uint64_t)(q_block + (r0 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r0 & 7u)) * 256u;
                out[b0 + col0] = o00[i] * inv_l; out[b0 + col1] = o01[i] * inv_l;
            }
            if ((r1 >> 3) < q_rem) {
                float inv_l = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
                uint64_t b1 = (uint64_t)(q_block + (r1 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r1 & 7u)) * 256u;
                out[b1 + col0] = o10[i] * inv_l; out[b1 + col1] = o11[i] * inv_l;
            }
            if ((r2 >> 3) < q_rem) {
                float inv_l = (s_l[r2] > 0.0f) ? (1.0f / s_l[r2]) : 0.0f;
                uint64_t b2 = (uint64_t)(q_block + (r2 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r2 & 7u)) * 256u;
                out[b2 + col0] = o20[i] * inv_l; out[b2 + col1] = o21[i] * inv_l;
            }
            if ((r3 >> 3) < q_rem) {
                float inv_l = (s_l[r3] > 0.0f) ? (1.0f / s_l[r3]) : 0.0f;
                uint64_t b3 = (uint64_t)(q_block + (r3 >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r3 & 7u)) * 256u;
                out[b3 + col0] = o30[i] * inv_l; out[b3 + col1] = o31[i] * inv_l;
            }
        }
        return;
    }

    // quant_mode == 2: reuse s_q (33,792 B >= 32 * 256 * 4 B = 32,768 B!) in two 32-row passes for exact f32 FWHT
    float* s_out32 = reinterpret_cast<float*>(&s_q[0][0]); // [32][256] FP32
    // Pass 1: rows 0..31
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t r0 = row_off + i * 2u;
        uint32_t r1 = 16u + r0;
        float il0 = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
        float il1 = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
        s_out32[r0 * 256u + col0] = o00[i] * il0;
        s_out32[r0 * 256u + col1] = o01[i] * il0;
        s_out32[r1 * 256u + col0] = o10[i] * il1;
        s_out32[r1 * 256u + col1] = o11[i] * il1;
    }
    __syncthreads();
    for (uint32_t r = wave; r < 32u; r += 8u) {
        if ((r >> 3) < q_rem) {
            const float4* sp = reinterpret_cast<const float4*>(&s_out32[r * 256u + d8]);
            float4 a = sp[0], b = sp[1];
            float ov[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            prefill_wave32_fwht_256(ov, lane);
            uint64_t dst = (uint64_t)(q_block + (r >> 3)) * q_stride + (uint64_t)(kvh * 8u + (r & 7u)) * 256u + d8;
            float4* dp = reinterpret_cast<float4*>(out + dst);
            dp[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
            dp[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
        }
    }
    __syncthreads();

    // Pass 2: rows 32..63
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t r0 = row_off + i * 2u;
        uint32_t r2 = 32u + r0;
        uint32_t r3 = 48u + r0;
        float il2 = (s_l[r2] > 0.0f) ? (1.0f / s_l[r2]) : 0.0f;
        float il3 = (s_l[r3] > 0.0f) ? (1.0f / s_l[r3]) : 0.0f;
        s_out32[r0 * 256u + col0] = o20[i] * il2;
        s_out32[r0 * 256u + col1] = o21[i] * il2;
        s_out32[(16u + r0) * 256u + col0] = o30[i] * il3;
        s_out32[(16u + r0) * 256u + col1] = o31[i] * il3;
    }
    __syncthreads();
    for (uint32_t r = wave; r < 32u; r += 8u) {
        uint32_t gr = 32u + r;
        if ((gr >> 3) < q_rem) {
            const float4* sp = reinterpret_cast<const float4*>(&s_out32[r * 256u + d8]);
            float4 a = sp[0], b = sp[1];
            float ov[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            prefill_wave32_fwht_256(ov, lane);
            uint64_t dst = (uint64_t)(q_block + (gr >> 3)) * q_stride + (uint64_t)(kvh * 8u + (gr & 7u)) * 256u + d8;
            float4* dp = reinterpret_cast<float4*>(out + dst);
            dp[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
            dp[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
        }
    }
}

// ============================================================================
// [9b] Split-KV Parallel Quantized (Q8_G32 / FWHT+Q4_G32) GQA-8 WMMA FlashAttention-2
// Saturates all 40 CUs on Strix Halo for long-context small-batch incremental Prefill
// (e.g., B=1..256 at base_pos=8K..1M, where non-split-KV launches only 2..64 blocks!).
// Stage 2 reuses `gqa_flash_decode_reduce_f32` (which also performs inverse FWHT when quant_mode==2).
// Grid: (num_kv_heads, ceil(batch / 8), num_splits), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma_f32(
    const float* __restrict__ q,           // [B, num_q_heads, 256]
    const uint8_t* __restrict__ k_data,    // Q8: [max_seq, nkvh, 256] | Q4: [max_seq, nkvh, 128]
    const uint16_t* __restrict__ k_scales, // [max_seq, nkvh, 8] BF16
    const uint8_t* __restrict__ v_data,    // Q8: [max_seq, nkvh, 256] | Q4: [max_seq, nkvh, 128]
    const uint16_t* __restrict__ v_scales, // [max_seq, nkvh, 8] BF16
    float* __restrict__ partial_o,         // [B, num_q_heads, num_splits, 256]
    float* __restrict__ partial_m,         // [B, num_q_heads, num_splits]
    float* __restrict__ partial_l,         // [B, num_q_heads, num_splits]
    uint32_t base_kv_pos,
    uint32_t batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_splits,
    uint32_t quant_mode,
    float attn_scale
) {
    uint32_t kvh = blockIdx.x;
    uint32_t q_block = blockIdx.y * 8u;
    uint32_t split_id = blockIdx.z;
    if (kvh >= num_kv_heads || q_block >= batch || split_id >= num_splits || num_kv_heads == 0u) return;
    if (num_q_heads != num_kv_heads * 8u) return;

    uint32_t q_rem = batch - q_block;
    if (q_rem > 8u) q_rem = 8u;

    uint32_t tid = threadIdx.x;
    uint32_t max_kv_len = base_kv_pos + q_block + q_rem;
    uint32_t total_tiles = (max_kv_len + 15u) >> 4;
    uint32_t tiles_per_split = (total_tiles + num_splits - 1u) / num_splits;
    uint32_t kv_start = split_id * tiles_per_split * 16u;
    if (kv_start >= max_kv_len) {
        if (tid < q_rem * 8u) {
            uint32_t tok = q_block + (tid >> 3);
            uint32_t qh = kvh * 8u + (tid & 7u);
            uint64_t meta_idx = ((uint64_t)tok * num_q_heads + qh) * num_splits + split_id;
            partial_m[meta_idx] = -1e30f;
            partial_l[meta_idx] = 0.0f;
        }
        return;
    }
    uint32_t kv_end = kv_start + tiles_per_split * 16u;
    if (kv_end > max_kv_len) kv_end = max_kv_len;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;     // 0..7
    uint32_t lane16 = lane & 15u;
    uint32_t row_off = lane >> 4; // 0 or 1
    uint32_t grp = lane >> 2;     // 0..7
    uint32_t d8 = lane * 8u;

    uint64_t q_stride = (uint64_t)num_q_heads * 256u;

    __shared__ uint16_t s_q[64][264];    // 33,792 B
    __shared__ uint16_t s_k[16][264];    //  8,448 B
    __shared__ uint16_t s_vt[256][20];   // 10,240 B
    __shared__ float    s_sc[64][20];    //  5,120 B
    __shared__ uint16_t s_p[64][20];     //  2,560 B
    __shared__ float    s_m[64];
    __shared__ float    s_l[64];
    __shared__ float    s_alpha[64];

    for (uint32_t r = wave; r < 64u; r += 8u) {
        uint32_t tok_l = r >> 3;
        uint32_t qh = kvh * 8u + (r & 7u);
        if (tok_l < q_rem) {
            const float4* qp = reinterpret_cast<const float4*>(
                q + (uint64_t)(q_block + tok_l) * q_stride + (uint64_t)qh * 256u + d8
            );
            float4 a = qp[0], b = qp[1];
            float qv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (quant_mode == 2u) {
                prefill_wave32_fwht_256(qv, lane);
            }
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(
                pack_bf16x2(qv[0], qv[1]), pack_bf16x2(qv[2], qv[3]),
                pack_bf16x2(qv[4], qv[5]), pack_bf16x2(qv[6], qv[7])
            );
        } else {
            *reinterpret_cast<uint4*>(&s_q[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 64u) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    float8 o00 = {0,0,0,0,0,0,0,0}, o01 = {0,0,0,0,0,0,0,0};
    float8 o10 = {0,0,0,0,0,0,0,0}, o11 = {0,0,0,0,0,0,0,0};
    float8 o20 = {0,0,0,0,0,0,0,0}, o21 = {0,0,0,0,0,0,0,0};
    float8 o30 = {0,0,0,0,0,0,0,0}, o31 = {0,0,0,0,0,0,0,0};
    union Frag16 { short16 vec; uint4 u[2]; };

    for (uint32_t kv0 = kv_start; kv0 < kv_end; kv0 += 16u) {
        uint32_t kv_rem = kv_end - kv0;
        if (kv_rem > 16u) kv_rem = 16u;

        #pragma unroll
        for (uint32_t r = wave; r < 16u; r += 8u) {
            if (r < kv_rem) {
                uint64_t slot = (uint64_t)(kv0 + r) * num_kv_heads + kvh;
                float ksc = bf16_to_f32(k_scales[slot * 8u + grp]);
                float vsc = bf16_to_f32(v_scales[slot * 8u + grp]);
                float kf[8], vf[8];
                if (quant_mode == 2u) {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_data + slot * 128u)[lane];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(v_data + slot * 128u)[lane];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kf[i] = ((float)((pk >> (i * 4)) & 0xFu) - 8.0f) * ksc;
                        vf[i] = ((float)((pv >> (i * 4)) & 0xFu) - 8.0f) * vsc;
                    }
                } else {
                    uint2 pk = reinterpret_cast<const uint2*>(k_data + slot * 256u)[lane];
                    uint2 pv = reinterpret_cast<const uint2*>(v_data + slot * 256u)[lane];
                    kf[0] = (float)(int8_t)(pk.x & 0xFFu) * ksc;
                    kf[1] = (float)(int8_t)((pk.x >> 8) & 0xFFu) * ksc;
                    kf[2] = (float)(int8_t)((pk.x >> 16) & 0xFFu) * ksc;
                    kf[3] = (float)(int8_t)(pk.x >> 24) * ksc;
                    kf[4] = (float)(int8_t)(pk.y & 0xFFu) * ksc;
                    kf[5] = (float)(int8_t)((pk.y >> 8) & 0xFFu) * ksc;
                    kf[6] = (float)(int8_t)((pk.y >> 16) & 0xFFu) * ksc;
                    kf[7] = (float)(int8_t)(pk.y >> 24) * ksc;
                    vf[0] = (float)(int8_t)(pv.x & 0xFFu) * vsc;
                    vf[1] = (float)(int8_t)((pv.x >> 8) & 0xFFu) * vsc;
                    vf[2] = (float)(int8_t)((pv.x >> 16) & 0xFFu) * vsc;
                    vf[3] = (float)(int8_t)(pv.x >> 24) * vsc;
                    vf[4] = (float)(int8_t)(pv.y & 0xFFu) * vsc;
                    vf[5] = (float)(int8_t)((pv.y >> 8) & 0xFFu) * vsc;
                    vf[6] = (float)(int8_t)((pv.y >> 16) & 0xFFu) * vsc;
                    vf[7] = (float)(int8_t)(pv.y >> 24) * vsc;
                }
                *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(
                    pack_bf16x2(kf[0], kf[1]), pack_bf16x2(kf[2], kf[3]),
                    pack_bf16x2(kf[4], kf[5]), pack_bf16x2(kf[6], kf[7])
                );
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_vt[d8 + (uint32_t)i][r] = f32_to_bf16_rn(vf[i]);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_k[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_vt[d8 + (uint32_t)i][r] = (uint16_t)0u;
                }
            }
        }
        __syncthreads();

        if (wave < 4u) {
            uint32_t r_base = wave * 16u;
            float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 256u; ks += 16u) {
                Frag16 af, bf;
                const uint4* sa = reinterpret_cast<const uint4*>(&s_q[r_base + lane16][ks]);
                const uint4* sb = reinterpret_cast<const uint4*>(&s_k[lane16][ks]);
                af.u[0] = sa[0]; af.u[1] = sa[1];
                bf.u[0] = sb[0]; bf.u[1] = sb[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.vec, bf.vec, acc);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t row = r_base + row_off + i * 2u;
                s_sc[row][lane16] = acc[i] * attn_scale;
            }
        }
        __syncthreads();

        uint32_t half_id = wave * 2u + row_off;
        for (uint32_t r = half_id; r < 64u; r += 16u) {
            uint32_t tok_l = r >> 3;
            uint32_t q_pos = base_kv_pos + q_block + tok_l;
            uint32_t k_pos = kv0 + lane16;
            bool valid = (tok_l < q_rem) && (lane16 < kv_rem) && (k_pos <= q_pos);
            float sc = valid ? s_sc[r][lane16] : -1e30f;

            float m_blk = halfwave_reduce_max(sc);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
            float p = valid ? expf(sc - m_new) : 0.0f;
            float l_blk = halfwave_reduce_sum(p);

            s_p[r][lane16] = f32_to_bf16_rn(p);
            if (lane16 == 0u) {
                s_alpha[r] = alpha;
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + l_blk;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t r_in = row_off + i * 2u;
            float a0 = s_alpha[r_in];
            float a1 = s_alpha[16u + r_in];
            float a2 = s_alpha[32u + r_in];
            float a3 = s_alpha[48u + r_in];
            o00[i] *= a0; o01[i] *= a0;
            o10[i] *= a1; o11[i] *= a1;
            o20[i] *= a2; o21[i] *= a2;
            o30[i] *= a3; o31[i] *= a3;
        }
        uint32_t v_row0 = wave * 32u + lane16;
        uint32_t v_row1 = v_row0 + 16u;
        union Frag16U2 { short16 vec; uint2 u2[4]; };
        Frag16U2 vf0, vf1, pf;
        const uint2* sv0 = reinterpret_cast<const uint2*>(&s_vt[v_row0][0]);
        const uint2* sv1 = reinterpret_cast<const uint2*>(&s_vt[v_row1][0]);
        vf0.u2[0] = sv0[0]; vf0.u2[1] = sv0[1]; vf0.u2[2] = sv0[2]; vf0.u2[3] = sv0[3];
        vf1.u2[0] = sv1[0]; vf1.u2[1] = sv1[1]; vf1.u2[2] = sv1[2]; vf1.u2[3] = sv1[3];

        const uint2* sp0 = reinterpret_cast<const uint2*>(&s_p[lane16][0]);
        pf.u2[0] = sp0[0]; pf.u2[1] = sp0[1]; pf.u2[2] = sp0[2]; pf.u2[3] = sp0[3];
        o00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o00);
        o01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o01);

        const uint2* sp1 = reinterpret_cast<const uint2*>(&s_p[16u + lane16][0]);
        pf.u2[0] = sp1[0]; pf.u2[1] = sp1[1]; pf.u2[2] = sp1[2]; pf.u2[3] = sp1[3];
        o10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o10);
        o11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o11);

        const uint2* sp2 = reinterpret_cast<const uint2*>(&s_p[32u + lane16][0]);
        pf.u2[0] = sp2[0]; pf.u2[1] = sp2[1]; pf.u2[2] = sp2[2]; pf.u2[3] = sp2[3];
        o20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o20);
        o21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o21);

        const uint2* sp3 = reinterpret_cast<const uint2*>(&s_p[48u + lane16][0]);
        pf.u2[0] = sp3[0]; pf.u2[1] = sp3[1]; pf.u2[2] = sp3[2]; pf.u2[3] = sp3[3];
        o30 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf0.vec, o30);
        o31 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf.vec, vf1.vec, o31);

        __syncthreads();
    }

    // Write normalized partial_o = o / l, plus partial_m & partial_l for Stage 2 reduce
    uint32_t col0 = wave * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    auto write_row = [&](uint32_t r, float v0, float v1) {
        uint32_t tok_l = r >> 3;
        if (tok_l < q_rem) {
            uint32_t tok = q_block + tok_l;
            uint32_t qh = kvh * 8u + (r & 7u);
            uint64_t meta_idx = ((uint64_t)tok * num_q_heads + qh) * num_splits + split_id;
            float lr = s_l[r];
            float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
            uint64_t po_off = meta_idx * 256u;
            partial_o[po_off + col0] = v0 * inv_l;
            partial_o[po_off + col1] = v1 * inv_l;
            if (col0 == 0u) {
                partial_m[meta_idx] = s_m[r];
                partial_l[meta_idx] = lr;
            }
        }
    };
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t r0 = row_off + i * 2u;
        write_row(r0,       o00[i], o01[i]);
        write_row(16u + r0, o10[i], o11[i]);
        write_row(32u + r0, o20[i], o21[i]);
        write_row(48u + r0, o30[i], o31[i]);
    }
}

// ============================================================================
// [10] Fused Hyper-Connection Pre-Op: RMSNorm + INT8 Quant + Block-Inject!
// Replaces 3 separate kernels (rmsnorm_grouped + quantize_i8 + gemv_bf16_batch)
// and eliminates ~167 MB of redundant DRAM traffic per HC call (13.4 GB / chunk)!
// Grid: (batch, 1, 1), Block: (256, 1, 1). Requires hc_count == 4, hidden == 2048.
// ============================================================================
__device__ __forceinline__ uint32_t pack_f4_to_i8x4(float4 v, float inv_sc) {
    int q0 = __float2int_rn(v.x * inv_sc); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    int q1 = __float2int_rn(v.y * inv_sc); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    int q2 = __float2int_rn(v.z * inv_sc); if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    int q3 = __float2int_rn(v.w * inv_sc); if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
         | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

__device__ __forceinline__ float dot_f4_bf16x4(float4 a, uint2 w) {
    float w0 = bf16_to_f32((uint16_t)(w.x & 0xFFFFu));
    float w1 = bf16_to_f32((uint16_t)(w.x >> 16));
    float w2 = bf16_to_f32((uint16_t)(w.y & 0xFFFFu));
    float w3 = bf16_to_f32((uint16_t)(w.y >> 16));
    return fmaf(a.w, w3, fmaf(a.z, w2, fmaf(a.y, w1, a.x * w0)));
}

extern "C" __global__ void hc_norm_quant_inject_batch_f32(
    float* __restrict__ hc_streams,         // [B, 4, 2048] (in-place updated if prev_block_out != nullptr)
    const float* __restrict__ prev_block_out, // [B, 2048] or nullptr
    const float* __restrict__ prev_inj_logits,// [B, 4] or nullptr (safe to alias inj_out!)
    const uint16_t* __restrict__ norm_w,    // [4, 2048] BF16 (weight_offset = 1.0)
    const uint16_t* __restrict__ inj_w,     // [4, 8192] BF16 or nullptr
    uint16_t* __restrict__ hc_normed_bf16,  // [B, 4, 2048] BF16 (HALF the DRAM bandwidth!)
    int8_t* __restrict__ x_i8,              // [B, 8192]
    float* __restrict__ x_scales,           // [B]
    float* __restrict__ inj_out,            // [B, 4] (written iff inj_w != nullptr)
    uint32_t batch,
    float eps
) {
    uint32_t tok = blockIdx.x;
    if (tok >= batch) return;
    uint32_t tid = threadIdx.x; // 0..255
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    __shared__ float s_red[8];
    __shared__ float s_inj[4][8];

    uint64_t tok_base = (uint64_t)tok * 8192u;
    uint32_t d0 = tid * 4u;
    uint32_t d1 = 1024u + d0;

    float4 bo0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 bo1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has_prev = (prev_block_out != nullptr && prev_inj_logits != nullptr);
    if (has_prev) {
        bo0 = *reinterpret_cast<const float4*>(prev_block_out + (uint64_t)tok * 2048u + d0);
        bo1 = *reinterpret_cast<const float4*>(prev_block_out + (uint64_t)tok * 2048u + d1);
        const float* pinj = prev_inj_logits + (uint64_t)tok * 4u;
        pw[0] = 2.0f * sigmoid_f32(pinj[0] * 0.25f);
        pw[1] = 2.0f * sigmoid_f32(pinj[1] * 0.25f);
        pw[2] = 2.0f * sigmoid_f32(pinj[2] * 0.25f);
        pw[3] = 2.0f * sigmoid_f32(pinj[3] * 0.25f);
    }

    float4 n0[4];
    float4 n1[4];
    float local_max = 0.0f;
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint64_t s_off = (uint64_t)s * 2048u;
        float4 x0 = *reinterpret_cast<const float4*>(hc_streams + tok_base + s_off + d0);
        float4 x1 = *reinterpret_cast<const float4*>(hc_streams + tok_base + s_off + d1);

        if (has_prev) {
            float w = pw[s];
            x0.x = fmaf(w, bo0.x, x0.x); x0.y = fmaf(w, bo0.y, x0.y);
            x0.z = fmaf(w, bo0.z, x0.z); x0.w = fmaf(w, bo0.w, x0.w);
            x1.x = fmaf(w, bo1.x, x1.x); x1.y = fmaf(w, bo1.y, x1.y);
            x1.z = fmaf(w, bo1.z, x1.z); x1.w = fmaf(w, bo1.w, x1.w);
            *reinterpret_cast<float4*>(hc_streams + tok_base + s_off + d0) = x0;
            *reinterpret_cast<float4*>(hc_streams + tok_base + s_off + d1) = x1;
        }

        float sum_sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
                     + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        sum_sq = wave_reduce_sum(sum_sq);
        if (lane == 0u) s_red[wave] = sum_sq;
        __syncthreads();
        if (wave == 0u) {
            float tot = (lane < 8u) ? s_red[lane] : 0.0f;
            tot = wave_reduce_sum(tot);
            if (lane == 0u) s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_red[0];
        __syncthreads();

        uint2 nw0 = *reinterpret_cast<const uint2*>(norm_w + s_off + d0);
        uint2 nw1 = *reinterpret_cast<const uint2*>(norm_w + s_off + d1);
        float4 o0 = make_float4(
            x0.x * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw0.x & 0xFFFFu))),
            x0.y * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw0.x >> 16))),
            x0.z * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw0.y & 0xFFFFu))),
            x0.w * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw0.y >> 16)))
        );
        float4 o1 = make_float4(
            x1.x * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw1.x & 0xFFFFu))),
            x1.y * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw1.x >> 16))),
            x1.z * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw1.y & 0xFFFFu))),
            x1.w * inv_rms * (1.0f + bf16_to_f32((uint16_t)(nw1.y >> 16)))
        );

        *reinterpret_cast<uint2*>(hc_normed_bf16 + tok_base + s_off + d0) =
            make_uint2(pack_bf16x2(o0.x, o0.y), pack_bf16x2(o0.z, o0.w));
        *reinterpret_cast<uint2*>(hc_normed_bf16 + tok_base + s_off + d1) =
            make_uint2(pack_bf16x2(o1.x, o1.y), pack_bf16x2(o1.z, o1.w));
        n0[s] = o0;
        n1[s] = o1;

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o0.x), fabsf(o0.y)), fmaxf(fabsf(o0.z), fabsf(o0.w))));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o1.x), fabsf(o1.y)), fmaxf(fabsf(o1.z), fabsf(o1.w))));

        if (inj_w != nullptr) {
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                uint64_t iw_base = (uint64_t)m * 8192u + s_off;
                uint2 iw0 = *reinterpret_cast<const uint2*>(inj_w + iw_base + d0);
                uint2 iw1 = *reinterpret_cast<const uint2*>(inj_w + iw_base + d1);
                inj_acc[m] += dot_f4_bf16x4(o0, iw0) + dot_f4_bf16x4(o1, iw1);
            }
        }
    }

    // Reduce absmax across all 256 threads
    local_max = wave_reduce_max(local_max);
    if (lane == 0u) s_red[wave] = local_max;
    __syncthreads();
    if (wave == 0u) {
        float m = (lane < 8u) ? s_red[lane] : 0.0f;
        m = wave_reduce_max(m);
        if (lane == 0u) {
            float sc = fmaxf(m, 1e-8f) * (1.0f / 127.0f);
            x_scales[tok] = sc;
            s_red[0] = 127.0f / fmaxf(m, 1e-8f);
        }
    }
    __syncthreads();
    float inv_sc = s_red[0];

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint64_t s_off = (uint64_t)s * 2048u;
        *reinterpret_cast<uint32_t*>(x_i8 + tok_base + s_off + d0) = pack_f4_to_i8x4(n0[s], inv_sc);
        *reinterpret_cast<uint32_t*>(x_i8 + tok_base + s_off + d1) = pack_f4_to_i8x4(n1[s], inv_sc);
    }

    if (inj_w != nullptr) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            float v = wave_reduce_sum(inj_acc[m]);
            if (lane == 0u) s_inj[m][wave] = v;
        }
        __syncthreads();
        if (wave == 0u && lane < 4u) {
            float tot = s_inj[lane][0] + s_inj[lane][1] + s_inj[lane][2] + s_inj[lane][3]
                      + s_inj[lane][4] + s_inj[lane][5] + s_inj[lane][6] + s_inj[lane][7];
            inj_out[(uint64_t)tok * 4u + lane] = tot;
        }
    }
}

// ============================================================================
// [11] Fused INT8 WMMA Hyper-Connection Up + Sigmoid-Gated Mean (64x64 High-Occupancy)!
// Keeps A (x_i8[64, 256]) resident in LDS across all hc_count=4 streams (27.9 KB LDS ->
// 2 blocks/CU = 2x occupancy on gfx1151!), fuses sigmoid(U) * h_norm into epilogue!
// Grid: ((hidden + 63) / 64, (batch + 63) / 64, 1), Block: (256, 1, 1).
// Requires k == 256.
// ============================================================================
extern "C" __global__ void wmma_i8_hc_up_gated_mean_q4g64(
    const uint8_t* __restrict__ w_qs,       // [hc_count * hidden, 128]
    const float* __restrict__ w_scales,     // [hc_count * hidden, 4]
    const int8_t* __restrict__ x_i8,        // [B, 256]
    const float* __restrict__ x_scales,     // [B]
    const uint16_t* __restrict__ h_norm_bf16, // [B, hc_count, hidden] BF16
    float* __restrict__ mixed_out,          // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t block_n = blockIdx.x * 64u;
    uint32_t block_m = blockIdx.y * 64u;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lane16 = lane & 15u;
    uint32_t wave_m = wave >> 1; // 0..3 (16 rows each -> 64 rows!)
    uint32_t wave_n = wave & 1u; // 0..1 (32 cols each -> 64 cols!)

    __shared__ int8_t s_a[64][272];  // 17.4 KB (16-byte aligned, loaded ONCE!)
    __shared__ int8_t s_b[2][64][80]; // 10.2 KB (double-buffered 64x64 K-tile)
    __shared__ float s_xsc[64];

    // Load A[64, 256] into LDS once for all hc_count streams (4 uint4/thread)
    uint32_t a_r_base = tid >> 4;        // 0..15
    uint32_t a_c = (tid & 15u) * 16u;    // 0, 16, ..., 240
    #pragma unroll
    for (uint32_t rr = 0u; rr < 64u; rr += 16u) {
        uint32_t r = rr + a_r_base;
        uint32_t gr = block_m + r;
        uint4 v = (gr < batch)
            ? *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)gr * 256u + a_c)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_a[r][a_c]) = v;
    }
    if (tid < 64u) {
        uint32_t gr = block_m + tid;
        s_xsc[tid] = (gr < batch) ? x_scales[gr] : 0.0f;
    }
    __syncthreads();

    uint32_t ld_r = tid >> 2;         // 0..63
    uint32_t ld_c = (tid & 3u) * 16u; // 0, 16, 32, 48

    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;
    uint32_t lr0_base = wave_m * 16u + (lane >> 4);

    float8 acc0 = {0,0,0,0,0,0,0,0};
    float8 acc1 = {0,0,0,0,0,0,0,0};

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t s_row_off = s * hidden;
        auto load_b16 = [&](uint32_t kt) -> uint4 {
            uint32_t local_col = block_n + ld_r;
            if (local_col < hidden) {
                uint32_t w_row = s_row_off + local_col;
                uint2 pk = *reinterpret_cast<const uint2*>(w_qs + (uint64_t)w_row * 128u + ((kt + ld_c) >> 1));
                return unpack_q4x16_to_i8x16(pk);
            }
            return make_uint4(0u, 0u, 0u, 0u);
        };

        float8 c0 = {0,0,0,0,0,0,0,0};
        float8 c1 = {0,0,0,0,0,0,0,0};

        *reinterpret_cast<uint4*>(&s_b[0][ld_r][ld_c]) = load_b16(0u);
        __syncthreads();

        uint32_t buf = 0u;
        #pragma unroll
        for (uint32_t kt = 0u; kt < 256u; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;
            uint4 pb = (next_kt < 256u) ? load_b16(next_kt) : make_uint4(0u, 0u, 0u, 0u);

            int8_v i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                FragI8 af, bf0, bf1;
                af.u  = *reinterpret_cast<const uint4*>(&s_a[a_r0][kt + ks]);
                bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks]);
                bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks]);
                i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf0.vec, i0, false);
                i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf1.vec, i1, false);
            }

            uint32_t grp = kt >> 6;
            float ws0 = (col0 < hidden) ? w_scales[(uint64_t)(s_row_off + col0) * 4u + grp] : 0.0f;
            float ws1 = (col1 < hidden) ? w_scales[(uint64_t)(s_row_off + col1) * 4u + grp] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                c0[j] = fmaf((float)i0[j], ws0, c0[j]);
                c1[j] = fmaf((float)i1[j], ws1, c1[j]);
            }

            if (next_kt < 256u) {
                *reinterpret_cast<uint4*>(&s_b[next_buf][ld_r][ld_c]) = pb;
                __syncthreads();
                buf = next_buf;
            }
        }

        if (col0 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t lr0 = lr0_base + j * 2u;
                uint32_t r0 = block_m + lr0;
                if (r0 < batch) {
                    float hn = bf16_to_f32(h_norm_bf16[((uint64_t)r0 * hc_count + s) * hidden + col0]);
                    acc0[j] = fmaf(sigmoid_f32(c0[j] * s_xsc[lr0]), hn, acc0[j]);
                }
            }
        }
        if (col1 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t lr0 = lr0_base + j * 2u;
                uint32_t r0 = block_m + lr0;
                if (r0 < batch) {
                    float hn = bf16_to_f32(h_norm_bf16[((uint64_t)r0 * hc_count + s) * hidden + col1]);
                    acc1[j] = fmaf(sigmoid_f32(c1[j] * s_xsc[lr0]), hn, acc1[j]);
                }
            }
        }
        __syncthreads();
    }

    float inv_hc = 1.0f / (float)hc_count;
    if (col0 < hidden) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = block_m + lr0_base + j * 2u;
            if (r0 < batch) mixed_out[(uint64_t)r0 * hidden + col0] = acc0[j] * inv_hc;
        }
    }
    if (col1 < hidden) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = block_m + lr0_base + j * 2u;
            if (r0 < batch) mixed_out[(uint64_t)r0 * hidden + col1] = acc1[j] * inv_hc;
        }
    }
}

// ============================================================================
// [12] RDNA 3.5 Hardware INT8 WMMA (2x BF16 rate!) W8A8 Q8_G32 Dense GEMM:
//      Y_f32[B, M] = (X_i8[B, K] * X_scale[B]) * (W_i8[M, K] * W_scale[M, K/32])^T
// Block tile: 128 x 64 (B x M), K tile = 64 (2x Q8_G32 scale groups, uint4 loads!),
// 256 threads (4x2 Wave32 grid, 2x2 WMMA tiles). Halves barriers vs K32!
// Grid: ((M + 63) / 64, (B + 127) / 128, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void wmma_i8_gemm_q8g32_f32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    float* __restrict__ y,
    uint32_t batch,
    uint32_t m,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (batch == 0u || m == 0u || k == 0u) return;

    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 32 rows each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols each
    uint32_t block_m = blockIdx.y * 128u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ int8_t s_a[2][128][80]; // 20.48 KB (16-byte aligned!)
    __shared__ int8_t s_b[2][64][80];  // 10.24 KB (16-byte aligned!)

    float8 c00 = {0,0,0,0,0,0,0,0};
    float8 c01 = {0,0,0,0,0,0,0,0};
    float8 c10 = {0,0,0,0,0,0,0,0};
    float8 c11 = {0,0,0,0,0,0,0,0};

    // 256 threads: 64 rows * 4 threads/row -> 16 bytes (uint4) each!
    uint32_t ld_r = tid >> 2;          // 0..63
    uint32_t ld_c = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint64_t row_s_elems = k >> 5;

    auto load_a16 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < batch && (kt + ld_c) < k) {
            return *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)row * k + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_b16 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < m && (kt + ld_c) < k) {
            return *reinterpret_cast<const uint4*>(w_qs + (uint64_t)row * k + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    // Prologue kt = 0
    {
        *reinterpret_cast<uint4*>(&s_a[0][ld_r][ld_c])       = load_a16(block_m + ld_r, 0u);
        *reinterpret_cast<uint4*>(&s_a[0][ld_r + 64u][ld_c]) = load_a16(block_m + ld_r + 64u, 0u);
        *reinterpret_cast<uint4*>(&s_b[0][ld_r][ld_c])       = load_b16(block_n + ld_r, 0u);
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 32u + lane16;
    uint32_t a_r1 = a_r0 + 16u;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    uint32_t buf = 0u;
    for (uint32_t kt = 0u; kt < k; kt += 64u) {
        uint32_t next_kt = kt + 64u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pa1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
        if (next_kt < k) {
            pa0 = load_a16(block_m + ld_r, next_kt);
            pa1 = load_a16(block_m + ld_r + 64u, next_kt);
            pb0 = load_b16(block_n + ld_r, next_kt);
        }

        union FragI8 { int4_v vec; uint4 u; };
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            uint32_t ks_base = sub * 32u;
            if (kt + ks_base >= k) break;

            int8_v i00 = {0,0,0,0,0,0,0,0};
            int8_v i01 = {0,0,0,0,0,0,0,0};
            int8_v i10 = {0,0,0,0,0,0,0,0};
            int8_v i11 = {0,0,0,0,0,0,0,0};

            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                FragI8 af0, af1, bf0, bf1;
                af0.u = *reinterpret_cast<const uint4*>(&s_a[buf][a_r0][ks_base + ks]);
                af1.u = *reinterpret_cast<const uint4*>(&s_a[buf][a_r1][ks_base + ks]);
                bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks_base + ks]);
                bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks_base + ks]);
                i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0.vec, true, bf0.vec, i00, false);
                i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0.vec, true, bf1.vec, i01, false);
                i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1.vec, true, bf0.vec, i10, false);
                i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1.vec, true, bf1.vec, i11, false);
            }

            uint32_t grp = (kt + ks_base) >> 5;
            float ws0 = (col0 < m) ? w_scales[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
            float ws1 = (col1 < m) ? w_scales[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                c00[j] = fmaf((float)i00[j], ws0, c00[j]);
                c10[j] = fmaf((float)i10[j], ws0, c10[j]);
                c01[j] = fmaf((float)i01[j], ws1, c01[j]);
                c11[j] = fmaf((float)i11[j], ws1, c11[j]);
            }
        }

        if (next_kt < k) {
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r][ld_c])       = pa0;
            *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r + 64u][ld_c]) = pa1;
            *reinterpret_cast<uint4*>(&s_b[next_buf][ld_r][ld_c])       = pb0;
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t row0_base = block_m + wave_m * 32u + (lane >> 4);
    uint32_t row1_base = row0_base + 16u;

    if (col0 < m) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = row0_base + j * 2u;
            if (r0 < batch) y[(uint64_t)r0 * m + col0] = c00[j] * x_scales[r0];
            uint32_t r1 = row1_base + j * 2u;
            if (r1 < batch) y[(uint64_t)r1 * m + col0] = c10[j] * x_scales[r1];
        }
    }
    if (col1 < m) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = row0_base + j * 2u;
            if (r0 < batch) y[(uint64_t)r0 * m + col1] = c01[j] * x_scales[r0];
            uint32_t r1 = row1_base + j * 2u;
            if (r1 < batch) y[(uint64_t)r1 * m + col1] = c11[j] * x_scales[r1];
        }
    }
}

// ============================================================================
// [13] Hardware INT8 WMMA W8A8 Grouped MoE Gate+Up+SwiGLU for Q8_G32!
// Block tile: 64 tokens x 64 cols, K tile = 64 (= 2 Q8_G32 groups), uint4 16-byte loads!
// Double-buffered LDS = 30.7 KB (2x load width + 2x fewer __syncthreads() vs K32!).
// Grid: ((inter_dim + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_gate_up_swiglu_i8_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ x_i8,        // [B, hidden]
    const float* __restrict__ x_scales,     // [B]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    float* __restrict__ out_h,              // [B, top_k, inter_dim]
    uint32_t top_k,
    uint32_t inter_dim,
    uint32_t hidden,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= inter_dim) return;

    uint64_t row_q_bytes = hidden;
    uint64_t row_s_elems = hidden >> 5;
    uint64_t exp_q_off = (uint64_t)expert * (2u * inter_dim) * row_q_bytes;
    uint64_t exp_s_off = (uint64_t)expert * (2u * inter_dim) * row_s_elems;
    const int8_t* wg_qs = w_qs + exp_q_off;
    const int8_t* wu_qs = w_qs + exp_q_off + (uint64_t)inter_dim * row_q_bytes;
    const float* wg_sc = w_scales + exp_s_off;
    const float* wu_sc = w_scales + exp_s_off + (uint64_t)inter_dim * row_s_elems;
    uint32_t e_base = expert * max_b;

    __shared__ int8_t s_a[2][64][80];   // 10.24 KB (16-byte aligned)
    __shared__ int8_t s_bg[2][64][80];  // 10.24 KB
    __shared__ int8_t s_bu[2][64][80];  // 10.24 KB
    __shared__ uint32_t s_tk[64];
    __shared__ uint32_t s_sl[64];
    __shared__ float s_xsc[64];

    // 256 threads: 64 rows * 4 threads/row -> 16 bytes (uint4) each!
    uint32_t ld_r = tid >> 2;        // 0..63
    uint32_t ld_c = (tid & 3u) << 4; // 0, 16, 32, 48
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    auto load_a16 = [&](uint32_t rem, uint32_t kt) -> uint4 {
        if (ld_r < rem && (kt + ld_c) < hidden) {
            return *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)s_tk[ld_r] * hidden + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_w16 = [&](const int8_t* qs, uint32_t row, uint32_t kt) -> uint4 {
        if (row < inter_dim && (kt + ld_c) < hidden) {
            return *reinterpret_cast<const uint4*>(qs + (uint64_t)row * row_q_bytes + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 64u) {
        uint32_t rem = cnt - t0;
        if (rem > 64u) rem = 64u;
        if (tid < rem) {
            uint32_t tk = exp_tokens[e_base + t0 + tid];
            s_tk[tid] = tk;
            s_sl[tid] = exp_slots[e_base + t0 + tid];
            s_xsc[tid] = x_scales[tk];
        }
        __syncthreads();

        float8 cg0 = {0,0,0,0,0,0,0,0}, cg1 = {0,0,0,0,0,0,0,0};
        float8 cu0 = {0,0,0,0,0,0,0,0}, cu1 = {0,0,0,0,0,0,0,0};

        {
            *reinterpret_cast<uint4*>(&s_a[0][ld_r][ld_c])  = load_a16(rem, 0u);
            *reinterpret_cast<uint4*>(&s_bg[0][ld_r][ld_c]) = load_w16(wg_qs, block_n + ld_r, 0u);
            *reinterpret_cast<uint4*>(&s_bu[0][ld_r][ld_c]) = load_w16(wu_qs, block_n + ld_r, 0u);
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < hidden; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;

            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            uint4 pg = make_uint4(0u, 0u, 0u, 0u);
            uint4 pu = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < hidden) {
                pa = load_a16(rem, next_kt);
                pg = load_w16(wg_qs, block_n + ld_r, next_kt);
                pu = load_w16(wu_qs, block_n + ld_r, next_kt);
            }

            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                uint32_t ks_base = sub * 32u;
                if (kt + ks_base >= hidden) break;

                int8_v ig0 = {0,0,0,0,0,0,0,0}, ig1 = {0,0,0,0,0,0,0,0};
                int8_v iu0 = {0,0,0,0,0,0,0,0}, iu1 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                    FragI8 af, bfg0, bfg1, bfu0, bfu1;
                    af.u   = *reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks_base + ks]);
                    bfg0.u = *reinterpret_cast<const uint4*>(&s_bg[buf][b_r0][ks_base + ks]);
                    bfg1.u = *reinterpret_cast<const uint4*>(&s_bg[buf][b_r1][ks_base + ks]);
                    bfu0.u = *reinterpret_cast<const uint4*>(&s_bu[buf][b_r0][ks_base + ks]);
                    bfu1.u = *reinterpret_cast<const uint4*>(&s_bu[buf][b_r1][ks_base + ks]);
                    ig0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfg0.vec, ig0, false);
                    ig1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfg1.vec, ig1, false);
                    iu0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfu0.vec, iu0, false);
                    iu1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bfu1.vec, iu1, false);
                }

                uint32_t grp = (kt + ks_base) >> 5;
                float sg0 = (col0 < inter_dim) ? wg_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
                float sg1 = (col1 < inter_dim) ? wg_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
                float su0 = (col0 < inter_dim) ? wu_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
                float su1 = (col1 < inter_dim) ? wu_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    cg0[j] = fmaf((float)ig0[j], sg0, cg0[j]);
                    cg1[j] = fmaf((float)ig1[j], sg1, cg1[j]);
                    cu0[j] = fmaf((float)iu0[j], su0, cu0[j]);
                    cu1[j] = fmaf((float)iu1[j], su1, cu1[j]);
                }
            }

            if (next_kt < hidden) {
                *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r][ld_c])  = pa;
                *reinterpret_cast<uint4*>(&s_bg[next_buf][ld_r][ld_c]) = pg;
                *reinterpret_cast<uint4*>(&s_bu[next_buf][ld_r][ld_c]) = pu;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col0 < inter_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    float xs = s_xsc[r];
                    out_h[((uint64_t)s_tk[r] * top_k + s_sl[r]) * inter_dim + col0] =
                        silu_f32(cg0[j] * xs) * (cu0[j] * xs);
                }
            }
        }
        if (col1 < inter_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    float xs = s_xsc[r];
                    out_h[((uint64_t)s_tk[r] * top_k + s_sl[r]) * inter_dim + col1] =
                        silu_f32(cg1[j] * xs) * (cu1[j] * xs);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [14] Hardware INT8 WMMA W8A8 Grouped MoE Down + Scatter-Add for Q8_G32!
// Block tile: 64 tokens x 64 hidden rows, K tile = 64 (= 2 Q8_G32 groups), uint4 loads!
// Double-buffered LDS = 20.5 KB (3 blocks/WGP residency!).
// Grid: ((hidden + 63) / 64, num_experts, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ void moe_grouped_down_accum_i8_q8g32(
    const int8_t* __restrict__ w_qs,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ h_i8,        // [B * top_k, inter_dim]
    const float* __restrict__ h_scales,     // [B * top_k]
    const uint32_t* __restrict__ exp_counts,
    const uint32_t* __restrict__ exp_tokens,
    const uint32_t* __restrict__ exp_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out_y,              // [B, hidden] (pre-zeroed)
    uint32_t top_k,
    uint32_t hidden,
    uint32_t inter_dim,
    uint32_t max_b
) {
    uint32_t expert = blockIdx.y;
    uint32_t cnt = exp_counts[expert];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;
    uint32_t block_n = blockIdx.x * 64u;
    if (block_n >= hidden) return;

    uint64_t row_q_bytes = inter_dim;
    uint64_t row_s_elems = inter_dim >> 5;
    const int8_t* wd_qs = w_qs + (uint64_t)expert * hidden * row_q_bytes;
    const float* wd_sc = w_scales + (uint64_t)expert * hidden * row_s_elems;
    uint32_t e_base = expert * max_b;

    __shared__ int8_t s_a[2][64][80];   // 10.24 KB (16-byte aligned)
    __shared__ int8_t s_b[2][64][80];   // 10.24 KB
    __shared__ uint32_t s_tk[64];
    __shared__ uint32_t s_row_h[64];
    __shared__ float s_rw_hs[64];

    uint32_t ld_r = tid >> 2;
    uint32_t ld_c = (tid & 3u) << 4;
    uint32_t lane16 = lane & 15u;
    uint32_t a_row = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;

    auto load_h16 = [&](uint32_t rem, uint32_t kt) -> uint4 {
        if (ld_r < rem && (kt + ld_c) < inter_dim) {
            return *reinterpret_cast<const uint4*>(
                h_i8 + (uint64_t)s_row_h[ld_r] * inter_dim + kt + ld_c
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_w16 = [&](uint32_t row, uint32_t kt) -> uint4 {
        if (row < hidden && (kt + ld_c) < inter_dim) {
            return *reinterpret_cast<const uint4*>(wd_qs + (uint64_t)row * row_q_bytes + kt + ld_c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 64u) {
        uint32_t rem = cnt - t0;
        if (rem > 64u) rem = 64u;
        if (tid < rem) {
            uint32_t tk = exp_tokens[e_base + t0 + tid];
            uint32_t sl = exp_slots[e_base + t0 + tid];
            uint32_t rh = tk * top_k + sl;
            s_tk[tid] = tk;
            s_row_h[tid] = rh;
            s_rw_hs[tid] = exp_weights[e_base + t0 + tid] * h_scales[rh];
        }
        __syncthreads();

        float8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};

        {
            *reinterpret_cast<uint4*>(&s_a[0][ld_r][ld_c]) = load_h16(rem, 0u);
            *reinterpret_cast<uint4*>(&s_b[0][ld_r][ld_c]) = load_w16(block_n + ld_r, 0u);
        }
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t kt = 0u; kt < inter_dim; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;

            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            uint4 pw = make_uint4(0u, 0u, 0u, 0u);
            if (next_kt < inter_dim) {
                pa = load_h16(rem, next_kt);
                pw = load_w16(block_n + ld_r, next_kt);
            }

            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                uint32_t ks_base = sub * 32u;
                if (kt + ks_base >= inter_dim) break;

                int8_v i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                    FragI8 af, bf0, bf1;
                    af.u  = *reinterpret_cast<const uint4*>(&s_a[buf][a_row][ks_base + ks]);
                    bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks_base + ks]);
                    bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks_base + ks]);
                    i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf0.vec, i0, false);
                    i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf1.vec, i1, false);
                }

                uint32_t grp = (kt + ks_base) >> 5;
                float sw0 = (col0 < hidden) ? wd_sc[(uint64_t)col0 * row_s_elems + grp] : 0.0f;
                float sw1 = (col1 < hidden) ? wd_sc[(uint64_t)col1 * row_s_elems + grp] : 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    c0[j] = fmaf((float)i0[j], sw0, c0[j]);
                    c1[j] = fmaf((float)i1[j], sw1, c1[j]);
                }
            }

            if (next_kt < inter_dim) {
                *reinterpret_cast<uint4*>(&s_a[next_buf][ld_r][ld_c]) = pa;
                *reinterpret_cast<uint4*>(&s_b[next_buf][ld_r][ld_c]) = pw;
                __syncthreads();
                buf = next_buf;
            }
        }

        uint32_t row_base = wave_m * 16u + (lane >> 4);
        if (col0 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    atomicAdd(&out_y[(uint64_t)s_tk[r] * hidden + col0], s_rw_hs[r] * c0[j]);
                }
            }
        }
        if (col1 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t r = row_base + j * 2u;
                if (r < rem) {
                    atomicAdd(&out_y[(uint64_t)s_tk[r] * hidden + col1], s_rw_hs[r] * c1[j]);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// [15] 4-in-1 Fused INT8 WMMA HC Up + Sigmoid Gated Mean for Q8_G32!
// Eliminates hc_up_logits [B, 4, 2048] (5.1 GB DRAM/chunk!) and cuts HC from 503ms -> ~100ms!
// Grid: ((hidden + 63) / 64, (batch + 63) / 64, 1), Block: (256, 1, 1). Requires k == 256.
// ============================================================================
extern "C" __global__ void wmma_i8_hc_up_gated_mean_q8g32(
    const int8_t* __restrict__ w_qs,          // [hc_count * hidden, 256]
    const float* __restrict__ w_scales,       // [hc_count * hidden, 8]
    const int8_t* __restrict__ x_i8,          // [B, 256]
    const float* __restrict__ x_scales,       // [B]
    const uint16_t* __restrict__ h_norm_bf16, // [B, hc_count, hidden] BF16
    float* __restrict__ mixed_out,            // [B, hidden]
    uint32_t batch,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t block_n = blockIdx.x * 64u;
    uint32_t block_m = blockIdx.y * 64u;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lane16 = lane & 15u;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;

    __shared__ int8_t s_a[64][272];   // 17.4 KB (loaded ONCE!)
    __shared__ int8_t s_b[2][64][80]; // 10.2 KB (double-buffered 64x64 K-tile)
    __shared__ float s_xsc[64];

    uint32_t a_r_base = tid >> 4;
    uint32_t a_c = (tid & 15u) * 16u;
    #pragma unroll
    for (uint32_t rr = 0u; rr < 64u; rr += 16u) {
        uint32_t r = rr + a_r_base;
        uint32_t gr = block_m + r;
        uint4 v = (gr < batch)
            ? *reinterpret_cast<const uint4*>(x_i8 + (uint64_t)gr * 256u + a_c)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_a[r][a_c]) = v;
    }
    if (tid < 64u) {
        uint32_t gr = block_m + tid;
        s_xsc[tid] = (gr < batch) ? x_scales[gr] : 0.0f;
    }
    __syncthreads();

    uint32_t ld_r = tid >> 2;
    uint32_t ld_c = (tid & 3u) * 16u;
    uint32_t a_r0 = wave_m * 16u + lane16;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;
    uint32_t col0 = block_n + b_r0;
    uint32_t col1 = block_n + b_r1;
    uint32_t lr0_base = wave_m * 16u + (lane >> 4);

    float8 acc0 = {0,0,0,0,0,0,0,0};
    float8 acc1 = {0,0,0,0,0,0,0,0};

    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t s_row_off = s * hidden;
        auto load_b16 = [&](uint32_t kt) -> uint4 {
            uint32_t local_col = block_n + ld_r;
            if (local_col < hidden) {
                uint32_t w_row = s_row_off + local_col;
                return *reinterpret_cast<const uint4*>(w_qs + (uint64_t)w_row * 256u + kt + ld_c);
            }
            return make_uint4(0u, 0u, 0u, 0u);
        };

        float8 c0 = {0,0,0,0,0,0,0,0};
        float8 c1 = {0,0,0,0,0,0,0,0};

        *reinterpret_cast<uint4*>(&s_b[0][ld_r][ld_c]) = load_b16(0u);
        __syncthreads();

        uint32_t buf = 0u;
        #pragma unroll
        for (uint32_t kt = 0u; kt < 256u; kt += 64u) {
            uint32_t next_kt = kt + 64u;
            uint32_t next_buf = buf ^ 1u;
            uint4 pb = (next_kt < 256u) ? load_b16(next_kt) : make_uint4(0u, 0u, 0u, 0u);

            union FragI8 { int4_v vec; uint4 u; };
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                uint32_t ks_base = sub * 32u;
                int8_v i0 = {0,0,0,0,0,0,0,0}, i1 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                    FragI8 af, bf0, bf1;
                    af.u  = *reinterpret_cast<const uint4*>(&s_a[a_r0][kt + ks_base + ks]);
                    bf0.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r0][ks_base + ks]);
                    bf1.u = *reinterpret_cast<const uint4*>(&s_b[buf][b_r1][ks_base + ks]);
                    i0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf0.vec, i0, false);
                    i1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af.vec, true, bf1.vec, i1, false);
                }
                uint32_t grp = (kt + ks_base) >> 5;
                float ws0 = (col0 < hidden) ? w_scales[(uint64_t)(s_row_off + col0) * 8u + grp] : 0.0f;
                float ws1 = (col1 < hidden) ? w_scales[(uint64_t)(s_row_off + col1) * 8u + grp] : 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    c0[j] = fmaf((float)i0[j], ws0, c0[j]);
                    c1[j] = fmaf((float)i1[j], ws1, c1[j]);
                }
            }

            if (next_kt < 256u) {
                *reinterpret_cast<uint4*>(&s_b[next_buf][ld_r][ld_c]) = pb;
                __syncthreads();
                buf = next_buf;
            }
        }

        if (col0 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t lr0 = lr0_base + j * 2u;
                uint32_t r0 = block_m + lr0;
                if (r0 < batch) {
                    float hn = bf16_to_f32(h_norm_bf16[((uint64_t)r0 * hc_count + s) * hidden + col0]);
                    acc0[j] = fmaf(sigmoid_f32(c0[j] * s_xsc[lr0]), hn, acc0[j]);
                }
            }
        }
        if (col1 < hidden) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t lr0 = lr0_base + j * 2u;
                uint32_t r0 = block_m + lr0;
                if (r0 < batch) {
                    float hn = bf16_to_f32(h_norm_bf16[((uint64_t)r0 * hc_count + s) * hidden + col1]);
                    acc1[j] = fmaf(sigmoid_f32(c1[j] * s_xsc[lr0]), hn, acc1[j]);
                }
            }
        }
        __syncthreads();
    }

    float inv_hc = 1.0f / (float)hc_count;
    if (col0 < hidden) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = block_m + lr0_base + j * 2u;
            if (r0 < batch) mixed_out[(uint64_t)r0 * hidden + col0] = acc0[j] * inv_hc;
        }
    }
    if (col1 < hidden) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t r0 = block_m + lr0_base + j * 2u;
            if (r0 < batch) mixed_out[(uint64_t)r0 * hidden + col1] = acc1[j] * inv_hc;
        }
    }
}
