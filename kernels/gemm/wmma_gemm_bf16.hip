#include <hip/hip_runtime.h>
#include <stdint.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));

// High-throughput Prefill RDNA 3.5 (gfx1151) Hardware WMMA 16x16x16 BF16 -> FP32 GEMM:
//   C[M, N] = A[M, K] * B[N, K]^T
//
// Tiling hierarchy (empirically fastest on Radeon 8060S: 19.56 TFLOPS @ 1024x2048x2048):
//   - Block tile: 128 x 64 (M x N), K tile = 32
//   - Threads/block: 256 (8 Wave32 arranged as 4x2 wave grid)
//   - Per-Wave register tile: 32 x 32 = 2x2 grid of 16x16 WMMA accumulators (4x float8)
//   - Global loads: 128-bit uint4 vectorized (8x BF16 per load) with register prefetching
//   - LDS: double-buffered with +8 padding (30 KB total, >=2 blocks/WGP residency)
//
// Requires K % 32 == 0 (all Qwen4-35B-A3B hidden/inter/head dims satisfy K % 64 == 0).
// Grid: ((N + 63) / 64, (M + 127) / 128, 1), Block: (256, 1, 1).
extern "C" __global__ void wmma_gemm_bf16_nt_f32(
    const uint16_t* __restrict__ a_bf16, // [M, K]
    const uint16_t* __restrict__ b_bf16, // [N, K]
    float* __restrict__ c_f32,           // [M, N]
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    if (k == 0u) return;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;    // 0..7
    uint32_t wave_m = wave >> 1; // 0..3 -> 32 rows each
    uint32_t wave_n = wave & 1u; // 0..1 -> 32 cols each

    uint32_t block_m = blockIdx.y * 128u;
    uint32_t block_n = blockIdx.x * 64u;

    __shared__ uint16_t s_a[2][128][40];
    __shared__ uint16_t s_b[2][64][40];

    float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t ld_row0 = tid >> 2;         // 0..63
    uint32_t ld_row1 = ld_row0 + 64u;    // 64..127
    uint32_t ld_col = (tid & 3u) << 3;   // 0, 8, 16, 24

    auto load_u4_safe = [](const uint16_t* base, uint32_t row, uint32_t limit, uint32_t k_stride, uint32_t col) -> uint4 {
        if (row < limit) {
            return *reinterpret_cast<const uint4*>(base + (uint64_t)row * k_stride + col);
        }
        return make_uint4(0, 0, 0, 0);
    };

    auto store_u4_lds = [](uint16_t* dst, uint4 v) {
        *reinterpret_cast<uint4*>(dst) = v;
    };

    // Prologue: load first K tile (kt = 0) into buffer 0
    {
        uint4 a0 = load_u4_safe(a_bf16, block_m + ld_row0, m, k, ld_col);
        uint4 a1 = load_u4_safe(a_bf16, block_m + ld_row1, m, k, ld_col);
        uint4 b0 = load_u4_safe(b_bf16, block_n + ld_row0, n, k, ld_col);
        store_u4_lds(&s_a[0][ld_row0][ld_col], a0);
        store_u4_lds(&s_a[0][ld_row1][ld_col], a1);
        store_u4_lds(&s_b[0][ld_row0][ld_col], b0);
    }
    __syncthreads();

    uint32_t lane16 = lane & 15u;
    uint32_t a_r0 = wave_m * 32u + lane16;
    uint32_t a_r1 = a_r0 + 16u;
    uint32_t b_r0 = wave_n * 32u + lane16;
    uint32_t b_r1 = b_r0 + 16u;

    uint32_t buf = 0;
    for (uint32_t kt = 0; kt < k; kt += 32u) {
        uint32_t next_kt = kt + 32u;
        uint32_t next_buf = buf ^ 1u;

        uint4 pa0 = make_uint4(0, 0, 0, 0);
        uint4 pa1 = make_uint4(0, 0, 0, 0);
        uint4 pb0 = make_uint4(0, 0, 0, 0);
        if (next_kt < k) {
            pa0 = load_u4_safe(a_bf16, block_m + ld_row0, m, k, next_kt + ld_col);
            pa1 = load_u4_safe(a_bf16, block_m + ld_row1, m, k, next_kt + ld_col);
            pb0 = load_u4_safe(b_bf16, block_n + ld_row0, n, k, next_kt + ld_col);
        }

        union Frag16 {
            short16 vec;
            uint4 u[2];
        };

        #pragma unroll
        for (uint32_t k_sub = 0; k_sub < 32u; k_sub += 16u) {
            // 16-byte aligned uint4 loads from LDS (avoids 32-byte alignment UB on short16*)
            Frag16 af0, af1, bf0, bf1;
            const uint4* sa0 = reinterpret_cast<const uint4*>(&s_a[buf][a_r0][k_sub]);
            const uint4* sa1 = reinterpret_cast<const uint4*>(&s_a[buf][a_r1][k_sub]);
            const uint4* sb0 = reinterpret_cast<const uint4*>(&s_b[buf][b_r0][k_sub]);
            const uint4* sb1 = reinterpret_cast<const uint4*>(&s_b[buf][b_r1][k_sub]);
            af0.u[0] = sa0[0]; af0.u[1] = sa0[1];
            af1.u[0] = sa1[0]; af1.u[1] = sa1[1];
            bf0.u[0] = sb0[0]; bf0.u[1] = sb0[1];
            bf1.u[0] = sb1[0]; bf1.u[1] = sb1[1];

            c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf0.vec, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0.vec, bf1.vec, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1.vec, bf0.vec, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1.vec, bf1.vec, c11);
        }

        if (next_kt < k) {
            store_u4_lds(&s_a[next_buf][ld_row0][ld_col], pa0);
            store_u4_lds(&s_a[next_buf][ld_row1][ld_col], pa1);
            store_u4_lds(&s_b[next_buf][ld_row0][ld_col], pb0);
            __syncthreads();
            buf = next_buf;
        }
    }

    uint32_t col0 = block_n + wave_n * 32u + lane16;
    uint32_t col1 = col0 + 16u;
    uint32_t row0_base = block_m + wave_m * 32u + (lane >> 4);
    uint32_t row1_base = row0_base + 16u;

    if (col0 < n) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r0 = row0_base + i * 2u;
            if (r0 < m) c_f32[(uint64_t)r0 * n + col0] = c00[i];
            uint32_t r1 = row1_base + i * 2u;
            if (r1 < m) c_f32[(uint64_t)r1 * n + col0] = c10[i];
        }
    }
    if (col1 < n) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r0 = row0_base + i * 2u;
            if (r0 < m) c_f32[(uint64_t)r0 * n + col1] = c01[i];
            uint32_t r1 = row1_base + i * 2u;
            if (r1 < m) c_f32[(uint64_t)r1 * n + col1] = c11[i];
        }
    }
}
