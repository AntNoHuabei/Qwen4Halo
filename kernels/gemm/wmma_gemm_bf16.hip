#include <hip/hip_runtime.h>
#include <stdint.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8  __attribute__((ext_vector_type(8)));

// Prefill-oriented RDNA 3.5 (gfx1151) Hardware WMMA 16x16x16 BF16 -> FP32 GEMM:
//   C[M, N] = A[M, K] * B[N, K]^T
//
// Layout:
//   A: [M, K] row-major BF16 (activations / tokens)
//   B: [N, K] row-major BF16 (weights — zero transpose needed!)
//   C: [M, N] row-major FP32
//
// Block tiling: 32x32 output tile per block (2x2 grid of 16x16 Wave32 WMMA tiles, 128 threads/block).
// K tile = 16 loaded cooperatively into LDS (zero bank conflicts via padded stride = 16+8=24).
// Requires M, N, K multiples of 16 (Prefill pads token dim M to multiple of 16; all Qwen4 N, K are multiples of 64).
// Grid: (N / 32, M / 32, 1), Block: (128, 1, 1).
extern "C" __global__ void wmma_gemm_bf16_nt_f32(
    const uint16_t* __restrict__ a_bf16, // [M, K]
    const uint16_t* __restrict__ b_bf16, // [N, K]
    float* __restrict__ c_f32,           // [M, N]
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5; // 0..3 -> 2x2 wave grid
    uint32_t wave_m = wave >> 1; // 0 or 1
    uint32_t wave_n = wave & 1u; // 0 or 1

    uint32_t block_m = blockIdx.y * 32u;
    uint32_t block_n = blockIdx.x * 32u;

    // LDS tiles with +8 padding to avoid bank conflicts (32 rows x 24 shorts = 1536 bytes each)
    __shared__ uint16_t s_a[32][24];
    __shared__ uint16_t s_b[32][24];

    float8 c_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Cooperative load mapping: 128 threads load 32x16 = 512 uint16_t (4 uint16_t = 1 uint2 per thread)
    uint32_t load_row = tid >> 2;        // 0..31
    uint32_t load_col = (tid & 3u) << 2; // 0, 4, 8, 12

    uint32_t a_row_local = wave_m * 16u + (lane & 15u);
    uint32_t b_row_local = wave_n * 16u + (lane & 15u);

    for (uint32_t kt = 0; kt < k; kt += 16u) {
        // Load 32x16 tile of A and 32x16 tile of B into LDS
        uint32_t gm = block_m + load_row;
        uint32_t gn = block_n + load_row;

        if (gm < m) {
            const uint2* a_ptr = reinterpret_cast<const uint2*>(a_bf16 + (uint64_t)gm * k + kt + load_col);
            uint2 v = *a_ptr;
            uint16_t* dst = &s_a[load_row][load_col];
            dst[0] = (uint16_t)(v.x & 0xFFFFu);
            dst[1] = (uint16_t)(v.x >> 16);
            dst[2] = (uint16_t)(v.y & 0xFFFFu);
            dst[3] = (uint16_t)(v.y >> 16);
        } else {
            uint16_t* dst = &s_a[load_row][load_col];
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }

        if (gn < n) {
            const uint2* b_ptr = reinterpret_cast<const uint2*>(b_bf16 + (uint64_t)gn * k + kt + load_col);
            uint2 v = *b_ptr;
            uint16_t* dst = &s_b[load_row][load_col];
            dst[0] = (uint16_t)(v.x & 0xFFFFu);
            dst[1] = (uint16_t)(v.x >> 16);
            dst[2] = (uint16_t)(v.y & 0xFFFFu);
            dst[3] = (uint16_t)(v.y >> 16);
        } else {
            uint16_t* dst = &s_b[load_row][load_col];
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }

        __syncthreads();

        // Populate RDNA 3 / 3.5 Wave32 WMMA fragments (lanes 0..15 and 16..31 duplicate A & B)
        short16 a_frag;
        short16 b_frag;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            a_frag[i] = (short)s_a[a_row_local][i];
            b_frag[i] = (short)s_b[b_row_local][i];
        }

        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);

        __syncthreads();
    }

    // Store 16x16 WMMA output tile to C[M, N]
    // RDNA3 WMMA Wave32 C layout: lane 0..15 hold even rows (0,2,...,14), lane 16..31 hold odd rows (1,3,...,15)
    // wait: verify A*B^T orientation: builtin computes D[row, col] = sum_k A[row, k] * B[col, k]
    // where col = lane % 16, row = (lane / 16) + 2 * i  (for i = 0..7)
    uint32_t out_col = block_n + wave_n * 16u + (lane & 15u);
    uint32_t row_base = block_m + wave_m * 16u + (lane >> 4);
    if (out_col < n) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t out_row = row_base + i * 2u;
            if (out_row < m) {
                c_f32[(uint64_t)out_row * n + out_col] = c_frag[i];
            }
        }
    }
}
