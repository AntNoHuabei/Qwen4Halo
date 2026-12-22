#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

// GPU Embedding lookup: out[t, d] = bf16_to_f32(embed_table[token_ids[t], d])
// Grid: (num_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void embed_lookup_bf16_to_f32(
    const uint16_t* __restrict__ embed_table, // [vocab_size, hidden]
    const uint32_t* __restrict__ token_ids,   // [num_tokens]
    float* __restrict__ out,                  // [num_tokens, hidden]
    uint32_t num_tokens,
    uint32_t hidden
) {
    uint32_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    uint32_t id = token_ids[tok];
    const uint16_t* src = embed_table + (uint64_t)id * hidden;
    float* dst = out + (uint64_t)tok * hidden;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = bf16_to_f32(src[d]);
    }
}

// Append single-step K and V into KV cache at position `pos`.
// k_new / v_new: [num_kv_heads * head_dim]
// k_cache / v_cache: [max_seq_len, num_kv_heads * head_dim]
extern "C" __global__ void kv_cache_append_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    uint32_t pos,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    uint64_t dst_idx = (uint64_t)pos * kv_dim + i;
    k_cache[dst_idx] = k_new[i];
    v_cache[dst_idx] = v_new[i];
}

// Elementwise residual add: dst[i] += alpha * src[i]
extern "C" __global__ void vec_axpy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = fmaf(alpha, src[i], dst[i]);
}

// 4-stream Hyper-Connections linear stream mixing + block injection:
//   streams: [hc_count, hidden] (e.g. [4, 2048])
//   mix_mat: [hc_count, hc_count] (e.g. 4x4 stream mixing matrix)
//   inject_w: [hc_count] (per-stream injection weights for block output)
//   block_out: [hidden] (optional; if nullptr, only mixes streams)
//   out_streams: [hc_count, hidden]
//   out_streams[s, d] = sum_{r=0..hc-1} mix_mat[s, r] * streams[r, d] + inject_w[s] * block_out[d]
extern "C" __global__ void hc_mix_inject_f32(
    const float* __restrict__ streams,
    const float* __restrict__ mix_mat,
    const float* __restrict__ inject_w,
    const float* __restrict__ block_out,
    float* __restrict__ out_streams,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;

    float in_vals[8];
    for (uint32_t r = 0; r < hc_count; ++r) {
        in_vals[r] = streams[(uint64_t)r * hidden + d];
    }
    float bo = (block_out != nullptr) ? block_out[d] : 0.0f;

    for (uint32_t s = 0; s < hc_count; ++s) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < hc_count; ++r) {
            acc = fmaf(mix_mat[s * hc_count + r], in_vals[r], acc);
        }
        if (block_out != nullptr && inject_w != nullptr) {
            acc = fmaf(inject_w[s], bo, acc);
        }
        out_streams[(uint64_t)s * hidden + d] = acc;
    }
}
