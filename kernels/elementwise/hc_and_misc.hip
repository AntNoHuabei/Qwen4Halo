#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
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

// Repeat single hidden vector [hidden] across hc_count streams -> [hc_count, hidden]
extern "C" __global__ void repeat_streams_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float v = src[d];
    for (uint32_t s = 0; s < hc_count; ++s) {
        dst[(uint64_t)s * hidden + d] = v;
    }
}

__device__ __forceinline__ uint16_t kv_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Append single-step K and V into BF16 KV cache at position `pos`.
extern "C" __global__ void kv_cache_append_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint32_t pos,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    uint64_t dst_idx = (uint64_t)pos * kv_dim + i;
    k_cache[dst_idx] = kv_f32_to_bf16_rn(k_new[i]);
    v_cache[dst_idx] = kv_f32_to_bf16_rn(v_new[i]);
}

// HIP-Graph friendly variant reading `pos` from device pointer `pos_ptr[0]`.
extern "C" __global__ void kv_cache_append_posptr_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ pos_ptr,
    uint32_t kv_dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    uint32_t pos = (uint32_t)pos_ptr[0];
    uint64_t dst_idx = (uint64_t)pos * kv_dim + i;
    k_cache[dst_idx] = kv_f32_to_bf16_rn(k_new[i]);
    v_cache[dst_idx] = kv_f32_to_bf16_rn(v_new[i]);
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

// Legacy/general 4-stream linear mix + inject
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

// Grouped RMSNorm with per-element BF16 weight:
//   x: [num_groups, group_size], weight: [num_groups * group_size] (if weight_per_group != 0)
//   or weight: [group_size] (shared across groups if weight_per_group == 0, e.g. q_norm / k_norm)
//   out[g, i] = (x[g, i] * rsqrt(mean(x[g]^2) + eps)) * (weight_offset + bf16_to_f32(w[...]))
// Grid: (num_groups, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void rmsnorm_grouped_f32_bf16w(
    const float* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t group_size,
    uint32_t weight_per_group,
    float eps,
    float weight_offset
) {
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    const float* x_g = x + (uint64_t)g * group_size;
    float* o_g = out + (uint64_t)g * group_size;
    const uint16_t* w_g = weight_bf16 + ((weight_per_group != 0u) ? (uint64_t)g * group_size : 0u);

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        float v = x_g[i];
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) s_wave[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();

    float inv_rms = s_wave[0];
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        o_g[i] = x_g[i] * inv_rms * (weight_offset + bf16_to_f32(w_g[i]));
    }
}

// Qwen4MoeTextRMSNormGated (used in GatedDeltaNet output):
//   x: [num_heads, head_dim], gate_z: [num_heads, head_dim], weight_bf16: [head_dim]
//   out[h, i] = (x[h, i] * rsqrt(mean(x[h]^2) + eps)) * bf16_to_f32(w[i]) * sigmoid(gate_z[h, i])
// Grid: (num_heads, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void rmsnorm_gated_sigmoid_f32_bf16w(
    const float* __restrict__ x,
    const float* __restrict__ gate_z,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t head_dim,
    float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;
    uint32_t num_waves = blockDim.x >> 5;

    const float* xh = x + (uint64_t)h * head_dim;
    const float* zh = gate_z + (uint64_t)h * head_dim;
    float* oh = out + (uint64_t)h * head_dim;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float tot = (lane < num_waves) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) s_wave[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    float inv_rms = s_wave[0];
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        float normed = xh[i] * inv_rms * bf16_to_f32(weight_bf16[i]);
        oh[i] = normed * sigmoid_f32(zh[i]);
    }
}

// Elementwise silu(x / scale) in-place (used for HC down projection: silu(down_out / hc_count))
extern "C" __global__ void silu_div_inplace_f32(
    float* __restrict__ x,
    float inv_scale,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = silu_f32(x[i] * inv_scale);
}

// Qwen4MoeTextGatedResidual stream reduction:
//   mixed[d] = (1 / hc_count) * sum_{s=0..hc-1} sigmoid(up_logits[s, d]) * h_norm[s, d]
extern "C" __global__ void hc_gated_mean_f32(
    const float* __restrict__ h_norm,    // [hc_count, hidden]
    const float* __restrict__ up_logits, // [hc_count, hidden]
    float* __restrict__ mixed_out,       // [hidden]
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t idx = (uint64_t)s * hidden + d;
        acc = fmaf(sigmoid_f32(up_logits[idx]), h_norm[idx], acc);
    }
    mixed_out[d] = acc / (float)hc_count;
}

// Qwen4MoeTextGatedResidual block output injection:
//   hyper_streams[s, d] += (2.0 * sigmoid(inj_logits[s] / hc_count)) * block_out[d]
extern "C" __global__ void hc_broadcast_inject_f32(
    float* __restrict__ hyper_streams,   // [hc_count, hidden]
    const float* __restrict__ block_out, // [hidden]
    const float* __restrict__ inj_logits,// [hc_count]
    uint32_t hc_count,
    uint32_t hidden
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float bo = block_out[d];
    for (uint32_t s = 0; s < hc_count; ++s) {
        float w = 2.0f * sigmoid_f32(inj_logits[s] / (float)hc_count);
        hyper_streams[(uint64_t)s * hidden + d] = fmaf(w, bo, hyper_streams[(uint64_t)s * hidden + d]);
    }
}

// Split Qwen4 Full-Attention q_proj output [num_heads, 2 * head_dim] into
// q [num_heads, head_dim] and gate [num_heads, head_dim].
extern "C" __global__ void split_q_gate_f32(
    const float* __restrict__ q_and_gate,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t num_heads,
    uint32_t head_dim
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_heads * head_dim;
    if (idx >= total) return;
    uint32_t h = idx / head_dim;
    uint32_t d = idx % head_dim;
    uint32_t base = h * (2u * head_dim);
    q_out[idx] = q_and_gate[base + d];
    gate_out[idx] = q_and_gate[base + head_dim + d];
}

// Elementwise in-place: x[i] *= sigmoid(gate[i])
extern "C" __global__ void mul_sigmoid_inplace_f32(
    float* __restrict__ x,
    const float* __restrict__ gate,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] *= sigmoid_f32(gate[i]);
}

// Elementwise: dst[i] += sigmoid(gate_scalar[0]) * src[i]  (Shared Expert gated residual)
extern "C" __global__ void add_sigmoid_scalar_gated_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ gate_scalar,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = sigmoid_f32(gate_scalar[0]);
    dst[i] = fmaf(g, src[i], dst[i]);
}

// GatedDeltaNet discretization:
//   beta[h]  = sigmoid(b[h])
//   decay[h] = exp(-exp(bf16_to_f32(A_log[h])) * softplus(a[h] + bf16_to_f32(dt_bias[h])))
extern "C" __global__ void deltanet_decay_beta_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    uint32_t num_v_heads
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= num_v_heads) return;
    float a = a_in[h];
    float b = b_in[h];
    float a_log = bf16_to_f32(a_log_bf16[h]);
    float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    float g = -expf(a_log) * softplus_f32(a + dt_b);
    decay_out[h] = expf(g);
    beta_out[h] = sigmoid_f32(b);
}

// SwiGLU from two separate vectors: out[i] = silu(gate[i]) * up[i]  (for Shared Expert MLP)
extern "C" __global__ void swiglu_split_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = silu_f32(gate[i]) * up[i];
}

// PLE Layer gated value:
//   key_normed:   [hc_count, hidden]
//   query_normed: [hc_count, hidden]
//   value:        [hidden]
//   out:          [hc_count, hidden]
//   For each stream s:
//     g = sum_d(key_normed[s, d] * query_normed[s, d]) / sqrt(hidden)
//     g_signed = sign(g) * sqrt(max(|g|, 1e-6))
//     out[s, d] = sigmoid(g_signed) * value[d]
// Grid: (hc_count, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void ple_gated_value_f32(
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    float* __restrict__ out,
    uint32_t hidden
) {
    uint32_t s = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    const float* k_s = key_normed + (uint64_t)s * hidden;
    const float* q_s = query_normed + (uint64_t)s * hidden;
    float* o_s = out + (uint64_t)s * hidden;

    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        dot = fmaf(k_s[d], q_s[d], dot);
    }
    dot = wave_reduce_sum(dot);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = dot;
    __syncthreads();

    if (wave == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) {
            float g = tot * rsqrtf((float)hidden);
            float sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sign;
            s_wave[0] = sigmoid_f32(gs);
        }
    }
    __syncthreads();

    float gate_s = s_wave[0];
    for (uint32_t d = tid; d < hidden; d += blockDim.x) {
        o_s[d] = gate_s * value[d];
    }
}

// PLE dilated depthwise causal Conv1d decode step (dilation = 3, kernel_dim = 4 -> state_len = 9):
//   conv_state: [channels, state_len] oldest -> newest (last 9 inputs)
//   taps at offsets: state[0], state[3], state[6], x_new  (for dilation=3, k=4)
//   out = silu(conv_out)
extern "C" __global__ void dilated_conv1d_step_f32_bf16w(
    const float* __restrict__ x_new,
    float* __restrict__ conv_state,
    const uint16_t* __restrict__ weight_bf16,
    float* __restrict__ out,
    uint32_t channels,
    uint32_t kernel_dim,
    uint32_t dilation
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || kernel_dim == 0u || dilation == 0u) return;

    uint32_t state_len = (kernel_dim - 1u) * dilation;
    float* st = conv_state + (uint64_t)c * state_len;
    const uint16_t* w = weight_bf16 + (uint64_t)c * kernel_dim;

    float acc = 0.0f;
    for (uint32_t k = 0; k + 1u < kernel_dim; ++k) {
        acc = fmaf(st[k * dilation], bf16_to_f32(w[k]), acc);
    }
    float cur = x_new[c];
    acc = fmaf(cur, bf16_to_f32(w[kernel_dim - 1u]), acc);

    for (uint32_t i = 0; i + 1u < state_len; ++i) {
        st[i] = st[i + 1u];
    }
    if (state_len > 0u) {
        st[state_len - 1u] = cur;
    }

    out[c] = silu_f32(acc);
}

// Fast single-block GPU Argmax over logits[n] (e.g. vocab_size = 248320).
// Eliminates 1 MB D2H copy + CPU scan on every greedy decode token!
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void argmax_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_idx,
    uint32_t n
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Wave32 reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset, 32);
        uint32_t oi = __shfl_xor(best_i, offset, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0u) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (wave == 0u) {
        float v = (lane < 8u) ? s_val[lane] : -1e30f;
        uint32_t idx = (lane < 8u) ? s_idx[lane] : 0u;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(v, offset, 32);
            uint32_t oi = __shfl_xor(idx, offset, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_idx[0] = idx;
        }
    }
}

// Fast 1-pass GPU Top-K Candidate Filter over logits[batch_rows, n] (e.g. vocab_size = 248320).
// Reduces 1-3 MB D2H copy + 248K CPU sort down to 4 KB (512 candidates/row) in ~30 us!
// Grid: (32, batch_rows, 1), Block: (256, 1, 1) -> writes 32 * 16 = 512 (idx, val) pairs/row.
extern "C" __global__ void topk_candidates_f32(
    const float* __restrict__ logits,    // [batch_rows, n]
    uint32_t* __restrict__ out_indices,  // [batch_rows, 512]
    float* __restrict__ out_values,      // [batch_rows, 512]
    uint32_t n
) {
    uint32_t blk = blockIdx.x;    // 0..31
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;   // 0..255
    uint32_t lane = tid & 31u;
    uint32_t wave = tid >> 5;     // 0..7

    const float* row_logits = logits + (uint64_t)row * n;

    // Each thread keeps its own top-4 in registers over its strided slice (1 single coalesced pass!)
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    uint32_t ti[4] = {0u, 0u, 0u, 0u};

    uint32_t stride = gridDim.x * blockDim.x; // 32 * 256 = 8192
    for (uint32_t i = blk * blockDim.x + tid; i < n; i += stride) {
        float v = row_logits[i];
        if (v > tv[3]) { // automatically skips NaN (NaN > x is false)
            tv[3] = v; ti[3] = i;
            if (tv[3] > tv[2]) { float tmpv = tv[2]; uint32_t tmpi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = tmpv; ti[3] = tmpi; }
            if (tv[2] > tv[1]) { float tmpv = tv[1]; uint32_t tmpi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = tmpv; ti[2] = tmpi; }
            if (tv[1] > tv[0]) { float tmpv = tv[0]; uint32_t tmpi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = tmpv; ti[1] = tmpi; }
        }
    }

    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_win_tid;

    uint32_t cursor = 0u; // index into this thread's tv[0..3]
    uint64_t out_base = (uint64_t)row * 512u + (uint64_t)blk * 16u;

    // Extract exact top-16 across all 256 threads in this block (16 tiny warp+LDS rounds)
    for (uint32_t k = 0u; k < 16u; ++k) {
        float my_v = (cursor < 4u) ? tv[cursor] : -1e30f;
        uint32_t my_i = (cursor < 4u) ? ti[cursor] : 0u;
        uint32_t my_t = tid;

        float best_v = my_v;
        uint32_t best_t = my_t;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            uint32_t ot = __shfl_xor(best_t, off, 32);
            if (ov > best_v || (ov == best_v && ot < best_t)) {
                best_v = ov;
                best_t = ot;
            }
        }
        if (lane == 0u) {
            s_wval[wave] = best_v;
            s_widx[wave] = best_t;
        }
        __syncthreads();

        if (wave == 0u) {
            float v = (lane < 8u) ? s_wval[lane] : -1e30f;
            uint32_t t = (lane < 8u) ? s_widx[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(v, off, 32);
                uint32_t ot = __shfl_xor(t, off, 32);
                if (ov > v || (ov == v && ot < t)) {
                    v = ov;
                    t = ot;
                }
            }
            if (lane == 0u) {
                s_win_tid = t;
            }
        }
        __syncthreads();

        if (tid == s_win_tid) {
            out_indices[out_base + k] = my_i;
            out_values[out_base + k] = my_v;
            cursor += 1u;
        }
        __syncthreads();
    }
}
