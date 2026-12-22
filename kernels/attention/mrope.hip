#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

// Native 3D Interleaved M-RoPE for Qwen4-35B-A3B.
// Config: head_dim = 256, partial_rotary_factor = 0.25 -> rotary_dim = 64 (32 pairs).
// mrope_section = [sec_t=11, sec_h=11, sec_w=10], mrope_interleaved = true.
//
// In Phase 1 (text-only), pos_t == pos_h == pos_w == token_pos, degenerating to exact 1D RoPE.
// In Phase 2 (vision/video), caller passes true 3D (t, h, w) coordinates with zero kernel changes.
//
// Tensor layout: x is [num_tokens, num_heads, head_dim] (in-place rotation on first `rotary_dim` dims).
// Half-split RoPE pairing: pair j in [0, rotary_dim/2) rotates (x[j], x[j + rotary_dim/2]).
// Interleaved M-RoPE axis assignment for pair j:
//   - j % 3 == 1 and j < sec_h * 3  -> H axis (pos_h)
//   - j % 3 == 2 and j < sec_w * 3  -> W axis (pos_w)
//   - otherwise                     -> T axis (pos_t)
// (Matches Qwen3-VL / Qwen4 interleaved M-RoPE frequency-to-axis layout for [11, 11, 10].)
extern "C" __global__ void mrope_interleaved_f32(
    float* __restrict__ x,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t sec_h,
    uint32_t sec_w,
    float rope_theta
) {
    uint32_t half_rot = rotary_dim >> 1;
    uint32_t tok = blockIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t j = threadIdx.x;
    if (tok >= num_tokens || head >= num_heads || j >= half_rot) return;

    int32_t pos;
    uint32_t mod3 = j % 3u;
    if (mod3 == 1u && j < sec_h * 3u) {
        pos = pos_h[tok];
    } else if (mod3 == 2u && j < sec_w * 3u) {
        pos = pos_w[tok];
    } else {
        pos = pos_t[tok];
    }

    float inv_freq = powf(rope_theta, -2.0f * (float)j / (float)rotary_dim);
    float angle = (float)pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);

    uint64_t base = ((uint64_t)tok * num_heads + head) * head_dim;
    float x0 = x[base + j];
    float x1 = x[base + j + half_rot];
    x[base + j] = x0 * c - x1 * s;
    x[base + j + half_rot] = x1 * c + x0 * s;
}
