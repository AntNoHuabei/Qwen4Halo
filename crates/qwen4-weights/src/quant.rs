//! Offline quantization kernels (CPU) for `.q4halo` hardware-native formats:
//! - `Q8G32`: symmetric INT8 per 32-element group + FP32 scale (separate coalesced arrays)
//! - `Q4G64`: symmetric INT4 ([-8, 7] biased by +8 -> [0..15]) per 64-element group + FP32 scale

pub const Q8_GROUP_SIZE: usize = 32;
pub const Q4_GROUP_SIZE: usize = 64;

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Debug, Clone)]
pub struct QuantizedQ8G32 {
    pub rows: usize,
    pub cols: usize,
    /// `[rows, cols]` row-major signed INT8
    pub qs: Vec<i8>,
    /// `[rows, cols / 32]` row-major FP32 scales
    pub scales: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct QuantizedQ4G64 {
    pub rows: usize,
    pub cols: usize,
    /// `[rows, cols / 2]` row-major packed nibbles: low 4 bits = even col, high 4 bits = odd col (biased +8)
    pub qs: Vec<u8>,
    /// `[rows, cols / 64]` row-major FP32 scales
    pub scales: Vec<f32>,
}

/// Quantize row-major FP32 matrix `[rows, cols]` into `Q8G32` (`cols % 32 == 0`).
pub fn quantize_f32_to_q8g32(src: &[f32], rows: usize, cols: usize) -> QuantizedQ8G32 {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % Q8_GROUP_SIZE, 0, "Q8G32 requires cols % 32 == 0");

    let groups_per_row = cols / Q8_GROUP_SIZE;
    let mut qs = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows * groups_per_row];

    for r in 0..rows {
        let row_src = &src[r * cols..(r + 1) * cols];
        let row_q = &mut qs[r * cols..(r + 1) * cols];
        let row_s = &mut scales[r * groups_per_row..(r + 1) * groups_per_row];

        for (g, scale_slot) in row_s.iter_mut().enumerate().take(groups_per_row) {
            let off = g * Q8_GROUP_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..Q8_GROUP_SIZE {
                max_abs = max_abs.max(row_src[off + i].abs());
            }
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            *scale_slot = scale;
            for i in 0..Q8_GROUP_SIZE {
                let q = (row_src[off + i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                row_q[off + i] = q;
            }
        }
    }

    QuantizedQ8G32 {
        rows,
        cols,
        qs,
        scales,
    }
}

/// Quantize row-major BF16 (`u16`) matrix `[rows, cols]` directly into `Q8G32` using all CPU cores.
pub fn quantize_bf16_to_q8g32(src_bf16: &[u16], rows: usize, cols: usize) -> QuantizedQ8G32 {
    assert_eq!(src_bf16.len(), rows * cols);
    assert_eq!(cols % Q8_GROUP_SIZE, 0, "Q8G32 requires cols % 32 == 0");

    let groups_per_row = cols / Q8_GROUP_SIZE;
    let mut qs = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows * groups_per_row];

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let chunk_rows = rows.div_ceil(num_threads);

    std::thread::scope(|s| {
        let mut qs_rest = qs.as_mut_slice();
        let mut sc_rest = scales.as_mut_slice();
        for t in 0..num_threads {
            let r_start = t * chunk_rows;
            if r_start >= rows {
                break;
            }
            let r_count = chunk_rows.min(rows - r_start);
            let (qs_chunk, q_tail) = qs_rest.split_at_mut(r_count * cols);
            let (sc_chunk, s_tail) = sc_rest.split_at_mut(r_count * groups_per_row);
            qs_rest = q_tail;
            sc_rest = s_tail;
            let src_chunk = &src_bf16[r_start * cols..(r_start + r_count) * cols];

            s.spawn(move || {
                for r in 0..r_count {
                    let row_src = &src_chunk[r * cols..(r + 1) * cols];
                    let row_q = &mut qs_chunk[r * cols..(r + 1) * cols];
                    let row_s = &mut sc_chunk[r * groups_per_row..(r + 1) * groups_per_row];
                    for (g, scale_slot) in row_s.iter_mut().enumerate().take(groups_per_row) {
                        let off = g * Q8_GROUP_SIZE;
                        let mut max_abs = 0.0f32;
                        for i in 0..Q8_GROUP_SIZE {
                            max_abs = max_abs.max(bf16_to_f32(row_src[off + i]).abs());
                        }
                        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        *scale_slot = scale;
                        for i in 0..Q8_GROUP_SIZE {
                            let v = bf16_to_f32(row_src[off + i]);
                            row_q[off + i] = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            });
        }
    });

    QuantizedQ8G32 {
        rows,
        cols,
        qs,
        scales,
    }
}

/// Quantize row-major FP32 matrix `[rows, cols]` into `Q4G64` (`cols % 64 == 0`).
///
/// Packing convention per byte (2 elements):
/// - `lo = (q_even + 8) as u8` in `0..=15` (bits `0..4`)
/// - `hi = (q_odd  + 8) as u8` in `0..=15` (bits `4..8`)
pub fn quantize_f32_to_q4g64(src: &[f32], rows: usize, cols: usize) -> QuantizedQ4G64 {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(cols % Q4_GROUP_SIZE, 0, "Q4G64 requires cols % 64 == 0");

    let groups_per_row = cols / Q4_GROUP_SIZE;
    let packed_cols = cols / 2;
    let mut qs = vec![0u8; rows * packed_cols];
    let mut scales = vec![0.0f32; rows * groups_per_row];

    for r in 0..rows {
        let row_src = &src[r * cols..(r + 1) * cols];
        let row_q = &mut qs[r * packed_cols..(r + 1) * packed_cols];
        let row_s = &mut scales[r * groups_per_row..(r + 1) * groups_per_row];

        for g in 0..groups_per_row {
            let off = g * Q4_GROUP_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..Q4_GROUP_SIZE {
                max_abs = max_abs.max(row_src[off + i].abs());
            }
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            row_s[g] = scale;

            for pair in 0..(Q4_GROUP_SIZE / 2) {
                let q0 = (row_src[off + pair * 2] * inv_scale)
                    .round()
                    .clamp(-8.0, 7.0) as i32;
                let q1 = (row_src[off + pair * 2 + 1] * inv_scale)
                    .round()
                    .clamp(-8.0, 7.0) as i32;
                let lo = (q0 + 8) as u8;
                let hi = (q1 + 8) as u8;
                row_q[g * (Q4_GROUP_SIZE / 2) + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }

    QuantizedQ4G64 {
        rows,
        cols,
        qs,
        scales,
    }
}

pub fn quantize_bf16_to_q4g64(src_bf16: &[u16], rows: usize, cols: usize) -> QuantizedQ4G64 {
    assert_eq!(src_bf16.len(), rows * cols);
    assert_eq!(cols % Q4_GROUP_SIZE, 0, "Q4G64 requires cols % 64 == 0");

    let groups_per_row = cols / Q4_GROUP_SIZE;
    let packed_cols = cols / 2;
    let mut qs = vec![0u8; rows * packed_cols];
    let mut scales = vec![0.0f32; rows * groups_per_row];

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let chunk_rows = rows.div_ceil(num_threads);

    std::thread::scope(|s| {
        let mut qs_rest = qs.as_mut_slice();
        let mut sc_rest = scales.as_mut_slice();
        for t in 0..num_threads {
            let r_start = t * chunk_rows;
            if r_start >= rows {
                break;
            }
            let r_count = chunk_rows.min(rows - r_start);
            let (qs_chunk, q_tail) = qs_rest.split_at_mut(r_count * packed_cols);
            let (sc_chunk, s_tail) = sc_rest.split_at_mut(r_count * groups_per_row);
            qs_rest = q_tail;
            sc_rest = s_tail;
            let src_chunk = &src_bf16[r_start * cols..(r_start + r_count) * cols];

            s.spawn(move || {
                for r in 0..r_count {
                    let row_src = &src_chunk[r * cols..(r + 1) * cols];
                    let row_q = &mut qs_chunk[r * packed_cols..(r + 1) * packed_cols];
                    let row_s = &mut sc_chunk[r * groups_per_row..(r + 1) * groups_per_row];
                    for (g, scale_slot) in row_s.iter_mut().enumerate().take(groups_per_row) {
                        let off = g * Q4_GROUP_SIZE;
                        let mut max_abs = 0.0f32;
                        for i in 0..Q4_GROUP_SIZE {
                            max_abs = max_abs.max(bf16_to_f32(row_src[off + i]).abs());
                        }
                        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
                        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        *scale_slot = scale;
                        for pair in 0..(Q4_GROUP_SIZE / 2) {
                            let q0 = (bf16_to_f32(row_src[off + pair * 2]) * inv_scale)
                                .round()
                                .clamp(-8.0, 7.0) as i32;
                            let q1 = (bf16_to_f32(row_src[off + pair * 2 + 1]) * inv_scale)
                                .round()
                                .clamp(-8.0, 7.0) as i32;
                            let lo = (q0 + 8) as u8;
                            let hi = (q1 + 8) as u8;
                            row_q[g * (Q4_GROUP_SIZE / 2) + pair] =
                                (lo & 0x0F) | ((hi & 0x0F) << 4);
                        }
                    }
                }
            });
        }
    });

    QuantizedQ4G64 {
        rows,
        cols,
        qs,
        scales,
    }
}

pub fn dequantize_q8g32(q: &QuantizedQ8G32) -> Vec<f32> {
    let groups_per_row = q.cols / Q8_GROUP_SIZE;
    let mut out = vec![0.0f32; q.rows * q.cols];
    for r in 0..q.rows {
        for g in 0..groups_per_row {
            let s = q.scales[r * groups_per_row + g];
            let off = r * q.cols + g * Q8_GROUP_SIZE;
            for i in 0..Q8_GROUP_SIZE {
                out[off + i] = (q.qs[off + i] as f32) * s;
            }
        }
    }
    out
}

pub fn dequantize_q4g64(q: &QuantizedQ4G64) -> Vec<f32> {
    let groups_per_row = q.cols / Q4_GROUP_SIZE;
    let packed_cols = q.cols / 2;
    let mut out = vec![0.0f32; q.rows * q.cols];
    for r in 0..q.rows {
        for g in 0..groups_per_row {
            let s = q.scales[r * groups_per_row + g];
            let p_off = r * packed_cols + g * (Q4_GROUP_SIZE / 2);
            let o_off = r * q.cols + g * Q4_GROUP_SIZE;
            for pair in 0..(Q4_GROUP_SIZE / 2) {
                let byte = q.qs[p_off + pair];
                let q0 = ((byte & 0x0F) as i32) - 8;
                let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                out[o_off + pair * 2] = (q0 as f32) * s;
                out[o_off + pair * 2 + 1] = (q1 as f32) * s;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8g32_and_q4g64_roundtrip_snr() {
        let rows = 16;
        let cols = 256;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37) % 1000) as f32 / 500.0) - 1.0)
            .collect();

        let q8 = quantize_f32_to_q8g32(&src, rows, cols);
        let d8 = dequantize_q8g32(&q8);
        let max_err_q8 = src
            .iter()
            .zip(&d8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 0.01, "Q8G32 max_err={max_err_q8}");

        let q4 = quantize_f32_to_q4g64(&src, rows, cols);
        let d4 = dequantize_q4g64(&q4);
        let max_err_q4 = src
            .iter()
            .zip(&d4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q4 < 0.08, "Q4G64 max_err={max_err_q4}");
    }
}
