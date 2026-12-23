use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use qwen4_core::Qwen4Kernels;
use qwen4_hip::{DeviceBuffer, HipRuntime, HipStream};
use qwen4_weights::{Qwen4Config, SafetensorsIndex};

/// Output of encoding a single image through the 27-layer Qwen4 Vision Tower.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Flattened `[num_tokens, out_hidden_size (= 2048)]` FP32 visual embeddings.
    pub embeddings: Vec<f32>,
    /// Number of merged visual tokens (`(grid_h / 2) * (grid_w / 2)`).
    pub num_tokens: usize,
    /// `[grid_t (= 1), grid_h, grid_w]` before `spatial_merge_size (= 2)`.
    pub grid_thw: [usize; 3],
    pub out_hidden_size: usize,
}

/// Raw RGB8 image ready for Qwen4 patchification.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// Load any common image format (PNG/JPG/BMP/GIF/WebP) from a file path on Windows
    /// using built-in .NET `System.Drawing.Bitmap`, resizing smartly to multiples of 32
    /// while keeping total pixels `<= max_pixels`.
    pub fn load_and_smart_resize(path: &Path, max_pixels: usize) -> Result<Self> {
        if !path.exists() {
            bail!("image file not found: {}", path.display());
        }
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let path_str = abs.to_string_lossy().replace('\'', "''");

        // PowerShell script: load image, compute smart-resized (w, h) divisible by 32,
        // resize with HighQualityBicubic, and write [u32 w][u32 h][RGB...] to a temp file.
        let tmp_raw = std::env::temp_dir().join(format!(
            "qwen4halo_img_{}_{}.rgb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let out_str = tmp_raw.to_string_lossy().replace('\'', "''");

        let ps = format!(
            r#"
Add-Type -AssemblyName System.Drawing
$src = [System.Drawing.Image]::FromFile('{path_str}')
try {{
    $ow = [double]$src.Width
    $oh = [double]$src.Height
    $maxPx = [double]{max_pixels}
    $scale = 1.0
    if (($ow * $oh) -gt $maxPx) {{
        $scale = [Math]::Sqrt($maxPx / ($ow * $oh))
    }}
    $nw = [Math]::Max(32, [int]([Math]::Round(($ow * $scale) / 32.0) * 32))
    $nh = [Math]::Max(32, [int]([Math]::Round(($oh * $scale) / 32.0) * 32))
    $bmp = New-Object System.Drawing.Bitmap($nw, $nh, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    try {{
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        try {{
            $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $g.DrawImage($src, 0, 0, $nw, $nh)
        }} finally {{ $g.Dispose() }}
        $rect = New-Object System.Drawing.Rectangle(0, 0, $nw, $nh)
        $data = $bmp.LockBits($rect, [System.Drawing.Imaging.ImageLockMode]::ReadOnly, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        try {{
            $stride = [Math]::Abs($data.Stride)
            $raw = New-Object byte[] ($stride * $nh)
            [System.Runtime.InteropServices.Marshal]::Copy($data.Scan0, $raw, 0, $raw.Length)
            $out = New-Object byte[] (8 + $nw * $nh * 3)
            [BitConverter]::GetBytes([uint32]$nw).CopyTo($out, 0)
            [BitConverter]::GetBytes([uint32]$nh).CopyTo($out, 4)
            $dst = 8
            for ($y = 0; $y -lt $nh; $y++) {{
                $rowOff = $y * $stride
                for ($x = 0; $x -lt $nw; $x++) {{
                    $p = $rowOff + $x * 3
                    $out[$dst]     = $raw[$p + 2]
                    $out[$dst + 1] = $raw[$p + 1]
                    $out[$dst + 2] = $raw[$p]
                    $dst += 3
                }}
            }}
            [System.IO.File]::WriteAllBytes('{out_str}', $out)
        }} finally {{ $bmp.UnlockBits($data) }}
    }} finally {{ $bmp.Dispose() }}
}} finally {{ $src.Dispose() }}
"#
        );

        let output = Command::new("powershell")
            .args(["-NoProfile", "-Command", &ps])
            .output()
            .context("failed to launch PowerShell for image decoding")?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&tmp_raw);
            bail!(
                "image decode failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }

        let bytes = std::fs::read(&tmp_raw).context("failed to read decoded RGB temp file")?;
        let _ = std::fs::remove_file(&tmp_raw);
        if bytes.len() < 8 {
            bail!("decoded image buffer too small");
        }
        let width = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let rgb = bytes[8..].to_vec();
        if rgb.len() != width * height * 3 {
            bail!(
                "decoded RGB size mismatch: got {}, expected {}",
                rgb.len(),
                width * height * 3
            );
        }
        Ok(Self { width, height, rgb })
    }

    /// Decode a `data:image/...;base64,...` data URI, fast raw RGB frame URI
    /// (`data:image/x-q4h-rgb;w=<W>;h=<H>;base64,...` — zero-subprocess <0.3 ms ingest for live video!),
    /// or local file path.
    pub fn load_from_url_or_path(url_or_path: &str, max_pixels: usize) -> Result<Self> {
        if let Some(rest) = url_or_path.strip_prefix("data:image/x-q4h-rgb;") {
            let Some((meta, b64)) = rest.split_once("base64,") else {
                bail!("malformed x-q4h-rgb data URI");
            };
            let mut width = 0usize;
            let mut height = 0usize;
            for part in meta.split(';') {
                if let Some(w) = part.strip_prefix("w=") {
                    width = w.parse().unwrap_or(0);
                } else if let Some(h) = part.strip_prefix("h=") {
                    height = h.parse().unwrap_or(0);
                }
            }
            if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32)
            {
                bail!("x-q4h-rgb dimensions {width}x{height} must be non-zero multiples of 32");
            }
            let rgb = decode_base64(b64)?;
            if rgb.len() != width * height * 3 {
                bail!(
                    "x-q4h-rgb byte count {} != {}x{}x3",
                    rgb.len(),
                    width,
                    height
                );
            }
            return Ok(Self { width, height, rgb });
        }
        if let Some(rest) = url_or_path.strip_prefix("data:") {
            let Some((_, b64)) = rest.split_once("base64,") else {
                bail!("unsupported data URI (expected base64)");
            };
            let decoded = decode_base64(b64)?;
            let tmp_img = std::env::temp_dir().join(format!(
                "qwen4halo_b64_{}_{}.bin",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            std::fs::write(&tmp_img, &decoded)?;
            let res = Self::load_and_smart_resize(&tmp_img, max_pixels);
            let _ = std::fs::remove_file(&tmp_img);
            return res;
        }
        Self::load_and_smart_resize(Path::new(url_or_path), max_pixels)
    }

    /// Mean absolute pixel difference `[0.0, 255.0]` between two same-sized frames (for video motion gating).
    pub fn mean_abs_diff(&self, other: &Self) -> f32 {
        if self.width != other.width || self.height != other.height || self.rgb.is_empty() {
            return 255.0;
        }
        let sum: u64 = self
            .rgb
            .iter()
            .zip(other.rgb.iter())
            .map(|(&a, &b)| a.abs_diff(b) as u64)
            .sum();
        sum as f32 / self.rgb.len() as f32
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => bail!("invalid base64 byte: {b}"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

struct GpuVisionBlock {
    norm1_w: DeviceBuffer,
    norm1_b: DeviceBuffer,
    qkv_w: DeviceBuffer,
    qkv_b: DeviceBuffer,
    proj_w: DeviceBuffer,
    proj_b: DeviceBuffer,
    norm2_w: DeviceBuffer,
    norm2_b: DeviceBuffer,
    fc1_w: DeviceBuffer,
    fc1_b: DeviceBuffer,
    fc2_w: DeviceBuffer,
    fc2_b: DeviceBuffer,
}

/// Reusable GPU scratchpad for zero-allocation real-time Vision / Video frame encoding.
struct VisionScratch {
    max_seq_len: usize,
    patches_dev: DeviceBuffer,
    idx_dev: DeviceBuffer,
    w_dev: DeviceBuffer,
    cos_dev: DeviceBuffer,
    sin_dev: DeviceBuffer,
    hidden_dev: DeviceBuffer,
    norm_dev: DeviceBuffer,
    qkv_dev: DeviceBuffer,
    attn_out_dev: DeviceBuffer,
    proj_out_dev: DeviceBuffer,
    mlp_h_dev: DeviceBuffer,
    merger_h_dev: DeviceBuffer,
    out_dev: DeviceBuffer,
}

impl VisionScratch {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        rt: &HipRuntime,
        seq_len: usize,
        patch_dim: usize,
        hidden_size: usize,
        intermediate_size: usize,
        head_dim: usize,
        spatial_merge_size: usize,
        out_hidden_size: usize,
    ) -> Result<Self> {
        let merge2 = spatial_merge_size * spatial_merge_size;
        let num_merged = seq_len.div_ceil(merge2);
        let merged_dim = hidden_size * merge2;
        Ok(Self {
            max_seq_len: seq_len,
            patches_dev: rt.alloc_device(seq_len * patch_dim * 4)?,
            idx_dev: rt.alloc_device(seq_len * 4 * 4)?,
            w_dev: rt.alloc_device(seq_len * 4 * 4)?,
            cos_dev: rt.alloc_device(seq_len * head_dim * 4)?,
            sin_dev: rt.alloc_device(seq_len * head_dim * 4)?,
            hidden_dev: rt.alloc_device(seq_len * hidden_size * 4)?,
            norm_dev: rt.alloc_device(seq_len * hidden_size * 4)?,
            qkv_dev: rt.alloc_device(seq_len * hidden_size * 3 * 4)?,
            attn_out_dev: rt.alloc_device(seq_len * hidden_size * 4)?,
            proj_out_dev: rt.alloc_device(seq_len * hidden_size * 4)?,
            mlp_h_dev: rt.alloc_device(seq_len * intermediate_size * 4)?,
            merger_h_dev: rt.alloc_device(num_merged * merged_dim * 4)?,
            out_dev: rt.alloc_device(num_merged * out_hidden_size * 4)?,
        })
    }
}

/// GPU-resident 27-layer Qwen4 Vision Tower (~0.83 GB BF16), loaded directly from official
/// safetensors without requiring re-packing `.q4halo`.
pub struct Qwen4VisionEncoder {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_grid_per_side: usize,
    pub out_hidden_size: usize,

    patch_embed_w: DeviceBuffer, // [1152, 1536] BF16
    patch_embed_b: DeviceBuffer, // [1152] BF16
    pos_embed: DeviceBuffer,     // [2304, 1152] BF16
    blocks: Vec<GpuVisionBlock>,
    merger_norm_w: DeviceBuffer, // [1152] BF16
    merger_norm_b: DeviceBuffer, // [1152] BF16
    merger_fc1_w: DeviceBuffer,  // [4608, 4608] BF16
    merger_fc1_b: DeviceBuffer,  // [4608] BF16
    merger_fc2_w: DeviceBuffer,  // [2048, 4608] BF16
    merger_fc2_b: DeviceBuffer,  // [2048] BF16
    scratch: Option<VisionScratch>,
}

fn upload_st_tensor(rt: &HipRuntime, index: &SafetensorsIndex, name: &str) -> Result<DeviceBuffer> {
    let bytes = index
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor `{name}` in safetensors"))?;
    let buf = rt.alloc_device(bytes.len())?;
    buf.copy_from_host_bytes(bytes)?;
    Ok(buf)
}

impl Qwen4VisionEncoder {
    /// Load all 27 Vision Tower layers directly from the official safetensors model directory.
    pub fn load_from_model_dir(rt: &HipRuntime, model_dir: &Path, cfg: &Qwen4Config) -> Result<Self> {
        let vc = cfg
            .vision_config
            .as_ref()
            .context("model config has no vision_config")?;

        let mut index = SafetensorsIndex::load(model_dir)?;
        index.open_available_shards()?;

        let patch_embed_w = upload_st_tensor(rt, &index, "model.visual.patch_embed.proj.weight")?;
        let patch_embed_b = upload_st_tensor(rt, &index, "model.visual.patch_embed.proj.bias")?;
        let pos_embed = upload_st_tensor(rt, &index, "model.visual.pos_embed.weight")?;

        let mut blocks = Vec::with_capacity(vc.depth);
        for i in 0..vc.depth {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(GpuVisionBlock {
                norm1_w: upload_st_tensor(rt, &index, &format!("{p}.norm1.weight"))?,
                norm1_b: upload_st_tensor(rt, &index, &format!("{p}.norm1.bias"))?,
                qkv_w: upload_st_tensor(rt, &index, &format!("{p}.attn.qkv.weight"))?,
                qkv_b: upload_st_tensor(rt, &index, &format!("{p}.attn.qkv.bias"))?,
                proj_w: upload_st_tensor(rt, &index, &format!("{p}.attn.proj.weight"))?,
                proj_b: upload_st_tensor(rt, &index, &format!("{p}.attn.proj.bias"))?,
                norm2_w: upload_st_tensor(rt, &index, &format!("{p}.norm2.weight"))?,
                norm2_b: upload_st_tensor(rt, &index, &format!("{p}.norm2.bias"))?,
                fc1_w: upload_st_tensor(rt, &index, &format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: upload_st_tensor(rt, &index, &format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: upload_st_tensor(rt, &index, &format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: upload_st_tensor(rt, &index, &format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }

        let merger_norm_w = upload_st_tensor(rt, &index, "model.visual.merger.norm.weight")?;
        let merger_norm_b = upload_st_tensor(rt, &index, "model.visual.merger.norm.bias")?;
        let merger_fc1_w = upload_st_tensor(rt, &index, "model.visual.merger.linear_fc1.weight")?;
        let merger_fc1_b = upload_st_tensor(rt, &index, "model.visual.merger.linear_fc1.bias")?;
        let merger_fc2_w = upload_st_tensor(rt, &index, "model.visual.merger.linear_fc2.weight")?;
        let merger_fc2_b = upload_st_tensor(rt, &index, "model.visual.merger.linear_fc2.bias")?;

        let num_grid_per_side = (vc.num_position_embeddings as f64).sqrt().round() as usize;

        Ok(Self {
            hidden_size: vc.hidden_size,
            intermediate_size: vc.intermediate_size,
            num_heads: vc.num_heads,
            head_dim: vc.hidden_size / vc.num_heads,
            patch_size: vc.patch_size,
            temporal_patch_size: vc.temporal_patch_size,
            spatial_merge_size: vc.spatial_merge_size,
            num_grid_per_side,
            out_hidden_size: vc.out_hidden_size,
            patch_embed_w,
            patch_embed_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            scratch: None,
        })
    }

    /// Encode a single still `RgbImage` (duplicating across both `temporal_patch_size = 2` slots).
    pub fn encode_image(
        &mut self,
        rt: &HipRuntime,
        stream: &HipStream,
        ops: &Qwen4Kernels,
        img: &RgbImage,
    ) -> Result<EncodedImage> {
        self.encode_frame_pair(rt, stream, ops, img, img)
    }

    /// Encode a pair of consecutive video frames (`frame0`, `frame1`) natively into Qwen4's
    /// `temporal_patch_size = 2` 3D patch embedding — giving 2x temporal token compression
    /// and motion-aware visual tokens with zero per-frame GPU buffer reallocation!
    pub fn encode_frame_pair(
        &mut self,
        rt: &HipRuntime,
        stream: &HipStream,
        ops: &Qwen4Kernels,
        frame0: &RgbImage,
        frame1: &RgbImage,
    ) -> Result<EncodedImage> {
        if frame0.width != frame1.width || frame0.height != frame1.height {
            bail!(
                "video frame pair dimensions mismatch: {}x{} vs {}x{}",
                frame0.width,
                frame0.height,
                frame1.width,
                frame1.height
            );
        }
        let img = frame0;
        let unit = self.patch_size * self.spatial_merge_size;
        if !img.width.is_multiple_of(unit) || !img.height.is_multiple_of(unit) {
            bail!(
                "image dimensions {}x{} must be divisible by {}",
                img.width,
                img.height,
                unit
            );
        }

        let grid_h = img.height / self.patch_size;
        let grid_w = img.width / self.patch_size;
        let seq_len = grid_h * grid_w;
        let merge_h = grid_h / self.spatial_merge_size;
        let merge_w = grid_w / self.spatial_merge_size;
        let num_merged = merge_h * merge_w;
        let patch_dim = 3 * self.temporal_patch_size * self.patch_size * self.patch_size; // 1536

        // 1. Patchify in spatial-merge-block order (bh, bw, mh, mw) + compute bilinear pos interp & 2D RoPE
        let mut patches = vec![0.0f32; seq_len * patch_dim];
        let mut interp_idx = vec![0i32; seq_len * 4];
        let mut interp_w = vec![0.0f32; seq_len * 4];

        let spatial_dim = self.head_dim / 2; // 36
        let half_spatial = spatial_dim / 2; // 18
        let inv_freq: Vec<f32> = (0..half_spatial)
            .map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / (spatial_dim as f32)))
            .collect();
        let mut cos_table = vec![0.0f32; seq_len * self.head_dim];
        let mut sin_table = vec![0.0f32; seq_len * self.head_dim];

        let max_side = (self.num_grid_per_side - 1) as f32;
        let scale_h = if grid_h > 1 {
            max_side / (grid_h - 1) as f32
        } else {
            0.0
        };
        let scale_w = if grid_w > 1 {
            max_side / (grid_w - 1) as f32
        } else {
            0.0
        };

        let mut p_idx = 0usize;
        for bh in 0..merge_h {
            for bw in 0..merge_w {
                for mh in 0..self.spatial_merge_size {
                    for mw in 0..self.spatial_merge_size {
                        let ph = bh * self.spatial_merge_size + mh;
                        let pw = bw * self.spatial_merge_size + mw;

                        // Fill patch [3, 2, 16, 16] with normalized RGB: (v/255 - 0.5) / 0.5
                        let dst = &mut patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                        let y0 = ph * self.patch_size;
                        let x0 = pw * self.patch_size;
                        let p2 = self.patch_size * self.patch_size;
                        for dy in 0..self.patch_size {
                            let row_off = (y0 + dy) * img.width;
                            for dx in 0..self.patch_size {
                                let pix = (row_off + x0 + dx) * 3;
                                for c in 0..3 {
                                    let val0 = (frame0.rgb[pix + c] as f32) * (2.0 / 255.0) - 1.0;
                                    let val1 = (frame1.rgb[pix + c] as f32) * (2.0 / 255.0) - 1.0;
                                    let base =
                                        c * self.temporal_patch_size * p2 + dy * self.patch_size + dx;
                                    dst[base] = val0;
                                    dst[base + p2] = val1;
                                }
                            }
                        }

                        // Bilinear pos_embed indices & weights (align_corners = True)
                        let hf = (ph as f32) * scale_h;
                        let wf = (pw as f32) * scale_w;
                        let h0 = (hf.floor() as usize).min(self.num_grid_per_side - 1);
                        let w0 = (wf.floor() as usize).min(self.num_grid_per_side - 1);
                        let h1 = (h0 + 1).min(self.num_grid_per_side - 1);
                        let w1 = (w0 + 1).min(self.num_grid_per_side - 1);
                        let dh = hf - h0 as f32;
                        let dw = wf - w0 as f32;

                        let g = self.num_grid_per_side;
                        interp_idx[p_idx * 4] = (h0 * g + w0) as i32;
                        interp_idx[p_idx * 4 + 1] = (h0 * g + w1) as i32;
                        interp_idx[p_idx * 4 + 2] = (h1 * g + w0) as i32;
                        interp_idx[p_idx * 4 + 3] = (h1 * g + w1) as i32;

                        interp_w[p_idx * 4] = (1.0 - dh) * (1.0 - dw);
                        interp_w[p_idx * 4 + 1] = (1.0 - dh) * dw;
                        interp_w[p_idx * 4 + 2] = dh * (1.0 - dw);
                        interp_w[p_idx * 4 + 3] = dh * dw;

                        // 2D Axial RoPE cos/sin table: [freq_h(18), freq_w(18), freq_h(18), freq_w(18)]
                        let c_dst = &mut cos_table[p_idx * self.head_dim..(p_idx + 1) * self.head_dim];
                        let s_dst = &mut sin_table[p_idx * self.head_dim..(p_idx + 1) * self.head_dim];
                        for (i, &invf) in inv_freq.iter().enumerate() {
                            let ah = (ph as f32) * invf;
                            let aw = (pw as f32) * invf;
                            let (sh, ch) = ah.sin_cos();
                            let (sw, cw) = aw.sin_cos();
                            c_dst[i] = ch;
                            c_dst[half_spatial + i] = cw;
                            c_dst[spatial_dim + i] = ch;
                            c_dst[spatial_dim + half_spatial + i] = cw;
                            s_dst[i] = sh;
                            s_dst[half_spatial + i] = sw;
                            s_dst[spatial_dim + i] = sh;
                            s_dst[spatial_dim + half_spatial + i] = sw;
                        }

                        p_idx += 1;
                    }
                }
            }
        }

        // 2. Ensure reusable Vision GPU workspace has enough capacity & upload inputs
        let needs_alloc = self
            .scratch
            .as_ref()
            .is_none_or(|s| s.max_seq_len < seq_len);
        if needs_alloc {
            let cap = seq_len.max(1024);
            self.scratch = Some(VisionScratch::allocate(
                rt,
                cap,
                patch_dim,
                self.hidden_size,
                self.intermediate_size,
                self.head_dim,
                self.spatial_merge_size,
                self.out_hidden_size,
            )?);
        }
        let sc = self.scratch.as_ref().unwrap();
        sc.patches_dev.copy_from_slice_on(stream, &patches)?;
        sc.idx_dev.copy_from_slice_on(stream, &interp_idx)?;
        sc.w_dev.copy_from_slice_on(stream, &interp_w)?;
        sc.cos_dev.copy_from_slice_on(stream, &cos_table)?;
        sc.sin_dev.copy_from_slice_on(stream, &sin_table)?;

        let sl = seq_len as u32;
        let hs = self.hidden_size as u32;
        let inter = self.intermediate_size as u32;
        let nh = self.num_heads as u32;
        let hd = self.head_dim as u32;
        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();

        // 3. Patch Embedding + Interpolated 2D Pos Embed
        ops.vision_linear_bf16_f32(
            stream,
            &sc.patches_dev,
            &self.patch_embed_w,
            Some(&self.patch_embed_b),
            &sc.hidden_dev,
            sl,
            hs,
            patch_dim as u32,
        )?;
        ops.vision_add_pos_embed_f32(
            stream,
            &sc.hidden_dev,
            &self.pos_embed,
            &sc.idx_dev,
            &sc.w_dev,
            sl,
            hs,
        )?;

        // 4. 27 Vision Transformer Blocks
        for blk in &self.blocks {
            ops.layernorm_f32_bf16wb(
                stream,
                &sc.hidden_dev,
                &blk.norm1_w,
                &blk.norm1_b,
                &sc.norm_dev,
                sl,
                hs,
                1e-6,
            )?;
            ops.vision_linear_bf16_f32(
                stream,
                &sc.norm_dev,
                &blk.qkv_w,
                Some(&blk.qkv_b),
                &sc.qkv_dev,
                sl,
                hs * 3,
                hs,
            )?;
            ops.vision_rope_2d_qkv_f32(stream, &sc.qkv_dev, &sc.cos_dev, &sc.sin_dev, sl, nh, hd)?;
            ops.vision_full_attn_f32(stream, &sc.qkv_dev, &sc.attn_out_dev, sl, nh, hd, attn_scale)?;
            ops.vision_linear_bf16_f32(
                stream,
                &sc.attn_out_dev,
                &blk.proj_w,
                Some(&blk.proj_b),
                &sc.proj_out_dev,
                sl,
                hs,
                hs,
            )?;
            ops.vec_axpy_f32(stream, &sc.hidden_dev, &sc.proj_out_dev, 1.0, sl * hs)?;

            ops.layernorm_f32_bf16wb(
                stream,
                &sc.hidden_dev,
                &blk.norm2_w,
                &blk.norm2_b,
                &sc.norm_dev,
                sl,
                hs,
                1e-6,
            )?;
            ops.vision_linear_bf16_f32(
                stream,
                &sc.norm_dev,
                &blk.fc1_w,
                Some(&blk.fc1_b),
                &sc.mlp_h_dev,
                sl,
                inter,
                hs,
            )?;
            ops.gelu_inplace_f32(stream, &sc.mlp_h_dev, sl * inter, true)?;
            ops.vision_linear_bf16_f32(
                stream,
                &sc.mlp_h_dev,
                &blk.fc2_w,
                Some(&blk.fc2_b),
                &sc.proj_out_dev,
                sl,
                hs,
                inter,
            )?;
            ops.vec_axpy_f32(stream, &sc.hidden_dev, &sc.proj_out_dev, 1.0, sl * hs)?;
        }

        // 5. Patch Merger (use_postshuffle_norm = false -> LayerNorm on 1152, then view as [N_merged, 4608])
        ops.layernorm_f32_bf16wb(
            stream,
            &sc.hidden_dev,
            &self.merger_norm_w,
            &self.merger_norm_b,
            &sc.norm_dev,
            sl,
            hs,
            1e-6,
        )?;
        let merged_dim = (self.hidden_size * self.spatial_merge_size * self.spatial_merge_size) as u32;
        let nm = num_merged as u32;

        ops.vision_linear_bf16_f32(
            stream,
            &sc.norm_dev,
            &self.merger_fc1_w,
            Some(&self.merger_fc1_b),
            &sc.merger_h_dev,
            nm,
            merged_dim,
            merged_dim,
        )?;
        ops.gelu_inplace_f32(stream, &sc.merger_h_dev, nm * merged_dim, false)?;
        ops.vision_linear_bf16_f32(
            stream,
            &sc.merger_h_dev,
            &self.merger_fc2_w,
            Some(&self.merger_fc2_b),
            &sc.out_dev,
            nm,
            self.out_hidden_size as u32,
            merged_dim,
        )?;

        stream.synchronize()?;
        let mut embeddings = vec![0.0f32; num_merged * self.out_hidden_size];
        sc.out_dev.copy_to_slice_on(stream, &mut embeddings)?;

        Ok(EncodedImage {
            embeddings,
            num_tokens: num_merged,
            grid_thw: [1, grid_h, grid_w],
            out_hidden_size: self.out_hidden_size,
        })
    }
}
