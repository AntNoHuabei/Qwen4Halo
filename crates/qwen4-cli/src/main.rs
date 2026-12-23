mod server;
mod session;

use std::ffi::c_void;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use qwen4_core::{Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_hip::ffi::{HIP_HOST_MALLOC_MAPPED, HIP_HOST_MALLOC_NON_COHERENT};
use qwen4_hip::{BENCH_HSACO, HipRuntime};
use qwen4_model::Qwen4Model;
use qwen4_weights::{PackProfile, Qwen4Config, SafetensorsIndex, pack_safetensors_to_q4halo};
use session::{ChatMessage, ChatSession, GenerationParams};

#[derive(Parser)]
#[command(name = "qwen4-cli", about = "Qwen4Halo — Strix Halo specialized inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print Strix Halo GPU & ROCm/HIP runtime details
    Info,
    /// Run M0 hardware microbenchmarks (allocation limit, VRAM vs UMA bandwidth, HIP Graph latency)
    Bench {
        /// Skip probing large VRAM allocations (up to 64 GB)
        #[arg(long)]
        skip_alloc_probe: bool,
    },
    /// Probe AMD Strix Halo XDNA2 NPU (Ryzen AI 1.7.1) and benchmark Q4_G64 MatMulNBits TFLOPs
    BenchNpu,
    /// Run Needle-in-a-Haystack long-context accuracy & MTP regression evaluation
    Eval {
        /// Path to packed `.q4halo` weight file
        #[arg(long)]
        q4halo: PathBuf,
        /// Path to Qwen4-35B-A3B model directory
        #[arg(long, default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// Target context length in tokens for Needle-in-a-Haystack test
        #[arg(long, default_value_t = 8192)]
        needle_ctx: usize,
    },
    /// Inspect Qwen4-35B-A3B config.json, safetensors index, and downloaded shard inventory
    Inspect {
        /// Path to Qwen4-35B-A3B model directory
        #[arg(default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
    },
    /// Encode and round-trip decode text using Qwen4 tiktoken BPE tokenizer
    Tokenize {
        /// Text to tokenize
        text: String,
        /// Path to Qwen4-35B-A3B model directory
        #[arg(long, default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// Disallow special tokens
        #[arg(long)]
        no_special: bool,
    },
    /// Offline-pack official BF16 safetensors into hardware-aligned `.q4halo` format
    Pack {
        /// Source Qwen4-35B-A3B safetensors directory
        #[arg(default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// Output `.q4halo` file path
        #[arg(short, long)]
        output: PathBuf,
        /// Quantization profile: q4-moe-fast | q8-lossless | bf16-ref
        #[arg(long, default_value = "q4-moe-fast")]
        profile: String,
        /// Include Phase 2 Vision Tower weights
        #[arg(long)]
        include_vision: bool,
        /// Include 38 GB N-gram/PLE tables inside the same file
        #[arg(long)]
        include_ngram: bool,
    },
    /// Run autoregressive text generation on Strix Halo 8060S using `.q4halo` weights
    Generate {
        /// Path to packed `.q4halo` weight file
        #[arg(long)]
        q4halo: PathBuf,
        /// Path to Qwen4-35B-A3B model directory (for config.json, tokenizer, and mmap N-gram tables)
        #[arg(long, default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// User prompt
        #[arg(short, long, default_value = "你好，请用两句话介绍一下你自己。")]
        prompt: String,
        /// Maximum new tokens to generate
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// Max context length for KV cache allocation
        #[arg(long, default_value_t = 4096)]
        max_seq_len: usize,
        /// Sampling temperature (0 = greedy)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Print per-component GPU timing breakdown for a decode step
        #[arg(long)]
        profile: bool,
        /// Measure 1-layer MTP Draft Head acceptance rate across generated tokens
        #[arg(long)]
        check_mtp: bool,
        /// Enable 1-layer MTP Speculative Decoding (Batch-2/3 Verify HIP Graph, lossless greedy)
        #[arg(long)]
        mtp: bool,
        /// Number of chained MTP draft tokens per verify step (1 = Batch-2 Verify, 2 = Batch-3 Verify)
        #[arg(long, default_value_t = 1)]
        mtp_steps: usize,
        /// Optional image path (PNG/JPG/BMP/WebP) for Phase 2 Multimodal Vision + 3D M-RoPE inference
        #[arg(long)]
        image: Option<PathBuf>,
    },
    /// Interactive multi-turn terminal chat with automatic KV prefix reuse and MTP acceleration
    Chat {
        /// Path to packed `.q4halo` weight file
        #[arg(long, default_value = r"D:\models\qwen4-35b-a3b-q4ultra.q4halo")]
        q4halo: PathBuf,
        /// Path to Qwen4-35B-A3B model directory
        #[arg(long, default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// Optional system prompt
        #[arg(long, default_value = "You are Qwen4 running natively on AMD Strix Halo.")]
        system: String,
        /// Max new tokens per assistant turn
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
        /// Max context length for KV cache allocation
        #[arg(long, default_value_t = 8192)]
        max_seq_len: usize,
        /// Sampling temperature (0 = greedy, required for --mtp)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Enable chain-of-thought `<think>` output
        #[arg(long)]
        thinking: bool,
        /// Disable 1-layer MTP speculative decoding (enabled by default when temperature=0)
        #[arg(long)]
        no_mtp: bool,
        /// Number of chained MTP draft tokens per verify step (0 = Adaptive K=1/K=2, 1 = Batch-2, 2 = Batch-3)
        #[arg(long, default_value_t = 0)]
        mtp_steps: usize,
    },
    /// Start an OpenAI-compatible HTTP/SSE API server (`/v1/chat/completions`, `/v1/models`, `/health`)
    Serve {
        /// Path to packed `.q4halo` weight file
        #[arg(long, default_value = r"D:\models\qwen4-35b-a3b-q4ultra.q4halo")]
        q4halo: PathBuf,
        /// Path to Qwen4-35B-A3B model directory
        #[arg(long, default_value = r"D:\models\Qwen4-35B-A3B")]
        model_dir: PathBuf,
        /// Bind host address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind TCP port
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Max context length for KV cache allocation
        #[arg(long, default_value_t = 8192)]
        max_seq_len: usize,
        /// Enable chain-of-thought `<think>` output by default
        #[arg(long)]
        thinking: bool,
        /// Disable 1-layer MTP speculative decoding (enabled by default when temperature=0)
        #[arg(long)]
        no_mtp: bool,
        /// Number of chained MTP draft tokens per verify step (0 = Adaptive K=1/K=2, 1 = Batch-2, 2 = Batch-3)
        #[arg(long, default_value_t = 0)]
        mtp_steps: usize,
        /// Optional SenseVoice-Small INT8 ONNX directory for real-time ASR (`/v1/audio/transcriptions`)
        #[arg(long, default_value = r"D:\models\asr\sense-voice")]
        asr_dir: PathBuf,
        /// Route SenseVoice ONNX through VitisAIExecutionProvider (for static-shape QDQ XDNA2 NPU graphs)
        #[arg(long)]
        asr_npu: bool,
    },
    /// Transcribe a WAV file using local SenseVoice-Small INT8 on Ryzen AI ORT (Zen 5 AVX-512 or XDNA2 NPU)
    Asr {
        /// Path to input WAV audio file
        wav: PathBuf,
        /// Path to SenseVoice-Small ONNX model directory
        #[arg(long, default_value = r"D:\models\asr\sense-voice")]
        asr_dir: PathBuf,
        /// Language hint (auto | zh | en | yue | ja | ko)
        #[arg(long, default_value = "auto")]
        language: String,
        /// Route through VitisAIExecutionProvider (XDNA2 NPU, for static QDQ models)
        #[arg(long)]
        npu: bool,
    },
}

fn format_gb(bytes: usize) -> String {
    format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn format_gb_u64(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn cmd_eval(q4halo: &PathBuf, model_dir: &PathBuf, needle_ctx: usize) -> Result<()> {
    println!("=== Qwen4Halo Accuracy & Long-Context Needle-in-a-Haystack Eval ===");
    let max_seq = (needle_ctx + 2048).max(4096);
    let t0 = Instant::now();
    let tokenizer = Qwen4Tokenizer::from_model_dir(model_dir)?;
    let model = Qwen4Model::load_q4halo(q4halo, model_dir, max_seq)?;
    println!(
        "Loaded model in {:.2}s | max_seq_len={max_seq} (BF16 KV Cache: {:.1} MB)",
        t0.elapsed().as_secs_f64(),
        model.kv_cache.total_bytes() as f64 / (1024.0 * 1024.0)
    );

    let passkey = "HALO-8060S-9427";
    let filler = "The AMD Ryzen AI Max Strix Halo architecture integrates 40 RDNA 3.5 compute units with a 256-bit unified LPDDR5X memory bus and an XDNA2 neural processing unit for local AI workloads. ";
    let filler_toks = tokenizer.encode(filler, false).len().max(1);
    let repeats = (needle_ctx / filler_toks).max(4);
    let half = repeats / 2;

    let mut doc = String::with_capacity(repeats * filler.len() + 256);
    for _ in 0..half {
        doc.push_str(filler);
    }
    doc.push_str(&format!(
        "\nIMPORTANT SECRET RECORD: The hidden Strix Halo passkey is {passkey}. Remember this exact passkey.\n"
    ));
    for _ in half..repeats {
        doc.push_str(filler);
    }
    doc.push_str("\nQuestion: What is the exact hidden Strix Halo passkey mentioned in the text above? Reply with ONLY the passkey.");

    let mut session = ChatSession::new(model, tokenizer, model_dir.clone());
    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: doc,
        images: Vec::new(),
    }];
    let params = GenerationParams {
        max_tokens: 32,
        temperature: 0.0,
        top_p: 1.0,
        enable_thinking: false,
        thinking_budget: None,
        use_mtp: true,
        mtp_steps: 2,
        stop: Vec::new(),
    };
    let (reply, stats) = session.generate_messages(&msgs, &params, |_| Ok(true))?;
    let passed = reply.contains(passkey);
    println!("Needle Depth:          50% of {} prompt tokens", stats.prompt_tokens);
    println!("Expected Passkey:      {passkey}");
    println!("Model Reply:           {}", reply.trim());
    println!(
        "Prefill:               {} tok in {:.2}s ({:.2} tok/s)",
        stats.prompt_tokens,
        stats.prefill_s,
        stats.prefill_tps()
    );
    println!(
        "Decode (MTP K=2):      {} tok in {:.2}s ({:.2} tok/s)",
        stats.completion_tokens,
        stats.decode_s,
        stats.decode_tps()
    );
    println!(
        "Needle-in-a-Haystack:  {}",
        if passed { "PASS (100% exact retrieval!)" } else { "FAIL" }
    );
    if !passed {
        anyhow::bail!("Needle-in-a-Haystack failed: expected `{passkey}` in `{reply}`");
    }
    Ok(())
}

fn cmd_bench_npu() -> Result<()> {
    println!("=== Qwen4Halo XDNA2 NPU Probe & MatMul Benchmark ===");
    let rt = qwen4_npu::NpuRuntime::init()?;
    println!("Ryzen AI Dir:          {}", rt.install_dir().display());
    println!("ONNX Runtime Version:  {}", rt.version());
    println!("Available Providers:   {:?}", rt.available_providers()?);

    print!("Running quicktest/test_model.onnx on VitisAI EP (XDNA2 NPU)... ");
    io::stdout().flush()?;
    match rt.run_quicktest(30) {
        Ok(ms) => println!("OK ({ms:.3} ms/iter)"),
        Err(e) => println!("FAILED: {e}"),
    }

    let shapes: &[(usize, usize, usize, &str)] = &[
        (2048, 2048, 512, "Shared Expert Gate/Up [2048x2048x512]"),
        (2048, 2048, 4096, "Linear Attn in_proj_z [2048x2048x4096]"),
        (2048, 2048, 8192, "Linear Attn in_proj_qkv [2048x2048x8192]"),
    ];

    for &(m, k, n, label) in shapes {
        let w_i8 = vec![3i8; k * n];
        print!("  [XDNA2-VitisAI-I8] {label} ... ");
        io::stdout().flush()?;
        match qwen4_npu::NpuMatMulQdqI8::new(rt.clone(), m, k, n, &w_i8) {
            Ok(mm) => {
                let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
                let x = vec![0.25f32; m * k];
                let mut y = vec![0.0f32; m * n];
                mm.execute_f32(&x, &mut y)?;
                let iters = 10usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    mm.execute_f32(&x, &mut y)?;
                }
                let sec = t0.elapsed().as_secs_f64() / iters as f64;
                println!(
                    "{:.2} ms ({:.2} TOPS/s, y[0]={:.3})",
                    sec * 1000.0,
                    flops / sec / 1e12,
                    y[0]
                );
            }
            Err(e) => println!("ERR: {e}"),
        }

        print!("  [XDNA2-Dyn-I8]     {label} ... ");
        io::stdout().flush()?;
        match qwen4_npu::NpuDynamicMatMulI8::new(rt.clone(), m, k, n) {
            Ok(mm) => {
                let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
                let x = vec![25i8; m * k];
                let w = vec![3i8; k * n];
                let mut y = vec![0.0f32; m * n];
                mm.execute_i8(&x, &w, &mut y)?;
                let iters = 10usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    mm.execute_i8(&x, &w, &mut y)?;
                }
                let sec = t0.elapsed().as_secs_f64() / iters as f64;
                println!(
                    "{:.2} ms ({:.2} TOPS/s, y[0]={:.3})",
                    sec * 1000.0,
                    flops / sec / 1e12,
                    y[0]
                );
            }
            Err(e) => println!("ERR: {e}"),
        }
    }

    // Concurrent GPU (8060S INT8 WMMA) + NPU (XDNA2 Dyn-I8) Heterogeneous Overlap Test!
    println!("\n=== Concurrent Radeon 8060S GPU + XDNA2 NPU Overlap Test ===");
    let npu_mm = std::sync::Arc::new(qwen4_npu::NpuDynamicMatMulI8::new(rt.clone(), 2048, 2048, 512)?);
    let hip_rt = HipRuntime::init(0)?;
    let ops = qwen4_core::Qwen4Kernels::load(&hip_rt)?;
    let stream = hip_rt.create_stream()?;

    let (bm, bk, bn) = (2048u32, 2048u32, 4096u32);
    let w_qs = hip_rt.alloc_device((bn as usize) * (bk as usize / 2))?;
    let w_sc = hip_rt.alloc_device((bn as usize) * (bk as usize / 64) * 4)?;
    let x_i8 = hip_rt.alloc_device((bm as usize) * (bk as usize))?;
    let x_sc = hip_rt.alloc_device((bm as usize) * 4)?;
    let y_gpu = hip_rt.alloc_device((bm as usize) * (bn as usize) * 4)?;

    // Warmup GPU
    ops.wmma_i8_gemm_q4g64_f32(&stream, &w_qs, &w_sc, &x_i8, &x_sc, &y_gpu, bm, bn, bk)?;
    stream.synchronize()?;

    let gpu_iters = 40usize;
    let t_gpu_solo = Instant::now();
    for _ in 0..gpu_iters {
        ops.wmma_i8_gemm_q4g64_f32(&stream, &w_qs, &w_sc, &x_i8, &x_sc, &y_gpu, bm, bn, bk)?;
    }
    stream.synchronize()?;
    let gpu_solo_ms = t_gpu_solo.elapsed().as_secs_f64() * 1000.0;
    let gpu_flops = 2.0 * (bm as f64) * (bk as f64) * (bn as f64) * (gpu_iters as f64);

    let npu_iters = 40usize;
    let npu_x = vec![25i8; 2048 * 2048];
    let npu_w = vec![3i8; 2048 * 512];
    let mut npu_y = vec![0.0f32; 2048 * 512];
    npu_mm.execute_i8(&npu_x, &npu_w, &mut npu_y)?;
    let t_npu_solo = Instant::now();
    for _ in 0..npu_iters {
        npu_mm.execute_i8(&npu_x, &npu_w, &mut npu_y)?;
    }
    let npu_solo_ms = t_npu_solo.elapsed().as_secs_f64() * 1000.0;
    let npu_flops = 2.0 * 2048.0 * 2048.0 * 512.0 * (npu_iters as f64);

    println!(
        "  Solo GPU (40x 2048x2048x4096 W4A8 WMMA):  {gpu_solo_ms:.1} ms ({:.2} TFLOPs/s)",
        gpu_flops / (gpu_solo_ms / 1000.0) / 1e12
    );
    println!(
        "  Solo NPU (40x 2048x2048x512  XDNA2 I8):   {npu_solo_ms:.1} ms ({:.2} TOPS/s)",
        npu_flops / (npu_solo_ms / 1000.0) / 1e12
    );

    // Run BOTH simultaneously!
    let npu_handle_mm = npu_mm.clone();
    let t_both = Instant::now();
    let npu_thread = std::thread::spawn(move || -> Result<f64> {
        let x = vec![25i8; 2048 * 2048];
        let w = vec![3i8; 2048 * 512];
        let mut y = vec![0.0f32; 2048 * 512];
        let t0 = Instant::now();
        for _ in 0..npu_iters {
            npu_handle_mm.execute_i8(&x, &w, &mut y)?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    });
    let t_gpu_conc = Instant::now();
    for _ in 0..gpu_iters {
        ops.wmma_i8_gemm_q4g64_f32(&stream, &w_qs, &w_sc, &x_i8, &x_sc, &y_gpu, bm, bn, bk)?;
    }
    stream.synchronize()?;
    let gpu_conc_ms = t_gpu_conc.elapsed().as_secs_f64() * 1000.0;
    let npu_conc_ms = npu_thread.join().unwrap()?;
    let wall_both_ms = t_both.elapsed().as_secs_f64() * 1000.0;
    let serial_ms = gpu_solo_ms + npu_solo_ms;

    println!(
        "  Concurrent GPU+NPU Wall-Clock:            {wall_both_ms:.1} ms (GPU={gpu_conc_ms:.1}ms, NPU={npu_conc_ms:.1}ms)"
    );
    println!(
        "  Combined Effective Throughput:            {:.2} TFLOPs/s (vs {serial_ms:.1} ms serial -> {:.2}x overlap speedup!)",
        (gpu_flops + npu_flops) / (wall_both_ms / 1000.0) / 1e12,
        serial_ms / wall_both_ms
    );
    Ok(())
}

fn cmd_info() -> Result<()> {
    let rt = HipRuntime::init(0)?;
    let count = rt.device_count()?;
    let info = rt.device_info(0)?;

    println!("=== Qwen4Halo HIP Runtime ===");
    println!("Loaded DLL:            {}", rt.loaded_dll());
    println!("Device Count:          {count}");
    println!("Device #0:             {}", info.name);
    println!("GCN/RDNA Arch:         gfx{}{}", info.arch_major, info.arch_minor);
    println!(
        "WGPs / CUs:            {} WGPs (~{} CUs)",
        info.multiprocessor_count,
        info.multiprocessor_count * 2
    );
    println!("Warp Size:             {}", info.warp_size);
    println!("GPU Clock:             {} MHz", info.clock_khz / 1000);
    println!("L2 Cache:              {} KB", info.l2_cache_bytes / 1024);
    println!("Shared Mem / Block:    {} KB", info.shared_mem_per_block / 1024);
    println!("Integrated (UMA):      {}", info.is_integrated);
    println!("Can Map Host Mem:      {}", info.can_map_host_memory);
    println!("Cooperative Launch:    {}", info.cooperative_launch);
    println!(
        "HIP Global Mem:        {} free / {} total",
        format_gb(info.free_mem_bytes),
        format_gb(info.total_mem_bytes)
    );
    Ok(())
}

fn cmd_inspect(model_dir: PathBuf) -> Result<()> {
    let cfg = Qwen4Config::from_model_dir(&model_dir)?;
    let tc = &cfg.text_config;

    println!("=== Qwen4Halo Model Inspector ===");
    println!("Model Dir:             {}", model_dir.display());
    println!("Architecture:          {:?} ({})", cfg.architectures, cfg.model_type);
    println!(
        "Layers:                {} total ({} linear_attention + {} full_attention)",
        tc.num_hidden_layers,
        cfg.num_linear_layers(),
        cfg.num_full_layers()
    );
    println!(
        "Hidden / Vocab / Ctx:  hidden={} | vocab={} | max_pos={}",
        tc.hidden_size, tc.vocab_size, tc.max_position_embeddings
    );
    println!(
        "Full Attention:        Q_heads={} KV_heads={} head_dim={} rotary={:.2} mrope={:?} indexer_budget={}",
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim,
        tc.partial_rotary_factor,
        tc.rope_parameters.mrope_section,
        tc.indexer_budget
    );
    println!(
        "Linear Attention:      K_heads={}x{} V_heads={}x{} conv_k={} ssm_dtype={}",
        tc.linear_num_key_heads,
        tc.linear_key_head_dim,
        tc.linear_num_value_heads,
        tc.linear_value_head_dim,
        tc.linear_conv_kernel_dim,
        tc.mamba_ssm_dtype
    );
    println!(
        "MoE:                   {} experts, top-{} active (inter={}, shared_inter={})",
        tc.num_experts, tc.num_experts_per_tok, tc.moe_intermediate_size, tc.shared_expert_intermediate_size
    );
    println!(
        "Hyper-Connections:     streams={} lowrank={}",
        tc.hc_count, tc.hc_lowrank
    );
    println!(
        "N-gram / PLE:          ngram_size={} base_vocab={} parts={} ple_layers={:?}",
        tc.ngram_size, tc.ngram_vocab_size_base, tc.split_ngram_parts, tc.ple_layer_ids
    );
    println!(
        "MTP:                   {} hidden layers",
        tc.mtp_num_hidden_layers
    );
    if let Some(vc) = &cfg.vision_config {
        println!(
            "Vision (Phase 2):      depth={} hidden={} out={} patch={}",
            vc.depth, vc.hidden_size, vc.out_hidden_size, vc.patch_size
        );
    }

    let mut index = SafetensorsIndex::load(&model_dir)?;
    let avail = index.available_shard_count();
    let total_shards = index.shard_files.len();
    let opened = index.open_available_shards()?;

    println!("\n=== Safetensors Inventory ===");
    println!(
        "Shards on disk:        {avail} / {total_shards} (mmapped {opened})"
    );
    println!("Total tensors in map:  {}", index.weight_map.len());
    if let Some(sz) = index.total_size_metadata {
        println!("Total checkpoint size: {}", format_gb_u64(sz));
    }

    let summary = index.summarize_sections();
    println!(
        "\n{:<24} {:>10} {:>12} {:>12}",
        "Section", "Tensors", "Inspected", "Known Size"
    );
    println!("{}", "-".repeat(62));
    for (sec, s) in summary {
        println!(
            "{:<24} {:>10} {:>12} {:>12}",
            sec.label(),
            s.tensor_count,
            s.inspected_tensors,
            format_gb_u64(s.inspected_bytes)
        );
    }
    Ok(())
}

fn cmd_tokenize(model_dir: PathBuf, text: String, no_special: bool) -> Result<()> {
    let t0 = Instant::now();
    let tok = Qwen4Tokenizer::from_model_dir(&model_dir)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let ids = tok.encode(&text, !no_special);
    let decoded = tok.decode(&ids);

    println!("Loaded Qwen4Tokenizer (vocab={}) in {:.1} ms", tok.vocab_size(), load_ms);
    println!("Input:       {text:?}");
    println!("Token count: {}", ids.len());
    println!("Token IDs:   {ids:?}");
    println!("Decoded:     {decoded:?}");
    println!("Round-trip:  {}", if decoded == text { "EXACT MATCH" } else { "DIFF" });
    Ok(())
}

fn cmd_bench(skip_alloc_probe: bool) -> Result<()> {
    let rt = HipRuntime::init(0)?;
    let info = rt.device_info(0)?;
    println!("=== Qwen4Halo M0 Hardware Benchmark ===");
    println!(
        "Device: {} (gfx{}{}, {} WGPs, {} total mem)",
        info.name,
        info.arch_major,
        info.arch_minor,
        info.multiprocessor_count,
        format_gb(info.total_mem_bytes)
    );
    println!("DLL:    {}\n", rt.loaded_dll());

    let module = rt.load_module(BENCH_HSACO)?;
    let fn_copy = module.get_function("bench_copy_u4")?;
    let fn_read = module.get_function("bench_read_u4")?;
    let fn_noop = module.get_function("bench_noop")?;

    let stream = rt.create_stream()?;
    let ev_start = rt.create_event()?;
    let ev_end = rt.create_event()?;

    println!("--- [1] Memory Bandwidth (128-bit uint4 vectorized, gfx1151) ---");
    let block = [256u32, 1, 1];
    let grid = [(info.multiprocessor_count.max(1) as u32) * 32, 1, 1];
    let sink = rt.alloc_device(64)?;
    sink.zero()?;

    for &size_mb in &[256usize, 1024usize] {
        let bytes = size_mb * 1024 * 1024;
        let num_u4 = (bytes / 16) as u64;
        let iters = if size_mb <= 256 { 20 } else { 10 };

        let src = rt.alloc_device(bytes)?;
        let dst = rt.alloc_device(bytes)?;
        src.zero()?;
        dst.zero()?;
        rt.device_synchronize()?;

        let mut src_ptr = src.as_ptr();
        let mut dst_ptr = dst.as_ptr();
        let mut sink_ptr = sink.as_ptr();
        let mut n = num_u4;

        unsafe {
            let mut params = [
                &mut src_ptr as *mut _ as *mut c_void,
                &mut dst_ptr as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            fn_copy.launch(grid, block, 0, &stream, &mut params)?;
        }
        stream.synchronize()?;

        stream.record(&ev_start)?;
        for _ in 0..iters {
            unsafe {
                let mut params = [
                    &mut src_ptr as *mut _ as *mut c_void,
                    &mut dst_ptr as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                fn_copy.launch(grid, block, 0, &stream, &mut params)?;
            }
        }
        stream.record(&ev_end)?;
        ev_end.synchronize()?;
        let copy_ms = ev_start.elapsed_ms(&ev_end)? as f64 / iters as f64;
        let copy_gbs = (2.0 * bytes as f64) / (copy_ms * 1e-3) / 1e9;

        unsafe {
            let mut params = [
                &mut src_ptr as *mut _ as *mut c_void,
                &mut sink_ptr as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            fn_read.launch(grid, block, 0, &stream, &mut params)?;
        }
        stream.synchronize()?;

        stream.record(&ev_start)?;
        for _ in 0..iters {
            unsafe {
                let mut params = [
                    &mut src_ptr as *mut _ as *mut c_void,
                    &mut sink_ptr as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                fn_read.launch(grid, block, 0, &stream, &mut params)?;
            }
        }
        stream.record(&ev_end)?;
        ev_end.synchronize()?;
        let read_ms = ev_start.elapsed_ms(&ev_end)? as f64 / iters as f64;
        let read_gbs = (bytes as f64) / (read_ms * 1e-3) / 1e9;

        println!(
            "  hipMalloc ({:>4} MB):  Copy (R+W) = {:6.2} GB/s ({:.2} ms) | Read-Only = {:6.2} GB/s ({:.2} ms)",
            size_mb, copy_gbs, copy_ms, read_gbs, read_ms
        );
    }

    {
        let size_mb = 512usize;
        let bytes = size_mb * 1024 * 1024;
        let num_u4 = (bytes / 16) as u64;
        let iters = 10;
        match rt.alloc_host_mapped(bytes, HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_NON_COHERENT) {
            Ok(host_buf) => {
                host_buf.zero();
                let mut src_ptr = host_buf.device_ptr();
                let mut sink_ptr = sink.as_ptr();
                let mut n = num_u4;

                unsafe {
                    let mut params = [
                        &mut src_ptr as *mut _ as *mut c_void,
                        &mut sink_ptr as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    fn_read.launch(grid, block, 0, &stream, &mut params)?;
                }
                stream.synchronize()?;

                stream.record(&ev_start)?;
                for _ in 0..iters {
                    unsafe {
                        let mut params = [
                            &mut src_ptr as *mut _ as *mut c_void,
                            &mut sink_ptr as *mut _ as *mut c_void,
                            &mut n as *mut _ as *mut c_void,
                        ];
                        fn_read.launch(grid, block, 0, &stream, &mut params)?;
                    }
                }
                stream.record(&ev_end)?;
                ev_end.synchronize()?;
                let read_ms = ev_start.elapsed_ms(&ev_end)? as f64 / iters as f64;
                let read_gbs = (bytes as f64) / (read_ms * 1e-3) / 1e9;
                println!(
                    "  HostMapped ({:>3} MB):  Read-Only = {:6.2} GB/s ({:.2} ms)",
                    size_mb, read_gbs, read_ms
                );
            }
            Err(e) => {
                println!("  HostMapped ({size_mb} MB):  FAILED ({e})");
            }
        }
    }

    println!("\n--- [2] Windows WDDM Launch Overhead vs HIP Graph (200 kernels/step) ---");
    let kernels_per_step = 200usize;
    let steps = 50usize;
    let mut sink_ptr = sink.as_ptr();

    for _ in 0..10 {
        unsafe {
            let mut params = [&mut sink_ptr as *mut _ as *mut c_void];
            fn_noop.launch([1, 1, 1], [32, 1, 1], 0, &stream, &mut params)?;
        }
    }
    stream.synchronize()?;

    let t0 = Instant::now();
    for _ in 0..steps {
        for _ in 0..kernels_per_step {
            unsafe {
                let mut params = [&mut sink_ptr as *mut _ as *mut c_void];
                fn_noop.launch([1, 1, 1], [32, 1, 1], 0, &stream, &mut params)?;
            }
        }
        stream.synchronize()?;
    }
    let direct_us_per_step = t0.elapsed().as_secs_f64() * 1e6 / steps as f64;
    let direct_us_per_kernel = direct_us_per_step / kernels_per_step as f64;
    println!(
        "  Direct Launch:  {:8.1} us/step ({:.2} us/kernel)",
        direct_us_per_step, direct_us_per_kernel
    );

    stream.begin_capture()?;
    for _ in 0..kernels_per_step {
        unsafe {
            let mut params = [&mut sink_ptr as *mut _ as *mut c_void];
            fn_noop.launch([1, 1, 1], [32, 1, 1], 0, &stream, &mut params)?;
        }
    }
    let graph_exec = stream.end_capture()?;
    graph_exec.launch(&stream)?;
    stream.synchronize()?;

    let t1 = Instant::now();
    for _ in 0..steps {
        graph_exec.launch(&stream)?;
        stream.synchronize()?;
    }
    let graph_us_per_step = t1.elapsed().as_secs_f64() * 1e6 / steps as f64;
    let graph_us_per_kernel = graph_us_per_step / kernels_per_step as f64;
    println!(
        "  HIP Graph:      {:8.1} us/step ({:.2} us/kernel)  --> {:.2}x speedup",
        graph_us_per_step,
        graph_us_per_kernel,
        direct_us_per_step / graph_us_per_step
    );

    if !skip_alloc_probe {
        println!("\n--- [3] Single-Allocation VRAM Limit Probe (hipMalloc) ---");
        for &gb in &[16usize, 32, 48, 64, 72] {
            let bytes = gb * 1024 * 1024 * 1024;
            match rt.alloc_device(bytes) {
                Ok(buf) => {
                    println!("  hipMalloc({:>2} GB): OK", gb);
                    drop(buf);
                }
                Err(e) => {
                    println!("  hipMalloc({:>2} GB): FAILED ({e})", gb);
                    break;
                }
            }
        }
    }

    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info => cmd_info(),
        Commands::Bench { skip_alloc_probe } => cmd_bench(skip_alloc_probe),
        Commands::BenchNpu => cmd_bench_npu(),
        Commands::Eval {
            q4halo,
            model_dir,
            needle_ctx,
        } => cmd_eval(&q4halo, &model_dir, needle_ctx),
        Commands::Inspect { model_dir } => cmd_inspect(model_dir),
        Commands::Tokenize {
            text,
            model_dir,
            no_special,
        } => cmd_tokenize(model_dir, text, no_special),
        Commands::Pack {
            model_dir,
            output,
            profile,
            include_vision,
            include_ngram,
        } => {
            let prof = match profile.as_str() {
                "bf16-ref" => PackProfile::Bf16Ref,
                "q8-lossless" => PackProfile::Q8Lossless,
                "q4-moe-fast" => PackProfile::Q4MoeFast,
                "q4-ultra" => PackProfile::Q4Ultra,
                other => anyhow::bail!(
                    "Unknown profile `{other}` (use q4-ultra | q4-moe-fast | q8-lossless | bf16-ref)"
                ),
            };
            let t0 = Instant::now();
            println!(
                "Packing {} -> {} (profile={}, vision={}, ngram={})...",
                model_dir.display(),
                output.display(),
                prof.as_str(),
                include_vision,
                include_ngram
            );
            let manifest = pack_safetensors_to_q4halo(
                &model_dir,
                &output,
                prof,
                include_vision,
                include_ngram,
            )?;
            println!(
                "Done in {:.2}s: packed {} tensors for arch {}.",
                t0.elapsed().as_secs_f64(),
                manifest.tensors.len(),
                manifest.arch_target
            );
            Ok(())
        }
        Commands::Generate {
            q4halo,
            model_dir,
            prompt,
            max_tokens,
            max_seq_len,
            temperature,
            profile,
            check_mtp,
            mtp,
            mtp_steps,
            image,
        } => {
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let mut model = Qwen4Model::load_q4halo(&q4halo, &model_dir, max_seq_len)?;
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s",
                q4halo.display(),
                t_load.elapsed().as_secs_f64()
            );

            // If an image is provided, route through Phase 2 Multimodal ChatSession (Vision Tower + 3D M-RoPE + MTP!)
            if let Some(img_path) = image {
                let mut session = ChatSession::new(model, tokenizer, model_dir);
                let msgs = vec![ChatMessage {
                    role: "user".to_string(),
                    content: prompt,
                    images: vec![img_path.to_string_lossy().into_owned()],
                }];
                let params = GenerationParams {
                    max_tokens,
                    temperature,
                    top_p: 0.9,
                    enable_thinking: false,
                    thinking_budget: None,
                    use_mtp: mtp,
                    mtp_steps,
                    stop: Vec::new(),
                };
                print!("\nAssistant: ");
                io::stdout().flush()?;
                let (_, stats) = session.generate_messages(&msgs, &params, |piece| {
                    print!("{piece}");
                    io::stdout().flush()?;
                    Ok(true)
                })?;
                println!(
                    "\n\n--- Multimodal Stats ---\nPrefill (incl. Vision): {} tok in {:.2}s ({:.2} tok/s)\nDecode:                 {} tok in {:.2}s ({:.2} tok/s){}",
                    stats.prompt_tokens,
                    stats.prefill_s,
                    stats.prefill_tps(),
                    stats.completion_tokens,
                    stats.decode_s,
                    stats.decode_tps(),
                    if stats.mtp_total > 0 {
                        format!(
                            "\nMTP Draft Acceptance:   {}/{} ({:.1}%)",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0
                        )
                    } else {
                        String::new()
                    }
                );
                return Ok(());
            }

            let formatted = format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            );
            let prompt_ids = tokenizer.encode(&formatted, true);
            println!("Prompt tokens: {}", prompt_ids.len());

            let use_mtp_spec = mtp && temperature <= 0.0 && !profile && model.mtp.is_some();
            if mtp && !use_mtp_spec {
                eprintln!(
                    "Warning: --mtp requires greedy decoding (--temperature 0) and MTP weights in .q4halo; falling back to standard decode."
                );
            }

            let t_prefill = Instant::now();
            let mut first_greedy_tok: Option<u32> = None;
            let mut logits = Vec::new();
            if prompt_ids.len() > 1 {
                let mtp_next = if check_mtp || use_mtp_spec {
                    Some(&prompt_ids[1..])
                } else {
                    None
                };
                model.forward_prefill_tokens(&prompt_ids[..prompt_ids.len() - 1], mtp_next)?;
            }
            if let Some(&last_tok) = prompt_ids.last() {
                if temperature <= 0.0 && !profile {
                    first_greedy_tok = Some(model.forward_token_greedy(last_tok)?);
                } else if let Some(l) = model.forward_token(last_tok, true)? {
                    logits = l;
                }
            }
            let prefill_s = t_prefill.elapsed().as_secs_f64();
            let prefill_tps = prompt_ids.len() as f64 / prefill_s;

            if profile {
                let first_tok = Sampler::new(SamplerConfig::greedy()).sample(&mut logits, &[]);
                let breakdown = model.profile_decode_token(first_tok)?;
                breakdown.print();
                return Ok(());
            }

            let mut sampler = Sampler::new(if temperature <= 0.0 {
                SamplerConfig::greedy()
            } else {
                SamplerConfig {
                    temperature,
                    ..SamplerConfig::default()
                }
            });

            let mut generated = Vec::new();
            let mut mtp_hits = 0usize;
            let mut mtp_total = 0usize;
            let mut mtp_draft_s = 0.0f64;
            let mut verify2_s = 0.0f64;
            let mut commit_s = 0.0f64;
            print!("\nAssistant: ");
            io::stdout().flush()?;

            let t_decode = Instant::now();
            let mut next_tok = match first_greedy_tok {
                Some(t) => t,
                None => sampler.sample(&mut logits, &generated),
            };
            if use_mtp_spec && mtp_steps >= 2 {
                let mut mtp_d1_hits = 0usize;
                let mut mtp_d2_hits = 0usize;
                while generated.len() < max_tokens {
                    if next_tok == tokenizer.eos_id || next_tok == tokenizer.pad_id {
                        break;
                    }
                    generated.push(next_tok);
                    print!("{}", tokenizer.decode(&[next_tok]));
                    io::stdout().flush()?;

                    if generated.len() >= max_tokens {
                        break;
                    }
                    if generated.len() + 2 >= max_tokens {
                        next_tok = model.forward_token_greedy(next_tok)?;
                        continue;
                    }

                    let mtp_pos = model.seq_pos - 1;
                    let t0 = Instant::now();
                    let d1 = model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
                    let d2 = model.mtp_draft_token_chained(d1, mtp_pos + 1)?.unwrap();
                    mtp_draft_s += t0.elapsed().as_secs_f64();

                    let t1 = Instant::now();
                    let (v0, v1, v2) = model.forward_verify3_greedy(next_tok, d1, d2)?;
                    verify2_s += t1.elapsed().as_secs_f64();

                    mtp_total += 1;
                    let accepted_drafts = if v0 == d1 {
                        mtp_d1_hits += 1;
                        if v1 == d2 {
                            mtp_d2_hits += 1;
                            2
                        } else {
                            1
                        }
                    } else {
                        0
                    };
                    mtp_hits += accepted_drafts;

                    let t2 = Instant::now();
                    model.commit_verify3_step(accepted_drafts, d1, d2)?;
                    commit_s += t2.elapsed().as_secs_f64();

                    match accepted_drafts {
                        2 => {
                            if d1 == tokenizer.eos_id || d1 == tokenizer.pad_id {
                                break;
                            }
                            generated.push(d1);
                            print!("{}", tokenizer.decode(&[d1]));
                            if d2 == tokenizer.eos_id || d2 == tokenizer.pad_id {
                                io::stdout().flush()?;
                                break;
                            }
                            generated.push(d2);
                            print!("{}", tokenizer.decode(&[d2]));
                            io::stdout().flush()?;
                            next_tok = v2;
                        }
                        1 => {
                            if d1 == tokenizer.eos_id || d1 == tokenizer.pad_id {
                                break;
                            }
                            generated.push(d1);
                            print!("{}", tokenizer.decode(&[d1]));
                            io::stdout().flush()?;
                            next_tok = v1;
                        }
                        _ => {
                            next_tok = v0;
                        }
                    }
                }
                if mtp_total > 0 {
                    println!(
                        "\n[MTP K=2 Detail] d1={}/{} ({:.1}%) | d2={}/{} ({:.1}%)",
                        mtp_d1_hits,
                        mtp_total,
                        mtp_d1_hits as f64 / mtp_total as f64 * 100.0,
                        mtp_d2_hits,
                        mtp_total,
                        mtp_d2_hits as f64 / mtp_total as f64 * 100.0
                    );
                }
            } else if use_mtp_spec {
                while generated.len() < max_tokens {
                    if next_tok == tokenizer.eos_id || next_tok == tokenizer.pad_id {
                        break;
                    }
                    generated.push(next_tok);
                    print!("{}", tokenizer.decode(&[next_tok]));
                    io::stdout().flush()?;

                    if generated.len() >= max_tokens {
                        break;
                    }
                    if generated.len() + 1 == max_tokens {
                        next_tok = model.forward_token_greedy(next_tok)?;
                        continue;
                    }

                    let mtp_pos = model.seq_pos - 1;
                    let t0 = Instant::now();
                    let draft = model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
                    mtp_draft_s += t0.elapsed().as_secs_f64();

                    let t1 = Instant::now();
                    let (v0, v1) = model.forward_verify2_greedy(next_tok, draft)?;
                    verify2_s += t1.elapsed().as_secs_f64();

                    mtp_total += 1;
                    let accepted = v0 == draft;
                    let t2 = Instant::now();
                    model.commit_verify2_step(accepted, draft)?;
                    commit_s += t2.elapsed().as_secs_f64();

                    if accepted {
                        mtp_hits += 1;
                        if draft == tokenizer.eos_id || draft == tokenizer.pad_id {
                            break;
                        }
                        generated.push(draft);
                        print!("{}", tokenizer.decode(&[draft]));
                        io::stdout().flush()?;
                        next_tok = v1;
                    } else {
                        next_tok = v0;
                    }
                }
            } else {
                for step in 0..max_tokens {
                    if next_tok == tokenizer.eos_id || next_tok == tokenizer.pad_id {
                        break;
                    }
                    generated.push(next_tok);
                    let piece = tokenizer.decode(&[next_tok]);
                    print!("{piece}");
                    io::stdout().flush()?;

                    let draft_opt = if check_mtp && step + 1 < max_tokens {
                        let mtp_pos = model.seq_pos - 1;
                        model.mtp_draft_token(next_tok, mtp_pos)?
                    } else {
                        None
                    };

                    if step + 1 < max_tokens {
                        if temperature <= 0.0 {
                            next_tok = model.forward_token_greedy(next_tok)?;
                        } else {
                            logits = model.forward_token(next_tok, true)?.unwrap();
                            next_tok = sampler.sample(&mut logits, &generated);
                        }
                        if let Some(draft) = draft_opt {
                            mtp_total += 1;
                            if draft == next_tok {
                                mtp_hits += 1;
                            }
                        }
                    }
                }
            }
            let decode_s = t_decode.elapsed().as_secs_f64();
            let decode_tps = if decode_s > 0.0 {
                generated.len() as f64 / decode_s
            } else {
                0.0
            };

            println!(
                "\n\n--- Stats ---\nPrefill: {} tok in {:.2}s ({:.2} tok/s)\nDecode:  {} tok in {:.2}s ({:.2} tok/s)",
                prompt_ids.len(),
                prefill_s,
                prefill_tps,
                generated.len(),
                decode_s,
                decode_tps
            );
            if (check_mtp || use_mtp_spec) && mtp_total > 0 {
                println!(
                    "MTP Draft Acceptance: {}/{} ({:.1}%, avg {:.2} tok/verify)",
                    mtp_hits,
                    mtp_total,
                    (mtp_hits as f64 / mtp_total as f64) * 100.0,
                    (mtp_total + mtp_hits) as f64 / mtp_total as f64
                );
                if use_mtp_spec {
                    let n = mtp_total as f64;
                    println!(
                        "MTP Timing Breakdown: draft={:.2}ms | verify={:.2}ms | commit={:.2}ms (per verify)",
                        mtp_draft_s * 1e3 / n,
                        verify2_s * 1e3 / n,
                        commit_s * 1e3 / n
                    );
                }
            }
            Ok(())
        }
        Commands::Chat {
            q4halo,
            model_dir,
            system,
            max_tokens,
            max_seq_len,
            temperature,
            thinking,
            no_mtp,
            mtp_steps,
        } => {
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let model = Qwen4Model::load_q4halo(&q4halo, &model_dir, max_seq_len)?;
            let use_mtp = !no_mtp && temperature <= 0.0 && model.mtp.is_some();
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s | ctx={} | MTP={}",
                q4halo.display(),
                t_load.elapsed().as_secs_f64(),
                max_seq_len,
                if use_mtp {
                    match mtp_steps {
                        0 => "ON (Adaptive K=1/K=2)",
                        1 => "ON (K=1)",
                        _ => "ON (K=2)",
                    }
                } else {
                    "OFF"
                }
            );
            println!("Commands: /clear (reset history), /system <prompt>, /exit\n");

            let mut session = ChatSession::new(model, tokenizer, model_dir);
            let mut history: Vec<ChatMessage> = Vec::new();
            if !system.trim().is_empty() {
                history.push(ChatMessage {
                    role: "system".to_string(),
                    content: system,
                    images: Vec::new(),
                });
            }

            let params = GenerationParams {
                max_tokens,
                temperature,
                top_p: 0.9,
                enable_thinking: thinking,
                thinking_budget: None,
                use_mtp: !no_mtp,
                mtp_steps,
                stop: Vec::new(),
            };

            let stdin = io::stdin();
            let mut line = String::new();
            loop {
                print!("User> ");
                io::stdout().flush()?;
                line.clear();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let input = line.trim();
                if input.is_empty() {
                    continue;
                }
                if input == "/exit" || input == "/quit" {
                    break;
                }
                if input == "/clear" {
                    session.reset()?;
                    let sys = history.first().filter(|m| m.role == "system").cloned();
                    history.clear();
                    if let Some(s) = sys {
                        history.push(s);
                    }
                    println!("[Conversation and KV cache cleared]\n");
                    continue;
                }
                if let Some(new_sys) = input.strip_prefix("/system ") {
                    session.reset()?;
                    history.clear();
                    history.push(ChatMessage {
                        role: "system".to_string(),
                        content: new_sys.trim().to_string(),
                        images: Vec::new(),
                    });
                    println!("[System prompt updated & KV cache cleared]\n");
                    continue;
                }

                history.push(ChatMessage {
                    role: "user".to_string(),
                    content: input.to_string(),
                    images: Vec::new(),
                });

                print!("Assistant> ");
                io::stdout().flush()?;
                let (reply, stats) = session.generate_messages(&history, &params, |piece| {
                    print!("{piece}");
                    io::stdout().flush()?;
                    Ok(true)
                })?;

                history.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: reply,
                    images: Vec::new(),
                });

                println!(
                    "\n[{} tok | {:.2} tok/s | prefill {:.2}s (cached {} tok){}]\n",
                    stats.completion_tokens,
                    stats.decode_tps(),
                    stats.prefill_s,
                    stats.cached_prefix_tokens,
                    if stats.mtp_total > 0 {
                        format!(
                            " | MTP {}/{} ({:.1}%)",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0
                        )
                    } else {
                        String::new()
                    }
                );
            }
            Ok(())
        }
        Commands::Serve {
            q4halo,
            model_dir,
            host,
            port,
            max_seq_len,
            thinking,
            no_mtp,
            mtp_steps,
            asr_dir,
            asr_npu,
        } => {
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let model = Qwen4Model::load_q4halo(&q4halo, &model_dir, max_seq_len)?;
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s | ctx={}",
                q4halo.display(),
                t_load.elapsed().as_secs_f64(),
                max_seq_len
            );
            let asr = if asr_dir.join("model.int8.onnx").exists() || asr_dir.join("model.onnx").exists() {
                match qwen4_npu::NpuRuntime::init()
                    .and_then(|rt| qwen4_npu::NpuAsrEngine::load_with_ep(rt, &asr_dir, asr_npu))
                {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        eprintln!("[warn] failed to load SenseVoice ASR from {}: {e:#}", asr_dir.display());
                        None
                    }
                }
            } else {
                None
            };
            let session = ChatSession::new(model, tokenizer, model_dir);
            server::run_openai_server(session, asr, &host, port, !no_mtp, mtp_steps, thinking)
        }
        Commands::Asr {
            wav,
            asr_dir,
            language,
            npu,
        } => {
            let t0 = Instant::now();
            let rt = qwen4_npu::NpuRuntime::init()?;
            let asr = qwen4_npu::NpuAsrEngine::load_with_ep(rt, &asr_dir, npu)?;
            println!(
                "Loaded SenseVoice-Small ({}) on {} in {:.2}s",
                asr_dir.display(),
                asr.provider,
                t0.elapsed().as_secs_f64()
            );
            let wav_bytes = std::fs::read(&wav)?;
            let res = asr.transcribe_wav(&wav_bytes, Some(&language), true)?;
            println!("Audio:     {:.2}s", res.audio_duration_s);
            println!(
                "Inference: {:.1} ms (RTF = {:.4})",
                res.inference_ms,
                (res.inference_ms / 1000.0) / res.audio_duration_s.max(0.001)
            );
            println!("Meta:      lang={} emotion={} event={}", res.language, res.emotion, res.event);
            println!("Text:      {}", res.text);
            Ok(())
        }
    }
}
