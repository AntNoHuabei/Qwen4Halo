//! 硬件诊断、微基准压测（GPU 带宽 / HIP Graph / XDNA2 NPU 并发）、模型检查与大海捞针评测。

use std::ffi::c_void;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use qwen4_core::Qwen4Tokenizer;
use qwen4_hip::ffi::{HIP_HOST_MALLOC_MAPPED, HIP_HOST_MALLOC_NON_COHERENT};
use qwen4_hip::{BENCH_HSACO, HipRuntime};
use qwen4_model::Qwen4Model;
use qwen4_weights::{Qwen4Config, SafetensorsIndex};

use crate::session::{ChatMessage, ChatSession, GenerationParams};

fn format_gb(bytes: usize) -> String {
    format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn format_gb_u64(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

pub fn cmd_eval(q4halo: &PathBuf, model_dir: &PathBuf, needle_ctx: usize) -> Result<()> {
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

pub fn cmd_bench_npu() -> Result<()> {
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

    println!("\n=== Concurrent Radeon 8060S GPU + XDNA2 NPU Overlap Test ===");
    let npu_mm =
        std::sync::Arc::new(qwen4_npu::NpuDynamicMatMulI8::new(rt.clone(), 2048, 2048, 512)?);
    let hip_rt = HipRuntime::init(0)?;
    let ops = qwen4_core::Qwen4Kernels::load(&hip_rt)?;
    let stream = hip_rt.create_stream()?;

    let (bm, bk, bn) = (2048u32, 2048u32, 4096u32);
    let w_qs = hip_rt.alloc_device((bn as usize) * (bk as usize / 2))?;
    let w_sc = hip_rt.alloc_device((bn as usize) * (bk as usize / 64) * 4)?;
    let x_i8 = hip_rt.alloc_device((bm as usize) * (bk as usize))?;
    let x_sc = hip_rt.alloc_device((bm as usize) * 4)?;
    let y_gpu = hip_rt.alloc_device((bm as usize) * (bn as usize) * 4)?;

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

pub fn cmd_info() -> Result<()> {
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

pub fn cmd_inspect(model_dir: PathBuf) -> Result<()> {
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
        tc.num_experts,
        tc.num_experts_per_tok,
        tc.moe_intermediate_size,
        tc.shared_expert_intermediate_size
    );
    println!(
        "Hyper-Connections:     streams={} lowrank={}",
        tc.hc_count, tc.hc_lowrank
    );
    println!(
        "N-gram / PLE:          ngram_size={} base_vocab={} parts={} ple_layers={:?}",
        tc.ngram_size, tc.ngram_vocab_size_base, tc.split_ngram_parts, tc.ple_layer_ids
    );
    println!("MTP:                   {} hidden layers", tc.mtp_num_hidden_layers);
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
    println!("Shards on disk:        {avail} / {total_shards} (mmapped {opened})");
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

pub fn cmd_tokenize(model_dir: PathBuf, text: String, no_special: bool) -> Result<()> {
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

pub fn cmd_bench(skip_alloc_probe: bool) -> Result<()> {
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
            Err(e) => println!("  HostMapped ({size_mb} MB):  FAILED ({e})"),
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
