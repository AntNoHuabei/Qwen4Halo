mod diagnostics;
mod server;
mod session;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use diagnostics::{cmd_bench, cmd_bench_npu, cmd_eval, cmd_info, cmd_inspect, cmd_tokenize};
use qwen4_core::{KvQuantMode, Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_model::Qwen4Model;
use qwen4_weights::{PackProfile, pack_safetensors_to_q4halo};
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
        /// Pre-fault the 38.15 GiB mmap'd PLE N-gram table into OS page cache on startup
        #[arg(long, default_value_t = false)]
        warmup_ngram: bool,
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
        /// KV Cache quantization mode: q8 (default, near-lossless 1.88x) | q4wht (3.56x Hadamard Q4) | bf16
        #[arg(long, default_value = "q8")]
        kv_quant: String,
        /// Pre-fault the 38.15 GiB mmap'd PLE N-gram table into OS page cache on startup
        #[arg(long, default_value_t = false)]
        warmup_ngram: bool,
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
        /// KV Cache quantization mode: q8 (default, near-lossless 1.88x) | q4wht (3.56x Hadamard Q4) | bf16
        #[arg(long, default_value = "q8")]
        kv_quant: String,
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
        /// Pre-fault the 38.15 GiB mmap'd PLE N-gram table into OS page cache on startup (recommended on >= 64 GB CPU RAM)
        #[arg(long, default_value_t = false)]
        warmup_ngram: bool,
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
            warmup_ngram,
        } => {
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let mut model = Qwen4Model::load_q4halo(&q4halo, &model_dir, max_seq_len)?;
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s",
                q4halo.display(),
                t_load.elapsed().as_secs_f64()
            );
            if warmup_ngram
                && let Some((bytes, shards, secs)) = model.warmup_ple_ngram()
                && bytes > 0
            {
                let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "Warmed up PLE N-gram cache: {:.2} GiB ({shards} shards) in {:.2}s ({:.2} GiB/s)",
                    gib,
                    secs,
                    gib / secs.max(1e-6)
                );
            }

            // If an image is provided, route through Phase 2 Multimodal ChatSession (Vision Tower + 3D M-RoPE + MTP!)
            if let Some(img_path) = image {
                let mut session = ChatSession::new(model, tokenizer, model_dir);
                let mut msg = ChatMessage::text("user", prompt);
                msg.images.push(img_path.to_string_lossy().into_owned());
                let msgs = vec![msg];
                let params = GenerationParams {
                    max_tokens,
                    temperature,
                    top_p: 0.95,
                    enable_thinking: false,
                    thinking_budget: None,
                    use_mtp: mtp,
                    mtp_steps,
                    stop: Vec::new(),
                    ..GenerationParams::default()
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
            kv_quant,
            warmup_ngram,
        } => {
            let kv_mode = KvQuantMode::parse(&kv_quant).map_err(anyhow::Error::msg)?;
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let model =
                Qwen4Model::load_q4halo_with_kv_quant(&q4halo, &model_dir, max_seq_len, kv_mode)?;
            let use_mtp = !no_mtp && model.mtp.is_some();
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s | ctx={} | kv={} ({:.2} GB) | MTP={}",
                q4halo.display(),
                t_load.elapsed().as_secs_f64(),
                max_seq_len,
                kv_mode.as_str(),
                model.kv_cache.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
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
            if warmup_ngram
                && let Some((bytes, shards, secs)) = model.warmup_ple_ngram()
                && bytes > 0
            {
                let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "Warmed up PLE N-gram cache: {:.2} GiB ({shards} shards) in {:.2}s ({:.2} GiB/s)",
                    gib,
                    secs,
                    gib / secs.max(1e-6)
                );
            }
            println!("Commands: /clear (reset history), /system <prompt>, /exit\n");

            let mut session = ChatSession::new(model, tokenizer, model_dir);
            let mut history: Vec<ChatMessage> = Vec::new();
            if !system.trim().is_empty() {
                history.push(ChatMessage::text("system", system));
            }

            let params = GenerationParams {
                max_tokens,
                temperature,
                top_p: 0.95,
                enable_thinking: thinking,
                thinking_budget: None,
                use_mtp: !no_mtp,
                mtp_steps,
                stop: Vec::new(),
                ..GenerationParams::default()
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
                    history.push(ChatMessage::text("system", new_sys.trim()));
                    println!("[System prompt updated & KV cache cleared]\n");
                    continue;
                }

                history.push(ChatMessage::text("user", input));

                print!("Assistant> ");
                io::stdout().flush()?;
                let (reply, stats) = session.generate_messages(&history, &params, |piece| {
                    print!("{piece}");
                    io::stdout().flush()?;
                    Ok(true)
                })?;

                history.push(ChatMessage::text("assistant", reply));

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
            kv_quant,
            thinking,
            no_mtp,
            mtp_steps,
            asr_dir,
            asr_npu,
            warmup_ngram,
        } => {
            let kv_mode = KvQuantMode::parse(&kv_quant).map_err(anyhow::Error::msg)?;
            let t_load = Instant::now();
            let tokenizer = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let model =
                Qwen4Model::load_q4halo_with_kv_quant(&q4halo, &model_dir, max_seq_len, kv_mode)?;
            println!(
                "Loaded Qwen4-35B-A3B ({}) in {:.2}s | ctx={} | kv={} ({:.2} GB)",
                q4halo.display(),
                t_load.elapsed().as_secs_f64(),
                max_seq_len,
                kv_mode.as_str(),
                model.kv_cache.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            let mut ngram_warmed = false;
            if warmup_ngram
                && let Some((bytes, shards, secs)) = model.warmup_ple_ngram()
                && bytes > 0
            {
                let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "Warmed up PLE N-gram cache: {:.2} GiB ({shards} shards) in {:.2}s ({:.2} GiB/s)",
                    gib,
                    secs,
                    gib / secs.max(1e-6)
                );
                ngram_warmed = true;
            }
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
            server::run_openai_server(
                session,
                asr,
                &host,
                port,
                !no_mtp,
                mtp_steps,
                thinking,
                ngram_warmed,
            )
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
