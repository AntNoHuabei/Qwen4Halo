# Qwen4Halo

[![Platform](https://img.shields.io/badge/Platform-Windows%2011%20%7C%20ROCm%207.2-blue)]()
[![Target](https://img.shields.io/badge/GPU-AMD%20Radeon%208060S%20(gfx1151)-red)]()
[![NPU](https://img.shields.io/badge/NPU-AMD%20XDNA2%2050%20TOPS%20(Ryzen%20AI%201.7.1)-purple)]()
[![Language](https://img.shields.io/badge/Engine-Rust%20%2B%20Custom%20HIP%20C%2B%2B-orange)]()
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(Text%20%2B%20Vision)-green)]()

**Qwen4Halo** 是专为 **AMD Ryzen AI Max+ (Strix Halo / Radeon 8060S, `gfx1151`, 40 CUs, 128 GB 统一内存)** 从零打造的 **Qwen4-35B-A3B** 专用 Rust + 手写 HIP C++ 推理引擎。

零外部 BLAS / 推理框架依赖（不依赖 rocBLAS / hipBLASLt / MIOpen / llama.cpp），全链路针对 **RDNA 3.5 原生 W4A8 INT8 WMMA**、**Wave32 宽访存**、**全图 HIP Graph**、**MTP 多步无损推测解码**、**27 层 ViT 硬件 WMMA 多模态** 与 **XDNA2 NPU 异构并发** 深度定制。

---

## 核心特性

- **原生 `gfx1151` W4A8 INT8 WMMA Prefill**：基于 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`（2× BF16 硬件算力），`K_tile=64` 1:1 对齐 `Q4_G64` 量化组，配合 SWAR 4 路并行解包、`1×` 激活量化跨投影复用、Batch-2048 `64×64×64` Grouped MoE、四合一跨层融合 Hyper-Connections、全 WMMA Chunk-32 Gated DeltaNet 与 WMMA FlashAttention-2，**纯 GPU Prefill 达 `1,418 tok/s`（单块 `1,452 tok/s`，稠密 WMMA 峰值 `32.46 TFLOPs/s`）**。
- **全图 HIP Graph + 上下文自适应 MTP (`K=1 <-> K=2`) 无损推测解码**：手写专用低 VGPR Batch-2 / Batch-3 Verify 算子与双层无损状态快照回滚（30 层 Linear Attention SSM/Conv1D + Layer 1 PLE），默认 `--mtp-steps 0` 根据滑动窗口接受率自动在 `K=1`（日常对话 `45–53 tok/s`）与 `K=2`（代码 / JSON / 工具调用 **`71+ tok/s`**）之间无感切换，贪心输出 100% 逐字等价。
- **全链路 BF16 KV Cache + 多会话混合 SSM/KV RAM Checkpoint 池**：仅 10/40 层需要 KV Cache（`10K` 上下文仅占 **200 MB**），Decode 阶段 1 Wave32 负责 1 Q-head + 128-bit `uint4` 合并访存，**12K 超长上下文 Decode 稳跑 `30.00 tok/s`（较 FP32 KV 提速 3.0×）**；依托 128 GB 统一内存维护多会话 LRU 状态快照池（30 层 Gated DeltaNet SSM/Conv1D + PLE + 10 层 BF16 KV + MTP KV），面对客户端插队生成标题、重新生成或切换会话时 **`2.7 ms` 满血无损恢复**，彻底告别前缀缓存失效。
- **Phase 2 原生多模态 & 实时视频流（2-Frame `temporal_patch_size=2` + 3D M-RoPE）**：27 层 ViT 全线启用硬件 BF16 WMMA 与零重分配 `VisionScratch`，支持将相邻两帧原生打包进 `temporal_patch_size=2` 3D 卷积（视觉 Token 减半，仅 **96 tok/帧对**），配合免子进程 `x-q4h-rgb` 直传协议，**热态双帧视觉编码 + 40 层 Prefill 首字延迟低至 `636 ms`**。
- **本地实时语音识别（SenseVoice-Small INT8, `POST /v1/audio/transcriptions`）**：纯 Rust 零依赖实现 80-dim Kaldi Log-Mel Fbank + LFR + CMVN + CTC 解码，依托 Ryzen AI ORT（Zen 5 AVX-512 INT8，0% 抢占 8060S GPU；支持 `--asr-npu` 对接静态 QDQ XDNA2 NPU 模型），**5.6 秒中文实测 `57.6 ms`（97× 实时）、7.2 秒英文 `76.9 ms`（93× 实时）**，原生兼容 OpenAI Whisper API。
- **生产级 OpenAI API 服务 + 内置多模态音视频 Web 控制台**：原生支持 `/v1/chat/completions`（SSE 流式正文与 **`delta.tool_calls` 流式工具调用**、多模态图/视频帧对、`json_object` / `json_schema`）与 `/v1/audio/transcriptions`，浏览器直连 `http://127.0.0.1:8080/` 即可体验**语音输入 + 实时屏幕共享 / 摄像头视觉问答**。
- **纯 Rust XDNA2 NPU 异构后端（`crates/qwen4-npu`）**：动态加载 Ryzen AI 1.7.1 `onnxruntime.dll` C API + `VitisAIExecutionProvider` + 零依赖内存 ONNX Protobuf 构建器，**实测与 Radeon 8060S 真并发异构重叠达 `34.13 TFLOPs/s`（`1.63×` 重叠加速比、零驱动冲突）**。

---

## Benchmarks（实测性能数据）

> **测试平台**：AMD Ryzen AI Max+ 395 (`Strix Halo`) · Radeon 8060S (`gfx1151`, 20 WGPs / 40 CUs, 2900 MHz) · XDNA2 NPU (`PCI\VEN_1022&DEV_17F0`, 50 TOPS) · 128 GB LPDDR5X-8000 Unified Memory · Windows 11 · ROCm 7.2 · Ryzen AI 1.7.1  
> **模型权重**：`Qwen/Qwen4-35B-A3B` 打包为 `q4-ultra`（`19.57 GB`，Routed MoE / 稠密线性层 `Q4_G64`，Norm / Router / SSM / Conv1D / PLE 保持 BF16/FP32，含 MTP 1-Layer Head；未降低专家精度）。

### 1. 端到端 Prefill & Decode 综合表现

| 测试场景 | 上下文长度 | 模式 | Prefill 速度 | Decode 速度 | 精度 / 备注 |
| :--- | ---: | :--- | ---: | ---: | :--- |
| 短文本生成（高接受率） | ~200 tok | `--mtp --mtp-steps 2` | — | **`69.20 tok/s`** | MTP `K=1/2` 100% 贪心无损等价 |
| 单块峰值 Prefill (`B=2048`) | 2,013 tok | 纯 GPU W4A8 WMMA | **`1,384.47 tok/s`** (`1.45s`) | `29.09 tok/s` | 单块 `B=2048` 剖面达 **`1,452.6 tok/s`** |
| 长文本 Prefill（2 块） | 3,561 tok | 纯 GPU W4A8 WMMA | **`1,418.30 tok/s`** (`2.51s`) | `21.24 tok/s` | 较 M3 初版 `51.4 tok/s` 提速 **27.6×** |
| 长文本 + MTP K=2 | 3,672 tok | `--mtp --mtp-steps 2` | **`1,199.62 tok/s`** (`3.06s`) | **`29.98 tok/s`** | `d1=70% / d2=50%` (`2.20 tok/verify`) |
| 8K 大海捞针 (`eval`) | 8,059 tok | `--mtp --mtp-steps 2` | **`1,281.48 tok/s`** (`6.29s`) | **`32.45 tok/s`** | 50% 深度口令 **100% 精准召回 (PASS)** |
| 12K 超长上下文 | 12,137 tok | BF16 KV + MTP K=2 | **`1,135.57 tok/s`** (`10.69s`) | **`30.00 tok/s`** | 较 FP32 KV (`10.12 tok/s`) 提速 **3.0×**，`2.88 tok/verify` |
| 多模态图文 (`test_vision.png`) | 189 tok | WMMA ViT + MTP K=2 | **`2.38s`** *(含 0.83 GB 首次懒加载)* | **`68.88 tok/s`** | 形状 / 颜色 / OCR 文本 100% 精准识别 |
| 实时双帧视频 (`384×256` 帧对) | 122 tok | `temporal_patch=2` + `VisionScratch` | **`636.1 ms`** *(热态含 2 帧 ViT + LLM)* | **`38.9 tok/s`** | 2 帧压缩为 96 视觉 Token，免子进程 `x-q4h-rgb` |
| 流式工具调用 (SSE Tool Call) | 164 tok | 自适应 MTP (`K1=6 → K2=21`) | **`376 ms`** | **`71.11 tok/s`** | 原生 `delta.tool_calls` + `finish_reason: tool_calls` |
| 多会话插队恢复 (Checkpoint Pool) | 338 tok | RAM SSM+KV 快照恢复 | **`2.67 ms`** *(恢复 310 tok)* | **`48.66 tok/s`** | 插队标题请求后 100% 精准恢复对话记忆 |
| 本地语音识别 (`SenseVoice-Small`) | 5.59s 中文 / 7.15s 英文 | RyzenAI ORT Zen5 AVX-512 INT8 | **`57.6 ms`** / **`76.9 ms`** | **`97×` / `93×` 实时** | **0% GPU 占用**，中/英/粤/日/韩 + 情感识别 |

### 2. Prefill 演进轨迹（`Qwen4-35B-A3B q4-ultra`，纯 GPU）

| 里程碑 | 核心优化 | Prefill 吞吐 | 相对初版 |
| :--- | :--- | ---: | ---: |
| M3 基线 | Batch-1 全图 HIP Graph | `51.38 tok/s` | `1.0×` |
| M3.5c | Batch-8 权重共享 `prefill_q4.hip` + 算子融合 | `149.97 tok/s` | `2.9×` |
| M3.5e (Stage 1) | Batch-256 BF16 WMMA + 寄存器驻留 Grouped MoE | `363.94 tok/s` | `7.1×` |
| M3.5e (Stage 2) | Batch-512 WMMA MoE + Chunk-32 DeltaNet + FlashAttn-2 | `631.39 tok/s` | `12.3×` |
| M3.5e (Stage 3) | 1-Pass Q4→BF16 `128×64` WMMA + 256-thread `32×64` MoE | `705.48 tok/s` | `13.7×` |
| M3.5e (Stage 4) | 原生 `gfx1151` W4A8 INT8 WMMA (`K=64` 对齐 `Q4_G64`) | `1,067.15 tok/s` | `20.8×` |
| **M3.5e Final** | **Batch-2048 `64×64` 2×2 MoE + 四合一跨层 HC + 全 WMMA DeltaNet + 并行 Conv1D** | **`1,418.30 tok/s`** | **`27.6×`** |

### 3. Batch-2048 逐组件 GPU 剖面（`QWEN4_PROFILE_PREFILL=1`，`Total = 1,410.1 ms`）

| 组件 | 40 层总耗时 | 占比 | 说明 |
| :--- | ---: | ---: | :--- |
| **MoE (256 专家 Top-8)** | `370.4 ms` | `26.3%` | 18.1 GB Q4 权重 + 4.12 TFLOPs (`64×64×64` 2×2 INT8 WMMA) |
| **Hyper-Connections (80×)** | `353.2 ms` | `25.0%` | Qwen4 独有 4-stream HC，四合一跨层融合 + BF16 `hc_normed` |
| **Linear Attention SSM (30 层)** | `232.8 ms` | `16.5%` | Chunk-32 全 WMMA Gated DeltaNet + 40-CU 并行 Conv1D |
| **Linear Attention Proj (30 层)** | `188.7 ms` | `13.4%` | W4A8 INT8 WMMA，**实测 `21.8 TFLOPs/s`**（单算子峰值 **`32.46 TFLOPs/s`**） |
| **Full Attention (10 层)** | `98.4 ms` | `7.0%` | WMMA FlashAttention-2 (`Br=16, Bc=32`，直读 BF16 KV) |
| **Full Attention Proj (10 层)** | `61.8 ms` | `4.4%` | `1×` 激活量化复用 across Q/K/V |
| **Shared Expert (40 层)** | `53.7 ms` | `3.8%` | 复用 MoE `x_i8` 量化结果 |
| **Router + PLE** | `51.1 ms` | `3.6%` | BF16 WMMA Router + 256 线程并行 Top-K + Layer 1 N-gram PLE |

### 4. Radeon 8060S GPU + Strix Halo XDNA2 NPU 真并发异构微基准（`qwen4-cli bench-npu`）

| 压测项 | 耗时 | 实测算力 | 说明 |
| :--- | ---: | ---: | :--- |
| XDNA2 NPU `quicktest/test_model.onnx` | `1.86 ms` | — | `VitisAIExecutionProvider` 实机直跑 |
| XDNA2 NPU 动态权重 INT8 `[2048×2048×512]` | `0.72 ms` | **`6.00 TOPS/s`** | 1 个编译 Session 复用于全部 40 层 |
| XDNA2 NPU 动态权重 INT8 `[2048×2048×4096]` | `5.28 ms` | **`6.51 TOPS/s`** | `in_proj_z` 维度 |
| XDNA2 NPU 动态权重 INT8 `[2048×2048×8192]` | `9.64 ms` | **`7.13 TOPS/s`** | `in_proj_qkv` 维度 |
| **Solo GPU**（40× `2048×2048×4096` W4A8 WMMA） | `42.3 ms` | **`32.46 TFLOPs/s`** | Radeon 8060S 满血 INT8 WMMA |
| **Solo NPU**（40× `2048×2048×512` Dyn-I8） | `31.3 ms` | **`5.49 TOPS/s`** | XDNA2 NPU 独立运行 |
| **GPU + NPU 真并发重叠** | **`45.3 ms`** | **`34.13 TFLOPs/s`** | 对比串行 `73.6 ms` 达 **`1.63×` 重叠加速比**（GPU 仅 6% PPT 波动，零冲突） |

### 5. M0 底层硬件基线（`qwen4-cli bench`）

| 指标 | 实测结果 | 架构意义 |
| :--- | :--- | :--- |
| GPU 规格 | `gfx1151` · 20 WGPs (40 CUs) · Wave32 · 2900 MHz | RDNA 3.5 满血规格，64 KB LDS/CU |
| `hipMalloc` / `HostMapped` 只读带宽 | **222.23 GB/s** / **219.53 GB/s** | 达到 LPDDR5X-8000 理论带宽 ~87%，UMA 零衰减 |
| LM Head Q4/Q8 Decode 带宽 | **213.4 GB/s (96.1% 上限)** | 接近物理显存带宽极限 |
| WDDM Launch vs HIP Graph (200 kernels) | **1.74 µs** vs **1.71 µs** / kernel | 全图 HIP Graph 消除主机调度瓶颈 |
| 单次 `hipMalloc` 上限 | **72 GB OK**（总可用 `76.79 GB`） | 权重与 64K–128K BF16 KV Cache 轻松常驻 |

---

## 快速开始

### 环境要求
- **硬件**：AMD Ryzen AI Max / Strix Halo（Radeon 8060S, `gfx1151`）
- **系统与驱动**：Windows 11 + AMD ROCm 7.2（含 `hipcc` 与 `amdhip64_7.dll`）；可选 AMD Ryzen AI 1.7.1（用于 `bench-npu`）
- **工具链**：Rust 1.85+（Edition 2024）

### 1. 编译 Release
```powershell
cargo build --release -p qwen4-cli
```

### 2. 打包 `.q4halo` 权重（`q4-ultra`，19.57 GB）
```powershell
.\target\release\qwen4-cli.exe pack D:\models\Qwen4-35B-A3B `
  -o D:\models\qwen4-35b-a3b-q4ultra.q4halo `
  --profile q4-ultra
```

### 3. 启动 OpenAI 兼容 API 服务 + 语音/视频多模态 Web 控制台
```powershell
.\target\release\qwen4-cli.exe serve `
  --q4halo D:\models\qwen4-35b-a3b-q4ultra.q4halo `
  --model-dir D:\models\Qwen4-35B-A3B `
  --asr-dir D:\models\asr\sense-voice `
  --mtp-steps 0 --max-seq-len 16384 --port 8080
```
- 浏览器访问 **`http://127.0.0.1:8080/`** 打开内置多模态控制台（支持 **语音输入、实时屏幕共享 / 摄像头 2-Frame 视觉问答**、流式对话、实时 Adaptive MTP / Checkpoint Pool / ASR 状态监控）。
- OpenAI 客户端（Chatbox / Open WebUI / Cherry Studio / Cline 等）指向 `http://127.0.0.1:8080/v1`，支持 `stream`、`image_url`、`tools`（含 SSE `delta.tool_calls`）、`response_format` 与 Whisper 兼容接口 `POST /v1/audio/transcriptions`。

### 4. CLI 推理 / 语音识别 / 多模态 / 评测 / 硬件压测
```powershell
# 本地实时语音识别（中/英/粤/日/韩，0% GPU 占用）
.\target\release\qwen4-cli.exe asr D:\models\asr\sense-voice\test_wavs\zh.wav

# 单次文本生成（开启 K=2 MTP 推测解码）
.\target\release\qwen4-cli.exe generate --q4halo D:\models\qwen4-35b-a3b-q4ultra.q4halo `
  --mtp --mtp-steps 2 --prompt "用 Rust 写一个无锁环形缓冲区" --max-tokens 256

# 图文多模态推理
.\target\release\qwen4-cli.exe generate --q4halo D:\models\qwen4-35b-a3b-q4ultra.q4halo `
  --image .\demo.png --mtp --mtp-steps 2 --prompt "请描述图片中的内容和文字"

# 交互式多轮终端对话
.\target\release\qwen4-cli.exe chat --q4halo D:\models\qwen4-35b-a3b-q4ultra.q4halo --mtp-steps 2

# 8K 长上下文大海捞针精度回归测试
.\target\release\qwen4-cli.exe eval --q4halo D:\models\qwen4-35b-a3b-q4ultra.q4halo --needle-ctx 8192

# 硬件微基准（GPU 带宽 / HIP Graph）与 XDNA2 NPU 异构并发压测
.\target\release\qwen4-cli.exe bench
.\target\release\qwen4-cli.exe bench-npu
```

---

## 工程目录结构

```text
Qwen4Halo/
├── Cargo.toml                  # Rust Workspace (6 crates, Edition 2024)
├── crates/
│   ├── qwen4-hip/              # 动态加载 amdhip64 DLL、UMA 内存池、HIP Graph、gfx1151 .hsaco 加载
│   ├── qwen4-npu/              # 纯 Rust XDNA2 NPU 后端（Ryzen AI ORT C API + 内存 ONNX 构建器）
│   ├── qwen4-weights/          # safetensors 零拷贝加载 + .q4halo 离线量化打包与 mmap 读取
│   ├── qwen4-core/             # BF16 KV Cache、Linear-Attn SSM Pool、Tiktoken BPE、Sampler、算子封装
│   ├── qwen4-model/            # Qwen4-35B-A3B 专用前向引擎（MTP K=2、Batch-2048 Prefill、27 层 ViT）
│   └── qwen4-cli/              # CLI、OpenAI API Server（Tool Calling / JSON）、内置 Web 控制台、Eval/Bench
└── kernels/                    # 手写 HIP C++ 算子（离线编译为 gfx1151 .hsaco）
    ├── bench/                  # 8060S 带宽与 WDDM/HIP Graph 微基准算子
    ├── gemv/                   # Decode 专用 Fused Dequant GEMV / Batch-2 / Batch-3 / MoE Top-8 GEMV
    ├── gemm/                   # Prefill 专用 W4A8 INT8 WMMA、Grouped MoE、跨层 HC、Chunk-32 DeltaNet、FA2
    ├── attention/              # Zero-Sync Wave32 BF16-KV GQA Decode、M-RoPE、Batch-2/3 Speculative Attn
    ├── elementwise/            # RMSNorm、Hyper-Connections、SwiGLU、256 线程并行 Router Top-K
    └── vision/                 # 27 层 ViT 算子（LayerNorm、2D Axial RoPE、PosEmbed、FullAttn、Bias）
```

---

## License

Dual-licensed under **MIT** or **Apache-2.0**.
