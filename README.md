# Qwen4Halo

专为 **AMD Ryzen AI Max (Strix Halo / Radeon 8060S, `gfx1151`, 128GB Unified Memory)** 打造的 **Qwen4-35B-A3B** 专用推理引擎。

## 核心定位与设计目标

- **极致硬件契合**：面向 Windows + ROCm/HIP (`gfx1151`, RDNA 3.5, 40 CUs, 256-bit LPDDR5X 统一内存) 手写定制算子，充分释放带宽与 WMMA 矩阵算力。
- **专模专用**：针对 `Qwen/Qwen4-35B-A3B` 的混合架构（30 层 Linear Attention + 10 层 Full Attention + Indexer 稀疏注意力 + 256 专家 Top-8 MoE + 4-stream Hyper-Connections + N-gram/PLE + MTP）深度定制，而非通用图执行器。
- **全指标拉满**：
  - **Decode 带宽利用率**：Fused Dequant-GEMV + Wave32 128-bit 宽加载 + **HIP Graph** 消除 Windows WDDM Launch 开销 + MTP 推测解码；
  - **Prefill 吞吐**：RDNA 3.5 **WMMA (`16x16x16`)** Grouped MoE GEMM + FlashAttention；
  - **超长上下文**：Paged KV Cache（仅 10 层 Full Attention 需要 KV Cache）+ Linear Attention FP32 Recurrent State + Indexer 稀疏注意力。
- **纯文本先行，天然兼顾多模态**：第一阶段聚焦纯文本推理与 MTP，但在架构层从第一天预留 `InputEmbeddings` 统一入口、3D M-RoPE (`mrope_section: [11, 11, 10]`) 以及分段式权重容器，第二阶段无缝接入 27 层 Vision Tower。

## 技术栈

- **主机端语言**：Rust（Workspace 架构，零额外开销、强类型内存与资源管理）
- **计算后端**：Windows ROCm 7.2 / HIP（Rust 通过 `libloading` 动态加载 `amdhip64*.dll`，不强依赖庞大的 rocBLAS/MIOpen）
- **自定义 Kernel**：HIP C++（离线 `hipcc --genco --offload-arch=gfx1151` 编译为 `.hsaco` Code Object，由 Rust 运行时加载执行）
- **权重格式与量化策略**（面向 128GB 统一内存，放弃 GGUF 约束）：
  - **BF16 基准档**：直接零拷贝读取官方 `safetensors`，用于开发期逐层精度对齐；
  - **`.q4halo` 自研分段格式**（按 Wave32 / WMMA 硬件布局离线预重排，启动 `mmap` 秒开）：
    - **Q8 无损主力档**：敏感小层（Norm / Router / HC / Linear-Attn SSM / Indexer / MTP）FP16/FP32，其余全 Q8；
    - **Q4 极速主力档**：仅 256 个 Routed MoE Experts 使用 Group-INT4 (`G=64`)，其余层保持 Q8/FP16/FP32；
    - 独立分段存储 `text_core` / `ngram_ple` / `mtp` / `vision`（按需加载）。

## 工程目录结构

```text
Qwen4Halo/
├── Cargo.toml                  # Rust workspace
├── crates/
│   ├── qwen4-weights/          # safetensors 零拷贝加载 + .q4halo 离线量化打包与读取
│   ├── qwen4-hip/              # 动态加载 amdhip64 DLL、UMA 内存池、HIP Graph、.hsaco 加载
│   ├── qwen4-core/             # Tensor/Buffer、Paged KV Cache、Linear-Attn State、Tokenizer、Sampler
│   ├── qwen4-model/            # Qwen4-35B-A3B 专用前向引擎（含 3D M-RoPE & InputEmbeddings 视觉预留）
│   └── qwen4-cli/              # CLI 推理、逐层精度校验、8060S 带宽/延迟 Benchmark
└── kernels/                    # HIP C++ 自定义算子（编译为 gfx1151 .hsaco）
    ├── common/                 # Wave32 工具、WMMA 封装、Group-Q4/Q8 解包
    ├── bench/                  # 8060S 带宽与 WDDM Launch/Graph 延迟微基准算子
    ├── gemv/                   # Decode 专用 Fused Dequant GEMV / MoE Top-8 GEMV
    ├── gemm/                   # Prefill 专用 WMMA Grouped GEMM
    ├── attention/              # Linear Attention (Gated DeltaNet + Conv1d)、Full Attention + Indexer、M-RoPE
    └── elementwise/            # RMSNorm、Hyper-Connections (4-stream)、SwiGLU、Router TopK
```

## 开发路线图

- [x] 初始化 Git 仓库与技术栈定型
- [x] **M0 — 硬件摸底与底座**：搭建 Rust Workspace、`qwen4-hip` 动态绑定与 `gfx1151` `.hsaco` 编译管线；完成 8060S 实测摸底
- [x] **M1 — 权重与配置解析**：完成 `qwen4-weights`（强类型 `Qwen4Config`、零拷贝 `safetensors` mmap 读取器、`.q4halo` 分段格式规范）与纯 Rust `Qwen4Tokenizer`（与官方 Python `tiktoken` 100% 逐 Token ID 对齐）
- [x] **M2 — 纯文本端到端跑通**：完成 30 层 Linear Attention (Gated DeltaNet) + 10 层 Full Attention (QK-Norm / 3D M-RoPE / Output Gate) + 256 专家 Top-8 MoE + 4-stream 低秩 Hyper-Connections + Layer 1 PLE 零拷贝 N-gram 查表；已在 Radeon 8060S 上跑通真实中文对话生成
- [x] **M3 — 量化加速与全图 HIP Graph**：完成 `q4-ultra` (19.57 GB)、多线程打包、128-Block Gated DeltaNet、Half-Wave MoE Q4、Quarter-Wave 融合 Hyper-Connections、融合 Shared Expert、GPU Argmax 与 40 层全图 **HIP Graph** 捕获；Decode 从 26.95 tok/s 飙升至 **48.33 tok/s (+79.3%)**，Prefill 提升至 **51.38 tok/s**
- [x] **M3.5a — MTP 1-Layer 推测解码**：手写 Batch-2 权重共享 `gemv_batch2.hip` + `spec_attn2.hip`（30 层 LinearAttn/Conv1d + Layer 1 PLE 自动状态快照与无损回滚）、GPU 融合 MTP Head + 40 层 Batch-2 Verify **HIP Graph**；100% 贪心逐字无损等价，无 MTP 单 token 达 **50.49 tok/s**，开启 `--mtp` 达 **69.20 tok/s**（接受率 **90.3%**，平均 1.90 tok/verify，较初版 26.95 tok/s 提升 **2.57×**）
- [x] **M3.5b — 交互式多轮对话与 OpenAI API 服务**：新增 `qwen4-cli chat`（多轮交互终端，支持 `/clear`、`/system`、UTF-8 安全流式输出与默认 MTP 加速）与 `qwen4-cli serve`（零外部依赖原生 HTTP/1.1 + SSE 服务，完整兼容 `/v1/chat/completions` 流式/非流式、`/v1/models`、`/health` 与 CORS，可直接对接 OpenWebUI / Cherry Studio / Chatbox）
- [x] **M3.5c — Batch-8 权重共享 Prefill & 核心算子深度融合**：手写 `prefill_q4.hip`（Batch-8 权重共享 Q4 GEMM）、8 路并发预取单归约 MoE Q4、BF16-inject 融合 HC（单 token / Batch-2 / Batch-3 / Batch-8 全覆盖）、4-in-1 融合 `in_proj_qkvzab`、128 线程融合 `gated_deltanet_rmsnorm`（含 Batch-2/Batch-3）及 8 线程并行 mmap 预热加载；Prefill 达 **`149.97 tok/s` (+2.9×)**，模型加载降至 **`7.86s` (-41%)**，LM Head 实测 **`213.4 GB/s` (96.1% 硬件带宽上限)**
- [x] **M3.5d — 多步级联 MTP (`K=2`) & 专用零溢出 Batch-3 Verify HIP Graph**：实现 `mtp_chain_graph` 两步级联草稿生成、双层无损状态快照/回滚（`ssm_backups1`/`conv_backups1` + Layer 1 PLE 2-level rollback）、7 个独立低 VGPR 专用 Batch-3 kernel（`gemv3_*` / `hc_down_inject3` / `hc_up_gated_mean3` / `lin_in_proj_qkvzab3` / `shared_*3`）与 40 层 `verify3_graph`；`generate` / `chat` / `serve` 全线支持 `--mtp-steps <1|2>`，高接受率代码场景实测 `d1=93.5% / d2=80.6%`（平均 **`2.74 tok/verify`**，100% 贪心逐字无损等价）
- [x] **M3.5e — 全管线 RDNA 3.5 原生 W4A8 INT8 WMMA Prefill（突破 `1,418 tok/s`！）**：新增 `kernels/gemm/prefill_wmma.hip`，零外部 BLAS 依赖纯手写打通四大硬件 WMMA 引擎：① **原生 W4A8 INT8 WMMA（`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`）** + SWAR 4 路并行解包 + `1×` 激活量化跨投影复用 + **Batch-2048 `64×64×64` 2×2 WMMA Grouped MoE**（`K_tile=64` 精准对齐 `Q4_G64` 量化组，稠密投影实测 **`21.8 TFLOPs/s`**）；② **跨层融合 Hyper-Connections**（`hc_broadcast_inject + hc_norm + INT8 quant + block_inject` 四合一单遍融合 + BF16 `hc_normed` 带宽减半 + `64×64` 双倍驻留率融合 `wmma_i8_hc_up_gated_mean_q4g64`）；③ **全 WMMA Chunkwise Parallel Gated DeltaNet**（`chunk=32` WY/UT 全 WMMA 化 + 40-CU 并行 `causal_conv1d_parallel` + 256 线程并行 Router Top-K）；④ **WMMA FlashAttention-2**（`Br=16, Bc=32` 在线 Softmax + 因果早退）；实测 2,013-token Prefill 达 **`1.45s (1,384.47 tok/s)`**，3,561-token 长上下文突破 **`2.51s (1,418.30 tok/s)`**（单块 `B=2048` 达 **`1,452.6 tok/s`**，较 M3 初版 `51.4 tok/s` 暴涨 **27.6×**！10.6K 超长上下文仍稳跑 **`1,028.61 tok/s`**）
- [x] **M4 — 第二阶段多模态扩展**：手写 `kernels/vision/vision.hip`（27 层 ViT、4-token 权重共享线性层、双线性插值位置编码、2D Axial RoPE、非因果全序列 Self-Attention、Patch Merger），零重打包直接从官方 `safetensors` 懒加载 0.83 GB BF16 Vision Tower；打通原生 3D Interleaved M-RoPE (`[11, 11, 10]`) 与 `--image` / OpenAI `image_url`（支持 PNG/JPG/BMP/WebP 与 Base64）端到端图文推理，支持图文后无缝衔接 HIP Graph + MTP 推测解码（实测图文 Prefill 降至 `2.62s`，图文 Decode 达 **`69.06 tok/s`**，形状/颜色/OCR 100% 精准识别）
- [x] **M4.5 — Batch-2048 MTP Prefill & XDNA2 NPU 异构后端（`crates/qwen4-npu`）**：
  - 将 `--mtp` 模式下的 1 层 MTP Draft Head KV 预填充由逐 token 升级为 **Batch-2048 W4A8 INT8 WMMA 批量预填充**，`--mtp --mtp-steps 2` 3,672-token Prefill 提速 **+22%**（`982 → 1,199.62 tok/s`）；
  - 新增纯 Rust 零外部编译依赖的 **`crates/qwen4-npu`** 异构后端（动态加载 Ryzen AI 1.7.1 `onnxruntime.dll` C API + `VitisAIExecutionProvider` + 零依赖内存 ONNX Protobuf 构建器）与 **`qwen4-cli bench-npu`** 压测命令；实测打通本机 **Strix Halo XDNA2 50 TOPS NPU**（`PCI\VEN_1022&DEV_17F0`）：动态权重 INT8 `[2048×2048×512]` 达 **`0.72 ms (6.00 TOPS/s)`**、`[2048×2048×8192]` 达 **`9.64 ms (7.13 TOPS/s)`**，与 Radeon 8060S W4A8 WMMA（`32.46 TFLOPs/s`）**真并发异构重叠达 `34.13 TFLOPs/s`（`1.63×` 重叠加速比、零驱动冲突）**
- [x] **M5 — 生产级全面升级（WMMA ViT / BF16 KV / Tool Calling / Web 控制台 / 大海捞针评测）**：
  - **27 层 Vision Tower 全线切换硬件 BF16 WMMA** + `vision_add_bias_bf16_f32`（图文 Prefill 降至 `2.38s`、含懒加载权重，Decode **`68.88 tok/s`**）；
  - **全链路 BF16 KV Cache（显存减半，10K 上下文仅 200 MB）+ 零 `__syncthreads()` Wave32 `uint4` GQA Decode + 零转换 FlashAttention-2**：12,137-token 超长上下文 Decode 速度暴涨 **3.0×**（`10.12 → 30.00 tok/s`，MTP `K=2` 接受率 `d1=100% / d2=87.5%`，平均 `2.88 tok/verify`），Prefill 达 **`1,135.57 tok/s`**；
  - **OpenAI API 生产补齐**：支持标准 `tools` / `tool_choice` / `<tool_call>` 解析输出与 `response_format`（`json_object` / `json_schema`），`qwen4-cli serve` 内置零依赖暗色 **Web 多模态控制台（`GET /`）**（支持流式对话、粘贴/上传图片、实时 TTFT/tok/s/Prefix Cache 监控）；
  - **自动化精度回归 `qwen4-cli eval`**：实测 8,059-token 50% 深度 **Needle-in-a-Haystack（大海捞针）** 100% 精准召回（Prefill **`1,281.48 tok/s`**，Decode **`32.45 tok/s`**）

## M0 实测硬件基线（Radeon 8060S + Windows ROCm 7.2）

通过 `cargo run --release -p qwen4-cli -- bench` 在本机实测：

| 指标 | 实测结果 | 架构意义 |
| :--- | :--- | :--- |
| GPU 架构与规模 | `gfx1151` · 20 WGPs (40 CUs) · Wave32 · 2900 MHz | 确认 RDNA 3.5 满血规格，`cooperativeLaunch = false`（不依赖 grid-wide sync） |
| `hipMalloc` 只读带宽 (256 MB / 1 GB) | **222.23 / 216.36 GB/s**（Copy: ~190 GB/s） | 达到 256 GB/s 理论带宽的 ~87%，Decode 带宽上限极高 |
| `HostMapped` UMA 只读带宽 (512 MB) | **219.53 GB/s** | 零拷贝统一内存与 `hipMalloc` **同速无衰减**，非常适合 N-gram/PLE 超大查表与免拷贝加载 |
| WDDM Launch vs HIP Graph (200 kernels) | **1.74 µs** vs **1.71 µs** / kernel | ROCm 7.2 Windows 调度开销极低，整层 40 层前向调度开销仅亚毫秒级 |
| 单次 `hipMalloc` 上限探测 | **72 GB OK**（总可用 76.79 GB） | Q8/Q4 权重与超长上下文 KV Cache 可轻松全量常驻 |
| Fused Top-8 MoE `Q4_G64` (2048×512) | **44.3 µs/层**（相对误差 `1.19e-7`） | 40 层冷主存读取预计仅 ~2.6 ms，支持 100+ tok/s Decode 目标 |
| Prefill WMMA `16x16x16` BF16 GEMM (1024×2048×2048) | **0.439 ms · 19.56 TFLOPS** | `128x64x32` 8-Wave 2×2 寄存器分块 + LDS 双缓冲（相比初版 3.51× 提速） |

## License

TBD
