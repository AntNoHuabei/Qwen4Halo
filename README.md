# Qwen4Halo

专为 **AMD Ryzen AI Max (Strix Halo)** 平台打造的 **Qwen4** 专用推理项目。

## 项目目标

面向 Strix Halo 独特的硬件架构（统一内存 / 大容量高带宽 LPDDR5X、RDNA 3.5 核显、XDNA 2 NPU 与 Zen 5 CPU），探索并实现针对 Qwen4 模型家族的高效本地推理方案。

核心关注方向：
- 充分利用 Strix Halo 大容量统一内存（Unified Memory），支持大参数量 Qwen4 模型及长上下文推理
- 针对 RDNA 3.5 iGPU（及可选 CPU / NPU 协同）定制计算与访存优化
- 围绕 Qwen4 模型结构与量化格式进行端到端专用优化

## 技术栈与架构

> 🚧 **规划中**：当前仓库刚完成初始化，具体推理后端、计算框架、编程语言与量化路线将在下一步确定并补充至本文档。

## 开发状态

- [x] 初始化 Git 仓库与基础文档
- [ ] 确定技术栈与硬件加速后端方案
- [ ] 搭建项目工程结构与基准测试框架
- [ ] 实现 Qwen4 模型加载与基础推理
- [ ] Strix Halo 专项性能优化

## License

TBD
