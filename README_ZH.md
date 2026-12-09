<h1 align="center">Think-Infer</h1>

<p align="center">
  <b>在 6 GB 笔记本电脑上流畅运行 Qwen4（Qwen4-35B-A3B）—— 默认 1M 上下文 + 看图，RTX 3060 6 GB 实测最高 92.5 tok/s。</b>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#6-gb-笔记本实测性能qwen4--qwen4-35b-a3b">6 GB 笔记本实测</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="#主要改进">主要改进</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/ARCHITECTURE.md">技术细节</a> ·
  <a href="LICENSE">MIT 协议</a>
</p>

---

**Think-Infer** 是一个面向 **6 GB 笔记本电脑**（如普通 RTX 3060 6 GB + 16 GB 内存，同时兼容 4–12 GB 消费级显卡）的本地推理引擎，专为 **Qwen4**（**Qwen4-35B-A3B**，GGUF、多模态、1M 超长上下文）等大参数模型深度优化。在一台普通的 **6 GB 显存 RTX 3060 笔记本电脑** 上，默认开启 **1M 上下文** 运行 **Qwen4-35B-A3B**：

- **生成速度**：标准 4 题 HTTP 跑分均值 **79.4 tok/s**（峰值 **82.1 tok/s**），连续对话峰值 **92.5 tok/s**
- **长文读取**：1.8K HTTP 文本 **1,019 tok/s**（热态 **1,155 tok/s**），4K 最高 **1,548 tok/s**，24K **1,389–1,501 tok/s**，64K **1,263–1,436 tok/s**
- **超长上下文**：支持 **1M（1,048,576 token）**，24K / 64K 信息检索测试 **100% 准确召回**，用完自动释放显存
- **多模态看图**：支持图片输入，视觉计算运行在 CPU 上，**0 MiB 显存占用**
- **开箱即用**：内置硬件自动配参、OpenAI / Anthropic 兼容接口与中英文网页对话界面

---

## 6 GB 笔记本实测性能（Qwen4 / Qwen4-35B-A3B）

测试笔记本：**RTX 3060 Laptop（6 GB 显存）**、Ryzen 7 5800H（8 核 16 线程）、15 GiB 内存、Ubuntu Linux。  
测试模型：**Qwen4 / Qwen4-35B-A3B**（`UD-IQ2_XS` GGUF，搭配草稿预测层与图像理解模块）。

### 1. 标准 4 题 HTTP 跑分（`think-infer bench`，1M 上下文开启）

通过 [think_infer/bench.py](think_infer/bench.py) 一键复现（`temperature=0.0`，`effort=low`）：

| 测试项目 | 输入长度 | 生成长度 | 读取速度 | 生成速度 | 总耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 冷启动中文问答（`p1_cold`） | 52 | 120 | 85.5 tok/s | **69.8 tok/s** | 2.41 s |
| Python 代码生成（`p2_short`） | 45 | 200 | 125.3 tok/s | **76.9 tok/s** | 3.01 s |
| 1.8K 长文总结（`p3_long`） | 1,819 | 200 | **1,019.1 tok/s** | **82.1 tok/s** | 4.45 s |
| 热态技术问答（`p4_warm`） | 43 | 200 | 118.1 tok/s | **79.3 tok/s** | 2.92 s |
| **热态均值 / 峰值（`p2`–`p4`）** | — | — | **1,019.1 tok/s** | **79.4 / 82.1 tok/s** | — |

### 2. 长文本读取与 1M 上下文验证

| 测试场景 | 实测速度 | 说明 |
| :--- | :---: | :--- |
| 连续中文/代码对话（1M 模式） | **83.9–92.5 tok/s** | 保留 2,234–2,258 个显卡常驻专家槽位 |
| 1.8K / 4K 文本读取（0% 缓存） | **1,019–1,155 / 最高 1,548 tok/s** | 短文 CPU 分摊 + 整层传输缓冲环 |
| **24K 长文信息检索（1M 模式）** | 读取 **1,389–1,501 tok/s** · 生成 **70–89 tok/s** | **100% 准确召回**，保持大块连续读取 |
| **64K 长文信息检索（1M 模式）** | 读取 **1,263–1,436 tok/s** · 生成 **57–77 tok/s** | **100% 准确召回**，读取提速近 2 倍，用完自动回收显存 |

### 3. 版本优化演进

| 版本 | 上下文 | 暖机均值 | 峰值 | 64K 读取 | 主要变化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 初始基线 | 8K | 59.3 tok/s | 59.5 tok/s | — | 基础 GPU + CPU 协同推理 |
| v1 | 8K | 74.5 tok/s | 76.0 tok/s | — | 共享输出头加速草稿预测 + 异步缓存调度 |
| v2 | 1M | 76.7 tok/s | 77.9 tok/s（对话 91.1） | 730 tok/s | 1M 按需显存/内存管理 + CPU 批量加速 |
| v3 | 1M | 79.4 tok/s | 82.1 tok/s（对话 92.5） | 730 tok/s | 动态投机长度控制 + 长文计算加速 |
| **v4（当前）** | **1M** | **79.4 tok/s** | **82.1 tok/s（对话 92.5）** | **1,263–1,436 tok/s** | 1M 长文大块连续借用 + 整层缓冲环 + 短文 CPU 分摊 |

---

## 核心特性

- **显卡与内存协同**：高频用到的模型参数常驻显卡，其余部分常驻系统内存并由多核 CPU 协同计算，避免反复通过主板总线搬运数据。
- **1M 超长上下文按需分配**：启动时只占极少量显存和内存，对话变长时自动扩容，短对话时自动回收，不影响日常速度。
- **无损加速生成**：结合草稿预测与动态长度控制，在不改变模型输出质量的前提下显著提升生成速度。
- **0 显存多模态**：图片编码按需在 CPU 上运行，闲置自动释放，不挤占显卡显存。
- **自动适配硬件**：根据本机显卡显存、内存和 CPU 核数自动选择最优运行参数，一条命令即可启动服务。

---

## 主要改进

Think-Infer 基于开源推理引擎 [Strata](https://github.com/Niko1221/Strata)（已同步至 `v0.2.29`），针对小显存显卡与普通内存环境重点做了以下改进（底层代码细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：

1. **按需分配的 1M 上下文管理**（[layer.cpp](engine/src/core/layer.cpp)、[kv_stream.cu](engine/src/kernels/cuda/kv_stream.cu)、[prefill.cpp](engine/src/prefill/prefill.cpp)、[generate.cpp](engine/src/program/generate.cpp)）  
   跳过启动时 256 MiB 的位置编码静态表，改用实时计算；将长上下文索引、内存上下文缓存以及长文暂存区全部改为按当前对话长度动态分配与自动回收。启动阶段几乎不增加额外占用，1M 模式下依然保留超过 2,230 个显卡热专家槽位。

2. **共享主输出头的草稿预测**（[native_mmvq.cu](engine/src/kernels/cuda/native_mmvq.cu)、[mtp.cpp](engine/src/core/mtp.cpp)、[think_infer/vocab.py](think_infer/vocab.py)）  
   草稿预测阶段只需用一份约 237 KB 的高频词表索引，直接原地读取主模型的输出层权重，不再单独拷贝约 97 MiB 的子词表权重进显存。既多留出 100 多个热专家位置，又把每轮草稿预测耗时缩短了 63%（`5.84 → 2.16 ms`），最终校验仍走完整词表，输出完全无损。

3. **动态投机步数控制与硬件自动配参**（[think_infer/hw.py](think_infer/hw.py)）  
   在 GPU 与 CPU 协同推理时，根据本机实时测得的单步耗时自动决定每次预测几个字，避免低把握预测浪费 CPU 算力，使草稿命中率提升至 72%–84%，暖机生成速度额外提升约 6–8 tok/s。

4. **CPU 端一次读取同时计算多个词**（[native_expert.cpp](engine/src/kernels/cpu/native_expert.cpp)）  
   针对低比特量化模型中大量在 CPU 上执行的专家层（覆盖 40 层中的 37 层），在多词验证与长文分摊时一次解码权重供多个词复用，CPU 专家计算有效带宽提升 12.9%，耗时降低 13.9%。

5. **Linux 异步直读磁盘**（[direct_file.cpp](engine/src/platform/direct_file.cpp)）  
   直接调用 Linux 内核原生异步 IO 能力（无需安装额外依赖库，不支持的环境自动回退），大幅减少冷启动长文本查表的磁盘提交等待（4K 冷文本提交耗时从 `396.6 ms` 降至 `2.71 ms`）。

6. **全长度文本读取（Prefill）大幅提速**（[generate.cpp](engine/src/program/generate.cpp)、[ngram.cpp](engine/src/kernels/ngram.cpp)、[prefill.cpp](engine/src/prefill/prefill.cpp)、[think_infer/hw.py](think_infer/hw.py)）  
   将长上下文动态扩容统一从显存缓存最顶部回收，使 24K / 64K 长文依然能借用完整连续显存区域（单块保持 `4,608` token，不再退化到 `512`），长文读取提速最高近 2 倍；同时启用 192 槽位整层传输缓冲环（将 4K / 64K 数据搬运等待从 `15–20%` 压到 `1.2%` 以内），并在 2.5K 以内短文自动启用多核 CPU 协同分摊与无损磁盘查表去重。

7. **减少后台无效争抢与体验修复**（[generate.cpp](engine/src/program/generate.cpp)、[frontend.py](runtime/serve/frontend.py)）  
   当系统内存已经完整装下剩余模型参数时，自动关闭多余的磁盘预读线程（每轮节省约 9.4 ms）；修复了思考标签与代码块紧邻时可能出现空回复的问题；提供统一的命令行与一键测速工具。

---

## 快速开始

### 1. 编译安装（Linux + CUDA 12+）

```bash
git clone https://github.com/y442108983-png/think-infer.git
cd think-infer

# 自动检测显卡架构并编译推理引擎
./scripts/build.sh

# 安装命令行工具
pip install -e .
```

### 2. 检查本机硬件与推荐配置

```bash
think-infer doctor
```

### 3. 生成模型配置与精简草稿词表

```bash
think-infer pack /path/to/Qwen4-35B-A3B-Pack --vocab-preset zh-en-fast
```

### 4. 启动服务（默认 1M 上下文 + API + 网页对话）

```bash
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096

# 笔记本低温静音模式（限制 CPU 线程占用）
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --cool
```

打开 `http://127.0.0.1:18096/?lang=zh` 即可聊天和上传图片。接口调用示例见 [examples/multimodal_chat.py](examples/multimodal_chat.py)。

### 5. 运行标准测速

```bash
think-infer bench --url http://127.0.0.1:18096
```

---

## 协议与致谢

本项目采用 **MIT 协议**（见 [LICENSE](LICENSE)）。

感谢开源项目 [Strata](https://github.com/Niko1221/Strata)（`v0.2.29`，MIT）提供的坚实基础。Think-Infer 在此基础上针对 4–12 GB 小显存设备进行了持续优化与工具化封装。完整版权与第三方声明见 [NOTICE](NOTICE) 与 [notices/](notices/)。
