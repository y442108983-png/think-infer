<h1 align="center">Think-Infer</h1>

<p align="center">
  <b>在 6 GB 笔记本电脑上流畅运行 Qwen4（Qwen4-35B-A3B）—— 默认 1M 上下文 + 可选 30× 加速显卡看图，无损最高 92.5 tok/s（开启 --turbo 峰值 130 tok/s）。</b>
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

- **生成速度**：标准 4 题 HTTP 无损均值 **79.4 tok/s**（峰值 **82.1 tok/s**），连续对话峰值 **92.5 tok/s**；开启可选 `--turbo` / `--turbo max` 可达 **115–130 tok/s**
- **长文读取**：1.8K 文本 **1,015–1,219 tok/s**，4K 最高 **1,594 tok/s**，24K **1,543–1,758 tok/s**，64K **1,403–1,651 tok/s**（INT8 Tensor Core 注意力提速 2.3 倍）
- **超长上下文**：支持 **1M（1,048,576 token）**，24K / 64K 信息检索测试 **100% 准确召回**，用完自动释放显存
- **双模式看图**：默认 **0 MiB 显存** 按需 CPU 编码；可选 `--vision-gpu` 开启 CUDA 显卡编码，提速 **30 倍**（384×384 仅 **41 ms** / 256×256 仅 **18 ms**，端到端看图响应 **1.06–1.61 秒**）
- **热重启与开箱即用**：自动记忆高频热专家表，重启即享高命中率；内置硬件自动配参、OpenAI / Anthropic 兼容接口与中英文网页对话界面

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
| 连续中文/代码对话（1M 模式） | **83.9–92.5 tok/s** | 保留约 2,177 个显卡常驻专家槽位（8-bit KV） |
| 1.8K / 4K 文本读取（0% 缓存） | **1,015–1,219 / 最高 1,594 tok/s** | 短文 CPU 分摊 + INT8 TC 注意力 + 融合注入核 |
| **24K 长文信息检索（1M 模式）** | 读取 **1,543–1,758 tok/s** · 生成 **73–107 tok/s** | **100% 准确召回**，`--kv int8` 注意力提速 2.3 倍 |
| **64K 长文信息检索（1M 模式）** | 读取 **1,403–1,651 tok/s** · 生成 **56–92.6 tok/s** | **100% 准确召回**，读取提速 **2.26 倍**，用完自动回收显存 |
| **极速模式（`--turbo` / `--turbo max`）** | 均值 **115.3–116.7 tok/s** · 峰值 **130.0 tok/s** | 可选常驻亲和路由 + 草稿层对齐 + INT8 KV |
| **多模态 / 机器人视觉（`--vision-gpu --turbo max`）** | **1.34–1.61 s**（384px）· **1.06 s**（256px） | CUDA 编码仅 41 ms / 18 ms + 108–113 tok/s 回复 |

### 3. 版本优化演进

| 版本 | 上下文 | 暖机均值 | 峰值 | 64K 读取 | 主要变化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 初始基线 | 8K | 59.3 tok/s | 59.5 tok/s | — | 基础 GPU + CPU 协同推理 |
| v1 | 8K | 74.5 tok/s | 76.0 tok/s | — | 共享输出头加速草稿预测 + 异步缓存调度 |
| v2 | 1M | 76.7 tok/s | 77.9 tok/s（对话 91.1） | 730 tok/s | 1M 按需显存/内存管理 + CPU 批量加速 |
| v3 | 1M | 79.4 tok/s | 82.1 tok/s（对话 92.5） | 730 tok/s | 动态投机长度控制 + 长文计算加速 |
| v4 | 1M | 79.4 tok/s | 82.1 tok/s（对话 92.5） | 1,263–1,436 tok/s | 1M 长文大块连续借用 + 整层缓冲环 + 短文 CPU 分摊 |
| **v5（当前）** | **1M** | **79.4 无损 / 115.3 极速** | **92.5 无损 / 130.0 极速** | **1,403–1,651 tok/s** | `--kv int8` 2.3× 注意力 + `PF_FUSE_INJECT` + Qwen4 `--turbo` 草稿对齐 + 30× `--vision-gpu` + 热专家持久化 |

---

## 核心特性

- **显卡与内存协同**：高频用到的模型参数常驻显卡，其余部分常驻系统内存并由多核 CPU 协同计算，避免反复通过主板总线搬运数据。
- **1M 超长上下文按需分配**：启动时只占极少量显存和内存，对话变长时自动扩容，短对话时自动回收，不影响日常速度。
- **无损加速生成**：结合草稿预测与动态长度控制，在不改变模型输出质量的前提下显著提升生成速度。
- **双模式多模态看图**：默认 0 显存按需 CPU 编码（闲置自动释放），也可通过 `--vision-gpu` 开启 CUDA 显卡编码提速 30 倍（384×384 仅 41 ms）。
- **自动适配硬件**：根据本机显卡显存、内存和 CPU 核数自动选择最优运行参数，一条命令即可启动服务。

---

## 主要改进

Think-Infer 基于开源推理引擎 [Strata](https://github.com/Niko1221/Strata)（已同步至 `v0.2.29`），针对小显存显卡与普通内存环境重点做了以下改进（底层代码细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：

1. **按需分配的 1M 上下文管理**（[layer.cpp](engine/src/core/layer.cpp)、[kv_stream.cu](engine/src/kernels/cuda/kv_stream.cu)、[prefill.cpp](engine/src/prefill/prefill.cpp)、[generate.cpp](engine/src/program/generate.cpp)）  
   跳过启动时 256 MiB 的位置编码静态表，改用实时计算；将长上下文索引、内存上下文缓存以及长文暂存区全部改为按当前对话长度动态分配与自动回收。启动阶段几乎不增加额外占用，1M 模式 + 8-bit KV 下依然保留超过 2,170 个显卡热专家槽位。

2. **共享主输出头的草稿预测**（[native_mmvq.cu](engine/src/kernels/cuda/native_mmvq.cu)、[mtp.cpp](engine/src/core/mtp.cpp)、[think_infer/vocab.py](think_infer/vocab.py)）  
   草稿预测阶段只需用一份约 237 KB 的高频词表索引，直接原地读取主模型的输出层权重，不再单独拷贝约 97 MiB 的子词表权重进显存。既多留出 100 多个热专家位置，又把每轮草稿预测耗时缩短了 63%（`5.84 → 2.16 ms`），最终校验仍走完整词表，输出完全无损。

3. **动态投机步数控制与硬件自动配参**（[think_infer/hw.py](think_infer/hw.py)）  
   在 GPU 与 CPU 协同推理时，根据本机实时测得的单步耗时自动决定每次预测几个字，避免低把握预测浪费 CPU 算力，使草稿命中率提升至 72%–84%，暖机生成速度额外提升约 6–8 tok/s。

4. **CPU 端一次读取同时计算多个词**（[native_expert.cpp](engine/src/kernels/cpu/native_expert.cpp)）  
   针对低比特量化模型中大量在 CPU 上执行的专家层（覆盖 40 层中的 37 层），在多词验证与长文分摊时一次解码权重供多个词复用，CPU 专家计算有效带宽提升 12.9%，耗时降低 13.9%。

5. **Linux 异步直读磁盘**（[direct_file.cpp](engine/src/platform/direct_file.cpp)）  
   直接调用 Linux 内核原生异步 IO 能力（无需安装额外依赖库，不支持的环境自动回退），大幅减少冷启动长文本查表的磁盘提交等待（4K 冷文本提交耗时从 `396.6 ms` 降至 `2.71 ms`）。

6. **全长度文本读取（Prefill）大幅提速**（[generate.cpp](engine/src/program/generate.cpp)、[ngram.cpp](engine/src/kernels/ngram.cpp)、[prefill.cpp](engine/src/prefill/prefill.cpp)、[think_infer/hw.py](think_infer/hw.py)）  
   将长上下文动态扩容统一从显存缓存最顶部回收，使 24K / 64K 长文保持大块连续读取（单块 `4,352–4,608` token，不再退化到 `512`）；将默认 KV 缓存升级为 8-bit（`--kv int8`），直接激活 Ampere INT8 Tensor Core 注意力提速 **2.3 倍**且精度更高；叠加融合注入核（`STRATA_PF_FUSE_INJECT=1`）、192 槽位整层传输缓冲环（数据搬运等待压到 `<1.9%`）、短文 CPU 协同分摊与无损磁盘查表去重，使 24K 读取达 **1,758 tok/s**、64K 达 **1,651 tok/s**（提速 **2.26 倍**）。

7. **可选极速路由、CUDA 显卡看图与热重启持久化**（[route_prior.cu](engine/src/kernels/cuda/route_prior.cu)、[native_router.cu](engine/src/kernels/cuda/native_router.cu)、[mtp.cpp](engine/src/core/mtp.cpp)、[think_infer/cli.py](think_infer/cli.py)）  
   将显卡常驻亲和路由与草稿层对齐完整适配至 Qwen4 的 `256×8` 结构（`--turbo` 保持 Top-5 专家完全不变，`--turbo max` 结合轻量缓存偏置，在 6 GB 笔记本上实现 **115–130 tok/s** 且通过代码/数学/长文检索质检）。新增可选 `--vision-gpu` CUDA 视觉编码（提速 **30 倍**，闲置自动卸载）并自动保存动态学习到的热专家表，重启即可保持高命中率。

8. **减少后台无效争抢与体验修复**（[generate.cpp](engine/src/program/generate.cpp)、[frontend.py](runtime/serve/frontend.py)）  
   当系统内存已经完整装下剩余模型参数时，自动关闭多余的磁盘预读线程（每轮节省约 9.4 ms）；将对话前缀缓存门槛降至 256 token 提升连续多轮复用率；修复了思考标签与代码块紧邻时可能出现空回复的问题；提供统一的命令行与一键测速工具。

---

## 快速开始

### 1. 编译安装（Linux + CUDA 12+）

```bash
git clone https://github.com/y442108983-png/think-infer.git
cd think-infer

# 自动检测显卡架构并编译推理引擎（同时构建 CPU/CUDA 双模式视觉模块）
./scripts/build.sh --vision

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
# 默认无损模式（1M 上下文、0 显存 CPU 看图、自动持久化热专家表）
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096

# 可选 100+ tok/s 极速模式（balanced 保持 Top-5 不变；max 开启草稿对齐偏置）
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --turbo max

# 可选低延迟多模态 / 机器人视觉模式（30× 加速 CUDA 看图 + 极速路由）
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --turbo max --vision-gpu

# 笔记本低温静音模式（限制 CPU 线程占用）
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --cool
```

> **笔记本散热甜点建议**：持续高负载下，若笔记本显卡温度触及 87–88°C 温度墙，持续速度会因降频下降约 15–20%。建议配合 `--cool` 或将笔记本显卡功耗墙限制在 75–85 W 甜点区（例如 RTX 3060 笔记本执行 `sudo nvidia-smi -pl 80`），可长时间稳定保持满频吞吐。

打开 `http://127.0.0.1:18096/?lang=zh` 即可聊天和上传图片。接口调用示例见 [examples/multimodal_chat.py](examples/multimodal_chat.py)。

### 5. 运行标准测速

```bash
think-infer bench --url http://127.0.0.1:18096
```

---

## 协议与致谢

本项目采用 **MIT 协议**（见 [LICENSE](LICENSE)）。

感谢开源项目 [Strata](https://github.com/Niko1221/Strata)（`v0.2.29`，MIT）提供的坚实基础。Think-Infer 在此基础上针对 4–12 GB 小显存设备进行了持续优化与工具化封装。完整版权与第三方声明见 [NOTICE](NOTICE) 与 [notices/](notices/)。
