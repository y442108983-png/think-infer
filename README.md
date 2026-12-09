<h1 align="center">Think-Infer</h1>

<p align="center">
  <b>Run Qwen4 (Qwen4-35B-A3B) on a 6 GB laptop GPU — 1M context, vision, up to 92.5 tok/s on RTX 3060 6 GB.</b>
</p>

<p align="center">
  <a href="README_ZH.md">简体中文</a> ·
  <a href="#qwen4--qwen4-35b-a3b-performance-on-a-6-gb-laptop">6 GB Laptop Benchmarks</a> ·
  <a href="#key-features">Key Features</a> ·
  <a href="#key-improvements">Key Improvements</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="LICENSE">MIT License</a>
</p>

---

**Think-Infer** is a local GPU + CPU inference engine built to run **Qwen4** (**Qwen4-35B-A3B**, GGUF, multimodal, 1M context) smoothly on an everyday **6 GB laptop** (such as an **RTX 3060 Laptop 6 GB + 16 GB RAM**, and compatible with 4–12 GB consumer GPUs). On a **6 GB RTX 3060 laptop** running **Qwen4-35B-A3B** with **1M context enabled by default**:

- **Generation speed**: **79.4 tok/s** warm average (**82.1 tok/s** peak) on the 4-prompt HTTP benchmark, and up to **92.5 tok/s** peak in continuous chat/coding
- **Prompt reading**: **1,019 tok/s** on 1.8K HTTP prompts (up to **1,155 tok/s** warm), up to **1,548 tok/s** at 4K, **1,389–1,501 tok/s** at 24K, and **1,263–1,436 tok/s** at 64K
- **1M context (`1,048,576` tokens)**: **100% passkey recall** at 24K and 64K context lengths, with automatic memory reclaim on short prompts
- **Image input with 0 MiB VRAM**: Vision encoding runs on demand on the CPU and unloads when idle
- **Ready to use**: Automatic hardware tuning, OpenAI / Anthropic compatible APIs, and a built-in WebUI

---

## Qwen4 / Qwen4-35B-A3B Performance on a 6 GB Laptop

Test laptop: **RTX 3060 Laptop (6 GB VRAM)**, Ryzen 7 5800H (8C/16T), 15 GiB RAM, Ubuntu Linux.  
Model: **Qwen4 / Qwen4-35B-A3B** (`UD-IQ2_XS` GGUF, with speculative draft layer and vision encoder).

### 1. Standardized 4-Prompt HTTP Benchmark (`think-infer bench`, 1M Context Active)

Reproducible via [think_infer/bench.py](think_infer/bench.py) (`temperature=0.0`, `effort=low`):

| Benchmark Case | Prompt Tokens | Output Tokens | Prompt Speed | Generation Speed | Total Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cold Q&A (`p1_cold`) | 52 | 120 | 85.5 tok/s | **69.8 tok/s** | 2.41 s |
| Python coding (`p2_short`) | 45 | 200 | 125.3 tok/s | **76.9 tok/s** | 3.01 s |
| 1.8K summary (`p3_long`) | 1,819 | 200 | **1,019.1 tok/s** | **82.1 tok/s** | 4.45 s |
| Warm Q&A (`p4_warm`) | 43 | 200 | 118.1 tok/s | **79.3 tok/s** | 2.92 s |
| **Warm Avg / Peak (`p2`–`p4`)** | — | — | **1,019.1 tok/s** | **79.4 / 82.1 tok/s** | — |

### 2. Long Prompts & 1M Context Verification

| Workload | Measured Speed | Notes |
| :--- | :---: | :--- |
| Continuous chat / coding (1M mode) | **83.9–92.5 tok/s** | Retains 2,234–2,258 GPU resident expert slots |
| 1.8K / 4K prompts (0% prefix cache) | **1,019–1,155 / up to 1,548 tok/s** | CPU-assisted short prompts + full-layer streaming ring |
| **24K retrieval test (1M mode)** | **1,389–1,501 tok/s** read · **70–89 tok/s** gen | **100% exact recall**, contiguous full-chunk borrow |
| **64K retrieval test (1M mode)** | **1,263–1,436 tok/s** read · **57–77 tok/s** gen | **100% exact recall**, ~2× faster read, auto-shrinks back |

### 3. Optimization Progression

| Version | Context | Warm Avg | Peak | 64K Read | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline | 8K | 59.3 tok/s | 59.5 tok/s | — | Standard GPU + CPU hybrid inference |
| v1 | 8K | 74.5 tok/s | 76.0 tok/s | — | Shared output head for drafting + async cache swaps |
| v2 | 1M | 76.7 tok/s | 77.9 tok/s (chat 91.1) | 730 tok/s | On-demand 1M memory + multi-token CPU expert compute |
| v3 | 1M | 79.4 tok/s | 82.1 tok/s (chat 92.5) | 730 tok/s | Dynamic draft length control + faster prompt compute |
| **v4 (Current)** | **1M** | **79.4 tok/s** | **82.1 tok/s (chat 92.5)** | **1,263–1,436 tok/s** | Contiguous 1M prompt borrowing + full-layer ring + CPU-assisted short reads |

---

## Key Features

- **GPU + CPU cooperation**: Frequently used weights stay in VRAM while remaining weights stay in system RAM and run on multi-core CPU threads, avoiding PCIe transfer bottlenecks.
- **On-demand 1M context**: Allocates minimal VRAM and RAM at startup, grows smoothly for long prompts, and releases memory back to the model cache on short chats.
- **Lossless speculative acceleration**: Dynamically adjusts how many draft tokens to propose per step based on measured local speed, keeping exact full-vocabulary verification.
- **Zero-VRAM image input**: Vision encoding runs on the CPU only when needed and unloads after idle, leaving 100% of VRAM for text generation.
- **Automatic hardware tuning**: Detects GPU VRAM, system RAM, and CPU cores to pick tested defaults automatically.

---

## Key Improvements

Think-Infer builds on [Strata](https://github.com/Niko1221/Strata) (synced with `v0.2.29`) with focused improvements for 4–12 GB GPUs and 16 GB machines (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for low-level implementation details):

1. **On-Demand 1M Context Memory** ([layer.cpp](engine/src/core/layer.cpp), [kv_stream.cu](engine/src/kernels/cuda/kv_stream.cu), [prefill.cpp](engine/src/prefill/prefill.cpp), [generate.cpp](engine/src/program/generate.cpp))  
   Computes positional encoding on the fly (saving 256 MiB of static tables) and allocates context indexes, host context buffers, and prompt staging memory incrementally as conversation length grows — then shrinks them automatically when returning to short chats. Startup keeps over 2,230 GPU hot expert slots even in 1M mode.

2. **Shared Output Head for Speculative Drafting** ([native_mmvq.cu](engine/src/kernels/cuda/native_mmvq.cu), [mtp.cpp](engine/src/core/mtp.cpp), [think_infer/vocab.py](think_infer/vocab.py))  
   Reads a compact 237 KB high-frequency token index directly against the main output head in VRAM instead of copying ~97 MiB of subset weights. Frees room for 100+ additional GPU experts and cuts drafting time by 63% (`5.84 → 2.16 ms/round`) with 100% lossless full-vocabulary verification.

3. **Dynamic Speculative Length & Hardware Auto-Tuning** ([think_infer/hw.py](think_infer/hw.py))  
   Measures actual hybrid GPU+CPU verification time per step and stops drafting when extra tokens no longer pay off, raising draft acceptance to 72–84% and adding ~6–8 tok/s without changing outputs.

4. **Multi-Token CPU Expert Execution** ([native_expert.cpp](engine/src/kernels/cpu/native_expert.cpp))  
   Reuses each decoded low-bit weight block across multiple tokens at once in CPU expert layers (covering 37 of 40 layers), lifting effective CPU expert bandwidth by 12.9% and reducing CPU wait time by 13.9%.

5. **Native Linux Async Disk Reads** ([direct_file.cpp](engine/src/platform/direct_file.cpp))  
   Uses native Linux kernel async I/O with zero extra build dependencies (with automatic fallback), reducing cold-prompt table submission overhead from `396.6 ms` to `2.71 ms` on 4K prompts.

6. **Fast Short-to-Long Prompt Reading** ([generate.cpp](engine/src/program/generate.cpp), [ngram.cpp](engine/src/kernels/ngram.cpp), [prefill.cpp](engine/src/prefill/prefill.cpp), [think_infer/hw.py](think_infer/hw.py))  
   Reclaims on-demand context memory strictly from the top of the GPU cache so long prompts keep a single contiguous borrowable region (`4,608`-token chunks instead of falling back to `512`), cutting 24K–64K prompt read time by up to ~2×. Pairs a 192-slot full-layer streaming buffer (cutting 4K/64K data-transfer waits from `15–20%` to `<1.2%`) with CPU-assisted reading on short prompts (≤ 2.5K) and lossless deduplication for repeated disk table lookups.

7. **Reduced Background Contention & Stability Fixes** ([generate.cpp](engine/src/program/generate.cpp), [frontend.py](runtime/serve/frontend.py))  
   Automatically disables redundant disk prefetch threads when remaining weights already live in RAM (~9.4 ms/round saved), fixes edge cases when code fences sit directly next to `</think>`, and provides a unified CLI and benchmark tool.

---

## Quick Start

### 1. Build & Install (Linux + CUDA 12+)

```bash
git clone https://github.com/y442108983-png/think-infer.git
cd think-infer

# Auto-detect GPU architecture and build the inference engine
./scripts/build.sh

# Install the CLI
pip install -e .
```

### 2. Inspect Hardware & Auto-Selected Plan

```bash
think-infer doctor
```

### 3. Prepare Model Config & Draft Vocab

```bash
think-infer pack /path/to/Qwen4-35B-A3B-Pack --vocab-preset zh-en-fast
```

### 4. Start Server (1M Context + API + WebUI)

```bash
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096

# Optional quieter/cooler laptop mode (limits CPU thread usage)
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --cool
```

Open `http://127.0.0.1:18096/?lang=zh` (or `http://127.0.0.1:18096/`) in your browser. See [examples/multimodal_chat.py](examples/multimodal_chat.py) for API usage.

### 5. Run Benchmark

```bash
think-infer bench --url http://127.0.0.1:18096
```

---

## License & Acknowledgments

Released under the **MIT License** (see [LICENSE](LICENSE)).

Built upon the open-source [Strata](https://github.com/Niko1221/Strata) engine (`v0.2.29`, MIT), with focused optimizations and tooling for 4–12 GB consumer GPUs. See [NOTICE](NOTICE) and [notices/](notices/) for full third-party attributions.
