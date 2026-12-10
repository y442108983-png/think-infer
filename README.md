<h1 align="center">Think-Infer</h1>

<p align="center">
  <b>Run Qwen4 (Qwen4-35B-A3B) on a 6 GB laptop GPU — 1M context, 30× faster optional GPU vision, up to 92.5 tok/s exact (130 tok/s with --turbo).</b>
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

- **Generation speed**: **79.4 tok/s** warm average (**82.1 tok/s** peak) exact lossless on the 4-prompt HTTP benchmark, up to **92.5 tok/s** in continuous chat/coding, and **115–130 tok/s** with optional `--turbo` / `--turbo max`
- **Prompt reading**: **1,015–1,219 tok/s** on 1.8K prompts, up to **1,594 tok/s** at 4K, **1,543–1,758 tok/s** at 24K, and **1,403–1,651 tok/s** at 64K (2.3× faster QSA attention via INT8 Tensor Cores)
- **1M context (`1,048,576` tokens)**: **100% passkey recall** at 24K and 64K context lengths, with automatic memory reclaim on short prompts
- **Dual-mode vision**: **0 MiB VRAM** elastic CPU mode by default, or **30× faster CUDA `--vision-gpu`** (**41 ms** for 384×384 / **18 ms** for 256×256; **1.06–1.61 s** end-to-end multimodal frame latency)
- **Warm restarts & ready to use**: Persists learned hot-expert rankings across restarts, with automatic hardware tuning, OpenAI / Anthropic APIs, and a built-in WebUI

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
| Continuous chat / coding (1M mode) | **83.9–92.5 tok/s** | Retains ~2,177 GPU resident expert slots (8-bit KV) |
| 1.8K / 4K prompts (0% prefix cache) | **1,015–1,219 / up to 1,594 tok/s** | CPU-assisted short prompts + INT8 TC attention + fused HC inject |
| **24K retrieval test (1M mode)** | **1,543–1,758 tok/s** read · **73–107 tok/s** gen | **100% exact recall**, 2.3× faster QSA attention (`--kv int8`) |
| **64K retrieval test (1M mode)** | **1,403–1,651 tok/s** read · **56–92.6 tok/s** gen | **100% exact recall**, **2.26×** faster read, auto-shrinks back |
| **Turbo mode (`--turbo` / `--turbo max`)** | **115.3–116.7 tok/s** avg · **130.0 tok/s** peak | Opt-in GPU-resident routing + aligned MTP + INT8 KV |
| **Multimodal / VLA (`--vision-gpu --turbo max`)** | **1.34–1.61 s** (384px) · **1.06 s** (256px) | 41 ms / 18 ms CUDA vision encode + 108–113 tok/s reply |

### 3. Optimization Progression

| Version | Context | Warm Avg | Peak | 64K Read | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline | 8K | 59.3 tok/s | 59.5 tok/s | — | Standard GPU + CPU hybrid inference |
| v1 | 8K | 74.5 tok/s | 76.0 tok/s | — | Shared output head for drafting + async cache swaps |
| v2 | 1M | 76.7 tok/s | 77.9 tok/s (chat 91.1) | 730 tok/s | On-demand 1M memory + multi-token CPU expert compute |
| v3 | 1M | 79.4 tok/s | 82.1 tok/s (chat 92.5) | 730 tok/s | Dynamic draft length control + faster prompt compute |
| v4 | 1M | 79.4 tok/s | 82.1 tok/s (chat 92.5) | 1,263–1,436 tok/s | Contiguous 1M prompt borrowing + full-layer ring + CPU-assisted short reads |
| **v5 (Current)** | **1M** | **79.4 exact / 115.3 turbo** | **92.5 exact / 130.0 turbo** | **1,403–1,651 tok/s** | INT8 TC QSA attn (`--kv int8`) + `PF_FUSE_INJECT` + Qwen4 `--turbo` aligned MTP + 30× `--vision-gpu` + learned profile |

---

## Key Features

- **GPU + CPU cooperation**: Frequently used weights stay in VRAM while remaining weights stay in system RAM and run on multi-core CPU threads, avoiding PCIe transfer bottlenecks.
- **On-demand 1M context**: Allocates minimal VRAM and RAM at startup, grows smoothly for long prompts, and releases memory back to the model cache on short chats.
- **Lossless speculative acceleration**: Dynamically adjusts how many draft tokens to propose per step based on measured local speed, keeping exact full-vocabulary verification.
- **Dual-mode image input**: Defaults to 0 MiB VRAM elastic CPU vision (unloads after idle), with an optional `--vision-gpu` CUDA mode that encodes images 30× faster (~41 ms for 384×384).
- **Automatic hardware tuning**: Detects GPU VRAM, system RAM, and CPU cores to pick tested defaults automatically.

---

## Key Improvements

Think-Infer builds on [Strata](https://github.com/Niko1221/Strata) (synced with `v0.2.29`) with focused improvements for 4–12 GB GPUs and 16 GB machines (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for low-level implementation details):

1. **On-Demand 1M Context Memory** ([layer.cpp](engine/src/core/layer.cpp), [kv_stream.cu](engine/src/kernels/cuda/kv_stream.cu), [prefill.cpp](engine/src/prefill/prefill.cpp), [generate.cpp](engine/src/program/generate.cpp))  
   Computes positional encoding on the fly (saving 256 MiB of static tables) and allocates context indexes, host context buffers, and prompt staging memory incrementally as conversation length grows — then shrinks them automatically when returning to short chats. Startup keeps over 2,170 GPU hot expert slots even in 1M mode with 8-bit KV cache.

2. **Shared Output Head for Speculative Drafting** ([native_mmvq.cu](engine/src/kernels/cuda/native_mmvq.cu), [mtp.cpp](engine/src/core/mtp.cpp), [think_infer/vocab.py](think_infer/vocab.py))  
   Reads a compact 237 KB high-frequency token index directly against the main output head in VRAM instead of copying ~97 MiB of subset weights. Frees room for 100+ additional GPU experts and cuts drafting time by 63% (`5.84 → 2.16 ms/round`) with 100% lossless full-vocabulary verification.

3. **Dynamic Speculative Length & Hardware Auto-Tuning** ([think_infer/hw.py](think_infer/hw.py))  
   Measures actual hybrid GPU+CPU verification time per step and stops drafting when extra tokens no longer pay off, raising draft acceptance to 72–84% and adding ~6–8 tok/s without changing outputs.

4. **Multi-Token CPU Expert Execution** ([native_expert.cpp](engine/src/kernels/cpu/native_expert.cpp))  
   Reuses each decoded low-bit weight block across multiple tokens at once in CPU expert layers (covering 37 of 40 layers), lifting effective CPU expert bandwidth by 12.9% and reducing CPU wait time by 13.9%.

5. **Native Linux Async Disk Reads** ([direct_file.cpp](engine/src/platform/direct_file.cpp))  
   Uses native Linux kernel async I/O with zero extra build dependencies (with automatic fallback), reducing cold-prompt table submission overhead from `396.6 ms` to `2.71 ms` on 4K prompts.

6. **Fast Short-to-Long Prompt Reading** ([generate.cpp](engine/src/program/generate.cpp), [ngram.cpp](engine/src/kernels/ngram.cpp), [prefill.cpp](engine/src/prefill/prefill.cpp), [think_infer/hw.py](think_infer/hw.py))  
   Reclaims on-demand context memory strictly from the top of the GPU cache so long prompts keep a single contiguous borrowable region (`4,352–4,608`-token chunks instead of falling back to `512`), switches default context cache to 8-bit (`--kv int8`) to unlock 2.3× faster INT8 Tensor-Core attention with higher precision, and fuses extra projection steps (`STRATA_PF_FUSE_INJECT=1`). Combined with a 192-slot streaming buffer (cutting 4K/64K data-transfer waits from `15–20%` to `<1.9%`), CPU-assisted short reads (≤ 2.5K), and lossless disk lookup deduplication, 24K–64K prompt reading speeds up by **2.26×** (up to **1,758 tok/s** at 24K and **1,651 tok/s** at 64K).

7. **Optional Turbo Routing, GPU Vision & Warm Restarts** ([route_prior.cu](engine/src/kernels/cuda/route_prior.cu), [native_router.cu](engine/src/kernels/cuda/native_router.cu), [mtp.cpp](engine/src/core/mtp.cpp), [think_infer/cli.py](think_infer/cli.py))  
   Extends GPU-resident routing and aligned MTP drafting to Qwen4's `256×8` MoE shape (`--turbo` keeps Top-5 experts untouched; `--turbo max` applies a mild cache prior, pushing 6 GB laptops to **115–130 tok/s** while passing code, math, and long-context retrieval checks). Adds optional CUDA `--vision-gpu` (**30× faster** image encoding with automatic idle unload) and persists learned hot-expert rankings across restarts (`--expert-profile-save`).

8. **Reduced Background Contention & Stability Fixes** ([generate.cpp](engine/src/program/generate.cpp), [frontend.py](runtime/serve/frontend.py))  
   Automatically disables redundant disk prefetch threads when remaining weights already live in RAM (~9.4 ms/round saved), lowers prefix-cache admission to 256 tokens for faster multi-turn reuse, fixes edge cases when code fences sit directly next to `</think>`, and provides a unified CLI and benchmark tool.

---

## Quick Start

### 1. Build & Install (Linux + CUDA 12+)

```bash
git clone https://github.com/y442108983-png/think-infer.git
cd think-infer

# Auto-detect GPU architecture and build engine (+ dual-mode CPU/CUDA vision encoder)
./scripts/build.sh --vision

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
# Default exact lossless mode (1M context, 0-VRAM CPU vision, auto-saved hot-expert profile)
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096

# Optional 100+ tok/s turbo mode (balanced: Top-5 untouched; max: aligned cache prior)
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --turbo max

# Optional low-latency multimodal / robot VLA mode (30x faster CUDA vision + turbo)
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --turbo max --vision-gpu

# Quieter/cooler laptop mode (limits CPU thread usage)
think-infer serve /path/to/Qwen4-35B-A3B-Pack --port 18096 --cool
```

> **Laptop thermal tip**: Under sustained heavy load, laptop GPUs hitting 87–88°C can throttle sustained throughput by 15–20%. Pairing `--cool` or capping GPU power to its 75–85 W sweet spot (e.g., `sudo nvidia-smi -pl 80` on RTX 3060 Laptop) keeps clocks and speeds steady across long sessions.

Open `http://127.0.0.1:18096/?lang=zh` (or `http://127.0.0.1:18096/`) in your browser. See [examples/multimodal_chat.py](examples/multimodal_chat.py) for API usage.

### 5. Run Benchmark

```bash
think-infer bench --url http://127.0.0.1:18096
```

---

## License & Acknowledgments

Released under the **MIT License** (see [LICENSE](LICENSE)).

Built upon the open-source [Strata](https://github.com/Niko1221/Strata) engine (`v0.2.29`, MIT), with focused optimizations and tooling for 4–12 GB consumer GPUs. See [NOTICE](NOTICE) and [notices/](notices/) for full third-party attributions.
