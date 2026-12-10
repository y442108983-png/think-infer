# Think-Infer Architecture

Think-Infer is engineered around a single hardware reality on 4–12 GB consumer GPUs (such as laptop RTX 3060 6 GB over PCIe Gen3 x8 at 6.7 GB/s):

> **PCIe bandwidth is 35× slower than VRAM bandwidth, and 6× slower than dual-channel DDR4/DDR5 RAM.**

Streaming cold MoE experts over PCIe to the GPU caps 35B-class MoE decode around 18–20 tok/s. Think-Infer eliminates the PCIe bottleneck through four coordinated mechanisms:

```mermaid
flowchart LR
    P["Prompt / Tokens"] --> R["Router Top-K on GPU"]
    R -->|"~75-80% Hot Experts"| GPU["GPU VRAM Expert Cache (IQ2_XS / IQ2_S)"]
    R -->|"~3% Mid Experts"| PCIE["Async PCIe Swap (--adapt-async 1)"]
    R -->|"~18-21% Cold Experts"| CPU["Page-Locked RAM + AVX2/AVX-512 Pool"]
    GPU --> COMB["Combine + Residual Stream"]
    PCIE --> COMB
    CPU --> COMB
    COMB --> HEAD["Main Output Head (Q6_K / Q8_0 in VRAM)"]
    HEAD -.->|"Zero-VRAM Indirect Row Read (0.23 MiB Index)"| MTP["MTP Q2_0/Q4 Drafter (Indexed Draft Head)"]
    MTP -->|"Speculative Draft Tokens"| P
    IMG["Input Image"] --> VIT["Dual-Mode Vision Encoder (0-VRAM CPU / 30x CUDA --vision-gpu)"]
    VIT -->|"Visual Embeddings (GENI)"| P
```

## 1. Zero-VRAM Indexed Draft Head (`native_mmvq_indexed`)

In speculative decoding with Multi-Token Prediction (MTP), the draft layer predicts 3–4 candidate tokens before each target verification pass. On modern models with a 248K-token vocabulary (e.g. Qwen4), the `Q6_K` output head weighs **397.8 MiB**:

- **Full-head drafting**: Scans all 397.8 MiB on every draft step (~5.8 ms/round on RTX 3060 6 GB).
- **Copied-subset drafting**: Copies 60K–106K vocabulary rows into a separate `dhead_` buffer, consuming **97–170 MiB of precious VRAM** (evicting 100–180 hot MoE experts from GPU cache).
- **Think-Infer Indexed Draft Head (`native_mmvq_indexed`)**: Stores only a sorted `int32_t` token-ID index array (**0.23 MiB** for 60,712 CJK+EN tokens) and dispatches a coalesced indirect CUDA GEMV directly over `head_->weights()` in VRAM:
  - Supports all 10 standard GGUF head quantization types (`Q6_K`, `Q8_0`, `Q4_K`, `Q5_K`, `Q3_K`, `IQ4_XS`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q2_0`).
  - For `Q6_K` (`F::T = 32`), all 32 threads in a warp read the same indexed row, keeping global memory transactions **100% coalesced** while reusing quantized activations across 4 rows per thread block (`ROWS=4` at `T=1`).
  - **100% lossless output quality**: Target verification always runs over the full 248,320-token head.

## 2. Resident-RAM Auto-Idle Prefetch

When `--resident-experts` places the entire non-GPU expert complement into page-locked RAM, decode performs **0 file reads** from disk. Think-Infer automatically detaches file-tier `RouterLookahead` and `io_prefetch` threads when the resident RAM complement covers all remaining experts, avoiding ~9.4 ms/round of unnecessary CPU and memory-bus contention alongside the AVX2 cold-expert worker pool.

## 3. Small-VRAM Budget Engineering

On 6 GB GPUs, every 100 MiB saved translates directly into ~105 additional hot MoE experts in VRAM:
- **Elastic INT8 KV (`--kv int8 --kv-grow`)**: Allocates KV VRAM lazily via CUDA Virtual Memory Management (VMM) as context grows, lending unused KV capacity to the GPU hot-expert cache while unlocking Ampere+ **INT8 `m16n8k32` Tensor-Core QSA attention** (`launch_i8v3`, **2.3× faster** prompt attention vs `q4_0` with zero `fwht256` rotation overhead and higher 8-bit precision, costing only ~54 MiB / 57 slots for 8,192 resident cells).
- **Zero-Overhead CUDA Graphs (`--lookup-max-t 0`)**: Avoids capturing unused multi-length prompt-lookup CUDA graphs (~60–105 MiB saved).
- **Compact MTP (`Q2_0` experts + `--mtp-q4 proj`)**: Shrinks the MTP draft layer from ~512 MiB to ~332 MiB total VRAM.
- **Asynchronous Adaptive Tier (`--adapt-async 1`, `STRATA_ADAPT_NOWAIT=1`, `--expert-profile-save`)**: Moves expert cache promotions off the critical decode path, eliminating ~5 ms/round of synchronous PCIe stalls, and persists learned hot-expert rankings to `.think-infer-home/learned-profile.bin` every 5 minutes and on exit for warm restarts.
- **Dual-Mode Elastic Vision (`strata-vision`)**: Defaults to 0 MiB VRAM elastic CPU AVX2 (auto-sized to 75% of logical threads, unloading after 180 s idle). Passing `--vision-gpu` runs `vit_gpu.cu` on CUDA (`41.5 ms` for 384×384 / `17.7 ms` for 256×256 — **30× faster**), automatically reserving `1,280 MiB` VRAM on compact GPUs and unloading after 180 s idle.

## 4. `IQ2_S` (ggml type 22) & `IQ3_XXS` (ggml type 18) Full-Stack GPU Support

- **Decode (`iq_kernels.cu`)**: Enables `X(22)` in `STRATA_D_FMTS` so `UD-IQ2_XS` MoE checkpoints (which pair `IQ2_XS` gate/up with `IQ2_S` down projections) run natively on GPU expert cache slots without CPU fallback.
- **Prefill (`moe_fused_iq.cu`)**: Extends the fused INT8 Tensor Core (`mma.sync.aligned.m16n8k32`) kernel to support 256-value superblock `T_IQ2_S` and `T_IQ3_XXS` down projections whenever `D_ROWS_K % 256 == 0` (`n_ff = 512` on `q4_lite`). This moves **all 40 of 40 layers** of `Qwen4-35B-A3B UD-IQ2_XS` (24× `IQ2_XS/IQ2_S` + 16× `IQ2_S/IQ3_XXS`) off the slow FP16 dequantize + cuBLAS path onto fused INT8 Tensor Cores — cutting 4K MoE compute from `1,639 ms → 624 ms` (**2.63× faster**) with **100% bit-identical output tokens**.

## 5. Native Linux `io_uring` `DirectFile` & Zero-Bubble Prefill Ring

- **Zero-Dependency `io_uring` (`direct_file.cpp`)**: Invokes raw Linux `SYS_io_uring_setup` / `SYS_io_uring_enter` (`SQ=1024, CQ=2048, O_DIRECT`) with an `eventfd` wakeup read so N-gram Per-Layer Embedding (PLE) table reads no longer spawn 16 blocking `pread` worker threads. Cuts PLE submission CPU overhead by **80×–146×** (`396.6 ms → 2.71 ms` on 4K cold prompts) while keeping graceful fallback to POSIX `pread` when `io_uring` is unavailable or `OPEN_INFER_IO_URING=0`.
- **Smooth Fused Prefill Ring & Stager (`prefill.cpp`)**: On 6–12 GB GPUs where 75%–89% of streamed experts are page-locked and 11%–25% come from borrowed cache slots, a 96-slot prefill ring (`g_pinned_share < 0.90`) with `Stager::kRing = 16` can incur ~392 ms of `wait_copy` PCIe stalls on 4K prompts. Think-Infer uses a **192-slot fused ring** + **64-slot pinned host `Stager`** (and excludes the first CPU-shared layer's one-time page-fault warmup from poisoning `cpu_gate`), reducing 4K `wait_copy` stalls from **392 ms → 1 ms (0.0%)** over PCIe Gen3 x8.

## 6. Zero-Overhead 1M (`1,048,576`-Token) Context Architecture

Allocating a 1M-token context naively consumes **~8.5 GiB** upfront across VRAM and pinned RAM (`256 MiB` RoPE tables + `1.27 GiB` QSA `idx_pooled` + `5.62 GiB` pinned host KV + `576 MiB` prefill KV stage + `1.0 GiB` MTP KV), immediately OOM-ing 6 GB GPUs and 15 GiB laptops. Think-Infer removes every 1M startup cliff while keeping fixed device addresses for CUDA Graphs:

- **On-The-Fly RoPE (`layer.cpp`, `OPEN_INFER_NO_ROPE_TABLE=1`)**: Skips allocating the `256 MiB` `cos_tab`/`sin_tab` VRAM buffer whenever native on-the-fly RoPE and QSA indexer kernels are active.
- **Elastic VMM `idx_pooled` (`layer.hpp`, `layer.cpp`)**: Places all 10 QSA layers' `idx_pooled` tables inside CUDA VMM reservations mapped only to the active context (`0.02 / 1.27 GiB` at startup), unlocking `--kv-grow` together with both `--kv-resident` and `--resident-experts` (`generate.cpp`) and preserving the middle of `xcache` (`kvg_top`) so even a 6 GB GPU can elastically grow `idx_pooled` all the way to 1M tokens.
- **`2 MiB`-Aligned Chunked UVA Host KV (`ElasticHostPool`, `layer.cpp`, `kv_stream.cu`)**: Reserves a single `2 MiB`-aligned virtual `mmap` range per QSA layer and pins only active `2 MiB` chunks on demand via `cudaHostRegister(Portable|Mapped)` (`0.08 / 5.62 GiB` at startup), releasing them via `cudaHostUnregister` + `madvise(MADV_DONTNEED)` during `kvg_trim`. `kv_stream.cu` splits async host↔device DMAs at `2 MiB` boundaries (`memcpy_host_chunked`) so transfers never straddle distinct CUDA host-registered chunks.
- **Elastic Prefill Staging (`prefill.hpp`, `prefill.cpp`)**: Sizes `m.stage` to the active elastic context (`9 MiB` instead of `576 MiB` at startup, dynamically re-carved on growth up to 256K cells, and switching seamlessly to direct zero-copy UVA host KV above 256K).

## 7. Multi-Token CPU `IQ2_S` / `IQ3_XXS` Down Projections & Decode Tuning

- **CPU Multi-Token IQ Down (`native_expert.cpp`, `OPEN_INFER_CPU_IQ_DOWN=1`)**: Wires ggml-bit-exact `iq256x_rows` (AVX2) and `iq512x_rows` (AVX-512) into `native_down_rows_impl` for 256-value superblock IQ formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`). On `Qwen4-35B-A3B UD-IQ2_XS`, 37 of 40 layers use `IQ2_S`/`IQ3_XXS` down projections; decoding each weight block once per multi-token verify window (`nt=2..6`) or L1-tiled prefill share (`nt>=7`) boosts CPU expert throughput from `20.2 → 22.8 GB/s` (`-13.9%` CPU pool latency).
- **Retuned Speculation & PCIe Miss Share (`hw.py`)**: Because Zero-VRAM Indexed Draft Head cut drafting to `~2.1–2.4 ms/round` and CPU multi-token IQ down accelerated cold misses, `think-infer` automatically sets `--spec 4 --spec-min-p 0.18 --pcie-frac 0.08 --vram-reserve-mib 80` on 6 GB cards — cutting GPU `waitB` PCIe stalls by `1.5–2.6 ms/window`.

## 8. Strata `v0.2.29` Core Integration, Cost-Aware MTP & Curated `sm_86` Kernels

Think-Infer's 6 GB + 1M patchset is rebased cleanly onto upstream **Strata `v0.2.29`**, inheriting single-launch 256-expert MoE prefill (`kMaxBatch=256`), `IQ2_S` mode-8 LDS down, `STRATA_Q6K_CPASYNC`, `IQ1_S`/`IQ1_M` support, and `sm_86` correctness fixes.

Controlled A/B screening on RTX 3060 Laptop 6 GB (`sm_86`) established the default runtime bundle in `think_infer/hw.py`:
- **Enabled (Verified Exact / Numerically Validated Wins)**:
  - `STRATA_SPEC_COST=1`: Dynamically halts draft chains where measured hybrid GPU+CPU verify cost exceeds expected token gain — lifting 6 GB MTP acceptance to **72–85%** and boosting standardized 4-prompt HTTP decode from `71.73 → 79.4 tok/s` (100% lossless).
  - `STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1` (live parity validated `rel = 8e-7..6e-6`, skipping 80 cuBLAS GEMMs per chunk), `STRATA_GDN_NORM_WARP=1`, `STRATA_SELECT_TC_V2=1`, `OPEN_INFER_PLE_DEDUP=1`.
  - `--kv int8` (`launch_i8v3` INT8 Tensor-Core QSA attention): cuts QSA prompt attention by **2.3×** (`2,795 → 1,235 ms` at 24K; `388 → 166 ms` at 4K), lifting 4K prefill up to **1,594 tok/s**, 24K up to **1,758 tok/s**, and 64K up to **1,651 tok/s** (`92.6 tok/s` 64K decode) while speeding up long-context decode by +5–8 tok/s.
  - `STRATA_PREFILL_RING=192` + `STRATA_PREFILL_CPU_SHARE=auto` (`MAX=2560`): keeps PCIe `wait_copy` under `0.8–1.9%` on 24K–64K prompts while halving streamed experts on short (`<= 2.5K`) prompts.
- **Rejected (Measured Regressions or Quality Failures on 6 GB `q4_lite`)**:
  - `STRATA_FUSE_HEAD_GR=1` / `STRATA_MTP_FUSE_HEAD_GR=1`: corrupted greedy code generation on Qwen4 (`q4_lite`).
  - `STRATA_QSA_SPLIT_ATTN=1`: thrashed the 3 MiB L2 cache on 30-SM RTX 3060, regressing 64K decode to 23.6 tok/s.
  - `STRATA_L2_PF=1`, `STRATA_PF_SG_DOT=1`, `STRATA_SELECT_TWO_PASS=1`, `STRATA_SEL_OVERLAP=1`, `STRATA_GDN_TC_NP=2`, `STRATA_PF_FUSED_NT=256`, `STRATA_PF_FUSED_F16=1`: neutral or regressed on 6 GB `sm_86`.
  - `STRATA_RESIDENT_PLAN_FAST=2` + `STRATA_EMB_REUSE_ACCOUNT=1`: regressed 6 GB warm decode (`77.70 → 72.70 tok/s`).

## 9. Qwen4 (`256×8`) Resident-Affinity Turbo Routing & Aligned MTP (`--turbo`)

Upstream resident-affinity kernels (`route_prior.cu`, `native_router.cu`) were originally specialized only for `(512, 10)` MoE shapes. Think-Infer templates both kernels for `(256, 8)` (`Qwen4-35B-A3B`) and wires `STRATA_ROUTE_PRIOR` directly into `MtpDrafter` (`mtp.hpp`, `mtp.cpp`, `generate.cpp`, `STRATA_ROUTE_PRIOR_MTP=1`) so draft and verifier routing stay aligned (+10% warm decode vs unaligned MTP):
- **Default (`think-infer serve`)**: 100% exact routing (`79.4 tok/s` HTTP warm avg / `92.5 tok/s` chat peak).
- **`--turbo` (`balanced`)**: Leaves Top-5 routed experts 100% untouched; swaps tail ranks `5–7` to GPU-resident experts within a `0.60` logit margin (`STRATA_ROUTE_RESIDENT=0.60`, `RANKS=5-7`, `MTP=1`).
- **`--turbo max`**: Applies a mild cache-conditioned logit prior (`STRATA_ROUTE_PRIOR=0.60`, `STRATA_ROUTE_PRIOR_MTP=1`) with unbiased router softmax weights — reaching **115–130 tok/s** on RTX 3060 6 GB while passing executable code (`fib_fast`, `LRUCache`, `merge_intervals`), math, and long-context retrieval gates.
- Paired with `--vision-gpu`, end-to-end multimodal / Robot VLA distinct-frame latency drops from `6.9–9.6 s` (baseline) → `3.0–3.2 s` (12T CPU vision) → **`1.34–1.61 s` (384×384) / `1.06 s` (256×256)** at `108–113 tok/s` decode on 6 GB VRAM.
