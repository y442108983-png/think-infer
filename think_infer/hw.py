"""Hardware discovery and VRAM/CPU-aware auto-tuner for Think-Infer."""

from __future__ import annotations

import dataclasses
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any


@dataclasses.dataclass
class GPUInfo:
    index: int
    name: str
    total_mib: int
    free_mib: int
    temp_c: int | None = None
    compute_cap: str = ""


@dataclasses.dataclass
class HardwareProfile:
    gpus: list[GPUInfo]
    physical_cores: int
    logical_cores: int
    cpu_model: str
    cpu_isa: list[str]
    ram_total_mib: int
    ram_avail_mib: int
    os_name: str = platform.system()

    @property
    def primary_gpu(self) -> GPUInfo | None:
        return self.gpus[0] if self.gpus else None


@dataclasses.dataclass
class TuningPlan:
    tier_name: str
    kv_format: str
    kv_grow: bool
    max_context: int
    vram_reserve_mib: int
    lookup_max_t: int
    mtp_enabled: bool
    mtp_q4: str | None
    indexed_draft_head: bool
    spec_k: int
    spec_min_p: float
    resident_experts: bool
    resident_headroom_gib: float
    adapt_async: bool
    aux_cpus: str
    pool_workers: int | None
    hc_q8: bool
    ple_inflight: int
    env_overrides: dict[str, str]
    notes: list[str]
    kv_resident: int | None = None
    rope_scaling: str | None = None
    rope_scale: float | None = None
    yarn_orig_ctx: int | None = None
    pcie_frac: float | None = None


def parse_context_length(raw: str | int | None) -> int | None:
    """Parse human-readable context lengths like '1m', '512k', '256K', or '1048576'."""
    if raw is None:
        return None
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"Context length must be positive, got {raw}")
        return raw
    s = str(raw).strip().lower().replace("_", "")
    if not s:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([km])?", s)
    if not m:
        raise ValueError(f"Invalid context length: {raw!r} (expected e.g. 8192, 256k, 1m)")
    val = float(m.group(1))
    unit = m.group(2)
    mult = 1024 * 1024 if unit == "m" else (1024 if unit == "k" else 1)
    out = int(round(val * mult))
    if out <= 0:
        raise ValueError(f"Context length must be positive, got {raw!r}")
    return out


def _read_proc_cpuinfo() -> tuple[int, int, str, list[str]]:
    logical = os.cpu_count() or 4
    model = platform.processor() or "Unknown CPU"
    flags: set[str] = set()
    phys_pairs: set[tuple[str, str]] = set()
    phys_id = "0"
    core_id = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if ":" not in line:
                if core_id:
                    phys_pairs.add((phys_id, core_id))
                    core_id = ""
                continue
            k, v = (p.strip() for p in line.split(":", 1))
            if k == "model name" and model in ("", "Unknown CPU", "x86_64"):
                model = v
            elif k == "physical id":
                phys_id = v
            elif k == "core id":
                core_id = v
            elif k == "flags":
                flags.update(v.split())
        if core_id:
            phys_pairs.add((phys_id, core_id))

    physical = len(phys_pairs) if phys_pairs else max(1, logical // 2)
    isa = [f for f in ("avx512f", "avx512_vnni", "avx_vnni", "avx2", "fma", "f16c") if f in flags]
    return physical, logical, model, isa


def _read_meminfo() -> tuple[int, int]:
    total_kib = 0
    avail_kib = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kib = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kib = int(line.split()[1])
    return total_kib // 1024, avail_kib // 1024


def probe_gpus() -> list[GPUInfo]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,temperature.gpu,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
    except Exception:
        return []
    gpus: list[GPUInfo] = []
    for raw in out.strip().splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 4:
            continue
        try:
            temp = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None
            cc = parts[5] if len(parts) > 5 else ""
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mib=int(float(parts[2])),
                    free_mib=int(float(parts[3])),
                    temp_c=temp,
                    compute_cap=cc,
                )
            )
        except ValueError:
            continue
    return gpus


def probe_hardware() -> HardwareProfile:
    phys, logi, model, isa = _read_proc_cpuinfo()
    ram_tot, ram_avail = _read_meminfo()
    return HardwareProfile(
        gpus=probe_gpus(),
        physical_cores=phys,
        logical_cores=logi,
        cpu_model=model,
        cpu_isa=isa,
        ram_total_mib=ram_tot,
        ram_avail_mib=ram_avail,
    )


def build_tuning_plan(
    hw: HardwareProfile,
    *,
    ctx: int | str | None = None,
    enable_mtp: bool = True,
    cool_mode: bool = False,
    has_draft_vocab: bool = True,
    spec_k: int | None = None,
    spec_min_p: float | None = None,
    pcie_frac: float | None = None,
    turbo: str | None = None,
    vision_gpu: bool = False,
) -> TuningPlan:
    """Compute an empirically validated runtime plan for the detected GPU/CPU/RAM."""
    gpu = hw.primary_gpu
    free_mib = gpu.free_mib if gpu else 0
    total_mib = gpu.total_mib if gpu else 0
    ram_gib = hw.ram_total_mib / 1024.0
    is_linux = hw.os_name.lower() == "linux"
    notes: list[str] = []

    if free_mib <= 7000:
        tier = "compact-6gb"
        kv_format = "int8"  # Unlocks sm_80+ INT8 m16n8k32 Tensor-Core QSA attention (2.3x faster attn, 0 fwht256, +40 MiB VRAM vs q4_0)
        kv_grow = True
        default_ctx = 1_048_576 if is_linux else 8192
        default_kv_res = 8192
        vram_reserve = 80
        lookup_max_t = 0  # Save ~60-105 MiB VRAM from extra lookup CUDA graphs for hot experts
        mtp_q4: str | None = "proj"
        default_spec = 4  # With -63% Zero-VRAM Indexed Draft Head, spec=4@0.18 peaks at 87-91 tok/s
        default_min_p = 0.18
        default_pcie_frac: float | None = 0.08  # Avoids 1.5-2.6 ms/window PCIe waitB stalls on 6 GB cards
        hc_q8 = True  # +6.3 tok/s measured on RTX 3060 6GB vs BF16 HC reads
        notes.append("Compact <=6-7GB VRAM profile: zero-overhead 1M elastic int8 KV (2.3x Tensor-Core QSA attn) + --lookup-max-t 0 + --mtp-q4 proj + spec=4@0.18 + pcie_frac=0.08")
    elif free_mib <= 13000:
        tier = "mid-8-12gb"
        kv_format = "int8"
        kv_grow = True
        default_ctx = 1_048_576 if is_linux else 16384
        default_kv_res = 16384
        vram_reserve = 96
        lookup_max_t = 0
        mtp_q4 = "proj"
        default_spec = 4
        default_min_p = 0.18
        default_pcie_frac = 0.10
        hc_q8 = True
        notes.append("Mid 8-12GB VRAM profile: zero-overhead 1M elastic int8 KV (Tensor-Core QSA attn) + Q4 MTP projections + zero-VRAM draft head")
    else:
        tier = "high-16gb+"
        kv_format = "int8"
        kv_grow = True
        default_ctx = 1_048_576 if is_linux else 32768
        default_kv_res = 32768
        vram_reserve = 128
        lookup_max_t = 8
        mtp_q4 = None
        default_spec = 4
        default_min_p = 0.20
        default_pcie_frac = None
        hc_q8 = True
        notes.append(f"High VRAM ({total_mib} MiB) profile: zero-overhead 1M elastic context + full adaptive caching")

    if vision_gpu:
        vram_reserve = max(vram_reserve, 1280)
        notes.append(
            "CUDA GPU vision enabled (--vision-gpu): reserving 1280 MiB VRAM for strata-vision --gpu "
            "(~41 ms/384px, ~18 ms/256px; unloads after 180 s idle)"
        )

    target_ctx = parse_context_length(ctx) or default_ctx
    # Stream KV with elastic UVA host pool whenever context exceeds the tier's VRAM-resident window
    kv_resident = default_kv_res if target_ctx > default_kv_res else None
    yarn_orig_ctx: int | None = None
    rope_scaling: str | None = None
    rope_scale: float | None = None
    if target_ctx > 262_144:
        yarn_orig_ctx = 262_144
        rope_scaling = "yarn"
        rope_scale = round(target_ctx / float(yarn_orig_ctx), 4)
        notes.append(
            f"1M-class context ({target_ctx:,} tokens): on-the-fly RoPE (0 MiB cos/sin table) + YaRN {rope_scale:g}x "
            f"+ elastic VMM idx_pooled & chunked UVA host KV ({kv_resident or target_ctx} VRAM-resident cells)"
        )

    resident = ram_gib >= 12.0
    headroom_gib = 1.5 if ram_gib <= 18.0 else 2.5
    if not resident:
        notes.append("RAM < 12 GiB: falling back to --mmap-experts instead of page-locked resident complement")

    pool_workers: int | None = None
    if cool_mode and hw.physical_cores >= 6:
        pool_workers = max(4, hw.physical_cores - 3)
        notes.append(f"Cool mode enabled: capping CPU expert workers to {pool_workers} cores")

    ple_inflight = 512 if is_linux else 256

    cc_num = 0.0
    if gpu and gpu.compute_cap:
        try:
            cc_num = float(gpu.compute_cap)
        except ValueError:
            cc_num = 0.0

    env_overrides: dict[str, str] = {
        "STRATA_ENGINE_NICE": "0",
        "STRATA_MTP_KEEP": "1" if enable_mtp else "0",
        "STRATA_SPEC_COST": "1" if enable_mtp else "0",
        "STRATA_HC_Q8": "1" if hc_q8 else "0",
        "STRATA_RESIDENT_HEADROOM_GIB": str(headroom_gib),
        "STRATA_DROP_CACHE_ON_EXIT": "1",
        "STRATA_ADAPT_NOWAIT": "1",
        "OPEN_INFER_INDEXED_HEAD": "1" if has_draft_vocab else "0",
        "OPEN_INFER_PF_IQ_DOWN": "1",
        "OPEN_INFER_CPU_IQ_DOWN": "1",
        "OPEN_INFER_NO_ROPE_TABLE": "1",
        "OPEN_INFER_PLE_DEDUP": "1",
    }
    if cc_num >= 8.0 or (gpu is not None and not gpu.compute_cap):
        # Verified Ampere+ prefill kernels (fused MoE combine+HC write, fused HC inject dot-product, warp GDN norm, 0-spill QSA TC v2)
        env_overrides["STRATA_PF_FUSE_COMBINE_WRITE"] = "1"
        env_overrides["STRATA_PF_FUSE_INJECT"] = "1"
        env_overrides["STRATA_GDN_NORM_WARP"] = "1"
        env_overrides["STRATA_SELECT_TC_V2"] = "1"
    if is_linux:
        env_overrides["OPEN_INFER_IO_URING"] = "1"
        notes.append("Linux io_uring DirectFile (SQ=1024, --ple-inflight 512) + 0-ULP PLE dedup + cost-aware MTP (STRATA_SPEC_COST=1) + 0-ULP fused prefill + AVX2/512 multi-token CPU IQ down")
    if tier in ("compact-6gb", "mid-8-12gb"):
        # Arm CPU prefill share for prompts <= 2,560 tokens (halving short-prompt PCIe traffic), while keeping
        # 4K+ prompts on pure fused GPU + 192-slot ring (fitting a full MoE layer's streamed experts to cut wait_copy <1.2%).
        env_overrides["STRATA_PREFILL_CPU_SHARE"] = "auto"
        env_overrides["STRATA_PREFILL_CPU_SHARE_MAX"] = "2560"
        env_overrides["STRATA_PREFILL_RING"] = "192"
    if resident:
        # Avoid burning ~9 ms/round on file-tier RouterLookahead & pread prefetch when experts live in RAM
        env_overrides["STRATA_LOOKAHEAD"] = "0"
        env_overrides["STRATA_IO_PREFETCH"] = "0"
        notes.append("Resident RAM mode: disabled redundant file-tier RouterLookahead/IO prefetch")
    if turbo == "balanced":
        # Verified 5/5 (code exec + math + 24K NIAH): Top-5 experts 100% untouched; swaps tail ranks 5-7 to GPU-resident within 0.60 logit margin.
        env_overrides["STRATA_ROUTE_RESIDENT"] = "0.60"
        env_overrides["STRATA_ROUTE_RESIDENT_RANKS"] = "5-7"
        env_overrides["STRATA_ROUTE_RESIDENT_MTP"] = "1"
        notes.append("Turbo (balanced): tail-rank resident-affinity routing (margin=0.60, ranks 5-7; Top-5 experts untouched)")
    elif turbo == "max":
        # Verified 5/5 (code exec + math + 24K NIAH): cache-conditioned logit prior (+0.60) with aligned MTP drafter & unbiased softmax weights.
        env_overrides["STRATA_ROUTE_PRIOR"] = "0.60"
        env_overrides["STRATA_ROUTE_PRIOR_MTP"] = "1"
        notes.append("Turbo (max): cache-conditioned routing prior (lambda=0.60, aligned MTP drafter, unbiased softmax weights)")

    return TuningPlan(
        tier_name=tier,
        kv_format=kv_format,
        kv_grow=kv_grow,
        max_context=target_ctx,
        vram_reserve_mib=vram_reserve,
        lookup_max_t=lookup_max_t,
        mtp_enabled=enable_mtp,
        mtp_q4=mtp_q4 if enable_mtp else None,
        indexed_draft_head=has_draft_vocab and enable_mtp,
        spec_k=spec_k if spec_k is not None else default_spec,
        spec_min_p=spec_min_p if spec_min_p is not None else default_min_p,
        resident_experts=resident,
        resident_headroom_gib=headroom_gib,
        adapt_async=resident,
        aux_cpus="auto",
        pool_workers=pool_workers,
        hc_q8=hc_q8,
        ple_inflight=ple_inflight,
        env_overrides=env_overrides,
        notes=notes,
        kv_resident=kv_resident,
        rope_scaling=rope_scaling,
        rope_scale=rope_scale,
        yarn_orig_ctx=yarn_orig_ctx,
        pcie_frac=pcie_frac if pcie_frac is not None else default_pcie_frac,
    )


def format_hardware_summary(hw: HardwareProfile, plan: TuningPlan | None = None) -> str:
    lines = [
        f"CPU : {hw.cpu_model} ({hw.physical_cores}P / {hw.logical_cores}L, ISA: {', '.join(hw.cpu_isa) or 'basic'})",
        f"RAM : {hw.ram_total_mib / 1024:.1f} GiB total, {hw.ram_avail_mib / 1024:.1f} GiB available",
    ]
    if hw.gpus:
        for g in hw.gpus:
            t_str = f", {g.temp_c}°C" if g.temp_c is not None else ""
            cc_str = f", sm_{g.compute_cap.replace('.', '')}" if g.compute_cap else ""
            lines.append(f"GPU{g.index}: {g.name} ({g.free_mib}/{g.total_mib} MiB free{cc_str}{t_str})")
    else:
        lines.append("GPU : None detected via nvidia-smi")
    if plan:
        rope_s = f" rope={plan.rope_scaling}({plan.rope_scale:g}x)" if plan.rope_scaling else ""
        kvr_s = f"/res={plan.kv_resident}" if plan.kv_resident else ""
        pcie_s = f" pcie_frac={plan.pcie_frac}" if plan.pcie_frac is not None else ""
        lines.append(
            f"Plan: tier={plan.tier_name} kv={plan.kv_format}{'+grow' if plan.kv_grow else ''}{kvr_s} "
            f"ctx={plan.max_context:,}{rope_s} spec={plan.spec_k}@{plan.spec_min_p}{pcie_s} "
            f"mtp_q4={plan.mtp_q4 or 'off'} indexed_head={'on' if plan.indexed_draft_head else 'off'} "
            f"adapt_async={'on' if plan.adapt_async else 'off'}"
        )
        for n in plan.notes:
            lines.append(f"  - {n}")
    return "\n".join(lines)
