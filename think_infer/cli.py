"""Unified command-line interface for Think-Infer."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from .bench import format_markdown_report, run_benchmark
from .hw import build_tuning_plan, format_hardware_summary, parse_context_length, probe_hardware
from .pack import (
    find_engine_binary,
    find_nvidia_lib_dirs,
    find_repo_root,
    find_vision_binary,
    init_pack_manifest,
    inspect_pack_dir,
)
from .vocab import build_draft_vocab


def _cmd_doctor(args: argparse.Namespace) -> int:
    hw = probe_hardware()
    plan = build_tuning_plan(hw, ctx=args.ctx, cool_mode=args.cool, turbo=args.turbo, vision_gpu=args.vision_gpu)
    print(f"Think-Infer v{__version__} — Hardware & Runtime Diagnostics")
    print("-" * 60)
    print(format_hardware_summary(hw, plan))
    eng = find_engine_binary(args.engine_bin)
    vis = find_vision_binary(args.vision_bin)
    libs = find_nvidia_lib_dirs(eng)
    print("-" * 60)
    print(f"Engine binary : {eng or 'NOT FOUND (run ./scripts/build.sh)'}")
    print(f"Vision binary : {vis or 'NOT FOUND (optional; run ./scripts/build.sh --vision)'}")
    print(f"CUDA lib dirs : {', '.join(libs) if libs else 'system default'}")
    return 0


def _cmd_vocab(args: argparse.Namespace) -> int:
    base = Path(args.base).expanduser().resolve() if args.base else None
    if base is None:
        default_en = find_repo_root() / "runtime" / "data" / "draft_vocab_en.bin"
        if default_en.is_file():
            base = default_en
    res = build_draft_vocab(
        Path(args.gguf).expanduser().resolve(),
        Path(args.out).expanduser().resolve(),
        preset=args.preset,
        base_vocab=base,
        han_limit=args.han_limit,
        extra_scripts=[s.strip() for s in args.add.split(",") if s.strip()],
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    out = init_pack_manifest(
        Path(args.pack_dir),
        vocab_preset=args.vocab_preset,
        ple_gguf=Path(args.ple_gguf) if args.ple_gguf else None,
        mmproj=Path(args.mmproj) if args.mmproj else None,
        model_name=args.model_name,
    )
    print(f"[think-infer] Wrote portable pack manifest: {out}")
    print(out.read_text(encoding="utf-8"))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark(args.url, model=args.model, effort=args.effort, temperature=args.temperature)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_markdown_report(report))
    return 0


def build_serve_config(
    pack_dir: Path,
    *,
    engine_bin: Path,
    vision_bin: Path | None,
    ctx: int | str | None = None,
    effort: str = "high",
    enable_mtp: bool = True,
    enable_vision: bool = True,
    vision_gpu: bool = False,
    vision_max_tokens: int = 512,
    cool_mode: bool = False,
    indexed_head: bool = True,
    draft_vocab_override: Path | None = None,
    spec_k: int | None = None,
    spec_min_p: float | None = None,
    pcie_frac: float | None = None,
    turbo: str | None = None,
    save_profile: bool = True,
    conv_cache_mib: int = 128,
) -> tuple[dict, dict[str, str], str]:
    info = inspect_pack_dir(pack_dir)
    if not info["trunk_gguf"] or not info["pack_dir"]:
        raise FileNotFoundError(
            f"Incomplete model pack in {pack_dir}: expected trunk GGUF and pack-* directory"
        )

    draft_vocab = draft_vocab_override or info["draft_vocab"]
    use_mtp = enable_mtp and info["mtp_dir"] is not None
    use_indexed = indexed_head and use_mtp and draft_vocab is not None and draft_vocab.is_file()
    use_vision_gpu = bool(vision_gpu and enable_vision and vision_bin and info["mmproj"])

    hw = probe_hardware()
    plan = build_tuning_plan(
        hw,
        ctx=ctx,
        enable_mtp=use_mtp,
        cool_mode=cool_mode,
        has_draft_vocab=use_indexed,
        spec_k=spec_k,
        spec_min_p=spec_min_p,
        pcie_frac=pcie_frac,
        turbo=turbo,
        vision_gpu=use_vision_gpu,
    )

    trunk = str(info["trunk_gguf"])
    engine_args: list[str] = [
        "--pack", str(info["pack_dir"]),
        "--native", trunk,
        "--native-dense-gguf", trunk,
    ]
    if info["ple_gguf"]:
        engine_args += ["--ple-gguf", str(info["ple_gguf"]), "--ple-inflight", str(plan.ple_inflight)]
    if info["expert_profile"]:
        pack_home = Path(pack_dir).expanduser().resolve() / ".think-infer-home"
        learned_profile = pack_home / "learned-profile.bin"
        active_profile = (
            learned_profile
            if save_profile and learned_profile.is_file() and learned_profile.stat().st_size > 0
            else info["expert_profile"]
        )
        engine_args += ["--expert-profile", str(active_profile)]
        if save_profile:
            engine_args += [
                "--expert-profile-save", str(learned_profile),
                "--expert-profile-save-every", "5",
            ]

    engine_args += [
        "--expert-cache", "auto",
        "--resident-experts" if plan.resident_experts else "--mmap-experts",
        "--prefill", "auto",
        "--kv", plan.kv_format,
        "--conversation-cache-mib", str(conv_cache_mib),
        "--conversation-cache-min-tokens", "256",
        "--max-context", str(plan.max_context),
        "--vram-reserve-mib", str(plan.vram_reserve_mib),
        "--lookup-max-t", str(plan.lookup_max_t),
        "--aux-cpus", plan.aux_cpus,
    ]
    if plan.kv_resident:
        engine_args += ["--kv-resident", str(plan.kv_resident)]
    if plan.kv_grow and info["expert_profile"]:
        engine_args.append("--kv-grow")
    if plan.rope_scaling:
        engine_args += ["--rope-scaling", plan.rope_scaling]
        if plan.rope_scale:
            engine_args += ["--rope-scale", f"{plan.rope_scale:g}"]
        if plan.yarn_orig_ctx:
            engine_args += ["--yarn-orig-ctx", str(plan.yarn_orig_ctx)]
    if plan.pcie_frac is not None:
        engine_args += ["--pcie-frac", f"{plan.pcie_frac:g}"]
    if plan.adapt_async:
        engine_args += ["--adapt-async", "1"]
    if plan.pool_workers:
        engine_args += ["--pool-workers", str(plan.pool_workers)]

    cfg: dict = {
        "arch": info["arch"],
        "backend": "cuda",
        "model_name": info["model_name"],
        "exe": str(engine_bin),
        "lib_dirs": find_nvidia_lib_dirs(engine_bin),
        "effort": effort,
    }
    if info["tokenizer_dir"]:
        cfg["tokenizer"] = str(info["tokenizer_dir"])

    if enable_vision and vision_bin and info["mmproj"]:
        engine_args.append("--vision")
        vis_threads = min(hw.logical_cores, max(4, hw.physical_cores, (hw.logical_cores * 3) // 4))
        vis_cfg: dict = {
            "exe": str(vision_bin),
            "mmproj": str(info["mmproj"]),
            "model": trunk,
            "gpu": use_vision_gpu,
            "threads": vis_threads,
            "max_tokens": vision_max_tokens,
            "elastic": True,
            "elastic_idle_s": 180,
        }
        if use_vision_gpu:
            vis_cfg["elastic_mib"] = 1200
        cfg["vision"] = vis_cfg

    if use_mtp:
        engine_args += [
            "--mtp", str(info["mtp_dir"]),
            "--spec", str(plan.spec_k),
            "--spec-min-p", str(plan.spec_min_p),
        ]
        if plan.mtp_q4:
            engine_args += ["--mtp-q4", plan.mtp_q4]
        if draft_vocab and draft_vocab.is_file():
            engine_args += ["--mtp-draft-vocab", str(draft_vocab)]
    else:
        engine_args += ["--spec", "2"]

    cfg["args"] = engine_args
    env_out = dict(plan.env_overrides)
    env_out["OPEN_INFER_INDEXED_HEAD"] = "1" if use_indexed else "0"
    summary = format_hardware_summary(hw, plan)
    return cfg, env_out, summary


def _cmd_serve(args: argparse.Namespace) -> int:
    eng = find_engine_binary(args.engine_bin)
    if not eng:
        print("Error: Think-Infer engine binary not found. Run ./scripts/build.sh or pass --engine-bin.", file=sys.stderr)
        return 1
    vis = None if args.no_vision else find_vision_binary(args.vision_bin)
    draft_vocab = Path(args.draft_vocab).expanduser().resolve() if args.draft_vocab else None

    cfg, extra_env, summary = build_serve_config(
        Path(args.pack_dir),
        engine_bin=eng,
        vision_bin=vis,
        ctx=args.ctx,
        effort=args.effort,
        enable_mtp=not args.no_mtp,
        enable_vision=not args.no_vision,
        vision_gpu=args.vision_gpu,
        vision_max_tokens=args.vision_max_tokens,
        cool_mode=args.cool,
        indexed_head=not args.no_indexed_head,
        draft_vocab_override=draft_vocab,
        spec_k=args.spec,
        spec_min_p=args.spec_min_p,
        pcie_frac=args.pcie_frac,
        turbo=args.turbo,
        save_profile=not args.no_profile_save,
    )

    print(f"[think-infer v{__version__}] Starting server -> http://{args.host}:{args.port}/?lang=zh", flush=True)
    print(summary, flush=True)
    if args.dry_run:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return 0

    runtime_dir = find_repo_root() / "runtime"
    if not (runtime_dir / "serve" / "server.py").is_file():
        print(f"Error: serve runtime not found under {runtime_dir}", file=sys.stderr)
        return 1

    pack_home = Path(args.pack_dir).expanduser().resolve() / ".think-infer-home"
    pack_home.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(extra_env)
    env["PYTHONPATH"] = f"{runtime_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(runtime_dir)
    if cfg.get("lib_dirs"):
        ld_prefix = os.pathsep.join(cfg["lib_dirs"])
        env["LD_LIBRARY_PATH"] = f"{ld_prefix}{os.pathsep}{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld_prefix
    env["STRATA_HOME"] = str(pack_home)

    with tempfile.NamedTemporaryFile("w", prefix="think-infer-", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf, indent=2)
        tmp_cfg = tf.name

    cmd = [
        sys.executable, "-m", "serve.server",
        "--engine", "strata",
        "--config", tmp_cfg,
        "--host", args.host,
        "--port", str(args.port),
    ]
    if not args.api_key:
        cmd.append("--no-api-key")
    else:
        cmd += ["--api-key", args.api_key]

    try:
        return subprocess.call(cmd, env=env)
    finally:
        try:
            os.unlink(tmp_cfg)
        except OSError:
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="think-infer",
        description="Think-Infer: High-throughput hybrid GPU+CPU MoE & multimodal inference engine.",
    )
    p.add_argument("--version", action="version", version=f"think-infer {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="Probe GPU/CPU/RAM and display recommended auto-tuning plan")
    doc.add_argument("--ctx", type=parse_context_length, default=None, help="Override context length (e.g. 256k, 1m, 1048576)")
    doc.add_argument("--cool", action="store_true", help="Preview cool/quiet laptop CPU worker budget")
    doc.add_argument("--turbo", nargs="?", const="balanced", default=None, choices=["balanced", "max"], help="Preview resident-affinity turbo routing (balanced or max)")
    doc.add_argument("--vision-gpu", action="store_true", help="Preview CUDA GPU vision encoder VRAM budget")
    doc.add_argument("--engine-bin", default=None, help="Explicit path to compiled engine binary")
    doc.add_argument("--vision-bin", default=None, help="Explicit path to compiled vision encoder binary")
    doc.set_defaults(func=_cmd_doctor)

    srv = sub.add_parser("serve", help="Start OpenAI/Anthropic API + Multimodal WebUI server")
    srv.add_argument("pack_dir", help="Path to prepared model pack directory")
    srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=18096, help="Bind port (default: 18096)")
    srv.add_argument("--ctx", type=parse_context_length, default=None, help="Max context window, e.g. 256k, 1m (default: 1M on Linux)")
    srv.add_argument("--effort", default="high", choices=["low", "medium", "high"], help="Default reasoning effort")
    srv.add_argument("--spec", type=int, default=None, help="MTP speculative draft window length")
    srv.add_argument("--spec-min-p", type=float, default=None, help="MTP minimum draft probability threshold")
    srv.add_argument("--pcie-frac", type=float, default=None, help="Fraction of missed experts offloaded over PCIe (default: auto-tuned)")
    srv.add_argument("--draft-vocab", default=None, help="Path to int32 draft vocabulary file")
    srv.add_argument("--no-indexed-head", action="store_true", help="Disable Zero-VRAM Indexed Draft Head")
    srv.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding")
    srv.add_argument("--no-vision", action="store_true", help="Disable elastic vision encoder")
    srv.add_argument("--vision-gpu", action="store_true", help="Run vision encoder on CUDA GPU (~30x faster: ~41 ms/384px, ~18 ms/256px; reserves 1280 MiB VRAM)")
    srv.add_argument("--vision-max-tokens", type=int, default=512, help="Max visual tokens per image")
    srv.add_argument("--no-profile-save", action="store_true", help="Disable automatic saving/loading of learned hot-expert profile")
    srv.add_argument("--cool", action="store_true", help="Cap CPU workers for cooler/quieter laptops")
    srv.add_argument("--turbo", nargs="?", const="balanced", default=None, choices=["balanced", "max"], help="Enable resident-affinity routing for 100+ tok/s on 6GB GPUs (balanced: Top-5 untouched; max: cache prior)")
    srv.add_argument("--api-key", default=None, help="Require bearer API key")
    srv.add_argument("--engine-bin", default=None, help="Explicit path to engine binary")
    srv.add_argument("--vision-bin", default=None, help="Explicit path to vision encoder binary")
    srv.add_argument("--dry-run", action="store_true", help="Print resolved JSON config and exit")
    srv.set_defaults(func=_cmd_serve)

    pk = sub.add_parser("pack", help="Generate portable think-infer.json manifest and compact draft vocab")
    pk.add_argument("pack_dir", help="Model pack directory")
    pk.add_argument("--vocab-preset", default="zh-en-fast", choices=["zh-en-fast", "zh-en-full", "cjk-en", "en"])
    pk.add_argument("--ple-gguf", default=None, help="Optional path to PLE GGUF shard")
    pk.add_argument("--mmproj", default=None, help="Optional path to vision mmproj GGUF")
    pk.add_argument("--model-name", default=None, help="Model display ID for /v1/models")
    pk.set_defaults(func=_cmd_pack)

    vc = sub.add_parser("vocab", help="Build an L2-sorted compact draft vocabulary from any GGUF")
    vc.add_argument("--gguf", required=True, help="Source GGUF file containing tokenizer metadata")
    vc.add_argument("--out", required=True, help="Output int32 .bin path")
    vc.add_argument("--preset", default="zh-en-fast", choices=["zh-en-fast", "zh-en-full", "cjk-en", "en"])
    vc.add_argument("--base", default=None, help="Optional base EN/code draft_vocab_en.bin")
    vc.add_argument("--han-limit", type=int, default=20000, help="Top-N frequent Han tokens for zh-en-fast")
    vc.add_argument("--add", default="", help="Extra scripts comma-separated: han,kana,hangul,cyrillic,arabic")
    vc.set_defaults(func=_cmd_vocab)

    bn = sub.add_parser("bench", help="Run standardized 4-prompt speed benchmark against a live server")
    bn.add_argument("--url", default="http://127.0.0.1:18096", help="Server base URL")
    bn.add_argument("--model", default=None, help="Model ID (default: auto from /v1/models)")
    bn.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    bn.add_argument("--temperature", type=float, default=0.0)
    bn.add_argument("--json", action="store_true", help="Emit raw JSON instead of Markdown")
    bn.set_defaults(func=_cmd_bench)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
