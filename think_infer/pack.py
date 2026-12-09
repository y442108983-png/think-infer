"""Model pack manifest discovery and automated preparation helpers for Think-Infer."""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

from .vocab import build_draft_vocab


def find_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_nvidia_lib_dirs(engine_bin: Path | None = None) -> list[str]:
    """Discover CUDA 12+ & cuBLAS shared library directories without hardcoded machine paths."""
    dirs: list[str] = []
    candidates: list[Path] = []

    # 1. Explicit env override
    for env_key in ("OPEN_INFER_CUDA_LIB", "CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val)
            candidates.extend([p, p / "lib64", p / "lib"])

    # 2. Local build lib directory or build-time CMakeCache CUDA_CUDART path (guarantees matching CUDA minor version)
    if engine_bin is not None:
        bdir = engine_bin.parent
        candidates.extend([bdir / "lib", bdir / "lib64"])
        cache = bdir / "CMakeCache.txt"
        if cache.is_file():
            try:
                for line in cache.read_text(errors="ignore").splitlines():
                    if line.startswith("CUDA_CUDART:FILEPATH="):
                        cpath = Path(line.split("=", 1)[1].strip()).parent
                        candidates.append(cpath)
                        break
            except OSError:
                pass

    # 3. Standard system CUDA 12+ locations (prefer newest minor version)
    for base in ("/usr/local/cuda-12.8/lib64", "/usr/local/cuda-12.6/lib64", "/usr/local/cuda-12/lib64", "/usr/local/cuda/lib64"):
        candidates.append(Path(base))

    # 4. Installed Python nvidia-cublas / nvidia-cuda-runtime wheels as fallback
    for sp in sys.path:
        if not sp:
            continue
        nv = Path(sp) / "nvidia"
        if nv.is_dir():
            for sub in ("cublas/lib", "cuda_runtime/lib", "cuda_nvrtc/lib"):
                candidates.append(nv / sub)

    seen: set[str] = set()
    for c in candidates:
        if c.is_dir():
            s = str(c.resolve())
            has_cu12 = any(c.glob("libcublas*.so.12*")) or any(c.glob("libcudart*.so.12*"))
            if s not in seen and has_cu12:
                seen.add(s)
                dirs.append(s)
    return dirs


def find_engine_binary(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() else None
    env_bin = os.environ.get("OPEN_INFER_ENGINE_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()

    root = find_repo_root()
    candidates = [
        root / "build" / "strata",
        root / "build-cuda" / "strata",
        root / "bin" / "think-infer-engine",
        root / "bin" / "strata",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    which = shutil.which("think-infer-engine") or shutil.which("strata")
    return Path(which).resolve() if which else None


def find_vision_binary(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() else None
    env_bin = os.environ.get("OPEN_INFER_VISION_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()

    root = find_repo_root()
    candidates = [
        root / "build-vision" / "bin" / "strata-vision",
        root / "build" / "bin" / "strata-vision",
        root / "bin" / "think-infer-vision",
        root / "bin" / "strata-vision",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    which = shutil.which("think-infer-vision") or shutil.which("strata-vision")
    return Path(which).resolve() if which else None


def inspect_pack_dir(pack_dir: Path) -> dict[str, Any]:
    """Auto-discover trunk GGUF, pack folder, expert profile, MTP runtime, draft vocab, PLE shard, and mmproj."""
    p = pack_dir.expanduser().resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"Pack directory does not exist: {p}")

    manifest_path = p / "think-infer.json"
    if not manifest_path.is_file() and (p / "open-infer.json").is_file():
        manifest_path = p / "open-infer.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    def resolve_opt(key: str, patterns: list[str], *, expect_dir: bool = False) -> Path | None:
        if key in manifest and manifest[key]:
            cand = Path(manifest[key])
            if not cand.is_absolute():
                cand = (p / cand).resolve()
            if (cand.is_dir() if expect_dir else cand.is_file()):
                return cand
        for pat in patterns:
            try:
                matches = sorted(p.glob(pat))
            except OSError:
                continue
            for m in matches:
                try:
                    if expect_dir and m.is_dir():
                        return m.resolve()
                    if not expect_dir and m.is_file():
                        return m.resolve()
                except OSError:
                    continue
        return None

    trunk = resolve_opt("trunk_gguf", ["*trunk*.gguf", "*.gguf"])
    pack_sub = resolve_opt("pack_dir", ["pack-trunk*", "pack*"], expect_dir=True)
    profile = resolve_opt("expert_profile", ["expert-profile-strp.bin", "expert-profile*.bin", "*.strp"])
    mtp_dir = resolve_opt("mtp_dir", ["mtp-rt-q2_0", "mtp-rt-*", "mtp*"], expect_dir=True)
    mmproj = resolve_opt("mmproj", ["*mmproj*.gguf"])
    if not mmproj and p.parent.is_dir():
        try:
            for sib in sorted(p.parent.iterdir()):
                if sib.is_dir() and sib != p:
                    for cand in sorted(sib.glob("*mmproj*.gguf")):
                        if cand.is_file():
                            mmproj = cand.resolve()
                            break
                if mmproj:
                    break
        except OSError:
            pass
    ple_gguf = resolve_opt("ple_gguf", ["*00002-of-*.gguf", "*ple*.gguf"])

    # Also read legacy strata-*.json if present to recover ple_gguf / mmproj / arch / model_name
    legacy_cfg: dict[str, Any] = {}
    for j in sorted(p.glob("strata-*.json")):
        try:
            legacy_cfg = json.loads(j.read_text(encoding="utf-8"))
            break
        except Exception:
            pass

    if not ple_gguf and "args" in legacy_cfg:
        largs = legacy_cfg["args"]
        for i, a in enumerate(largs):
            if a == "--ple-gguf" and i + 1 < len(largs) and Path(largs[i + 1]).is_file():
                ple_gguf = Path(largs[i + 1]).resolve()
                break
    if not mmproj and isinstance(legacy_cfg.get("vision"), dict):
        mp = legacy_cfg["vision"].get("mmproj")
        if mp and Path(mp).is_file():
            mmproj = Path(mp).resolve()

    draft_vocab = resolve_opt("draft_vocab", ["draft_vocab*.bin"])
    if not draft_vocab and mtp_dir:
        for pat in ("draft_vocab_zh_en_fast.bin", "draft_vocab.bin", "draft_vocab*.bin"):
            hits = sorted(mtp_dir.glob(pat))
            if hits:
                draft_vocab = hits[0].resolve()
                break

    tokenizer_dir = None
    if pack_sub and (pack_sub / "tokenizer").is_dir():
        tokenizer_dir = (pack_sub / "tokenizer").resolve()

    return {
        "pack_root": p,
        "arch": manifest.get("arch") or legacy_cfg.get("arch") or "qwen4exp_q4_lite",
        "model_name": manifest.get("model_name") or legacy_cfg.get("model_name") or p.name,
        "trunk_gguf": trunk,
        "pack_dir": pack_sub,
        "tokenizer_dir": tokenizer_dir,
        "expert_profile": profile,
        "mtp_dir": mtp_dir,
        "draft_vocab": draft_vocab,
        "ple_gguf": ple_gguf,
        "mmproj": mmproj,
    }


def extract_strp_profile(strata_file: Path, out_profile: Path) -> int:
    """Extract calibrated STRP hot-expert ranking binary from a .strata file."""
    data = strata_file.read_bytes()
    idx = data.find(b"STRP")
    if idx < 0:
        raise ValueError(f"No STRP expert profile header found inside {strata_file}")
    # STRP header: 4B magic + 4B version + 4B n_layers + 4B n_experts + 4B n_pairs (+ 4B pad/flags)
    header = data[idx : idx + 24]
    magic, version, n_layers, n_experts = struct.unpack("<4sIII", header[:16])
    n_pairs = n_layers * n_experts
    # Each ranked pair is (uint32 layer, uint32 expert) = 8 bytes, after 16-byte header
    expected_len = 16 + n_pairs * 8
    blob = data[idx : idx + expected_len]
    out_profile.parent.mkdir(parents=True, exist_ok=True)
    out_profile.write_bytes(blob)
    return n_pairs


def init_pack_manifest(
    pack_dir: Path,
    *,
    vocab_preset: str = "zh-en-fast",
    ple_gguf: Path | None = None,
    mmproj: Path | None = None,
    model_name: str | None = None,
) -> Path:
    """Generate a portable `think-infer.json` manifest and compact CJK+EN draft vocab for a pack directory."""
    info = inspect_pack_dir(pack_dir)
    p = info["pack_root"]
    if ple_gguf:
        info["ple_gguf"] = ple_gguf.expanduser().resolve()
    if mmproj:
        info["mmproj"] = mmproj.expanduser().resolve()

    if info["trunk_gguf"] and info["mtp_dir"] and not info["draft_vocab"]:
        base_en = find_repo_root() / "runtime" / "data" / "draft_vocab_en.bin"
        out_vocab = info["mtp_dir"] / f"draft_vocab_{vocab_preset.replace('-', '_')}.bin"
        res = build_draft_vocab(
            info["trunk_gguf"],
            out_vocab,
            preset=vocab_preset,
            base_vocab=base_en if base_en.is_file() else None,
        )
        info["draft_vocab"] = Path(str(res["out_path"]))

    def rel_or_abs(val: Path | None) -> str | None:
        if val is None:
            return None
        try:
            return str(val.relative_to(p))
        except ValueError:
            return str(val)

    manifest = {
        "schema": "think-infer/pack-v1",
        "arch": info["arch"],
        "model_name": model_name or info["model_name"],
        "trunk_gguf": rel_or_abs(info["trunk_gguf"]),
        "pack_dir": rel_or_abs(info["pack_dir"]),
        "expert_profile": rel_or_abs(info["expert_profile"]),
        "mtp_dir": rel_or_abs(info["mtp_dir"]),
        "draft_vocab": rel_or_abs(info["draft_vocab"]),
        "ple_gguf": rel_or_abs(info["ple_gguf"]),
        "mmproj": rel_or_abs(info["mmproj"]),
    }
    manifest_path = p / "think-infer.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path
