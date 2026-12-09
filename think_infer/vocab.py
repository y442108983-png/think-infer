"""Compact, L2-sorted draft vocabulary builder for Think-Infer's Zero-VRAM Indexed Draft Head."""

from __future__ import annotations

import struct
import sys
from array import array
from pathlib import Path
from typing import Iterable

SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "han": [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)],
    "kana": [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
    "hangul": [(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
    "cjk_punct": [(0x3000, 0x303F), (0xFF00, 0xFF65), (0xFFA0, 0xFFEF)],
    "cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
}


def _has_range(text: str, ranges: list[tuple[int, int]]) -> bool:
    for ch in text:
        cp = ord(ch)
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return True
    return False


def _read_gguf_tokens(gguf_path: Path) -> list[bytes]:
    """Read tokenizer.ggml.tokens directly from a GGUF file without external dependencies."""
    # GGUF value type codes
    UINT8, INT8, UINT16, INT16, UINT32, INT32 = 0, 1, 2, 3, 4, 5
    FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = 6, 7, 8, 9, 10, 11, 12
    SCALAR_SIZES = {
        UINT8: 1, INT8: 1, UINT16: 2, INT16: 2, UINT32: 4, INT32: 4,
        FLOAT32: 4, BOOL: 1, UINT64: 8, INT64: 8, FLOAT64: 8,
    }

    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path} is not a valid GGUF file (magic={magic!r})")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version < 2:
            raise ValueError(f"Unsupported GGUF version {version}")

        def read_str() -> bytes:
            (ln,) = struct.unpack("<Q", f.read(8))
            return f.read(ln)

        def skip_val(vtype: int) -> None:
            if vtype in SCALAR_SIZES:
                f.seek(SCALAR_SIZES[vtype], 1)
            elif vtype == STRING:
                (ln,) = struct.unpack("<Q", f.read(8))
                f.seek(ln, 1)
            elif vtype == ARRAY:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in SCALAR_SIZES:
                    f.seek(SCALAR_SIZES[atype] * alen, 1)
                else:
                    for _ in range(alen):
                        skip_val(atype)
            else:
                raise ValueError(f"Unknown GGUF metadata type {vtype}")

        for _ in range(n_kv):
            key = read_str().decode("utf-8", errors="replace")
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens" and vtype == ARRAY:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype != STRING:
                    raise ValueError("tokenizer.ggml.tokens is not a STRING array")
                return [read_str() for _ in range(alen)]
            skip_val(vtype)
    raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")


def build_draft_vocab(
    gguf_path: Path,
    out_path: Path,
    *,
    preset: str = "zh-en-fast",
    base_vocab: Path | None = None,
    han_limit: int = 20000,
    extra_scripts: Iterable[str] = (),
) -> dict[str, int | float | str]:
    """Generate a sorted int32 draft vocabulary file optimized for Zero-VRAM Indexed Draft Head.

    Presets:
      - `zh-en-fast`: EN/code + top 20,000 BPE Han tokens + CJK punct (~60K tokens, ~4.1x faster draft head)
      - `zh-en-full`: EN/code + all Han tokens + CJK punct (~96K tokens, ~2.6x faster draft head)
      - `cjk-en`:     EN/code + all Han/Kana/Hangul/CJK punct (~106K tokens)
      - `en`:         ASCII/Latin/code/special tokens (~40K tokens, ~6x faster draft head)
    """
    tokens = _read_gguf_tokens(gguf_path)
    n_vocab = len(tokens)
    selected: set[int] = set()

    if base_vocab and base_vocab.is_file():
        selected.update(i for i in array("i", base_vocab.read_bytes()) if 0 <= i < n_vocab)
    else:
        # Pure-GGUF fallback: pick ASCII/code/special tokens and lowest-ID BPE merges (most frequent)
        for i, raw in enumerate(tokens):
            if i < 2048:
                selected.add(i)
                continue
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if all(ord(c) < 0x0250 for c in s):
                selected.add(i)

    # Trim ASCII-heavy base to ~40K if built from scratch
    if not base_vocab and len(selected) > 42000:
        selected = set(sorted(selected)[:42000])

    han_ids: list[int] = []
    other_ids: dict[str, list[int]] = {k: [] for k in SCRIPT_RANGES if k != "han"}

    for i, raw in enumerate(tokens):
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if _has_range(s, SCRIPT_RANGES["han"]):
            han_ids.append(i)
        else:
            for name, ranges in SCRIPT_RANGES.items():
                if name != "han" and _has_range(s, ranges):
                    other_ids[name].append(i)

    if preset == "zh-en-fast":
        # Lower BPE token IDs correspond to higher training merge frequency
        selected.update(han_ids[:han_limit])
        selected.update(other_ids["cjk_punct"])
    elif preset == "zh-en-full":
        selected.update(han_ids)
        selected.update(other_ids["cjk_punct"])
    elif preset == "cjk-en":
        selected.update(han_ids)
        selected.update(other_ids["kana"])
        selected.update(other_ids["hangul"])
        selected.update(other_ids["cjk_punct"])
    elif preset == "en":
        pass
    else:
        raise ValueError(f"Unknown draft vocab preset: {preset}")

    for sc in extra_scripts:
        if sc == "han":
            selected.update(han_ids)
        elif sc in other_ids:
            selected.update(other_ids[sc])
        else:
            raise ValueError(f"Unknown script name: {sc}")

    # Strictly ascending sort maximizes GPU L2 cache spatial locality for indexed row loads
    ordered = sorted(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(array("i", ordered).tobytes())
    return {
        "preset": preset,
        "n_vocab": n_vocab,
        "n_selected": len(ordered),
        "ratio": round(len(ordered) / max(1, n_vocab), 4),
        "index_kib": round(len(ordered) * 4 / 1024.0, 1),
        "out_path": str(out_path),
    }
