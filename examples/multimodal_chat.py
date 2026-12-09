#!/usr/bin/env python3
"""Minimal multimodal & text client example for Think-Infer (OpenAI-compatible API)."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import urllib.request
from pathlib import Path


def encode_image(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Query a running Think-Infer server (text or image + text)")
    ap.add_argument("prompt", help="User prompt")
    ap.add_argument("--image", type=Path, default=None, help="Optional image file path")
    ap.add_argument("--url", default="http://127.0.0.1:18096/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-iq2_xs")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    args = ap.parse_args()

    if args.image:
        content: object = [
            {"type": "image_url", "image_url": {"url": encode_image(args.image)}},
            {"type": "text", "text": args.prompt},
        ]
    else:
        content = args.prompt

    payload = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens,
            "temperature": 0.2,
            "reasoning_effort": args.effort,
        }
    ).encode("utf-8")

    req = urllib.request.Request(args.url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))

    msg = data["choices"][0]["message"]
    if msg.get("reasoning_content"):
        print("[Thinking]\n" + msg["reasoning_content"] + "\n")
    print("[Answer]\n" + (msg.get("content") or ""))
    tim = data.get("timings", {})
    if tim:
        print(
            f"\n[Metrics] prefill={tim.get('prompt_per_second', 0):.1f} tok/s | "
            f"decode={tim.get('predicted_per_second', 0):.2f} tok/s"
        )


if __name__ == "__main__":
    main()
