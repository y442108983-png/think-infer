"""Reproducible 4-prompt benchmark suite for Think-Infer."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from typing import Any

DEFAULT_LONG_DOC = (
    "以下是关于混合专家模型（MoE）在消费级小显存 GPU 上进行异构推理优化的技术背景文档。"
    "在 6-8 GB 笔记本 GPU 上，PCIe 带宽通常远低于显存带宽，而多核 CPU 与系统内存可以协同承担冷专家计算。"
    "结合热专家显存缓存、页锁定冷专家内存、异步自适应换入以及零显存索引草稿头（Indexed Draft Head）投机解码，"
    "能够大幅降低每 Token 生成延迟。请仔细阅读以下编号记录并总结核心要点：\n"
) + "".join(
    f"[记录 {i:03d}] 层 {i % 40} 专家路由统计显示热专家命中率随显存槽位增加呈对数上升，"
    f"采用 Q4_0 动态扩容 KV 缓存与零显存索引草稿头可同时节省显存并提升吞吐。\n"
    for i in range(1, 30)
)

DEFAULT_SUITE: list[tuple[str, str, int]] = [
    ("p1_cold", "请用简洁的中文分三点说明为什么 MoE 大模型适合在 6GB 显存笔记本上用 GPU+CPU 混合推理。", 120),
    ("p2_short", "请用 Python 写一个支持 LRU 淘汰策略的线程安全缓存类，并简要说明时间复杂度。", 200),
    ("p3_long", DEFAULT_LONG_DOC + "\n请用三句话总结上述文档的核心架构结论。", 200),
    ("p4_warm", "请解释 CUDA Graph 捕获如何减少 LLM Decode 阶段的内核发射开销，分点简述。", 200),
]


def query_gpu_snapshot() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.used,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "N/A"


def run_benchmark(
    base_url: str = "http://127.0.0.1:18096",
    *,
    model: str | None = None,
    effort: str = "low",
    temperature: float = 0.0,
) -> dict[str, Any]:
    url_root = base_url.rstrip("/")
    if not model:
        try:
            with urllib.request.urlopen(f"{url_root}/v1/models", timeout=5) as r:
                d = json.loads(r.read().decode())
                items = d.get("data", [])
                model = items[0]["id"] if items else "default"
        except Exception:
            model = "default"

    results: list[dict[str, Any]] = []
    for name, prompt, max_tok in DEFAULT_SUITE:
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tok,
                "temperature": temperature,
                "reasoning_effort": effort,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url_root}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode("utf-8"))
        wall = time.perf_counter() - t0
        tim = resp.get("timings", {})
        usg = resp.get("usage", {})
        ptok = int(usg.get("prompt_tokens", tim.get("prompt_n", 0)) or 0)
        gtok = int(usg.get("completion_tokens", tim.get("predicted_n", 0)) or 0)
        ptps = float(tim.get("prompt_per_second", 0.0) or 0.0)
        gtps = float(tim.get("predicted_per_second", gtok / max(wall, 1e-6)) or 0.0)
        mtp_acc = int(tim.get("draft_n_accepted", tim.get("draft_accepted", 0)) or 0)
        mtp_tot = int(tim.get("draft_n", tim.get("draft_proposed", tim.get("draft_total", 0))) or 0)
        results.append(
            {
                "name": name,
                "wall_s": round(wall, 2),
                "prompt_tokens": ptok,
                "gen_tokens": gtok,
                "prefill_tps": round(ptps, 1),
                "decode_tps": round(gtps, 2),
                "mtp_accepted": mtp_acc,
                "mtp_total": mtp_tot,
            }
        )

    warm_speeds = [r["decode_tps"] for r in results[1:]]
    warm_avg = round(sum(warm_speeds) / max(1, len(warm_speeds)), 2)
    peak_decode = round(max(r["decode_tps"] for r in results), 2)
    long_prefill = results[2]["prefill_tps"] if len(results) > 2 else 0.0

    return {
        "model": model,
        "base_url": url_root,
        "gpu": query_gpu_snapshot(),
        "warm_avg_decode_tps": warm_avg,
        "peak_decode_tps": peak_decode,
        "long_prefill_tps": long_prefill,
        "cases": results,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"### Think-Infer Benchmark Report (`{report['model']}`)",
        f"- **GPU**: {report['gpu']}",
        f"- **Warm Avg Decode**: **{report['warm_avg_decode_tps']:.2f} tok/s** (Peak: **{report['peak_decode_tps']:.2f} tok/s**)",
        f"- **Long Context Prefill**: **{report['long_prefill_tps']:.1f} tok/s**",
        "",
        "| Case | Prompt Tok | Gen Tok | Prefill (tok/s) | Decode (tok/s) | Wall (s) | MTP Accept |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in report["cases"]:
        mtp_str = f"{r['mtp_accepted']}/{r['mtp_total']} ({100*r['mtp_accepted']/r['mtp_total']:.1f}%)" if r["mtp_total"] else "-"
        lines.append(
            f"| `{r['name']}` | {r['prompt_tokens']} | {r['gen_tokens']} | "
            f"{r['prefill_tps']:.1f} | **{r['decode_tps']:.2f}** | {r['wall_s']:.2f} | {mtp_str} |"
        )
    return "\n".join(lines)
