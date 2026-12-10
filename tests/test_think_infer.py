"""Unit tests for Think-Infer hardware auto-tuner, draft vocab builder, and CLI."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from array import array
from pathlib import Path

from think_infer.bench import format_markdown_report
from think_infer.cli import build_parser, build_serve_config
from think_infer.hw import GPUInfo, HardwareProfile, build_tuning_plan, parse_context_length
from think_infer.vocab import build_draft_vocab


def _make_tiny_gguf(path: Path, tokens: list[str]) -> None:
    """Write a minimal valid GGUF v3 file containing tokenizer.ggml.tokens."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    key = b"tokenizer.ggml.tokens"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 9)  # ARRAY
    buf += struct.pack("<IQ", 8, len(tokens))  # STRING array
    for t in tokens:
        tb = t.encode("utf-8")
        buf += struct.pack("<Q", len(tb)) + tb
    path.write_bytes(buf)


class TestHardwareAutoTuner(unittest.TestCase):
    def test_compact_6gb_profile(self) -> None:
        hw = HardwareProfile(
            gpus=[GPUInfo(index=0, name="RTX 3060 Laptop", total_mib=6144, free_mib=5790, temp_c=60, compute_cap="8.6")],
            physical_cores=8,
            logical_cores=16,
            cpu_model="Ryzen 7 5800H",
            cpu_isa=["avx2", "fma"],
            ram_total_mib=14336,
            ram_avail_mib=8192,
        )
        plan = build_tuning_plan(hw, has_draft_vocab=True)
        self.assertEqual(plan.tier_name, "compact-6gb")
        self.assertEqual(plan.kv_format, "int8")
        self.assertTrue(plan.kv_grow)
        self.assertEqual(plan.lookup_max_t, 0)
        self.assertEqual(plan.mtp_q4, "proj")
        self.assertTrue(plan.indexed_draft_head)
        self.assertTrue(plan.adapt_async)
        self.assertTrue(plan.hc_q8)
        self.assertEqual(plan.env_overrides["STRATA_LOOKAHEAD"], "0")
        self.assertEqual(plan.env_overrides["STRATA_ADAPT_NOWAIT"], "1")
        self.assertEqual(plan.env_overrides["STRATA_SPEC_COST"], "1")
        self.assertEqual(plan.env_overrides["STRATA_PF_FUSE_COMBINE_WRITE"], "1")
        self.assertEqual(plan.env_overrides["STRATA_PF_FUSE_INJECT"], "1")
        self.assertEqual(plan.env_overrides["STRATA_GDN_NORM_WARP"], "1")
        self.assertEqual(plan.env_overrides["STRATA_SELECT_TC_V2"], "1")
        self.assertEqual(plan.env_overrides["OPEN_INFER_INDEXED_HEAD"], "1")
        self.assertEqual(plan.env_overrides["OPEN_INFER_PF_IQ_DOWN"], "1")
        self.assertEqual(plan.env_overrides["OPEN_INFER_CPU_IQ_DOWN"], "1")
        self.assertEqual(plan.env_overrides["OPEN_INFER_NO_ROPE_TABLE"], "1")
        self.assertEqual(plan.env_overrides["OPEN_INFER_PLE_DEDUP"], "1")
        self.assertEqual(plan.env_overrides["STRATA_PREFILL_CPU_SHARE"], "auto")
        self.assertEqual(plan.env_overrides["STRATA_PREFILL_CPU_SHARE_MAX"], "2560")
        self.assertEqual(plan.env_overrides["STRATA_PREFILL_RING"], "192")
        self.assertEqual(plan.env_overrides["STRATA_RESIDENT_HEADROOM_GIB"], "1.5")
        self.assertEqual(plan.spec_k, 4)
        self.assertAlmostEqual(plan.spec_min_p, 0.18)
        self.assertAlmostEqual(plan.pcie_frac or 0.0, 0.08)
        if hw.os_name.lower() == "linux":
            self.assertEqual(plan.ple_inflight, 512)
            self.assertEqual(plan.env_overrides["OPEN_INFER_IO_URING"], "1")
            self.assertEqual(plan.max_context, 1_048_576)
            self.assertEqual(plan.kv_resident, 8192)
            self.assertEqual(plan.rope_scaling, "yarn")
            self.assertAlmostEqual(plan.rope_scale or 0.0, 4.0)
            self.assertEqual(plan.yarn_orig_ctx, 262_144)

    def test_parse_context_length_and_1m_override(self) -> None:
        self.assertEqual(parse_context_length("1m"), 1_048_576)
        self.assertEqual(parse_context_length("256K"), 262_144)
        self.assertEqual(parse_context_length("8192"), 8192)
        self.assertIsNone(parse_context_length(None))
        with self.assertRaises(ValueError):
            parse_context_length("0")
        with self.assertRaises(ValueError):
            parse_context_length("abc")
        hw = HardwareProfile(
            gpus=[GPUInfo(index=0, name="RTX 4090", total_mib=24576, free_mib=22000, compute_cap="8.9")],
            physical_cores=16,
            logical_cores=32,
            cpu_model="Test CPU",
            cpu_isa=["avx2"],
            ram_total_mib=65536,
            ram_avail_mib=48000,
        )
        p256 = build_tuning_plan(hw, ctx="256k")
        self.assertEqual(p256.max_context, 262_144)
        self.assertIsNone(p256.rope_scaling)
        self.assertEqual(p256.kv_resident, 32768)
        p1m = build_tuning_plan(hw, ctx="1m")
        self.assertEqual(p1m.max_context, 1_048_576)
        self.assertEqual(p1m.rope_scaling, "yarn")
        self.assertAlmostEqual(p1m.rope_scale or 0.0, 4.0)
        self.assertEqual(p1m.yarn_orig_ctx, 262_144)

    def test_cool_mode_caps_workers(self) -> None:
        hw = HardwareProfile(
            gpus=[GPUInfo(index=0, name="RTX 3060 Laptop", total_mib=6144, free_mib=5790, compute_cap="8.6")],
            physical_cores=8,
            logical_cores=16,
            cpu_model="Ryzen 7 5800H",
            cpu_isa=["avx2"],
            ram_total_mib=16384,
            ram_avail_mib=10240,
        )
        plan = build_tuning_plan(hw, cool_mode=True)
        self.assertEqual(plan.pool_workers, 5)

    def test_low_ram_disables_resident(self) -> None:
        hw = HardwareProfile(
            gpus=[GPUInfo(index=0, name="RTX 3060", total_mib=6144, free_mib=5790, compute_cap="8.6")],
            physical_cores=6,
            logical_cores=12,
            cpu_model="Test CPU",
            cpu_isa=["avx2"],
            ram_total_mib=8192,
            ram_avail_mib=4096,
        )
        plan = build_tuning_plan(hw)
        self.assertFalse(plan.resident_experts)
        self.assertFalse(plan.adapt_async)


class TestDraftVocabBuilder(unittest.TestCase):
    def test_build_sorted_zh_en_vocab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "mini.gguf"
            out = Path(td) / "vocab.bin"
            tokens = ["<pad>", "hello", "world", "def", "你", "好", "，", "の", "한", "中", "文"]
            _make_tiny_gguf(gguf, tokens)
            res = build_draft_vocab(gguf, out, preset="zh-en-fast", han_limit=3)
            ids = list(array("i", out.read_bytes()))
            # Strictly sorted ascending for L2 locality
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(res["n_vocab"], len(tokens))
            # Contains ASCII + Han + CJK punct
            self.assertIn(1, ids)  # hello
            self.assertIn(4, ids)  # 你
            self.assertIn(6, ids)  # ，


class TestCLIAndServeConfig(unittest.TestCase):
    def test_serve_config_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "model-trunk40.gguf").write_bytes(b"GGUF")
            (p / "pack-trunk40" / "tokenizer").mkdir(parents=True)
            (p / "expert-profile-strp.bin").write_bytes(b"STRP")
            (p / "mtp-rt-q2_0").mkdir()
            (p / "mtp-rt-q2_0" / "draft_vocab_zh_en_fast.bin").write_bytes(array("i", [0, 1, 2, 3]).tobytes())
            eng = p / "strata"
            eng.write_bytes(b"")

            cfg, env, _ = build_serve_config(p, engine_bin=eng, vision_bin=None, indexed_head=True, ctx="1m", turbo="balanced")
            self.assertIn("--kv-grow", cfg["args"])
            self.assertIn("--kv-resident", cfg["args"])
            self.assertIn("--conversation-cache-min-tokens", cfg["args"])
            self.assertIn("256", cfg["args"])
            self.assertIn("--rope-scaling", cfg["args"])
            self.assertIn("yarn", cfg["args"])
            self.assertIn("1048576", cfg["args"])
            self.assertIn("--mtp-draft-vocab", cfg["args"])
            self.assertIn("--mtp-q4", cfg["args"])
            self.assertIn("--expert-profile-save", cfg["args"])
            self.assertIn("--expert-profile-save-every", cfg["args"])
            self.assertEqual(env["OPEN_INFER_INDEXED_HEAD"], "1")
            self.assertEqual(env["OPEN_INFER_CPU_IQ_DOWN"], "1")
            self.assertEqual(env["OPEN_INFER_NO_ROPE_TABLE"], "1")
            self.assertEqual(env["STRATA_ROUTE_RESIDENT"], "0.60")
            self.assertEqual(env["STRATA_ROUTE_RESIDENT_RANKS"], "5-7")
            self.assertEqual(env["STRATA_ROUTE_RESIDENT_MTP"], "1")

            # Verify --turbo max enables aligned MTP route prior and learned-profile auto-load
            learned = p / ".think-infer-home" / "learned-profile.bin"
            learned.parent.mkdir(parents=True)
            learned.write_bytes(b"STRP_LEARNED")
            vis = p / "strata-vision"
            vis.write_bytes(b"")
            (p / "mmproj-BF16.gguf").write_bytes(b"GGUF")
            cfg_max, env_max, _ = build_serve_config(
                p, engine_bin=eng, vision_bin=vis, vision_gpu=True, indexed_head=True, ctx="1m", turbo="max"
            )
            self.assertEqual(env_max["STRATA_ROUTE_PRIOR"], "0.60")
            self.assertEqual(env_max["STRATA_ROUTE_PRIOR_MTP"], "1")
            self.assertTrue(cfg_max["vision"]["gpu"])
            self.assertEqual(cfg_max["vision"]["elastic_mib"], 1200)
            vidx = cfg_max["args"].index("--vram-reserve-mib")
            self.assertEqual(cfg_max["args"][vidx + 1], "1280")
            pidx = cfg_max["args"].index("--expert-profile")
            self.assertEqual(Path(cfg_max["args"][pidx + 1]), learned.resolve())

            # Opt-out of profile persistence
            cfg_nosave, _, _ = build_serve_config(
                p, engine_bin=eng, vision_bin=None, save_profile=False
            )
            self.assertNotIn("--expert-profile-save", cfg_nosave["args"])

    def test_parser_subcommands(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["doctor", "--cool", "--ctx", "1m", "--turbo", "--vision-gpu"])
        self.assertEqual(ns.command, "doctor")
        self.assertTrue(ns.cool)
        self.assertTrue(ns.vision_gpu)
        self.assertEqual(ns.ctx, 1_048_576)
        self.assertEqual(ns.turbo, "balanced")
        srv = parser.parse_args(["serve", "/tmp/pack", "--ctx", "512k", "--pcie-frac", "0.08", "--turbo", "max", "--vision-gpu", "--no-profile-save"])
        self.assertEqual(srv.ctx, 524_288)
        self.assertAlmostEqual(srv.pcie_frac, 0.08)
        self.assertEqual(srv.turbo, "max")
        self.assertTrue(srv.vision_gpu)
        self.assertTrue(srv.no_profile_save)

    def test_bench_report_formats_mtp_accept(self) -> None:
        md = format_markdown_report({
            "model": "qwen4-test",
            "gpu": "RTX 3060",
            "warm_avg_decode_tps": 100.0,
            "peak_decode_tps": 120.0,
            "long_prefill_tps": 1100.0,
            "cases": [{
                "name": "p2_short",
                "prompt_tokens": 45,
                "gen_tokens": 200,
                "prefill_tps": 180.0,
                "decode_tps": 100.0,
                "wall_s": 2.2,
                "mtp_accepted": 80,
                "mtp_total": 100,
            }],
        })
        self.assertIn("80/100 (80.0%)", md)


if __name__ == "__main__":
    unittest.main()
