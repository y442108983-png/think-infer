# Contributing to Think-Infer

Thank you for your interest in contributing to **Think-Infer**!

## Development Setup

```bash
# 1. Build the CUDA engine from source
./scripts/build.sh --arch 86

# 2. Install the Python CLI in editable mode
pip install -e .

# 3. Verify your hardware profile and tests
think-infer doctor
python3 -m unittest discover -s tests -v
```

## Benchmark Discipline

Performance PRs should include reproducible before/after numbers from `think-infer bench` on the exact same model pack and prompts, reporting:

1. Warm average decode (`tok/s`) and peak decode (`tok/s`)
2. Long-context prefill (`tok/s`)
3. GPU VRAM footprint & temperature
4. Quality / parity check (greedy output match or KL divergence vs reference)

## Licensing & Attribution

Think-Infer is released under the **MIT License** (see [LICENSE](LICENSE)) and builds upon the upstream Strata inference engine (MIT). Please preserve all upstream copyright notices and keep third-party attributions in [NOTICE](NOTICE) and `notices/` up to date.
