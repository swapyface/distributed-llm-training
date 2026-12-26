# Distributed LLM Training Framework

An experimental PyTorch project for studying decoder-only language model training, distributed execution, memory optimization, and reproducible benchmarks.

**Status: v0.1 single-process CPU baseline.** Distributed execution and GPU optimization are planned, not implemented. This is a small synthetic experiment, not a pretrained LLM or production training stack.

## Quick start

Python 3.11 or 3.12; CPU only for v0.1. No external dataset, model or paid API is required.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
llm-train --steps 100 --output results/cpu-baseline.json
```

## Baseline design

UTF-8 text is encoded as bytes (256 tokens). Independent seeded batch generators sample shifted input/target windows from separate synthetic train and validation templates. The decoder implements learned token and position embeddings, pre-norm residual blocks, explicit masked multi-head self-attention, GELU MLPs, and a vocabulary projection. Training uses FP32 cross-entropy and AdamW.

Validation compares the same independently sampled held-out windows before and after training. The baseline reports loss, token throughput, parameter count, workload hashes and execution environment. See [benchmark methodology](docs/benchmarking.md).

## Measured CPU baseline

The committed [reference report](benchmarks/cpu-baseline.json) records a 100-step local CPU experiment using 134,912 parameters, batch size 8, context length 32, seed 7 and one PyTorch thread.

| Metric | Observed |
| --- | ---: |
| Initial held-out loss | 5.5791 |
| Final held-out loss | 1.6040 |
| Training tokens | 25,600 |
| Training throughput | 38,778 tokens/s |

These results measure a tiny repetitive synthetic corpus on one machine; they do not establish natural-language quality, distributed scaling, or production throughput. Timing varies across machines. No GPU results are claimed.

## Roadmap

| Milestone | Scope |
| --- | --- |
| v0.1 | Implemented: Transformer, byte tokenizer, data pipeline, single-process baseline |
| v0.2 | Distributed data parallelism and gradient synchronization |
| v0.3 | Mixed precision, gradient accumulation and learning-rate scheduling |
| v0.4 | Fully sharded data parallelism and memory optimization |
| v0.5 | Tensor parallelism and activation checkpointing |
| v0.6 | Distributed checkpointing and training recovery |
| v1.0 | Reproducible benchmarks, profiling, CI, Docker and documentation |

## License

Apache License 2.0. See LICENSE.
