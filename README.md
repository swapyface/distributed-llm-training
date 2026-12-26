# Distributed LLM Training Framework

An experimental PyTorch project for studying decoder-only language model training, distributed execution, memory optimization, and reproducible benchmarks.

**Status: v0.2 single-node CPU data-parallel training.** GPU optimization and multi-node execution are not implemented. This is a small synthetic experiment, not a pretrained LLM or production training stack.

## Quick start

Python 3.11 or 3.12; CPU only for v0.1. No external dataset, model or paid API is required.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
llm-train --steps 100 --output results/cpu-baseline.json
```

## Distributed data parallelism

```bash
llm-train-ddp --steps 4 --global-batch 4 --context 8 --width 16 --layers 1 --world-sizes 1 2
llm-train-ddp --steps 100 --global-batch 8 --world-sizes 1 2 4 --skip-verification --output results/ddp-benchmark.json
```

The first command checks actual two-process Gloo training against a single-process reference: per-step global loss, held-out validation loss, final gradients and parameters, and replica agreement. The second measures fixed-global-batch CPU scaling without state-capture reruns. Each rank uses an equal shard of the same deterministic global batch; DDP averages gradients using AllReduce. See [distributed design and limitations](docs/distributed.md).

## Measured distributed CPU scaling

On the [GitHub Actions Python 3.12 runner](https://github.com/swapyface/distributed-llm-training/actions/runs/51911654830) (4 visible CPUs, PyTorch 2.5.1+cpu), the 100-step workload used a global batch of 8, context 32 and 25,600 target tokens for every process count. One thread per rank.

| Processes | Tokens/s | Speedup | Parallel efficiency | Final validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 55,429 | 1.000x | 100.0% | 1.603973 |
| 2 | 40,719 | 0.735x | 36.7% | 1.603972 |
| 4 | 31,187 | 0.563x | 14.1% | 1.603972 |

DDP was slower for this small CPU workload: synchronization overhead dominated. The separate 3-step equivalence run matched serial loss, gradients and parameters on 2 and 4 ranks (maximum parameter absolute error 2.42e-7; maximum gradient absolute error 8.94e-8; replicas exactly equal). [Scaling report](benchmarks/ddp-cpu-reference.json) and [correctness report](benchmarks/ddp-correctness-reference.json) contain the raw measured outputs. Results are single shared-runner observations, not GPU or multi-node performance claims.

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
| v0.2 | Implemented: single-node CPU distributed data parallelism and gradient synchronization |
| v0.3 | Mixed precision, gradient accumulation and learning-rate scheduling |
| v0.4 | Fully sharded data parallelism and memory optimization |
| v0.5 | Tensor parallelism and activation checkpointing |
| v0.6 | Distributed checkpointing and training recovery |
| v1.0 | Reproducible benchmarks, profiling, CI, Docker and documentation |

## License

Apache License 2.0. See LICENSE.
