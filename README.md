# Distributed LLM Training Framework

[![CI](https://github.com/swapyface/distributed-llm-training/actions/workflows/ci.yml/badge.svg)](https://github.com/swapyface/distributed-llm-training/actions/workflows/ci.yml)

An experimental PyTorch project for studying decoder-only language model training, distributed execution, memory optimization, and reproducible benchmarks.

**Status: v1.0 single-node CPU data-parallel training, mixed precision, educational full-sharding, tensor parallelism, deterministic checkpoint recovery, and CPU profiling.** GPU optimization and multi-node execution are not implemented. This is a small synthetic experiment, not a pretrained LLM or production training stack.

## Architecture

![Distributed LLM training — system overview](docs/architecture.svg)

The baseline, DDP, full-shard and tensor-parallel backends are independent comparisons with explicit collective communication. Mixed precision is experimental. Rank-local checkpoints use a verified manifest and fresh-worker restart; payload accounting excludes transient allocations and allocator overhead.

See the [architecture diagrams and backend trade-offs](docs/architecture.md) and [consolidated benchmark summary](benchmarks/summary.json). The four independent training backends share a deterministic decoder/data setup and report reproducible, scoped CPU experiments.

## Quick start

Python 3.11 or 3.12; CPU only. No external dataset, model or paid API is required.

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

## Training optimization

```bash
llm-train-ddp --steps 40 --global-batch 8 --world-sizes 1 --precision bf16 --accumulation-steps 2 --schedule cosine --warmup-steps 1 --max-grad-norm 1
llm-train-opt-bench --trials 3 --steps 40 --output results/optimization.json
```

CPU BF16 autocast retains FP32 parameters/gradients and computes cross-entropy in FP32. Equal microbatches preserve the effective batch size. DDP suppresses gradient synchronization on nonfinal microbatches, and the optimizer updates once per effective batch. The harness supports warmup, cosine decay and optional gradient clipping. See [optimization design and benchmark protocol](docs/optimization.md).

## Fully sharded training reference

```bash
llm-train-sharded --world-size 2 --steps 20 --global-batch 8 --output results/sharded-cpu.json
```

The CPU FSDP-style reference partitions layer parameters, reconstructs weights for forward/backward via all-gather, reduce-scatters averaged gradients and updates only local AdamW state. Reentrant activation checkpointing avoids retaining full gathered weights between forward/backward. It is an educational implementation, not native CUDA FSDP; only FP32 with one microbatch is supported on the sharded path. See [full-shard design and measurement boundaries](docs/sharding.md).

## Tensor parallelism

```bash
llm-train-tp --world-size 2 --steps 20 --global-batch 8 --output results/tp.json
llm-train-tp --world-size 4 --heads 4 --steps 3 --checkpoint-blocks
```

The independent CPU tensor-parallel backend partitions attention heads and feed-forward channels across ranks, using column/row-parallel linear projections and explicit autograd AllReduce semantics. Ranks share one logical batch; embeddings, norms and vocabulary projection remain replicated. Optional block checkpointing recomputes activations. See [tensor-parallel design and measurement boundaries](docs/tensor-parallel.md).

## Distributed checkpoint recovery

```bash
llm-train-recovery --backend sharded --world-size 2 --steps 10 --cut 5
```

Save rank-local model, optimizer and RNG state with a checksummed atomic manifest. Relaunch fresh workers at a committed step and compare final rank states and loss trajectory exactly to uninterrupted training. Supports CPU DDP, full-shard and tensor-parallel reference paths; same configuration/topology only. See [checkpoint protocol, CLI and limitations](docs/recovery.md).

## Measured checkpoint recovery

On the [GitHub Actions Python 3.12 runner](https://github.com/swapyface/distributed-llm-training/actions/runs/51968453553), two Gloo full-shard CPU ranks trained a 134,912-parameter model for 10 updates, stopping at step 5 and launching fresh workers. Batch 8, context 32, FP32, cosine schedule, clipping. [Raw report](benchmarks/recovery-cpu-reference.json).

| Metric | Result |
| --- | ---: |
| Rank files (checkpoint at step 5) | 1,654,032 bytes |
| Manifest | 1,102 bytes |
| Checkpoint save | 5.058 ms |
| Rank load and state restoration | 3.373 ms |
| Restarted segment launch-to-exit (5 updates + final save/capture) | 1.699 s |
| Final training loss, uninterrupted / resumed | 3.920079 / 3.920079 |
| All-rank model, optimizer and RNG state | Exact |
| Full loss trajectory | Exact |

This is a controlled stop/relaunch on a local shared filesystem. Save/restore timings are measured single trials; restore excludes process startup and parent preflight, and segment duration includes training and final checkpoint. They are not a production failure recovery SLA.

## Measured tensor-parallel CPU benchmark

Observed on the [GitHub Actions Python 3.12 runner](https://github.com/swapyface/distributed-llm-training/actions/runs/51966621457), PyTorch 2.5.1+cpu, 4 visible CPUs. Identical 134,912-parameter model, 20 updates, global batch 8, context 32, 5,120 tokens, FP32, one thread per rank. Each variant includes its own isolated serial control.

| Variant | Persistent payload/rank (MiB) | Tokens/s | Peak rank RSS (MiB) | Final validation loss |
| --- | ---: | ---: | ---: | ---: |
| Serial (TP control) | 2.059 | 52,727 | 343.383 | 2.327380 |
| 2-rank TP | 1.302 | 38,367 | 342.727 | 2.327380 |
| Serial (checkpoint control) | 2.059 | 56,381 | 343.520 | 2.327380 |
| 2-rank TP + checkpointing | 1.302 | 30,548 | 340.988 | 2.327380 |

TP reduced persistent tensor payload per rank by 36.8%. Throughput was 0.73x its serial control without checkpointing and 0.54x with checkpointing. Two-layer model collective count was 8 AllReduces per update without checkpointing and 12 with checkpointing. Both variants matched serial parameters and gradients within the documented FP32 criteria (maximum absolute parameter difference 7.669e-6, gradient difference 4.478e-6). The process high-water RSS changes are small; these short single-trial measurements do not establish activation/GPU savings or production scaling.

Raw reports: [TP](benchmarks/tp-cpu-reference.json), [TP + checkpointing](benchmarks/tp-checkpoint-cpu-reference.json).

## Measured full-shard CPU benchmark

Matched two-rank FP32 runs on the [GitHub Actions Python 3.12 runner](https://github.com/swapyface/distributed-llm-training/actions/runs/51914223350) (PyTorch 2.5.1+cpu, 4 visible CPUs): 134,912 parameters, 20 updates, global batch 8, context 32, 5,120 training tokens, one thread per rank. Raw outputs: [full-shard reference report](benchmarks/sharded-cpu-reference.json).

| Metric | DDP | Full-shard |
| --- | ---: | ---: |
| Persistent parameter + gradient + AdamW tensor payload/rank (MiB) | 2.059 | 1.029 |
| Peak rank process RSS (MiB) | 343.422 | 341.023 |
| Training throughput (tokens/s) | 42,610 | 21,329 |
| Final validation loss | 2.327380 | 2.327380 |

Persistent tensor payload fell by 50.0%, while throughput was 0.50x DDP. Parameters and gradients matched exactly in the separate 20-update correctness capture (maximum absolute difference zero). The largest single gathered weight vector was 199,936 bytes. Process RSS includes initial replicated model, runtime, activation storage and transient allocations; it did not fall by 50%. The measured overhead includes both collective communication and activation recomputation. This is one short shared-runner CPU trial, not a GPU performance claim.

## Measured CPU optimization benchmark

Three isolated trials per variant (40 optimizer updates, global batch 8, context 32, one thread, seed 7, cosine schedule and gradient clipping). Median results from the [raw report](benchmarks/optimization-cpu-reference.json).

| Precision | Microbatches/update | Tokens/s | Peak process RSS (MiB) | Final validation loss |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 1 | 29,345 | 273.64 | 2.01942 |
| fp32 | 2 | 28,186 | 270.27 | 2.01942 |
| bf16 | 1 | 32,945 | 278.94 | 2.01973 |
| bf16 | 2 | 20,363 | 279.63 | 2.01961 |

BF16 with one microbatch improved throughput in this particular small CPU experiment, but did not reduce process RSS. Splitting the same batch into two microbatches reduced throughput. RSS includes the Python/PyTorch runtime and is not peak activation or GPU memory. The results do not establish performance on other hardware or larger models.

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

## Profiling and reproducibility

```bash
llm-train-profile --steps 20 --warmup 5 --output results/profile.json --trace results/trace.json
llm-train-report --directory benchmarks --output results/summary.json
docker build -t distributed-llm-training .
docker run --rm --network none distributed-llm-training python /opt/training/smoke.py
```

The profiler separates uninstrumented phase timing from operator profiling. The summary consolidates observed results with source hashes without comparing unmatched workloads. The CPU container runs as a non-root user, and CI tests installed commands without external network access. See [profiling, trace interpretation and Docker instructions](docs/profiling.md).

## Measured CPU profile

Observed on the [GitHub Actions Python 3.12 runner](https://github.com/swapyface/distributed-llm-training/actions/runs/51973433194), 134,912 parameters, 5 warmup updates, 20 measured updates, batch 8, context 32, one CPU thread, FP32. Separate timed and instrumented trials produced exactly equal loss trajectories. [Raw profile](benchmarks/profile-cpu-reference.json).

| Phase | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| batch | 0.067 | 0.084 |
| zero grad | 0.133 | 0.230 |
| forward loss | 2.341 | 2.730 |
| backward | 3.213 | 3.348 |
| optimizer | 1.303 | 1.346 |
| step | 7.086 | 7.604 |

Unprofiled throughput: 36,281 tokens/s. Highest self-CPU-time operators in the separate instrumented trial: `aten::mm` (34.59 ms total), `aten::addmm` (13.18 ms total), `aten::copy_` (7.15 ms total). These values are single-run observations, not GPU benchmarks; phase timing includes Python overhead and the instrumented operator memory attribution is not peak memory.

## Roadmap

| Milestone | Scope |
| --- | --- |
| v0.1 | Implemented: Transformer, byte tokenizer, data pipeline, single-process baseline |
| v0.2 | Implemented: single-node CPU distributed data parallelism and gradient synchronization |
| v0.3 | Implemented: CPU BF16, gradient accumulation, warmup/cosine scheduling and clipping |
| v0.4 | Implemented: CPU FSDP-style parameter/gradient/optimizer sharding |
| v0.5 | Implemented: tensor-parallel attention/MLP and optional block activation checkpointing |
| v0.6 | Implemented: rank-local checkpoints, integrity validation and deterministic restart |
| v1.0 | Implemented: reproducible report, CPU profiling, Docker, CI and documentation |

## License

Apache License 2.0. See LICENSE.



## Benchmark visualization and demonstration

![Measured benchmark chart](docs/benchmark-chart.svg)

Source: [benchmarks/sharded-cpu-reference.json](benchmarks/sharded-cpu-reference.json). Matched two-rank CPU experiment; throughput 42,610 vs 21,329 tokens/s.

[Watch the short demonstration / benchmark walkthrough](docs/demo.mp4). See [demonstration notes](docs/demo.md) for reproduction and scope.

[Security policy](SECURITY.md) · [Contributing](CONTRIBUTING.md)
