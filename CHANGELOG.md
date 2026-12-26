# Changelog

## v0.1.0 (development baseline)

- Explicit decoder-only Transformer with causal attention.
- Deterministic byte tokenizer and synthetic train/validation batches.
- FP32 AdamW training, held-out loss and JSON benchmark report.
- CPU correctness suite and proposed GitHub Actions CPU matrix.

## v0.2.0

- Single-node CPU DDP launcher with Gloo, deterministic global-batch sharding and collective loss reporting.
- Serial-to-distributed gradient, parameter, loss and replica correctness checks.
- Fixed-global-batch CPU scaling benchmark and CI job.

## v0.3.0

- Native CPU BF16 autocast with FP32 persistent weights, gradients and loss.
- Equal microbatch accumulation, DDP no_sync and optimizer-step-based warmup/cosine scheduling.
- Optional gradient clipping and fail-fast nonfinite loss/gradient checks.
- Isolated repeated precision/accumulation benchmark, including process high-water RSS.

## v0.4.0

- Educational CPU full-shard decoder with layer-wise flat parameters, all-gather, checkpointed recomputation and averaged reduce-scatter.
- Rank-local AdamW state, global gradient norm clipping and shard-aware key-bias projection.
- Actual persistent tensor payload accounting and matched DDP/sharding comparison with full-state equivalence checks.

## v0.5.0

- CPU tensor-parallel decoder with column-parallel QKV/MLP expansion and row-parallel attention/MLP projections.
- Explicit autograd SUM collectives, replica-aware gradient clipping and optional block activation checkpointing.
- Matched serial versus two- and four-rank numerical equivalence, parameter payload and throughput reporting.

## v0.6.0

- Rank-local, versioned model/AdamW/RNG checkpoints for DDP, full-shard and tensor-parallel CPU reference paths.
- Checksummed manifests, fsync and atomic directory publication, explicit topology/config compatibility checks and safe tensor loading.
- Periodic checkpointing and restart from a committed optimizer step; independent worker relaunch compared exactly to uninterrupted training.
- Recovery benchmarking with checkpoint size, save/load duration and process launch-to-exit timing.

## v1.0.0

- Unprofiled CPU phase latency samples and separate instrumented PyTorch operator, memory attribution and Chrome trace reports.
- Consolidated measured benchmark summary with source file hashes and matched-comparison boundaries.
- Non-root CPU Docker image, installed CLI integration smoke tests, reproducible summary check, architecture documentation and release review.
