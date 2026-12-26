# v0.2: single-node CPU distributed data parallelism

## Design

The launcher uses PyTorch multiprocessing spawn and a private FileStore rendezvous. Each rank initializes the same decoder and optimizer and wraps the model in PyTorch DistributedDataParallel (DDP, Gloo backend). The default is one thread per rank. Ranks independently generate the same seeded sequence of global sample indices and materialize a contiguous equal-size shard. Sampling is with replacement; this guarantees matching global batch positions, not unique text windows. Global batch size must be divisible by world size.

Each rank computes mean cross-entropy on its own equal-size token shard. DDP averages parameter gradients; this is mathematically equivalent to taking the mean over the global batch. A collective finite-loss check precedes backward to keep failure behavior aligned; global loss is reduced for reporting. Before AdamW, both serial and DDP harnesses explicitly zero the mathematically null key-projection bias gradient: a shared key bias adds a constant to each attention row, which softmax cancels. This prevents tiny floating-point reduction noise from being amplified by AdamW near zero. The v0.1 CLI is unchanged; the v0.2 harness uses this same projection for all world sizes. Each replica performs the same AdamW update. Held-out validation also uses equal shards and an aggregated mean. Processes destroy their process group in a finally block; the collective timeout is configurable.

Correctness runs capture final gradients and parameters in a private temporary directory and compare all distributed replicas to a serial reference and to each other. Per-step global loss and both validation losses are checked separately. Float32 reduction ordering can cause small differences; checks use explicit relative and absolute tolerances. The reported gradients are the final training-step gradients before the optimizer update; parameters are after that update. The benchmark's untimed correctness reruns are distinct from the timed runs.

## Benchmark

Fixed global batch, model dimensions, number of optimization steps, seed, and corpus hashes across world sizes. Each process uses one CPU thread, so total requested threads increase with world size. The single-process reference uses the same distributed harness without DDP or collectives. Timing begins after initialization and a barrier, and ends after all ranks finish training; the maximum rank elapsed time is reported. Includes data sampling, forward/backward, DDP reductions, loss and finite-value collectives, and optimizer updates. Excludes process startup, initial and final evaluation and state capture.

Throughput = global target tokens / elapsed training seconds. Speedup = distributed throughput / one-process throughput. Parallel efficiency = speedup / world size. Small CPU workloads can slow down with DDP; synchronization overhead and shared-runner resource contention matter. A single observed run is not a hardware-independent speed claim. No per-collective timing, peak memory, GPU, NCCL, fault tolerance, or multi-node measurements are claimed.

Run the GitHub Actions matrix for actual Gloo tests and CPU measurements. A sandbox without permitted local sockets cannot execute Gloo; do not silently skip the distributed correctness test in CI. Local serial and shard tests remain usable in such environments.
