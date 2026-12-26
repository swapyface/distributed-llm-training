# v0.4: CPU full-sharding reference

This is an educational, independently implemented FSDP-style algorithm using PyTorch tensor operations and Gloo collectives, not the native torch.distributed.fsdp implementation and not a GPU implementation.

## Parameter and optimizer ownership

A deterministic replicated initialization is partitioned per layer into equal contiguous flat shards, padded with zeros when needed. A rank retains one real FP32 shard per group. The corresponding layer template has only shape-only meta parameters; replicated causal masks and other buffers remain real CPU tensors. AdamW owns and updates only local shards. Padding never contributes to the model output or loss; gradients for padding are zero. Initialization briefly holds the full decoder on each rank, so this reference is not a memory-bounded initialization algorithm.

## Execution state

Each token/position embedding, transformer block, final norm and output projection is its own shard unit. The forward gathers full padded weights via all_gather_into_tensor, views them with the original parameter shapes, and calls the meta template functionally. Reentrant activation checkpointing runs the forward without an autograd graph for the gathered weights. Backward recomputes each unit and gathers its weights again, then a custom autograd function calls reduce_scatter_tensor(SUM) and divides by world size to return the averaged local gradient shard. It does not retain one full model copy across forward/backward. This also recomputes activations; the throughput comparison therefore measures the combined cost of sharding and checkpointing. No communication overlap or prefetch is implemented.

The model uses equal-size local token batches matching DDP's effective global batch and data order. Optimizer scheduling and optional clipping are shared with the previous milestone. The global gradient norm reduces the sum of squared local shard gradients; key-bias null-gradient projection respects shard boundaries. Non-finite loss checks are collective. The v0.4 sharded path is FP32 with one microbatch; BF16 and gradient accumulation remain supported by the separate DDP path, not full-sharding.

## Measurement boundaries

The benchmark compares DDP and full-shard using the same model, seed, global batch, token count, updates and world size. State-capture correctness runs are separate from timing runs. Final parameters and gradients reconstructed on rank zero must match the DDP reference within explicit float32 tolerances; held-out validation and per-step loss must also match. Reconstruction is only for small reference tests; it is not a distributed checkpoint format.

Persistent tensor payload counts actual rank-local parameter bytes, final gradient bytes and AdamW tensor state bytes (including scalar step tensors). It excludes Python/runtime objects, replicated non-parameter buffers, activation storage, transient full-layer gathers and communication workspace. Largest single gather bytes is only the padded full weight vector of the largest unit, not peak temporary allocation. Peak rank RSS is process lifetime high-water RSS before correctness capture, including initial full model, allocator, and backend. Payload reduction is not an equivalent RSS or GPU memory reduction. Timing excludes initialization, validation and state capture. Single trials on a shared runner are illustrative, not general performance claims.

## Run

```bash
llm-train-sharded --world-size 2 --steps 20 --global-batch 8 --output results/sharded-cpu.json
```

GitHub CI runs actual collective tests and the matched benchmark. Local execution environments that disallow TCP sockets cannot run Gloo multi-rank training. No paid infrastructure, native CUDA FSDP, multi-node execution, distributed checkpointing, or GPU performance measurement is implied.
