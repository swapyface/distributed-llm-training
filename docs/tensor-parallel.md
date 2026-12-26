# v0.5: Tensor parallelism

This educational single-node CPU implementation partitions matrix operations across Gloo ranks. It is independent of native PyTorch tensor-parallel APIs, NCCL, and the full-shard backend. Tensor parallelism (TP) splits model computation, unlike DDP which splits the batch; every TP rank receives the same tokens and targets.

## Layout and collectives

| Component | Layout | Collective |
| --- | --- | --- |
| Token/position embeddings, norms, vocabulary output | Replicated | None |
| QKV projection | Column-parallel: independent Q, K, V head groups | Input-gradient SUM in backward |
| Attention softmax/value product | Local heads | None |
| Attention output | Row-parallel: input-width shard | Output SUM in forward |
| MLP expansion | Column-parallel: hidden-channel shard | Input-gradient SUM in backward |
| MLP contraction | Row-parallel: input-channel shard | Output SUM in forward |

Column-parallel linear slices weight rows (output features); row-parallel slices weight columns (input features). The QKV fused weight is partitioned separately within each of its three contiguous groups. Row-parallel bias is added once after the SUM. Attention heads must divide the TP world size.

Each block uses two forward and two backward activation-shaped AllReduce operations. CopyToTensorParallel is identity forward and SUM backward; ReduceFromTensorParallel is SUM forward and identity backward. No gradient division by world size is appropriate: all ranks compute a single logical loss, not independent data batches. Replicated parameter gradients already represent that logical loss. Gradient clipping sums squares over unique shards plus one copy of replicated parameters; every rank applies the same coefficient.

Optional reentrant activation checkpointing recomputes entire transformer blocks during backward, adding two forward AllReduces per block/update. It avoids retaining block intermediate activations at the cost of recomputation and communication. There is no dropout or other stochastic layer in the reference.

## Measurement

The benchmark uses identical initialization, seed, model, global batch, training data and optimizer updates. Timing runs and correctness captures are separate processes. Correctness reconstructs per-rank shards (interleaving Q/K/V slices appropriately), checks replicated tensors across ranks, and compares all final gradients, parameters, per-step losses, global gradient norms and held-out loss to serial within explicit float32 tolerances. The tensor-parallel benchmark uses rtol 2e-4, parameter atol 1e-5, an independent maximum absolute parameter-error cap of 2e-5, gradient atol 2e-6, and loss/norm rtol and atol 2e-5. The short distributed tests independently require maximum parameter/gradient absolute error at most 2e-6. Partitioned matmul changes FP32 summation order, and AdamW can accumulate rounding differences; the original 20-update attempt exceeded the stricter DDP threshold at one weight by about 7.67e-6. DDP and full-shard tolerances remain unchanged.

Persistent tensor payload is the sum of rank-local parameter, gradient and AdamW state bytes. The replicated embeddings, vocabulary projection, norms and row biases limit reduction. Peak RSS is a fresh process's lifetime high-water mark, including runtime/storage, initial full model and communication buffers; it is not device memory or peak activation memory. The collective count is analytical for model activations only; byte values count collective *input payload per rank*, not network traffic and not bandwidth measurements. Validation, scalar finite/norm checks, timing, initialization, and correctness gather traffic are excluded from that count.

## Run

```bash
llm-train-tp --world-size 2 --steps 20 --global-batch 8 --output results/tp.json
llm-train-tp --world-size 4 --heads 4 --steps 3 --checkpoint-blocks --output results/tp-checkpoint.json
```

Limitations: FP32, one microbatch, deterministic replicated input and initialization, single node; temporary full model during initialization. Embeddings/logits and norms are replicated. No native GPU kernels, vocabulary/sequence parallelism, TP+DP/FSDP composition, pipeline parallelism, communication overlap, multi-node, or paid compute. This benchmark establishes small-model correctness, not production LLM scaling.
