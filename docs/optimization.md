# v0.3: mixed precision and optimizer-step controls

## Mixed precision

Native PyTorch CPU autocast uses BF16 for eligible operators, not for every operation. Cross-entropy receives explicit FP32 logits; persistent parameters and gradients remain FP32 and AdamW state remains FP32. BF16 has the same exponent width as FP32, so loss scaling is not used. FP16/CUDA are not implemented or benchmarked. Before each backward a collective finite-loss check ensures rank agreement on failure; the gradient norm is checked for finiteness after reduction and before the optimizer step. A nonfinite value raises, rather than silently dropping an update.

## Accumulation and scheduling

Each optimizer step consumes one deterministic global batch. Every rank divides its equal local shard into equal microbatches. The loss is divided by the accumulation count before each backward. DDP uses no_sync across both forward and backward for all but the final microbatch, so the accumulated gradient is synchronized once per optimizer step (small finite-loss check collectives still run for every microbatch). One optimizer update follows; total training tokens and effective global batch remain identical across accumulation settings. The reported gradient norm is the pre-clipping norm; optional global-norm clipping runs once after accumulation and synchronization. The null key bias gradient projection from v0.2 remains enabled for both precisions; BF16 rounding can perturb algebraic invariances, so this is a deliberate consistent optimizer constraint.

The default is constant learning rate, no warmup, one microbatch, no clipping, and FP32. Optional linear warmup reaches the base rate on the final warmup step. Cosine decay begins at the base rate on the first post-warmup step, reaches the specified minimum ratio at the final step when at least two decay steps exist. The LR is computed from optimizer update count, not microbatch index. No checkpoint/resume schedule is claimed.

## Matched optimization benchmark

Run `llm-train-opt-bench --trials 3 --steps 40 --output results/optimization.json`. This launches each variant in a fresh serial CPU process and alternates variant order across rounds. All four variants use equal model dimensions, seed, optimizer updates, global batch, token count, warmup, cosine schedule and clipping. The independent process report records lifetime peak RSS (not peak activation bytes), including imports and initialization, and training throughput excluding initial/final validation and startup. RSS for distributed runs is the maximum observed per-rank lifetime high-water mark, not the sum of simultaneous resident memory. For measurements from repeated serial process launches, compare median RSS and median throughput; these numbers reflect the specific CPU and PyTorch kernel implementation. BF16 is not guaranteed to speed up or reduce RSS for tiny models.

Correctness tests compare FP32 accumulation to full-batch updates and final gradients at the same effective batch size, check schedule boundaries and invalid settings, and check finite BF16 loss with FP32 master parameters. Remote Gloo tests check FP32 accumulation across ranks and finite BF16 loss with replica agreement. Mixed-precision outputs need not match FP32 bit-for-bit.
