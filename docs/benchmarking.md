# Baseline benchmark methodology

The workload is deterministic synthetic text generated locally. The train and validation templates have separate corpora but intentionally share structure; validation therefore measures generalization to a held-out template, not a broad language-model benchmark. UTF-8 byte encoding avoids vocabulary training and network dependencies.

The benchmark reports wall-clock time from immediately before the training loop until after its last update, including CPU data sampling, forward/backward, optimizer steps and per-step scalar loss extraction. Initialization and validation are excluded. No warmup is excluded; early-step overhead is included. Training throughput is the count of target positions divided by elapsed seconds. CPU timing is not a hard CI gate.

To reproduce, use the same model dimensions, batch size, step count, seed, learning rate, PyTorch version, CPU thread count and corpus hashes:

```bash
llm-train --steps 100 --batch-size 8 --context 32 --width 64 --heads 4 --layers 2 --seed 7 --threads 1 --eval-batches 4 --learning-rate 0.003 --output results/cpu-baseline.json
```

The reference report is a single observed trial, not a claim about repeatability of speed. CI should enforce correctness rather than latency: tests include causality, shifted targets, reproducible batch sampling and loss history, finite gradients, parameter updates and a reduction in held-out synthetic loss. Later benchmarks will compare distributed configurations against this single-process reference at equal effective batch size and training-token count.

No parameter memory, peak RSS, GPU memory, communication throughput, or distributed scaling results are reported at v0.1.
