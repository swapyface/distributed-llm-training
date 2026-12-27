# Demonstration

Recorded benchmark walkthrough (not live training)

```text
llm-train-sharded --world-size 2 --steps 20 --global-batch 8
Payload per rank: DDP 2.059 MiB; shard 1.029 MiB
Measured throughput: 42,610 vs 21,329 tokens/s
```

[MP4 walkthrough](demo.mp4) · [Measured source](../benchmarks/sharded-cpu-reference.json). Matched two-rank CPU experiment; throughput 42,610 vs 21,329 tokens/s.

Single-node CPU synthetic training; not GPU/multi-node or production scaling.

Silent, edited text walkthrough; not a continuous screen capture. Training walkthroughs use committed reports rather than rerunning PyTorch in the current environment.
