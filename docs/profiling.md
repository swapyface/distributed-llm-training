# CPU profiling and benchmark consolidation

```bash
llm-train-profile --steps 20 --warmup 5 --output results/profile.json --trace results/trace.json
llm-train-report --directory benchmarks --output results/summary.json
```

The profiler executes two separately initialized, identically seeded single-process FP32 trials. Both apply the same warmup updates and measured updates. The timed trial uses perf_counter_ns around batch generation, zeroing gradients, forward/loss, backward and optimizer step; step time includes the finite check. It reports samples, median and interpolated p95, and logical token throughput. Per-phase times include Python call overhead. Small samples and shared CPUs make tails noisy.

The separate instrumented trial uses torch.profiler CPU activities, shape recording, memory accounting, and labeled phase ranges. The raw trace is Chrome trace JSON; open it in a compatible local trace viewer. Operator self CPU time excludes nested calls; inclusive CPU time overlaps hierarchically. Self CPU memory bytes are signed allocation/deallocation attribution, not peak process memory. The profile is not used for the latency or throughput claims. The two loss trajectories must match exactly. No GPU events or distributed communication tracing are claimed.

The consolidated summary reads committed raw reports, records their SHA-256 hashes and validates supported schema versions and numeric fields. It retains separate matched control/variant pairs and never ranks unmatched workloads. Recreate the summary from the repository root. CI checks exact equality of generated and committed summaries.

## Container

```bash
docker build -t distributed-llm-training .
docker run --rm distributed-llm-training
docker run --rm --network none distributed-llm-training python /opt/training/smoke.py
docker run --rm --network none distributed-llm-training llm-train-report --directory /opt/training/benchmarks
```

The image uses Python 3.12 and pinned CPU PyTorch 2.5.1, runs as UID 10001, and writes to /work. The default run writes an ephemeral report; to persist output, mount a writable directory owned by the container user (or use a named Docker volume). Linux Docker is the tested target. Build requires package/network access; training and smoke tests require no external network, datasets or paid compute. The base image and transitive dependencies are not digest-locked; this is a reproducible workload, not a bit-identical supply-chain build.
