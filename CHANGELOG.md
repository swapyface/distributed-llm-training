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
