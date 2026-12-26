# v0.6: checkpoint and recovery

The CPU recovery harness supports DDP, the educational full-shard backend, and tensor parallelism (with optional block activation checkpointing). It is a separate FP32, single-microbatch reference launcher. The total planned optimization horizon must be identical on resume so the cosine schedule continues at the correct optimizer step.

## Checkpoint protocol

At completed optimizer steps, all ranks synchronize. Rank zero creates a unique incomplete directory, then each rank saves its own model/optimizer tensors, CPU RNG, data-generator RNG, rank identity and completed step. The files are flushed and fsynced. After all writers finish, rank zero hashes every expected file, writes/fsyncs a versioned manifest and fsyncs the directory. A same-filesystem atomic rename exposes the complete checkpoint, followed by parent directory fsync. A final barrier prevents ranks continuing before publication. An incomplete directory is never selected for resume and existing checkpoint paths are not overwritten. Quarantine stale incomplete directories manually before retrying that step.

Resume preflights all file sizes and SHA-256 hashes, rank identities in the manifest, version, model/training configuration, backend, world size, PyTorch version and training corpus digest. Each rank also validates before loading its own state using weights_only=True. Checksums detect accidental corruption, not malicious modification of both data and manifest. Only load trusted local checkpoints. There is no automatic retention/deletion, concurrent writer support or untrusted filesystem security guarantee.

## CLI

Benchmark against uninterrupted training (fresh processes after a controlled stop):

```bash
llm-train-recovery --backend sharded --world-size 2 --steps 10 --cut 5
```

Train, checkpoint every two steps, stop cleanly at four, and restart with the same configuration:

```bash
llm-train-recovery --backend tp --world-size 2 --steps 10 --checkpoint-blocks --checkpoint-dir checkpoints/demo --checkpoint-every 2 --stop-after 4
llm-train-recovery --backend tp --world-size 2 --steps 10 --checkpoint-blocks --checkpoint-dir checkpoints/demo --checkpoint-every 2 --resume-step 4
```

Each segment writes its final checkpoint as well. To resume from an earlier checkpoint when subsequent checkpoint names already exist, copy the committed checkpoint to a new run directory; existing checkpoints are immutable. All ranks must see the same local directory. The harness does not change topology or reshard on load.

## Validation and measurements

The benchmark executes an uninterrupted control and separate interrupted/restarted jobs. It compares every rank's final model, AdamW state, RNG and data-generator RNG bit-for-bit, as well as the full loss trajectory. This is stronger than comparing only a final loss. The interruption is a controlled process exit at a checkpoint, not a forced host failure. Unit tests check incomplete publication, file corruption, mismatched metadata, periodic save and overwrite protection. Actual multi-rank runs use Gloo in CI.

Save duration is the maximum rank wall time including synchronization, serialization, checksums, manifest publication and fsync. Load duration includes rank-local all-file integrity checks, tensor loading and state restoration, but excludes process spawn and preflight validation. Launch-to-exit includes process spawn, model initialization, preflight where applicable only outside the recorded start, training, checkpoints and optional correctness capture. It is not an infrastructure failover SLA. Rank file bytes exclude manifest, which is reported separately. Replicated rank files are intentionally duplicated even for DDP; full-shard and TP retain their local representations. No remote/object storage, asynchronous checkpointing, topology migration, automatic failure detection/restart, GPU or multi-node fault-tolerance is claimed.
