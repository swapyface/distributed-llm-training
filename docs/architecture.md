# Architecture and trade-offs

![System overview](architecture.svg)

The baseline, DDP, full-shard and tensor-parallel backends are independent comparisons with explicit collective communication. Mixed precision is experimental. Rank-local checkpoints use a verified manifest and fresh-worker restart; payload accounting excludes transient allocations and allocator overhead.

```mermaid
flowchart TD
    A[Deterministic byte corpus] --> B[Token batches and seed]
    B --> C[Training configuration]
    C --> D[Single-process decoder]
    C --> E[Data parallel ranks]
    C --> F[Layer-wise full-shard ranks]
    C --> G[Tensor-parallel ranks]
    D --> H[AdamW and loss]
    E --> H
    F --> H
    G --> H
    H --> I[JSON metrics]
    H --> J[Rank-local checkpoint and manifest]
    J --> K[Fresh workers and exact resume]
    I --> L[Benchmark report]
    K --> L
    D --> M[CPU operator profile and trace]
```

| Backend | Input | Parameter ownership | Communication |
| --- | --- | --- | --- |
| Baseline | Full batch | Full model | None |
| DDP | Partitioned batch | Full replica | Averaged gradient AllReduce |
| Full-shard | Partitioned batch | Flat layer shards | Weight AllGather, gradient ReduceScatter |
| TP | Same batch | Attention/MLP matrix shards; other parameters replicated | Activation and input-gradient SUM AllReduce |

The backends are independent educational implementations. They do not compose into hybrid parallelism. The CPU profiling harness profiles a separate single-process training experiment; distributed traffic is reported by the relevant training benchmark, not inferred from CPU operator samples.

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant S as Shared filesystem
    R0->>S: Create incomplete directory
    R0->>S: Write and fsync rank 0
    R1->>S: Write and fsync rank 1
    Note over R0,R1: Barrier
    R0->>S: Verify hashes, publish manifest and rename
    Note over R0,R1: Barrier
    R0->>S: Restart: validate manifest and load rank 0
    R1->>S: Restart: validate manifest and load rank 1
```

See [DDP](distributed.md), [precision](optimization.md), [full-sharding](sharding.md), [tensor parallelism](tensor-parallel.md), [recovery](recovery.md) and [profiling](profiling.md).
