"""Single-node CPU full-shard training and matched DDP reference benchmark."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .distributed import TrainingConfig, _barrier, _mean, _validation, compare_states, execute
from .model import Decoder, ModelConfig
from .optimization import learning_rate_at, peak_rss_bytes
from .sharding import ShardedDecoder, sharded_grad_norm, tensor_payload_bytes
from .train import token_loss


def _worker(rank, world_size, model_cfg, cfg, directory, capture):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if world_size > 1:
        dist.init_process_group(backend="gloo", init_method=Path(directory, "rendezvous").as_uri(),
                                rank=rank, world_size=world_size,
                                timeout=timedelta(seconds=cfg.timeout_seconds))
    try:
        # Identical deterministic initialization on each rank, then discard
        # complete real parameter storage (templates retain only meta tensors).
        full = Decoder(model_cfg)
        model = ShardedDecoder(full, rank, world_size)
        del full
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        train, valid = synthetic_corpus()
        tokenizer = ByteTokenizer()
        training = TokenBatches(tokenizer.encode(train), model_cfg.context, cfg.seed + 1)

        def validate():
            return _validation(model, TokenBatches(tokenizer.encode(valid), model_cfg.context,
                                                   cfg.seed + 2), cfg, rank, world_size)

        initial = validate()
        losses = []
        _barrier(world_size)
        started = time.perf_counter()
        for step in range(cfg.steps):
            x, y = training.batch(cfg.global_batch, rank=rank, world_size=world_size)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate_at(step, cfg.steps, cfg.learning_rate, schedule=cfg.schedule,
                                  warmup_steps=cfg.warmup_steps, min_lr_ratio=cfg.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = token_loss(model(x), y)
            finite = torch.isfinite(loss).to(torch.int32)
            if world_size > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("non-finite loss on at least one rank")
            loss.backward()
            model.project_key_bias_gradients()
            sharded_grad_norm(model, world_size, cfg.max_grad_norm)
            optimizer.step()
            losses.append(_mean(loss.double(), world_size).item())
        _barrier(world_size)
        elapsed = torch.tensor(time.perf_counter() - started, dtype=torch.float64)
        if world_size > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        final = validate()
        rss = peak_rss_bytes()
        rss_tensor = torch.tensor(-1 if rss is None else rss, dtype=torch.int64)
        if world_size > 1:
            dist.all_reduce(rss_tensor, op=dist.ReduceOp.MAX)
        payload = tensor_payload_bytes(model, optimizer)
        logical = model.logical_parameters
        actual = sum(p.numel() for p in model.parameters())
        if capture:
            # All ranks participate; only rank zero retains the full state file.
            state = {"parameters": model.full_state(), "gradients": model.full_state(gradient=True)}
            if rank == 0:
                torch.save(state, Path(directory, "state.pt"))
            del state
        if rank == 0:
            tokens = cfg.steps * cfg.global_batch * model_cfg.context
            report = {
                "schema_version": 1, "workload": {"model": asdict(model_cfg), **asdict(cfg),
                    "world_size": world_size, "local_batch": cfg.global_batch // world_size,
                    "backend": "gloo-full-shard" if world_size > 1 else "local-full-shard"},
                "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                "platform": platform.platform(),
                                "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()},
                "parameters": logical,
                "metrics": {"initial_validation_loss": initial, "final_validation_loss": final,
                            "train_loss_by_step": losses, "training_tokens": tokens,
                            "training_seconds": elapsed.item(),
                            "tokens_per_second": tokens / elapsed.item(),
                            "peak_rank_rss_bytes": rss_tensor.item() if rss_tensor.item() >= 0 else None,
                            "persistent_tensor_payload_per_rank": payload,
                            "allocated_parameter_elements_per_rank": actual,
                            "padding_elements_across_ranks": actual * world_size - logical,
                            "largest_single_gather_bytes": model.largest_gather_bytes},
            }
            Path(directory, "report.json").write_text(json.dumps(report, allow_nan=False))
        _barrier(world_size)
        del optimizer, model
        _barrier(world_size)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def execute_sharded(model_cfg, cfg, world_size, *, capture=False):
    cfg.validate(world_size)
    if cfg.precision != "fp32" or cfg.accumulation_steps != 1:
        raise ValueError("v0.4 full-shard reference supports FP32 and one microbatch only")
    if model_cfg.vocab_size != ByteTokenizer.vocab_size:
        raise ValueError("byte tokenizer requires vocabulary size 256")
    if world_size > 1 and not dist.is_gloo_available():
        raise RuntimeError("PyTorch Gloo backend unavailable")
    with tempfile.TemporaryDirectory(prefix="llm-shard-") as directory:
        if world_size == 1:
            _worker(0, 1, model_cfg, cfg, directory, capture)
        else:
            mp.spawn(_worker, args=(world_size, model_cfg, cfg, directory, capture),
                     nprocs=world_size, join=True)
        report = json.loads(Path(directory, "report.json").read_text())
        state = torch.load(Path(directory, "state.pt"), weights_only=True, map_location="cpu") if capture else None
    return report, state


def compare_training(model_cfg, cfg, world_size, *, verify=True):
    ddp, _ = execute(model_cfg, cfg, world_size)
    sharded, _ = execute_sharded(model_cfg, cfg, world_size)
    a, b = ddp["metrics"], sharded["metrics"]
    reduction = 1 - b["persistent_tensor_payload_per_rank"]["total_bytes"] / a["persistent_tensor_payload_per_rank"]["total_bytes"]
    comparisons = None
    if verify:
        reference, replicas = execute(model_cfg, cfg, world_size, capture=True)
        actual, state = execute_sharded(model_cfg, cfg, world_size, capture=True)
        errors = compare_states(replicas[0], state)
        torch.testing.assert_close(torch.tensor(reference["metrics"]["train_loss_by_step"]),
                                   torch.tensor(actual["metrics"]["train_loss_by_step"]),
                                   rtol=2e-5, atol=2e-5)
        for key in ("initial_validation_loss", "final_validation_loss"):
            if not math.isclose(reference["metrics"][key], actual["metrics"][key], rel_tol=2e-5, abs_tol=2e-5):
                raise AssertionError(f"{key} mismatch")
        comparisons = {"matches": True, **errors}
    return {"schema_version": 1, "ddp": ddp, "sharded": sharded,
            "persistent_payload_reduction": reduction,
            "throughput_ratio": b["tokens_per_second"] / a["tokens_per_second"],
            "correctness": comparisons}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("world-size", 2), ("steps", 10), ("global-batch", 8),
                          ("context", 32), ("width", 64), ("heads", 4), ("layers", 2),
                          ("threads", 1), ("seed", 7), ("eval-batches", 2)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--skip-verification", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    model = ModelConfig(context=args.context, width=args.width, heads=args.heads, layers=args.layers)
    cfg = TrainingConfig(steps=args.steps, global_batch=args.global_batch, threads=args.threads,
                         seed=args.seed, eval_batches=args.eval_batches)
    report = compare_training(model, cfg, args.world_size, verify=not args.skip_verification)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
