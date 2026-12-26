"""CPU data-parallel training with matched global batches and correctness checks."""
import argparse
from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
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
from torch.nn.parallel import DistributedDataParallel

from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .model import Decoder, ModelConfig
from .train import token_loss


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 30
    global_batch: int = 8
    seed: int = 7
    learning_rate: float = 0.003
    eval_batches: int = 4
    threads: int = 1
    timeout_seconds: int = 60

    def validate(self, world_size):
        for field in ("steps", "global_batch", "eval_batches", "threads", "timeout_seconds"):
            v = getattr(self, field)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if type(world_size) is not int or world_size <= 0 or self.global_batch % world_size:
            raise ValueError("world size must divide the global batch")
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning rate must be positive and finite")


def _mean(value, world_size):
    result = value.detach().clone()
    if world_size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        result.div_(world_size)
    return result


def _barrier(world_size):
    if world_size > 1:
        dist.barrier()


@torch.no_grad()
def _validation(model, data, cfg, rank, world_size):
    model.eval()
    total = torch.zeros((), dtype=torch.float64)
    for _ in range(cfg.eval_batches):
        x, y = data.batch(cfg.global_batch, rank=rank, world_size=world_size)
        total += token_loss(model(x), y).double()
    model.train()
    return (_mean(total, world_size) / cfg.eval_batches).item()


def canonicalize_key_bias_gradient(model):
    """Remove roundoff gradients of the mathematically null key bias.

    Adding one key bias vector to every key shifts each query's attention
    logits by a constant; softmax is invariant to that shift. AdamW can
    amplify tiny roundoff values near zero. Apply this identical projection
    to both reference and distributed updates.
    """
    for block in model.blocks:
        bias = block.attention.qkv.bias
        width = model.config.width
        if bias.grad is not None:
            bias.grad[width:2 * width].zero_()


def _worker(rank, world_size, model_cfg, cfg, directory, capture):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if world_size > 1:
        dist.init_process_group(
            backend="gloo", init_method=Path(directory, "rendezvous").as_uri(),
            rank=rank, world_size=world_size, timeout=timedelta(seconds=cfg.timeout_seconds),
        )
    try:
        model = Decoder(model_cfg)
        wrapped = DistributedDataParallel(model) if world_size > 1 else model
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=cfg.learning_rate)
        train_text, valid_text = synthetic_corpus()
        tokenizer = ByteTokenizer()
        train_ids, valid_ids = tokenizer.encode(train_text), tokenizer.encode(valid_text)
        training = TokenBatches(train_ids, model_cfg.context, cfg.seed + 1)

        def validation():
            return _validation(wrapped, TokenBatches(valid_ids, model_cfg.context, cfg.seed + 2),
                               cfg, rank, world_size)

        initial = validation()
        losses = []
        _barrier(world_size)
        start = time.perf_counter()
        for _ in range(cfg.steps):
            x, y = training.batch(cfg.global_batch, rank=rank, world_size=world_size)
            optimizer.zero_grad(set_to_none=True)
            loss = token_loss(wrapped(x), y)
            # One collective ensures all ranks fail together before gradient collectives.
            finite = torch.isfinite(loss).to(torch.int32)
            if world_size > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("non-finite loss on at least one rank")
            loss.backward()  # DDP averages equal-size shard gradients across ranks.
            canonicalize_key_bias_gradient(model)
            optimizer.step()
            losses.append(_mean(loss.double(), world_size).item())
        _barrier(world_size)
        elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64)
        if world_size > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        final = validation()
        if capture:
            # Private temporary files created by this process, never external checkpoints.
            torch.save({
                "parameters": {k: v.detach().clone() for k, v in model.named_parameters()},
                "gradients": {k: v.grad.detach().clone() for k, v in model.named_parameters()},
            }, Path(directory, f"rank-{rank}.pt"))
        if rank == 0:
            tokens = cfg.steps * cfg.global_batch * model_cfg.context
            report = {
                "schema_version": 1,
                "workload": {"model": asdict(model_cfg), **asdict(cfg),
                             "world_size": world_size, "local_batch": cfg.global_batch // world_size,
                             "backend": "gloo" if world_size > 1 else "single-process",
                             "dtype": "float32",
                             "train_sha256": hashlib.sha256(train_text.encode()).hexdigest(),
                             "validation_sha256": hashlib.sha256(valid_text.encode()).hexdigest()},
                "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                "platform": platform.platform(),
                                "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()},
                "parameters": sum(p.numel() for p in model.parameters()),
                "metrics": {"initial_validation_loss": initial, "final_validation_loss": final,
                            "train_loss_by_step": losses, "training_tokens": tokens,
                            "training_seconds": elapsed.item(),
                            "tokens_per_second": tokens / elapsed.item()},
            }
            Path(directory, "report.json").write_text(json.dumps(report, allow_nan=False))
        # Complete rank-local state/report writes and release reducer references
        # before any rank begins process group teardown.
        _barrier(world_size)
        del optimizer, wrapped, model
        _barrier(world_size)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def execute(model_cfg, cfg, world_size, *, capture=False):
    """Run one local experiment. Capture final state only for correctness checks."""
    cfg.validate(world_size)
    if model_cfg.vocab_size != ByteTokenizer.vocab_size:
        raise ValueError("byte tokenizer requires vocabulary size 256")
    if world_size > 1 and not dist.is_gloo_available():
        raise RuntimeError("PyTorch Gloo backend unavailable")
    with tempfile.TemporaryDirectory(prefix="llm-ddp-") as directory:
        if world_size == 1:
            _worker(0, 1, model_cfg, cfg, directory, capture)
        else:
            mp.spawn(_worker, args=(world_size, model_cfg, cfg, directory, capture),
                     nprocs=world_size, join=True)
        report = json.loads(Path(directory, "report.json").read_text())
        states = [
            torch.load(Path(directory, f"rank-{rank}.pt"), weights_only=True, map_location="cpu")
            for rank in range(world_size)
        ] if capture else []
    return report, states


def compare_states(reference, candidate):
    """Fail on a material mismatch; return maximum absolute errors by tensor class."""
    errors = {}
    for category in ("parameters", "gradients"):
        if reference[category].keys() != candidate[category].keys():
            raise AssertionError(f"mismatched {category} names")
        maximum = 0.0
        for name, baseline in reference[category].items():
            actual = candidate[category][name]
            torch.testing.assert_close(actual, baseline, rtol=2e-4, atol=2e-6,
                                       msg=lambda msg: f"{category}.{name}: {msg}")
            maximum = max(maximum, (actual - baseline).abs().max().item())
        errors[category + "_max_abs"] = maximum
    return errors


def benchmark(model_cfg, cfg, worlds, *, verify=True):
    if not worlds or worlds[0] != 1 or len(set(worlds)) != len(worlds):
        raise ValueError("world sizes must start with 1 and contain no duplicates")
    for world in worlds:
        cfg.validate(world)
    reports = []
    for world in worlds:
        report, _ = execute(model_cfg, cfg, world)
        reports.append(report)
    baseline = reports[0]["metrics"]["tokens_per_second"]
    for world, report in zip(worlds, reports):
        speedup = report["metrics"]["tokens_per_second"] / baseline
        report["metrics"]["speedup_vs_one_process"] = speedup
        report["metrics"]["parallel_efficiency"] = speedup / world
    comparisons = []
    if verify and len(worlds) > 1:
        # Separate untimed state-capture runs; compare every replica to serial.
        reference, serial = execute(model_cfg, cfg, 1, capture=True)
        for world in worlds[1:]:
            candidate, replicas = execute(model_cfg, cfg, world, capture=True)
            torch.testing.assert_close(
                torch.tensor(candidate["metrics"]["train_loss_by_step"]),
                torch.tensor(reference["metrics"]["train_loss_by_step"]),
                rtol=2e-5, atol=2e-5,
            )
            for key in ("initial_validation_loss", "final_validation_loss"):
                if not math.isclose(candidate["metrics"][key], reference["metrics"][key],
                                    rel_tol=2e-5, abs_tol=2e-5):
                    raise AssertionError(f"{key} mismatch at world size {world}")
            errors = [compare_states(serial[0], replica) for replica in replicas]
            replica_errors = [compare_states(replicas[0], replica) for replica in replicas]
            comparisons.append({"world_size": world, "all_ranks_match": True,
                                "serial_comparisons": errors, "replica_comparisons": replica_errors})
    return {"schema_version": 1, "runs": reports, "correctness": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[1, 2])
    for name, default in (("steps", 30), ("global-batch", 8), ("seed", 7), ("threads", 1),
                          ("context", 32), ("width", 64), ("heads", 4), ("layers", 2),
                          ("eval-batches", 4), ("timeout-seconds", 60)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = ModelConfig(context=args.context, width=args.width, heads=args.heads, layers=args.layers)
    cfg = TrainingConfig(steps=args.steps, global_batch=args.global_batch, seed=args.seed,
                         learning_rate=args.learning_rate, eval_batches=args.eval_batches,
                         threads=args.threads, timeout_seconds=args.timeout_seconds)
    report = benchmark(model, cfg, args.world_sizes, verify=not args.skip_verification)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
