"""Deterministic rank-local checkpoint/resume for CPU DDP, full-shard and TP."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint as ck
from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .distributed import TrainingConfig, _barrier, _mean, canonicalize_key_bias_gradient
from .model import Decoder, ModelConfig
from .optimization import learning_rate_at
from .sharding import ShardedDecoder, sharded_grad_norm
from .tensor_parallel import TensorParallelDecoder, validate_tp
from .train import token_loss


def metadata(model_cfg, cfg, world, backend, checkpoint_blocks):
    if backend not in ("ddp", "sharded", "tp"):
        raise ValueError("unknown backend")
    if type(world) is not int or world < 1:
        raise ValueError("invalid world size")
    cfg.validate(1 if backend == "tp" else world)
    if backend == "tp":
        validate_tp(model_cfg, world)
    if cfg.precision != "fp32" or cfg.accumulation_steps != 1:
        raise ValueError("recovery reference supports FP32 and one microbatch")
    if checkpoint_blocks and backend != "tp":
        raise ValueError("block checkpoint flag applies only to TP")
    if model_cfg.vocab_size != ByteTokenizer.vocab_size:
        raise ValueError("byte tokenizer requires vocabulary 256")
    train, _ = synthetic_corpus()
    return {"model": asdict(model_cfg), "training": asdict(cfg), "world_size": world,
            "backend": backend, "checkpoint_blocks": checkpoint_blocks,
            "torch": str(torch.__version__), "train_sha256": hashlib.sha256(train.encode()).hexdigest()}


def snapshot(model, optimizer, data, rank, step):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "data_rng": data.generator.get_state(), "torch_rng": torch.get_rng_state(),
            "rank": rank, "step": step}


def _max_time(seconds, world):
    value = torch.tensor(seconds, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def _worker(rank, world, model_cfg, cfg, backend, checkpoint_blocks, root, start_step,
            stop_step, interval, directory, capture):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if world > 1:
        dist.init_process_group("gloo", init_method=Path(directory, "rendezvous").as_uri(),
                                rank=rank, world_size=world,
                                timeout=timedelta(seconds=cfg.timeout_seconds))
    try:
        meta = metadata(model_cfg, cfg, world, backend, checkpoint_blocks)
        model = Decoder(model_cfg)
        if backend == "sharded":
            model = ShardedDecoder(model, rank, world)
        elif backend == "tp":
            model = TensorParallelDecoder(model, rank, world, checkpoint_blocks=checkpoint_blocks)
        wrapped = DistributedDataParallel(model) if backend == "ddp" and world > 1 else model
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        train, _ = synthetic_corpus()
        data = TokenBatches(ByteTokenizer().encode(train), model_cfg.context, cfg.seed + 1)
        load_seconds = 0.0
        if start_step:
            started = time.perf_counter()
            state = ck.load_rank(root, start_step, rank, meta)
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            data.generator.set_state(state["data_rng"])
            torch.set_rng_state(state["torch_rng"])
            del state
            load_seconds = _max_time(time.perf_counter() - started, world)
        losses, checkpoints = [], []
        _barrier(world)
        train_started = time.perf_counter()
        for step in range(start_step, stop_step):
            x, y = data.batch(cfg.global_batch, rank=0 if backend == "tp" else rank,
                              world_size=1 if backend == "tp" else world)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate_at(step, cfg.steps, cfg.learning_rate, schedule=cfg.schedule,
                                  warmup_steps=cfg.warmup_steps, min_lr_ratio=cfg.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            logits = wrapped(x)
            loss = token_loss(logits, y)
            finite = torch.isfinite(loss).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("non-finite loss")
            loss.backward()
            if backend == "ddp":
                canonicalize_key_bias_gradient(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                    cfg.max_grad_norm if cfg.max_grad_norm is not None else float("inf"), error_if_nonfinite=True)
            elif backend == "sharded":
                model.project_key_bias_gradients()
                sharded_grad_norm(model, world, cfg.max_grad_norm)
            else:
                model.project_key_bias_gradients()
                model.clip_grad_norm(cfg.max_grad_norm)
            optimizer.step()
            losses.append(_mean(loss.double(), world if backend != "tp" else 1).item())
            completed = step + 1
            if root is not None and (completed == stop_step or (interval and completed % interval == 0)):
                _barrier(world)
                started = time.perf_counter()
                final = ck.step_path(root, completed)
                staging = final.with_name("." + final.name + ".incomplete")
                if rank == 0:
                    ck.begin(root, completed)
                _barrier(world)
                ck.write_rank(staging, rank, snapshot(model, optimizer, data, rank, completed))
                _barrier(world)
                if rank == 0:
                    ck.publish(root, completed, meta)
                _barrier(world)
                seconds = _max_time(time.perf_counter() - started, world)
                if rank == 0:
                    manifest = json.loads((final / "manifest.json").read_text())
                    checkpoints.append({"step": completed, "save_seconds": seconds,
                                        "rank_file_bytes": sum(f["bytes"] for f in manifest["files"]),
                                        "manifest_bytes": (final / "manifest.json").stat().st_size})
        elapsed = _max_time(time.perf_counter() - train_started, world)
        if capture:
            torch.save(snapshot(model, optimizer, data, rank, stop_step),
                       Path(directory, f"rank-{rank}.pt"))
        if rank == 0:
            Path(directory, "report.json").write_text(json.dumps({
                "start_step": start_step, "stop_step": stop_step, "losses": losses,
                "load_seconds": load_seconds, "segment_seconds": elapsed,
                "checkpoints": checkpoints}, allow_nan=False))
        _barrier(world)
        del logits, loss, optimizer, wrapped, model
        gc.collect()
        _barrier(world)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def run_segment(model_cfg, cfg, world, backend, *, root=None, start_step=0,
                stop_step=None, interval=0, checkpoint_blocks=False, capture=False, isolated=True):
    meta = metadata(model_cfg, cfg, world, backend, checkpoint_blocks)
    stop_step = cfg.steps if stop_step is None else stop_step
    if not 0 <= start_step < stop_step <= cfg.steps or interval < 0:
        raise ValueError("invalid segment or interval")
    root = str(Path(root).resolve()) if root is not None else None
    if start_step:
        if root is None:
            raise ValueError("resume needs checkpoint directory")
        ck.validate(root, start_step, meta)
    if root is not None:
        for step in range(start_step + 1, stop_step + 1):
            if step == stop_step or (interval and step % interval == 0):
                final = ck.step_path(root, step)
                if final.exists() or final.with_name("." + final.name + ".incomplete").exists():
                    raise FileExistsError(f"checkpoint path already exists: {final}")
    launch_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="llm-recover-") as directory:
        args = (world, model_cfg, cfg, backend, checkpoint_blocks, root, start_step,
                stop_step, interval, directory, capture)
        if world == 1 and not isolated:
            _worker(0, *args)
        else:
            mp.spawn(_worker, args=args, nprocs=world, join=True)
        report = json.loads(Path(directory, "report.json").read_text())
        states = [torch.load(Path(directory, f"rank-{r}.pt"), weights_only=True)
                  for r in range(world)] if capture else []
    report["launch_to_exit_seconds"] = time.perf_counter() - launch_started
    return report, states


def assert_exact(a, b, path="state"):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise AssertionError(f"tensor mismatch: {path}")
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise AssertionError(f"keys mismatch: {path}")
        for k in a:
            assert_exact(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError(f"sequence mismatch: {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            assert_exact(x, y, f"{path}.{i}")
    elif a != b:
        raise AssertionError(f"value mismatch: {path}")


def recovery_benchmark(model_cfg, cfg, world, backend, cut, *, checkpoint_blocks=False):
    if not 0 < cut < cfg.steps:
        raise ValueError("interruption must occur within run")
    opts = {"checkpoint_blocks": checkpoint_blocks, "capture": True}
    reference, before = run_segment(model_cfg, cfg, world, backend, **opts)
    with tempfile.TemporaryDirectory(prefix="llm-checkpoints-") as root:
        first, _ = run_segment(model_cfg, cfg, world, backend, root=root, stop_step=cut,
                               checkpoint_blocks=checkpoint_blocks)
        # Fresh independent worker processes; no live model/optimizer survives.
        second, after = run_segment(model_cfg, cfg, world, backend, root=root,
                                    start_step=cut, **opts)
    assert_exact(reference["losses"], first["losses"] + second["losses"], "losses")
    assert_exact(before, after)
    return {"schema_version": 1, "workload": metadata(model_cfg, cfg, world, backend, checkpoint_blocks),
            "interruption_step": cut, "uninterrupted": reference, "before_restart": first,
            "after_restart": second, "correctness": {"exact_all_rank_state": True,
             "exact_loss_trajectory": True, "ranks_verified": world}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("ddp", "sharded", "tp"), default="sharded")
    for name, value in (("world-size", 2), ("steps", 10), ("cut", 5), ("global-batch", 8),
                        ("context", 32), ("width", 64), ("heads", 4), ("layers", 2),
                        ("checkpoint-every", 0), ("resume-step", 0)):
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    model = ModelConfig(context=args.context, width=args.width, heads=args.heads, layers=args.layers)
    cfg = TrainingConfig(steps=args.steps, global_batch=args.global_batch,
                         schedule="cosine", warmup_steps=min(1, args.steps - 1), max_grad_norm=1.0)
    if args.checkpoint_dir:
        report, _ = run_segment(model, cfg, args.world_size, args.backend, root=args.checkpoint_dir,
                               start_step=args.resume_step, stop_step=args.stop_after,
                               interval=args.checkpoint_every, checkpoint_blocks=args.checkpoint_blocks)
    else:
        if args.resume_step or args.stop_after is not None or args.checkpoint_every:
            p.error("resume/stop/interval require --checkpoint-dir")
        report = recovery_benchmark(model, cfg, args.world_size, args.backend, args.cut,
                                   checkpoint_blocks=args.checkpoint_blocks)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
