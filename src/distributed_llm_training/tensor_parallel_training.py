"""Matched single-process vs tensor-parallel CPU training benchmark."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .distributed import TrainingConfig, _barrier, _validation, _worker as serial_worker, compare_states
from .model import Decoder, ModelConfig
from .optimization import learning_rate_at, peak_rss_bytes
from .sharding import tensor_payload_bytes
from .tensor_parallel import TensorParallelDecoder, validate_tp
from .train import token_loss


def _worker(rank, world_size, model_cfg, cfg, directory, capture, checkpoint_blocks):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    if world_size > 1:
        dist.init_process_group("gloo", init_method=Path(directory, "rendezvous").as_uri(),
                                rank=rank, world_size=world_size,
                                timeout=timedelta(seconds=cfg.timeout_seconds))
    try:
        full = Decoder(model_cfg)
        model = TensorParallelDecoder(full, rank, world_size, checkpoint_blocks=checkpoint_blocks)
        del full
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        train, valid = synthetic_corpus()
        tokenizer = ByteTokenizer()
        training = TokenBatches(tokenizer.encode(train), model_cfg.context, cfg.seed + 1)

        def validate():
            # Each TP rank consumes the SAME global batch, not a data shard.
            return _validation(model, TokenBatches(tokenizer.encode(valid), model_cfg.context,
                                                   cfg.seed + 2), cfg, 0, 1)

        initial = validate()
        losses, norms = [], []
        _barrier(world_size)
        start = time.perf_counter()
        for step in range(cfg.steps):
            x, y = training.batch(cfg.global_batch)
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
                raise FloatingPointError("non-finite loss")
            loss.backward()
            model.project_key_bias_gradients()
            norms.append(model.clip_grad_norm(cfg.max_grad_norm))
            optimizer.step()
            losses.append(loss.detach().item())
        _barrier(world_size)
        elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64)
        if world_size > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        final = validate()
        rss = peak_rss_bytes()
        rss_t = torch.tensor(-1 if rss is None else rss, dtype=torch.int64)
        if world_size > 1:
            dist.all_reduce(rss_t, op=dist.ReduceOp.MAX)
        payload = tensor_payload_bytes(model, optimizer)
        if capture:
            state = {"parameters": model.full_state(), "gradients": model.full_state(gradient=True)}
            if rank == 0:
                torch.save(state, Path(directory, "state.pt"))
            del state
        if rank == 0:
            tokens = cfg.steps * cfg.global_batch * model_cfg.context
            # Model collectives only (excludes finite checks, clipping, timing, validation).
            collectives = model_cfg.layers * (6 if checkpoint_blocks else 4) if world_size > 1 else 0
            report = {
                "schema_version": 1,
                "workload": {"model": asdict(model_cfg), **asdict(cfg), "world_size": world_size,
                             "local_batch": cfg.global_batch, "checkpoint_blocks": checkpoint_blocks,
                             "backend": "gloo-tensor-parallel" if world_size > 1 else "local-tensor-parallel"},
                "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                "platform": platform.platform(),
                                "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()},
                "parameters": model.logical_parameters,
                "metrics": {"initial_validation_loss": initial, "final_validation_loss": final,
                            "train_loss_by_step": losses, "gradient_norm_by_step": norms,
                            "training_tokens": tokens, "training_seconds": elapsed.item(),
                            "tokens_per_second": tokens / elapsed.item(),
                            "peak_rank_rss_bytes": rss_t.item() if rss_t.item() >= 0 else None,
                            "persistent_tensor_payload_per_rank": payload,
                            "allocated_parameter_elements_per_rank": sum(p.numel() for p in model.parameters()),
                            "model_allreduces_per_update": collectives,
                            "model_collective_input_bytes_per_rank_per_update":
                                collectives * cfg.global_batch * model_cfg.context * model_cfg.width * 4}}
            Path(directory, "report.json").write_text(json.dumps(report, allow_nan=False))
        _barrier(world_size)
        del optimizer, model
        _barrier(world_size)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def execute_tp(model_cfg, cfg, world_size, *, capture=False, checkpoint_blocks=False, isolated=True):
    cfg.validate(1)  # batch is replicated, not divided by TP size
    validate_tp(model_cfg, world_size)
    if cfg.precision != "fp32" or cfg.accumulation_steps != 1:
        raise ValueError("v0.5 tensor parallel reference supports FP32 and one microbatch")
    if model_cfg.vocab_size != ByteTokenizer.vocab_size:
        raise ValueError("byte tokenizer requires vocabulary size 256")
    if world_size > 1 and not dist.is_gloo_available():
        raise RuntimeError("Gloo required")
    with tempfile.TemporaryDirectory(prefix="llm-tp-") as directory:
        args = (world_size, model_cfg, cfg, directory, capture, checkpoint_blocks)
        if world_size == 1 and not isolated:
            _worker(0, *args)
        else:
            mp.spawn(_worker, args=args, nprocs=world_size, join=True)
        report = json.loads(Path(directory, "report.json").read_text())
        state = torch.load(Path(directory, "state.pt"), weights_only=True) if capture else None
    return report, state


def _serial(model_cfg, cfg, capture):
    with tempfile.TemporaryDirectory(prefix="llm-tp-serial-") as directory:
        mp.spawn(serial_worker, args=(1, model_cfg, cfg, directory, capture), nprocs=1)
        report = json.loads(Path(directory, "report.json").read_text())
        state = torch.load(Path(directory, "rank-0.pt"), weights_only=True) if capture else None
    return report, state


def compare_training(model_cfg, cfg, world_size, *, verify=True, checkpoint_blocks=False):
    # Fresh process per run for comparable process high-water RSS.
    serial, _ = _serial(model_cfg, cfg, False)
    tp, _ = execute_tp(model_cfg, cfg, world_size, checkpoint_blocks=checkpoint_blocks)
    a, b = serial["metrics"], tp["metrics"]
    correctness = None
    if verify:
        reference, expected = _serial(model_cfg, cfg, True)
        actual, state = execute_tp(model_cfg, cfg, world_size, capture=True, checkpoint_blocks=checkpoint_blocks)
        # Partitioned matmul changes floating-point summation order; AdamW
        # amplifies small gradient differences over repeated updates.
        errors = compare_states(expected, state, parameter_atol=1e-5)
        if errors["parameters_max_abs"] > 2e-5:
            raise AssertionError(f"TP parameter maximum absolute error exceeds 2e-5: {errors}")

        for key in ("train_loss_by_step", "gradient_norm_by_step"):
            torch.testing.assert_close(torch.tensor(reference["metrics"][key]),
                                       torch.tensor(actual["metrics"][key]), rtol=2e-5, atol=2e-5)
        for key in ("initial_validation_loss", "final_validation_loss"):
            if not math.isclose(reference["metrics"][key], actual["metrics"][key], rel_tol=2e-5, abs_tol=2e-5):
                raise AssertionError(f"{key} mismatch")
        correctness = {"matches": True, **errors}
    return {"schema_version": 1, "serial": serial, "tensor_parallel": tp,
            "persistent_payload_reduction": 1 - b["persistent_tensor_payload_per_rank"]["total_bytes"] /
                a["persistent_tensor_payload_per_rank"]["total_bytes"],
            "throughput_ratio": b["tokens_per_second"] / a["tokens_per_second"],
            "correctness": correctness}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("world-size", 2), ("steps", 10), ("global-batch", 8),
                          ("context", 32), ("width", 64), ("heads", 4), ("layers", 2),
                          ("threads", 1), ("seed", 7), ("eval-batches", 2)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--checkpoint-blocks", action="store_true")
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = ModelConfig(context=args.context, width=args.width, heads=args.heads, layers=args.layers)
    cfg = TrainingConfig(steps=args.steps, global_batch=args.global_batch, threads=args.threads,
                         seed=args.seed, eval_batches=args.eval_batches)
    report = compare_training(model, cfg, args.world_size, verify=not args.skip_verification,
                              checkpoint_blocks=args.checkpoint_blocks)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
