"""Numerically stable CPU training controls shared by serial and DDP runs."""
from contextlib import nullcontext
import math
import sys

import torch


def autocast_context(precision: str):
    if precision == "fp32":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    raise ValueError("precision must be fp32 or bf16")


def learning_rate_at(step, total_steps, base_lr, *, schedule="constant",
                     warmup_steps=0, min_lr_ratio=0.1):
    """LR applied before the zero-based optimizer update."""
    if not 0 <= step < total_steps:
        raise ValueError("step must be within optimizer update range")
    if schedule not in ("constant", "cosine") or not 0 <= warmup_steps < total_steps:
        raise ValueError("invalid schedule or warmup")
    if not 0 <= min_lr_ratio <= 1 or not math.isfinite(min_lr_ratio):
        raise ValueError("min_lr_ratio must be between zero and one")
    if warmup_steps and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def peak_rss_bytes():
    """Process lifetime high-water RSS, Linux or macOS; not tensor allocation."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        return int(rss * 1024)
    if sys.platform == "darwin":
        return int(rss)
    return None
