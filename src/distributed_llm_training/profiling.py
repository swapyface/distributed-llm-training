"""CPU operator profiler and unprofiled training-phase latency benchmark."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .model import Decoder, ModelConfig
from .train import token_loss


def _percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _trial(model_cfg, steps, warmup, batch, seed, trace_path=None, instrument=False):
    torch.manual_seed(seed)
    model = Decoder(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    text, _ = synthetic_corpus()
    data = TokenBatches(ByteTokenizer().encode(text), model_cfg.context, seed + 1)
    phases = ("batch", "zero_grad", "forward_loss", "backward", "optimizer")
    times = {p: [] for p in (*phases, "step")}
    losses = []

    def update(measure=False, annotate=False):
        def phase(name, fn):
            start = time.perf_counter_ns()
            if annotate:
                with record_function("training/" + name):
                    value = fn()
            else:
                value = fn()
            if measure:
                times[name].append((time.perf_counter_ns() - start) / 1e6)
            return value
        start = time.perf_counter_ns()
        x, y = phase("batch", lambda: data.batch(batch))
        phase("zero_grad", lambda: optimizer.zero_grad(set_to_none=True))
        loss = phase("forward_loss", lambda: token_loss(model(x), y))
        phase("backward", loss.backward)
        phase("optimizer", optimizer.step)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        if measure:
            times["step"].append((time.perf_counter_ns() - start) / 1e6)
        return loss.item()

    for _ in range(warmup):
        update()
    if not instrument:
        for _ in range(steps):
            losses.append(update(measure=True))
        return times, losses
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True, profile_memory=True) as prof:
        for _ in range(steps):
            losses.append(update(annotate=True))
            prof.step()
    if trace_path is not None:
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))
    events = prof.key_averages()
    operators = [{"name": e.key, "calls": e.count,
                  "self_cpu_us": e.self_cpu_time_total, "inclusive_cpu_us": e.cpu_time_total,
                  "self_cpu_memory_bytes": e.self_cpu_memory_usage}
                 for e in sorted(events, key=lambda e: e.self_cpu_time_total, reverse=True)
                 if e.key.startswith("aten::")]
    annotations = [{"name": e.key, "calls": e.count, "inclusive_cpu_us": e.cpu_time_total}
                   for e in events if e.key.startswith("training/")]
    return {"operators": operators, "phases": annotations}, losses


def run(model_cfg, *, steps=10, warmup=3, batch=8, threads=1, seed=7, trace_path=None):
    if min(steps, batch, threads) < 1 or warmup < 0:
        raise ValueError("positive steps, batch, threads and nonnegative warmup required")
    if model_cfg.vocab_size != 256:
        raise ValueError("byte tokenizer requires vocabulary 256")
    torch.set_num_threads(threads)
    samples, losses = _trial(model_cfg, steps, warmup, batch, seed)
    operators, prof_losses = _trial(model_cfg, steps, warmup, batch, seed, trace_path, instrument=True)
    torch.testing.assert_close(torch.tensor(losses), torch.tensor(prof_losses), rtol=0, atol=0)
    metrics = {name: {"samples_ms": values, "median_ms": statistics.median(values),
                      "p95_ms": _percentile(values, 0.95)}
               for name, values in samples.items()}
    tokens = steps * batch * model_cfg.context
    return {"schema_version": 1, "workload": {"model": asdict(model_cfg), "steps": steps,
             "warmup": warmup, "batch": batch, "threads": threads, "seed": seed, "precision": "fp32"},
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "platform": platform.platform()},
            "unprofiled": {"phase_latencies": metrics, "tokens_per_second": tokens / (sum(samples["step"]) / 1000),
                           "losses": losses},
            "profiled": operators, "correctness": {"exact_loss_trajectory": True}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("steps", 10), ("warmup", 3), ("batch", 8), ("threads", 1),
                          ("seed", 7), ("context", 32), ("width", 64), ("heads", 4), ("layers", 2)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--trace", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = run(ModelConfig(context=a.context, width=a.width, heads=a.heads, layers=a.layers),
                 steps=a.steps, warmup=a.warmup, batch=a.batch, threads=a.threads, seed=a.seed, trace_path=a.trace)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
