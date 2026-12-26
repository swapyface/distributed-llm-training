"""Single-process deterministic FP32 training and JSON benchmark reporting."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import platform
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import ByteTokenizer, TokenBatches, synthetic_corpus
from .model import Decoder, ModelConfig


def token_loss(logits, labels):
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten())


@torch.no_grad()
def evaluate(model, data, batch_size, batches, device):
    was_training = model.training
    model.eval()
    try:
        losses = []
        for _ in range(batches):
            x, y = data.batch(batch_size, device)
            losses.append(token_loss(model(x), y).item())
        return sum(losses) / len(losses)
    finally:
        model.train(was_training)


def run(config: ModelConfig, *, steps=30, batch_size=8, seed=7,
        learning_rate=0.003, eval_batches=4, threads=1, device="cpu"):
    if min(steps, batch_size, eval_batches, threads) <= 0:
        raise ValueError("steps, batch size, eval batches and threads must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be positive and finite")
    if config.vocab_size != ByteTokenizer.vocab_size:
        raise ValueError("byte tokenizer requires a vocabulary size of 256")
    if device != "cpu":
        raise ValueError("this reference supports only CPU")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = Decoder(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    tokenizer = ByteTokenizer()
    train_text, valid_text = synthetic_corpus()
    train_ids, valid_ids = tokenizer.encode(train_text), tokenizer.encode(valid_text)
    training = TokenBatches(train_ids, config.context, seed + 1)

    def validation():
        # Same held-out windows before and after training.
        return evaluate(model, TokenBatches(valid_ids, config.context, seed + 2),
                        batch_size, eval_batches, device)

    initial_validation = validation()
    losses = []
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        x, y = training.batch(batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        loss = token_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("training loss is not finite")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - started
    final_validation = validation()
    tokens = steps * batch_size * config.context
    return {
        "schema_version": 1,
        "workload": {"model": asdict(config), "steps": steps, "batch_size": batch_size,
                     "seed": seed, "learning_rate": learning_rate,
                     "eval_batches": eval_batches, "threads": threads, "device": device,
                     "dtype": "float32",
                     "train_sha256": hashlib.sha256(train_text.encode()).hexdigest(),
                     "validation_sha256": hashlib.sha256(valid_text.encode()).hexdigest()},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "platform": platform.platform(), "processor": platform.processor()},
        "parameters": sum(p.numel() for p in model.parameters()),
        "metrics": {"initial_validation_loss": initial_validation,
                    "final_validation_loss": final_validation,
                    "initial_train_loss": losses[0], "final_train_loss": losses[-1],
                    "train_loss_by_step": losses, "training_tokens": tokens,
                    "training_seconds": elapsed, "tokens_per_second": tokens / elapsed},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("steps", 30), ("batch-size", 8), ("seed", 7),
                          ("context", 32), ("width", 64), ("heads", 4),
                          ("layers", 2), ("eval-batches", 4), ("threads", 1)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--learning-rate", type=float, default=0.003)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = run(ModelConfig(context=a.context, width=a.width, heads=a.heads, layers=a.layers),
                 steps=a.steps, batch_size=a.batch_size, seed=a.seed,
                 learning_rate=a.learning_rate, eval_batches=a.eval_batches, threads=a.threads)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
