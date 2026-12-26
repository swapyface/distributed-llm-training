"""Run matched precision/accumulation variants in isolated CPU processes."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def run(trials=3, steps=40, global_batch=8, context=32, width=64, layers=2):
    if trials <= 0 or steps <= 1 or global_batch <= 0 or global_batch % 2:
        raise ValueError("positive trials, steps > 1 and positive even global batch required")
    variants = [("fp32", 1), ("fp32", 2), ("bf16", 1), ("bf16", 2)]
    samples = {variant: [] for variant in variants}
    for trial in range(trials):
        # Reverse the order on alternating rounds to reduce ordering bias.
        for precision, accumulation in variants if trial % 2 == 0 else reversed(variants):
            cmd = [sys.executable, "-m", "distributed_llm_training.distributed",
                   "--world-sizes", "1", "--skip-verification", "--steps", str(steps),
                   "--global-batch", str(global_batch), "--context", str(context),
                   "--width", str(width), "--layers", str(layers),
                   "--precision", precision, "--accumulation-steps", str(accumulation),
                   "--schedule", "cosine", "--warmup-steps", "1", "--max-grad-norm", "1"]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180)
            samples[(precision, accumulation)].append(json.loads(result.stdout)["runs"][0])
    runs = []
    for (precision, accumulation), reports in samples.items():
        metrics = [r["metrics"] for r in reports]
        rss = [m["peak_rank_rss_bytes"] for m in metrics if m["peak_rank_rss_bytes"] is not None]
        runs.append({"precision": precision, "accumulation_steps": accumulation,
                     "trials": reports, "median_tokens_per_second": statistics.median(
                         m["tokens_per_second"] for m in metrics),
                     "median_peak_rss_bytes": statistics.median(rss) if rss else None,
                     "median_final_validation_loss": statistics.median(
                         m["final_validation_loss"] for m in metrics)})
    return {"schema_version": 1, "variants": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("trials", 3), ("steps", 40), ("global-batch", 8), ("context", 32),
                          ("width", 64), ("layers", 2)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.trials, args.steps, args.global_batch, args.context, args.width, args.layers)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
