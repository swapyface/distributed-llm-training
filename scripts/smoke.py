"""Exercise installed CLI commands and persisted artifacts end-to-end."""
import json
from pathlib import Path
import subprocess
import tempfile


def invoke(root, name, args):
    path = root / (name + ".json")
    subprocess.run(args + ["--output", str(path)], check=True, stdout=subprocess.DEVNULL, timeout=180)
    return json.loads(path.read_text())


def main():
    with tempfile.TemporaryDirectory(prefix="llm-e2e-") as directory:
        root = Path(directory)
        common = ["--context", "8", "--width", "16", "--layers", "1"]
        baseline = invoke(root, "baseline", ["llm-train", "--steps", "3", "--batch-size", "2", *common])
        assert baseline["metrics"]["training_tokens"] == 48
        tp = invoke(root, "tp", ["llm-train-tp", "--steps", "2", "--world-size", "2", "--global-batch", "2", *common])
        assert tp["correctness"]["matches"]
        checkpoint = root / "checkpoints"
        args = ["llm-train-recovery", "--backend", "sharded", "--steps", "4", "--world-size", "2",
                "--global-batch", "2", "--checkpoint-dir", str(checkpoint), *common]
        first = invoke(root, "stop", args + ["--stop-after", "2"])
        second = invoke(root, "resume", args + ["--resume-step", "2"])
        control = invoke(root, "control", ["llm-train-recovery", "--backend", "sharded", "--steps", "4",
                         "--cut", "2", "--world-size", "2", "--global-batch", "2", *common])
        assert first["losses"] + second["losses"] == control["uninterrupted"]["losses"]
        assert control["correctness"]["exact_all_rank_state"]
        assert (checkpoint / "step-00000004" / "manifest.json").exists()
        prof = invoke(root, "profile", ["llm-train-profile", "--steps", "2", "--warmup", "1", "--batch", "2",
                     "--trace", str(root / "trace.json"), *common])
        assert prof["correctness"]["exact_loss_trajectory"]
        assert (root / "trace.json").stat().st_size > 0
        print("Installed CLI integration: baseline, TP, checkpoint/resume, profiler passed.")


if __name__ == "__main__":
    main()
