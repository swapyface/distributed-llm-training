"""Consolidate measured reference reports without comparing unmatched workloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path


FILES = ("cpu-baseline.json", "ddp-cpu-reference.json", "ddp-correctness-reference.json",
         "optimization-cpu-reference.json", "sharded-cpu-reference.json", "tp-cpu-reference.json",
         "tp-checkpoint-cpu-reference.json", "recovery-cpu-reference.json")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid benchmark metric")
    return value


def consolidate(directory):
    root = Path(directory)
    raw, provenance = {}, []
    for name in FILES:
        data = (root / name).read_bytes()
        d = json.loads(data)
        if d.get("schema_version") != 1:
            raise ValueError(f"unsupported schema: {name}")
        raw[name] = d
        provenance.append({"file": name, "sha256": hashlib.sha256(data).hexdigest()})
    baseline = raw[FILES[0]]
    ddp = raw[FILES[1]]
    opt = raw[FILES[3]]
    rows = []
    for r in ddp["runs"]:
        rows.append({"ranks": r["workload"]["world_size"], "tokens_per_second": _number(r["metrics"]["tokens_per_second"]),
                     "speedup": _number(r["metrics"]["speedup_vs_one_process"])})
    paired = []
    for file, name, control, variant in ((FILES[4], "full-shard", "ddp", "sharded"),
        (FILES[5], "tensor-parallel", "serial", "tensor_parallel"),
        (FILES[6], "tensor-parallel-checkpointed", "serial", "tensor_parallel")):
        d = raw[file]
        a, b = d[control]["metrics"], d[variant]["metrics"]
        paired.append({"name": name, "source": file, "control": control,
                       "control_tokens_per_second": _number(a["tokens_per_second"]),
                       "variant_tokens_per_second": _number(b["tokens_per_second"]),
                       "persistent_payload_reduction": _number(d["persistent_payload_reduction"]),
                       "correctness": d["correctness"]})
    recovery = raw[FILES[7]]
    result = {"schema_version": 1, "sources": provenance,
              "comparison_boundary": "Compare only within each source experiment; hardware, schedules, and trial counts differ.",
              "baseline": {"parameters": baseline["parameters"], "tokens_per_second": _number(baseline["metrics"]["tokens_per_second"])},
              "ddp_scaling": rows, "ddp_correctness": raw[FILES[2]]["correctness"],
              "optimization": [{"precision": v["precision"], "accumulation_steps": v["accumulation_steps"],
                  "median_tokens_per_second": _number(v["median_tokens_per_second"]),
                  "trials": len(v["trials"])} for v in opt["variants"]],
              "matched_pairs": paired, "recovery": {"checkpoint": recovery["before_restart"]["checkpoints"][0],
                  "load_seconds": _number(recovery["after_restart"]["load_seconds"]), "correctness": recovery["correctness"]}}
    profile_path = root / "profile-cpu-reference.json"
    if profile_path.exists():
        data = profile_path.read_bytes()
        p = json.loads(data)
        if p.get("schema_version") != 1:
            raise ValueError("unsupported profile schema")
        provenance.append({"file": profile_path.name, "sha256": hashlib.sha256(data).hexdigest()})
        result["profile"] = {"workload": p["workload"], "environment": p["environment"],
                             "phase_latencies": {n: {k: _number(m[k]) for k in ("median_ms", "p95_ms")}
                                                for n, m in p["unprofiled"]["phase_latencies"].items()},
                             "top_operators": p["profiled"]["operators"][:5]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("benchmarks"))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    rendered = json.dumps(consolidate(a.directory), indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
