"""Versioned, checksummed rank-local checkpoints on a shared local filesystem."""
import hashlib
import json
import os
from pathlib import Path

import torch


VERSION = 1


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def step_path(root, step):
    if type(step) is not int or step < 1:
        raise ValueError("step must be a positive integer")
    return Path(root) / f"step-{step:08d}"


def begin(root, step):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    final = step_path(root, step)
    staging = final.with_name("." + final.name + ".incomplete")
    if final.exists():
        raise FileExistsError(final)
    # Never overwrite an interrupted checkpoint; operator can quarantine it.
    staging.mkdir()
    return staging


def write_rank(staging, rank, state):
    target = Path(staging) / f"rank-{rank:05d}.pt"
    with target.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    return target


def publish(root, step, metadata):
    final = step_path(root, step)
    staging = final.with_name("." + final.name + ".incomplete")
    files = []
    for rank in range(metadata["world_size"]):
        path = staging / f"rank-{rank:05d}.pt"
        files.append({"rank": rank, "name": path.name, "bytes": path.stat().st_size,
                      "sha256": digest(path)})
    manifest = {"schema_version": VERSION, "step": step, "metadata": metadata, "files": files}
    with (staging / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(staging)
    if final.exists():
        raise FileExistsError(final)
    os.rename(staging, final)
    sync_dir(root)
    return final


def validate(root, step, metadata):
    final = step_path(root, step)
    manifest = json.loads((final / "manifest.json").read_text())
    if manifest.get("schema_version") != VERSION or manifest.get("step") != step:
        raise ValueError("checkpoint version or step mismatch")
    if manifest.get("metadata") != metadata:
        raise ValueError("checkpoint workload, topology or runtime mismatch")
    files = manifest.get("files", [])
    if len(files) != metadata["world_size"]:
        raise ValueError("checkpoint rank count mismatch")
    for rank, entry in enumerate(files):
        name = f"rank-{rank:05d}.pt"
        if entry.get("rank") != rank or entry.get("name") != name:
            raise ValueError("checkpoint rank manifest mismatch")
        path = final / name
        if path.is_symlink() or path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"checkpoint integrity failure: {name}")
    return manifest


def load_rank(root, step, rank, metadata):
    # Validate all ranks before any tensor deserialization.
    validate(root, step, metadata)
    state = torch.load(step_path(root, step) / f"rank-{rank:05d}.pt",
                       map_location="cpu", weights_only=True)
    if state["step"] != step or state["rank"] != rank:
        raise ValueError("checkpoint payload identity mismatch")
    return state
