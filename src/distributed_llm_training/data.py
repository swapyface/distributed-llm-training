"""Deterministic byte tokenizer and next-token batches."""
import torch


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="strict")


def synthetic_corpus() -> tuple[str, str]:
    """Separate text templates, no model downloads or private data."""
    train = "".join(
        f"item {i % 16:02d}: value {(i * 3) % 16:02d}; status ok.\n"
        for i in range(512)
    )
    valid = "".join(
        f"item {i % 16:02d}: value {(i * 3) % 16:02d}; status check.\n"
        for i in range(128)
    )
    return train, valid


class TokenBatches:
    def __init__(self, tokens: list[int], context: int, seed: int):
        if context <= 0 or len(tokens) <= context:
            raise ValueError("corpus must be longer than context")
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.context = context
        self.generator = torch.Generator().manual_seed(seed)

    def batch(self, size: int, device: torch.device | str = "cpu", *,
              rank: int = 0, world_size: int = 1):
        """Sample one global batch, then materialize only this rank's equal shard.

        Every rank must use the same seed and call order. Sampling is with
        replacement, so distinct positions can happen to contain equal windows.
        """
        if size <= 0 or world_size <= 0 or size % world_size:
            raise ValueError("global batch size must be positive and divisible by world size")
        if not 0 <= rank < world_size:
            raise ValueError("rank must be within world size")
        starts = torch.randint(
            len(self.tokens) - self.context, (size,), generator=self.generator
        )
        local = size // world_size
        starts = starts[rank * local:(rank + 1) * local]
        indices = starts[:, None] + torch.arange(self.context + 1)
        windows = self.tokens[indices]
        return windows[:, :-1].to(device), windows[:, 1:].to(device)
