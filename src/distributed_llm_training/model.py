"""Explicit decoder-only Transformer with causal attention."""
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    context: int = 32
    width: int = 64
    heads: int = 4
    layers: int = 2
    expansion: int = 4

    def __post_init__(self):
        for field in ("vocab_size", "context", "width", "heads", "layers", "expansion"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.vocab_size < 2:
            raise ValueError("vocab size must be at least two")


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.proj = nn.Linear(config.width, config.width)
        self.register_buffer(
            "mask", torch.ones(config.context, config.context, dtype=torch.bool).tril(),
            persistent=False,
        )

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(
            batch, length, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.masked_fill(~self.mask[:length, :length], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = CausalAttention(config)
        self.norm2 = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, config.width * config.expansion),
            nn.GELU(),
            nn.Linear(config.width * config.expansion, config.width),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab_size, config.width)
        self.position = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.layers)))
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be a [batch, sequence] int64 tensor")
        if tokens.shape[0] == 0 or not 0 < tokens.shape[1] <= self.config.context:
            raise ValueError("invalid batch size or context length")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions)
        return self.output(self.norm(self.blocks(x)))
