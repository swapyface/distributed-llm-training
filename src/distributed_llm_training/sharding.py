"""Educational CPU full-shard primitives; independent of native CUDA FSDP."""
from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from .model import Decoder


@dataclass(frozen=True)
class ShardLayout:
    elements: int
    world_size: int

    def __post_init__(self):
        if type(self.elements) is not int or self.elements <= 0:
            raise ValueError("element count must be positive")
        if type(self.world_size) is not int or self.world_size <= 0:
            raise ValueError("world size must be positive")

    @property
    def shard_size(self):
        return math.ceil(self.elements / self.world_size)

    @property
    def padded_size(self):
        return self.shard_size * self.world_size

    def partition(self, vector, rank):
        if vector.ndim != 1 or vector.numel() != self.elements:
            raise ValueError("flat vector does not match shard layout")
        if not 0 <= rank < self.world_size:
            raise ValueError("rank out of range")
        padded = torch.zeros(self.padded_size, dtype=vector.dtype, device=vector.device)
        padded[:self.elements].copy_(vector.detach())
        return padded.narrow(0, rank * self.shard_size, self.shard_size).clone()


def gathered(shard, world_size):
    if world_size == 1:
        return shard.clone()
    output = torch.empty(shard.numel() * world_size, dtype=shard.dtype, device=shard.device)
    dist.all_gather_into_tensor(output, shard.contiguous())
    return output


class GatherShard(torch.autograd.Function):
    """Gather full layer weights; backward returns the averaged local gradient shard."""

    @staticmethod
    def forward(ctx, shard, world_size):
        ctx.world_size = world_size
        ctx.shard_size = shard.numel()
        return gathered(shard, world_size)

    @staticmethod
    def backward(ctx, full_grad):
        if ctx.world_size == 1:
            return full_grad.contiguous(), None
        output = torch.empty(ctx.shard_size, dtype=full_grad.dtype, device=full_grad.device)
        dist.reduce_scatter_tensor(output, full_grad.contiguous(), op=dist.ReduceOp.SUM)
        return output.div_(ctx.world_size), None


class ShardedUnit(nn.Module):
    """Own one flat local shard; reconstruct parameters only inside a layer call."""

    def __init__(self, module, rank, world_size, *, key_bias_width=None):
        super().__init__()
        self.rank, self.world_size = rank, world_size
        parameters = list(module.named_parameters())
        self.specs = []
        offset = 0
        for name, parameter in parameters:
            self.specs.append((name, parameter.shape, offset, parameter.numel()))
            offset += parameter.numel()
        self.layout = ShardLayout(offset, world_size)
        vector = torch.cat([p.detach().flatten() for _, p in parameters])
        self.shard = nn.Parameter(self.layout.partition(vector, rank))
        # The template contains shape-only meta parameters. CPU buffers (causal
        # masks) are stored separately and passed explicitly to functional_call.
        self.buffers_cpu = {name: b.detach().clone() for name, b in module.named_buffers()}
        object.__setattr__(self, "template", module.to("meta"))
        self.key_bias_width = key_bias_width

    def views(self, full):
        return {name: full.narrow(0, offset, size).view(shape)
                for name, shape, offset, size in self.specs}

    def _call(self, shard, x):
        full = GatherShard.apply(shard, self.world_size)
        return functional_call(self.template, (self.views(full), self.buffers_cpu), (x,), strict=True)

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            # Reentrant checkpoint runs forward without autograd, discarding
            # gathered layer weights; backward re-gathers and recomputes.
            # Passing the shard explicitly also supports integer token inputs.
            return checkpoint(self._call, self.shard, x, use_reentrant=True)
        return self._call(self.shard, x)

    @torch.no_grad()
    def project_key_bias_gradient(self):
        if self.key_bias_width is None or self.shard.grad is None:
            return
        width = self.key_bias_width
        name, _, offset, size = next(s for s in self.specs if s[0] == "attention.qkv.bias")
        if size != 3 * width:
            raise RuntimeError("unexpected QKV bias shape")
        shard_start = self.rank * self.layout.shard_size
        start = max(offset + width, shard_start)
        stop = min(offset + 2 * width, shard_start + self.layout.shard_size)
        if stop > start:
            self.shard.grad[start - shard_start:stop - shard_start].zero_()

    @torch.no_grad()
    def full_state(self, gradient=False):
        vector = self.shard.grad if gradient else self.shard.detach()
        if vector is None:
            raise RuntimeError("gradient unavailable")
        return {name: value.detach().clone() for name, value in
                self.views(gathered(vector, self.world_size)).items()}


class ShardedDecoder(nn.Module):
    """Layer-wise fully sharded decoder with replicated non-parameter buffers."""

    def __init__(self, model: Decoder, rank: int, world_size: int):
        super().__init__()
        self.config = model.config
        self.token = ShardedUnit(model.token, rank, world_size)
        self.position = ShardedUnit(model.position, rank, world_size)
        self.blocks = nn.ModuleList(
            ShardedUnit(block, rank, world_size, key_bias_width=model.config.width)
            for block in model.blocks
        )
        self.norm = ShardedUnit(model.norm, rank, world_size)
        self.output = ShardedUnit(model.output, rank, world_size)

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be a [batch, sequence] int64 tensor")
        if tokens.shape[0] == 0 or not 0 < tokens.shape[1] <= self.config.context:
            raise ValueError("invalid batch size or context length")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions)
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x))

    def units(self):
        yield "token", self.token
        yield "position", self.position
        for index, block in enumerate(self.blocks):
            yield f"blocks.{index}", block
        yield "norm", self.norm
        yield "output", self.output

    def project_key_bias_gradients(self):
        for block in self.blocks:
            block.project_key_bias_gradient()

    def full_state(self, gradient=False):
        result = {}
        for prefix, unit in self.units():
            result.update({f"{prefix}.{name}": value
                           for name, value in unit.full_state(gradient).items()})
        return result

    @property
    def logical_parameters(self):
        return sum(unit.layout.elements for _, unit in self.units())

    @property
    def largest_gather_bytes(self):
        return max(unit.layout.padded_size * unit.shard.element_size() for _, unit in self.units())


def tensor_payload_bytes(model, optimizer):
    """Count actual persistent parameter, gradient and optimizer tensor payloads."""
    parameters = sum(p.numel() * p.element_size() for p in model.parameters())
    gradients = sum(p.grad.numel() * p.grad.element_size()
                    for p in model.parameters() if p.grad is not None)
    state = sum(t.numel() * t.element_size() for values in optimizer.state.values()
                for t in values.values() if isinstance(t, torch.Tensor))
    return {"parameter_bytes": parameters, "gradient_bytes": gradients,
            "optimizer_state_bytes": state, "total_bytes": parameters + gradients + state}


@torch.no_grad()
def sharded_grad_norm(model, world_size, max_norm=None):
    squared = torch.zeros((), dtype=torch.float64)
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.double().square().sum()
    if world_size > 1:
        dist.all_reduce(squared, op=dist.ReduceOp.SUM)
    norm = squared.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("non-finite global gradient norm")
    if max_norm is not None:
        factor = min(1.0, max_norm / (norm.item() + 1e-6))
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(factor)
    return norm.item()
