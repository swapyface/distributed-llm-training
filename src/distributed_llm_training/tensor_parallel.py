"""Educational tensor parallelism with explicit autograd collective semantics."""
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def validate_tp(config, world_size):
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("tensor parallel size must be positive")
    if config.heads % world_size:
        raise ValueError("attention heads must be divisible by tensor parallel size")
    if config.width * config.expansion % world_size:
        raise ValueError("MLP hidden size must be divisible by tensor parallel size")


class CopyToTensorParallel(torch.autograd.Function):
    """Replicated input: identity forward, SUM of partial input gradients."""
    @staticmethod
    def forward(ctx, x, world_size):
        ctx.world_size = world_size
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        if ctx.world_size > 1:
            grad = grad.contiguous().clone()
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        return grad, None


class ReduceFromTensorParallel(torch.autograd.Function):
    """Partial output: SUM forward, identity backward (one logical loss)."""
    @staticmethod
    def forward(ctx, x, world_size):
        if world_size > 1:
            x = x.contiguous().clone()
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _column_slice(tensor, rank, world_size, groups):
    # QKV uses three contiguous groups, each partitioned independently by head.
    return torch.cat([g.chunk(world_size, dim=0)[rank]
                      for g in tensor.chunk(groups, dim=0)], dim=0).detach().clone()


class ColumnParallelLinear(nn.Module):
    def __init__(self, linear, rank, world_size, *, groups=1):
        super().__init__()
        if not 0 <= rank < world_size or linear.out_features % (groups * world_size):
            raise ValueError("invalid column partition")
        self.world_size = world_size
        self.weight = nn.Parameter(_column_slice(linear.weight, rank, world_size, groups))
        self.bias = (nn.Parameter(_column_slice(linear.bias, rank, world_size, groups))
                     if linear.bias is not None else None)

    def forward(self, x):
        return F.linear(CopyToTensorParallel.apply(x, self.world_size), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def __init__(self, linear, rank, world_size):
        super().__init__()
        if not 0 <= rank < world_size or linear.in_features % world_size:
            raise ValueError("invalid row partition")
        self.world_size = world_size
        self.weight = nn.Parameter(linear.weight.chunk(world_size, dim=1)[rank].detach().clone())
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None

    def forward(self, x):
        # Bias is replicated and added exactly once, after summing partial outputs.
        y = ReduceFromTensorParallel.apply(F.linear(x, self.weight), self.world_size)
        return y if self.bias is None else y + self.bias


class ParallelAttention(nn.Module):
    def __init__(self, attention, rank, world_size):
        super().__init__()
        self.local_heads = attention.heads // world_size
        self.head_width = attention.head_width
        self.qkv = ColumnParallelLinear(attention.qkv, rank, world_size, groups=3)
        self.proj = RowParallelLinear(attention.proj, rank, world_size)
        self.register_buffer("mask", attention.mask.detach().clone(), persistent=False)

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.local_heads,
                                     self.head_width).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        weights = torch.softmax(scores.masked_fill(~self.mask[:length, :length], float("-inf")), dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(batch, length, -1))


class ParallelBlock(nn.Module):
    def __init__(self, block, rank, world_size):
        super().__init__()
        self.norm1, self.norm2 = block.norm1, block.norm2
        self.attention = ParallelAttention(block.attention, rank, world_size)
        self.mlp = nn.Sequential(ColumnParallelLinear(block.mlp[0], rank, world_size),
                                 nn.GELU(), RowParallelLinear(block.mlp[2], rank, world_size))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TensorParallelDecoder(nn.Module):
    def __init__(self, model, rank, world_size, *, checkpoint_blocks=False):
        super().__init__()
        validate_tp(model.config, world_size)
        if not 0 <= rank < world_size:
            raise ValueError("rank out of range")
        self.config, self.rank, self.world_size = model.config, rank, world_size
        self.checkpoint_blocks = checkpoint_blocks
        self.logical_parameters = sum(p.numel() for p in model.parameters())
        self.token, self.position = model.token, model.position
        self.blocks = nn.ModuleList(ParallelBlock(b, rank, world_size) for b in model.blocks)
        self.norm, self.output = model.norm, model.output

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be a [batch, sequence] int64 tensor")
        if tokens.shape[0] == 0 or not 0 < tokens.shape[1] <= self.config.context:
            raise ValueError("invalid batch size or context length")
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=True)
            else:
                x = block(x)
        return self.output(self.norm(x))

    @staticmethod
    def partition(name):
        """Return partition axis and independent group count, or None for replicas."""
        if name.endswith(("attention.qkv.weight", "attention.qkv.bias")):
            return (0, 3)
        if name.endswith(("attention.proj.weight", "mlp.2.weight")):
            return (1, 1)
        if name.endswith(("mlp.0.weight", "mlp.0.bias")):
            return (0, 1)
        return None

    @torch.no_grad()
    def project_key_bias_gradients(self):
        local_width = self.config.width // self.world_size
        for block in self.blocks:
            block.attention.qkv.bias.grad[local_width:2 * local_width].zero_()

    @torch.no_grad()
    def clip_grad_norm(self, max_norm=None):
        squared = torch.zeros((), dtype=torch.float64)
        for name, p in self.named_parameters():
            if p.grad is not None and (self.rank == 0 or self.partition(name) is not None):
                squared += p.grad.double().square().sum()
        if self.world_size > 1:
            dist.all_reduce(squared, op=dist.ReduceOp.SUM)
        norm = squared.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("non-finite global gradient norm")
        if max_norm is not None:
            scale = min(1.0, max_norm / (norm.item() + 1e-6))
            for p in self.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        return norm.item()

    @torch.no_grad()
    def full_state(self, *, gradient=False):
        """Only for small-model correctness tests; all ranks participate."""
        result = {}
        for name, p in self.named_parameters():
            local = (p.grad if gradient else p.detach()).contiguous()
            if self.world_size == 1:
                result[name] = local.clone()
                continue
            parts = [torch.empty_like(local) for _ in range(self.world_size)]
            dist.all_gather(parts, local)
            spec = self.partition(name)
            if spec is None:
                for other in parts[1:]:
                    torch.testing.assert_close(other, parts[0], rtol=1e-5, atol=1e-7,
                                               msg=lambda msg: f"replica {name}: {msg}")
                result[name] = parts[0]
            else:
                axis, groups = spec
                # QKV reconstruction interleaves rank slices within each group.
                split = [part.chunk(groups, dim=axis) for part in parts]
                result[name] = torch.cat([torch.cat([s[g] for s in split], dim=axis)
                                          for g in range(groups)], dim=axis)
        return result
