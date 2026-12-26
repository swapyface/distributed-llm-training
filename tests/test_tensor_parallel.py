import copy
import unittest

import torch
from torch import nn

from distributed_llm_training.distributed import TrainingConfig, canonicalize_key_bias_gradient
from distributed_llm_training.model import Decoder, ModelConfig
from distributed_llm_training.tensor_parallel import (
    ColumnParallelLinear, RowParallelLinear, TensorParallelDecoder, validate_tp,
)
from distributed_llm_training.tensor_parallel_training import compare_training, execute_tp
from distributed_llm_training.train import token_loss


class TensorParallelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.cfg = ModelConfig(context=8, width=16, heads=4, layers=1)

    def test_qkv_group_partition(self):
        layer = nn.Linear(2, 12)
        with torch.no_grad():
            layer.weight.copy_(torch.arange(24).reshape(12, 2))
            layer.bias.copy_(torch.arange(12))
        parts = [ColumnParallelLinear(layer, rank, 2, groups=3) for rank in range(2)]
        for rank, part in enumerate(parts):
            rows = torch.tensor([rank*2, rank*2+1, rank*2+4, rank*2+5, rank*2+8, rank*2+9])
            self.assertTrue(torch.equal(part.weight, layer.weight[rows]))
            self.assertTrue(torch.equal(part.bias, layer.bias[rows]))

    def test_column_row_partition_math(self):
        col, row = nn.Linear(4, 8), nn.Linear(8, 3)
        x = torch.randn(2, 4)
        columns = [ColumnParallelLinear(col, rank, 2) for rank in range(2)]
        rows = [RowParallelLinear(row, rank, 2) for rank in range(2)]
        partial = [torch.nn.functional.linear(torch.nn.functional.gelu(
            torch.nn.functional.linear(x, c.weight, c.bias)), r.weight)
            for c, r in zip(columns, rows)]
        torch.testing.assert_close(sum(partial) + rows[0].bias, row(torch.nn.functional.gelu(col(x))))
        for r in rows:
            torch.testing.assert_close(r.bias, row.bias)

    def test_parameter_storage_and_validation(self):
        full = Decoder(self.cfg)
        count = sum(p.numel() for p in full.parameters())
        rank0 = TensorParallelDecoder(copy.deepcopy(full), 0, 2)
        self.assertEqual(rank0.logical_parameters, count)
        self.assertLess(sum(p.numel() for p in rank0.parameters()), count)
        self.assertEqual(rank0.blocks[0].attention.local_heads, 2)
        for size in (0, 3, 8):
            with self.assertRaises(ValueError):
                validate_tp(self.cfg, size)
        for cfg in (TrainingConfig(precision="bf16"), TrainingConfig(accumulation_steps=2)):
            with self.assertRaises(ValueError):
                execute_tp(self.cfg, cfg, 1)

    def test_single_rank_logits_gradients_and_checkpoint(self):
        x = torch.randint(0, 256, (3, 8))
        y = torch.randint(0, 256, (3, 8))
        full = Decoder(self.cfg)
        loss = token_loss(full(x), y)
        loss.backward()
        canonicalize_key_bias_gradient(full)
        for checkpoint in (False, True):
            tp = TensorParallelDecoder(copy.deepcopy(full), 0, 1, checkpoint_blocks=checkpoint)
            tp.zero_grad(set_to_none=True)
            torch.testing.assert_close(tp(x), full(x))
            token_loss(tp(x), y).backward()
            tp.project_key_bias_gradients()
            for name, p in full.named_parameters():
                torch.testing.assert_close(tp.full_state(gradient=True)[name], p.grad)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_two_rank_training_matches_serial(self):
        # Odd global batch is legal for TP, unlike data-parallel batch splitting.
        cfg = TrainingConfig(steps=3, global_batch=3, eval_batches=1, max_grad_norm=0.5)
        result = compare_training(self.cfg, cfg, 2)
        self.assertTrue(result["correctness"]["matches"])
        self.assertLessEqual(result["correctness"]["parameters_max_abs"], 2e-6)
        self.assertLessEqual(result["correctness"]["gradients_max_abs"], 2e-6)
        self.assertGreater(result["persistent_payload_reduction"], 0.1)
        self.assertEqual(result["tensor_parallel"]["workload"]["local_batch"], 3)
        self.assertEqual(result["tensor_parallel"]["metrics"]["model_allreduces_per_update"], 4)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_four_rank_checkpointed_training_matches_serial(self):
        cfg = TrainingConfig(steps=2, global_batch=3, eval_batches=1, max_grad_norm=0.5)
        result = compare_training(self.cfg, cfg, 4, checkpoint_blocks=True)
        self.assertTrue(result["correctness"]["matches"])
        self.assertLessEqual(result["correctness"]["parameters_max_abs"], 2e-6)
        self.assertLessEqual(result["correctness"]["gradients_max_abs"], 2e-6)
        self.assertEqual(result["tensor_parallel"]["metrics"]["model_allreduces_per_update"], 6)


if __name__ == "__main__":
    unittest.main()
