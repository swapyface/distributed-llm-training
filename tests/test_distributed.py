import unittest

import torch

from distributed_llm_training.data import TokenBatches
from distributed_llm_training.distributed import TrainingConfig, benchmark, execute, canonicalize_key_bias_gradient
from distributed_llm_training.model import Decoder, ModelConfig


class DistributedTests(unittest.TestCase):
    def test_rank_shards_match_global_batches(self):
        data = list(range(100))
        serial = TokenBatches(data, 8, 19)
        shards = [TokenBatches(data, 8, 19) for _ in range(4)]
        for _ in range(3):
            x, y = serial.batch(12)
            local = [b.batch(12, rank=r, world_size=4) for r, b in enumerate(shards)]
            self.assertTrue(torch.equal(torch.cat([pair[0] for pair in local]), x))
            self.assertTrue(torch.equal(torch.cat([pair[1] for pair in local]), y))

    def test_invalid_shards(self):
        batch = TokenBatches(list(range(40)), 8, 1)
        for args in ({"rank": 2, "world_size": 2}, {"world_size": 3}, {"world_size": 0}):
            with self.assertRaises(ValueError):
                batch.batch(8, **args)

    def test_invalid_world_size(self):
        model = ModelConfig(context=8, width=16, heads=4, layers=1)
        with self.assertRaises(ValueError):
            execute(model, TrainingConfig(global_batch=5), 2)

    def test_key_bias_projection_preserves_other_gradients(self):
        model = Decoder(ModelConfig(context=8, width=16, heads=4, layers=1))
        bias = model.blocks[0].attention.qkv.bias
        bias.grad = torch.ones_like(bias)
        canonicalize_key_bias_gradient(model)
        self.assertTrue(torch.equal(bias.grad[:16], torch.ones(16)))
        self.assertTrue(torch.equal(bias.grad[16:32], torch.zeros(16)))
        self.assertTrue(torch.equal(bias.grad[32:], torch.ones(16)))

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_two_rank_equivalence(self):
        model = ModelConfig(context=8, width=16, heads=4, layers=1)
        config = TrainingConfig(steps=4, global_batch=4, eval_batches=2)
        report = benchmark(model, config, [1, 2])
        self.assertEqual(len(report["runs"]), 2)
        self.assertEqual(report["runs"][1]["metrics"]["training_tokens"], 128)
        self.assertEqual(report["runs"][1]["workload"]["local_batch"], 2)
        self.assertTrue(report["correctness"][0]["all_ranks_match"])
        self.assertEqual(len(report["correctness"][0]["serial_comparisons"]), 2)

if __name__ == "__main__":
    unittest.main()
