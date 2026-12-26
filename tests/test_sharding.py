import unittest

import torch

from distributed_llm_training.distributed import TrainingConfig
from distributed_llm_training.model import Decoder, ModelConfig
from distributed_llm_training.sharding import ShardLayout, ShardedDecoder
from distributed_llm_training.sharded_training import compare_training, execute_sharded


class ShardingTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(context=8, width=15, heads=3, layers=1)

    def test_padding_and_coverage(self):
        layout = ShardLayout(7, 3)
        vector = torch.arange(7, dtype=torch.float32)
        shards = [layout.partition(vector, rank) for rank in range(3)]
        self.assertEqual(layout.shard_size, 3)
        self.assertTrue(torch.equal(torch.cat(shards)[:7], vector))
        self.assertEqual(torch.cat(shards)[7:].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            layout.partition(vector, 3)

    def test_meta_templates_no_full_parameters(self):
        original = Decoder(self.model)
        count = sum(p.numel() for p in original.parameters())
        sharded = ShardedDecoder(original, 0, 2)
        self.assertEqual(sharded.logical_parameters, count)
        self.assertLess(sum(p.numel() for p in sharded.parameters()), count)
        for _, unit in sharded.units():
            self.assertTrue(all(p.is_meta for p in unit.template.parameters()))
            self.assertFalse(unit.shard.is_meta)

    def test_one_rank_equivalence(self):
        cfg = TrainingConfig(steps=3, global_batch=4, eval_batches=1, max_grad_norm=0.5)
        report = compare_training(self.model, cfg, 1)
        self.assertTrue(report["correctness"]["matches"])
        self.assertEqual(report["sharded"]["metrics"]["padding_elements_across_ranks"], 0)

    def test_reject_unsupported_precision_and_accumulation(self):
        for cfg in (TrainingConfig(precision="bf16"), TrainingConfig(accumulation_steps=2)):
            with self.assertRaises(ValueError):
                execute_sharded(self.model, cfg, 1)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_two_rank_full_shard(self):
        cfg = TrainingConfig(steps=3, global_batch=4, eval_batches=1, max_grad_norm=0.5)
        report = compare_training(self.model, cfg, 2)
        self.assertTrue(report["correctness"]["matches"])
        self.assertGreater(report["persistent_payload_reduction"], 0.45)
        self.assertLess(report["sharded"]["metrics"]["allocated_parameter_elements_per_rank"],
                        report["ddp"]["parameters"])


if __name__ == "__main__":
    unittest.main()
