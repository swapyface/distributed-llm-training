import math
import unittest

import torch

from distributed_llm_training.distributed import TrainingConfig, execute, compare_states
from distributed_llm_training.model import ModelConfig
from distributed_llm_training.optimization import learning_rate_at, autocast_context


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(context=8, width=16, heads=4, layers=1)

    def test_schedule_endpoints_and_warmup(self):
        rates = [learning_rate_at(i, 6, 0.01, schedule="cosine", warmup_steps=2,
                                  min_lr_ratio=0.2) for i in range(6)]
        self.assertAlmostEqual(rates[0], 0.005)
        self.assertAlmostEqual(rates[1], 0.01)
        self.assertAlmostEqual(rates[2], 0.01)
        self.assertAlmostEqual(rates[-1], 0.002)
        self.assertEqual(rates[2:], sorted(rates[2:], reverse=True))

    def test_invalid_configuration(self):
        for kwargs in ({"accumulation_steps": 3}, {"precision": "fp16"},
                       {"warmup_steps": 30}, {"max_grad_norm": 0}, {"min_lr_ratio": -1}):
            with self.assertRaises(ValueError):
                TrainingConfig(**kwargs).validate(2)

    def test_bf16_autocast(self):
        with autocast_context("bf16"):
            out = torch.nn.Linear(16, 16)(torch.ones(2, 16))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_accumulation_matches_single_batch(self):
        cfg = dict(steps=3, global_batch=4, eval_batches=1, max_grad_norm=0.5,
                   schedule="cosine", warmup_steps=1)
        baseline, a = execute(self.model, TrainingConfig(**cfg), 1, capture=True)
        accumulated, b = execute(self.model, TrainingConfig(**cfg, accumulation_steps=2), 1, capture=True)
        compare_states(a[0], b[0])
        torch.testing.assert_close(torch.tensor(baseline["metrics"]["train_loss_by_step"]),
                                   torch.tensor(accumulated["metrics"]["train_loss_by_step"]))
        self.assertEqual(accumulated["metrics"]["optimizer_updates"], 3)
        self.assertEqual(accumulated["metrics"]["training_tokens"], 96)
        self.assertGreater(max(accumulated["metrics"]["gradient_norm_by_step"]), 0.5)

    def test_bf16_training_finite_fp32_parameters(self):
        report, states = execute(self.model, TrainingConfig(steps=5, global_batch=4,
                                 precision="bf16", accumulation_steps=2, eval_batches=2), 1, capture=True)
        self.assertTrue(all(math.isfinite(x) for x in report["metrics"]["train_loss_by_step"]))
        self.assertTrue(all(p.dtype == torch.float32 for p in states[0]["parameters"].values()))
        self.assertLess(report["metrics"]["final_validation_loss"], report["metrics"]["initial_validation_loss"])
        self.assertEqual(report["workload"]["microbatch_per_rank"], 2)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_ddp_accumulation_and_bf16(self):
        cfg = dict(steps=3, global_batch=8, eval_batches=1, max_grad_norm=0.5)
        _, serial = execute(self.model, TrainingConfig(**cfg), 1, capture=True)
        _, distributed = execute(self.model, TrainingConfig(**cfg, accumulation_steps=2), 2, capture=True)
        for rank in distributed:
            compare_states(serial[0], rank)
        report, replicas = execute(self.model, TrainingConfig(**cfg, precision="bf16",
                                   accumulation_steps=2), 2, capture=True)
        compare_states(replicas[0], replicas[1])
        self.assertTrue(math.isfinite(report["metrics"]["final_validation_loss"]))

if __name__ == "__main__":
    unittest.main()
