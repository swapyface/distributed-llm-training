import tempfile
import unittest
from pathlib import Path

import torch

from distributed_llm_training import checkpoint as ck
from distributed_llm_training.distributed import TrainingConfig
from distributed_llm_training.model import ModelConfig
from distributed_llm_training.recovery import recovery_benchmark, run_segment, assert_exact


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(context=8, width=16, heads=4, layers=1)
        self.cfg = TrainingConfig(steps=4, global_batch=4, eval_batches=1,
                                  schedule="cosine", warmup_steps=1, max_grad_norm=0.5)

    def test_manifest_and_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            meta = {"world_size": 2, "backend": "tp"}
            staging = ck.begin(root, 2)
            ck.write_rank(staging, 0, {"rank": 0, "step": 2, "x": torch.ones(3)})
            with self.assertRaises(FileNotFoundError):
                ck.validate(root, 2, meta)
            with self.assertRaises(FileNotFoundError):
                ck.publish(root, 2, meta)
            ck.write_rank(staging, 1, {"rank": 1, "step": 2, "x": torch.zeros(3)})
            final = ck.publish(root, 2, meta)
            self.assertTrue(torch.equal(ck.load_rank(root, 2, 1, meta)["x"], torch.zeros(3)))
            with self.assertRaises(ValueError):
                ck.validate(root, 2, {"world_size": 1, "backend": "tp"})
            with self.assertRaises(FileExistsError):
                ck.begin(root, 2)
            path = final / "rank-00001.pt"
            with path.open("r+b") as f:
                first = f.read(1)
                f.seek(0)
                f.write(bytes([first[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "integrity"):
                ck.validate(root, 2, meta)

    def test_periodic_checkpoint_and_resume_one_rank(self):
        reference, expected = run_segment(self.model, self.cfg, 1, "ddp",
                                          capture=True, isolated=False)
        with tempfile.TemporaryDirectory() as root:
            first, _ = run_segment(self.model, self.cfg, 1, "ddp", root=root,
                                   stop_step=2, interval=1, isolated=False)
            self.assertEqual([c["step"] for c in first["checkpoints"]], [1, 2])
            second, actual = run_segment(self.model, self.cfg, 1, "ddp", root=root,
                                         start_step=2, capture=True, isolated=False)
            assert_exact(expected, actual)
            self.assertEqual(reference["losses"], first["losses"] + second["losses"])
            with self.assertRaises(FileExistsError):
                run_segment(self.model, self.cfg, 1, "ddp", root=root, start_step=2, isolated=False)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_ddp_restart(self):
        report = recovery_benchmark(self.model, self.cfg, 2, "ddp", 2)
        self.assertTrue(report["correctness"]["exact_all_rank_state"])

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_sharded_restart(self):
        report = recovery_benchmark(self.model, self.cfg, 2, "sharded", 2)
        self.assertTrue(report["correctness"]["exact_all_rank_state"])

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo required")
    def test_tp_checkpointed_restart(self):
        report = recovery_benchmark(self.model, self.cfg, 2, "tp", 2, checkpoint_blocks=True)
        self.assertTrue(report["correctness"]["exact_all_rank_state"])


if __name__ == "__main__":
    unittest.main()
