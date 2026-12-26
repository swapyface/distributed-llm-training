import math
import unittest

import torch
from torch.nn import functional as F

from distributed_llm_training.data import ByteTokenizer, TokenBatches, synthetic_corpus
from distributed_llm_training.model import Decoder, ModelConfig
from distributed_llm_training.train import run, token_loss


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(123)
        self.config = ModelConfig(context=8, width=16, heads=4, layers=1)
        self.model = Decoder(self.config)

    def test_tokenizer_round_trip(self):
        text = "hello, 世界 🌎"
        self.assertEqual(ByteTokenizer().decode(ByteTokenizer().encode(text)), text)

    def test_data_alignment_and_seed(self):
        data = list(range(40))
        x, y = TokenBatches(data, 8, 11).batch(4)
        x2, y2 = TokenBatches(data, 8, 11).batch(4)
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
        self.assertTrue(torch.equal(x, x2))
        self.assertTrue(torch.equal(y, y2))

    def test_distinct_corpora(self):
        train, valid = synthetic_corpus()
        self.assertNotEqual(train, valid)
        self.assertIn("status ok", train)
        self.assertIn("status check", valid)

    def test_invalid_config(self):
        for kw in ({"width": 10, "heads": 4}, {"layers": 0}, {"context": -1}):
            with self.assertRaises(ValueError):
                ModelConfig(**kw)

    def test_shape_and_invalid_input(self):
        self.assertEqual(self.model(torch.zeros(2, 8, dtype=torch.long)).shape, (2, 8, 256))
        for x in (torch.zeros(2, 9, dtype=torch.long), torch.zeros(2, 8),
                  torch.zeros(0, 8, dtype=torch.long)):
            with self.assertRaises(ValueError):
                self.model(x)

    def test_no_future_information(self):
        a = torch.tensor([[1, 2, 3, 4, 5, 6]])
        b = torch.tensor([[1, 2, 3, 9, 8, 7]])
        torch.testing.assert_close(self.model(a)[:, :3], self.model(b)[:, :3])

    def test_loss_matches_cross_entropy(self):
        x = torch.randint(256, (2, 8))
        y = torch.randint(256, (2, 8))
        logits = self.model(x)
        torch.testing.assert_close(token_loss(logits, y), F.cross_entropy(logits.transpose(1, 2), y))

    def test_backward_and_update(self):
        x = torch.randint(256, (2, 8))
        y = torch.randint(256, (2, 8))
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        before = self.model.token.weight.detach().clone()
        token_loss(self.model(x), y).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.model.parameters()))
        opt.step()
        self.assertFalse(torch.equal(before, self.model.token.weight))

    def test_training_convergence_and_reproducibility(self):
        opts = dict(steps=30, batch_size=4, eval_batches=2, seed=11, threads=1)
        a, b = run(self.config, **opts), run(self.config, **opts)
        m = a["metrics"]
        self.assertLess(m["final_validation_loss"], m["initial_validation_loss"])
        self.assertEqual(m["train_loss_by_step"], b["metrics"]["train_loss_by_step"])
        self.assertEqual(m["training_tokens"], 30 * 4 * 8)
        self.assertTrue(math.isfinite(m["tokens_per_second"]))
        self.assertGreater(m["tokens_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
