import json
from pathlib import Path
import tempfile
import unittest

from distributed_llm_training.model import ModelConfig
from distributed_llm_training.profiling import run, _percentile
from distributed_llm_training.report import consolidate


class ReleaseTests(unittest.TestCase):
    def test_percentile(self):
        self.assertAlmostEqual(_percentile([10, 0, 5], .95), 9.5)
        self.assertEqual(_percentile([7], .95), 7)

    def test_profile_and_trace(self):
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d) / "trace.json"
            result = run(ModelConfig(context=8, width=16, heads=4, layers=1),
                         steps=2, warmup=1, batch=2, trace_path=trace)
            self.assertTrue(result["correctness"]["exact_loss_trajectory"])
            self.assertEqual(len(result["unprofiled"]["phase_latencies"]["step"]["samples_ms"]), 2)
            self.assertGreater(result["unprofiled"]["tokens_per_second"], 0)
            self.assertTrue(result["profiled"]["operators"])
            self.assertEqual(len(result["profiled"]["phases"]), 5)
            self.assertTrue(json.loads(trace.read_text())["traceEvents"])

    def test_consolidated_report_is_reproducible(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks"
        report = consolidate(root)
        self.assertEqual(report, json.loads((root / "summary.json").read_text()))
        self.assertEqual(len(report["matched_pairs"]), 3)
        self.assertTrue(report["recovery"]["correctness"]["exact_all_rank_state"])

    def test_missing_reports_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                consolidate(d)


if __name__ == "__main__":
    unittest.main()
