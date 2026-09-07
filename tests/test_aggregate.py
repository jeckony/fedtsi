import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from fedtsi.config import ROOT, load_config
from fedtsi.evaluation.aggregate import aggregate
from fedtsi.provenance import file_hash


class AggregateTest(unittest.TestCase):
    def make_runs(self, root):
        runs = []
        for seed in range(3):
            run = root / f"seed{seed}"
            (run / "results").mkdir(parents=True)
            config = load_config(ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml")
            config["runtime"]["seed"] = seed
            config["training"]["global_rounds"] = 2
            config["evaluation"]["paper_protocol"] = False
            metrics = {"seed": seed, "dataset": "Cifar10_practical", "algorithm": "FedAdaMaskVIB",
                       "global_rounds": 2, "eval_rounds": [0, 1, 2], "validation_macro_accuracy": [0.1, 0.5, 0.6],
                       "best_val_round": 2, "macro_accuracy": [0.5 + seed * 0.1], "p10_accuracy": [0.2 + seed * 0.1],
                       "communication": [{"uplink_bytes": 10, "downlink_bytes": 20}] * 2,
                       "communication_summary": {"total_bytes": 60}}
            content = {
                "status.json": {"status": "complete"}, "resolved_config.json": config,
                "source_sha256.json": {"source.py": "a" * 64}, "dataset_layout.json": {"sha256": "b" * 64},
                "metadata.json": {"environment": {"packages": {"torch": "synthetic"}, "python": "synthetic"}},
                "torch_environment.json": {"torch": "synthetic"}, "results/fixture_metrics.json": metrics,
            }
            for name, value in content.items():
                (run / name).write_text(json.dumps(value), encoding="utf-8")
            (run / "artifacts.json").write_text(json.dumps({"results/fixture_metrics.json": file_hash(run / "results/fixture_metrics.json")}), encoding="utf-8")
            runs.append(run)
        return runs

    def test_sample_std_and_missing_duplicate_seed_rejection(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            runs = self.make_runs(root)
            summary = aggregate(runs, "0,1,2", root / "good")
            self.assertAlmostEqual(summary["mean_accuracy_pct_mean"], 60)
            self.assertAlmostEqual(summary["mean_accuracy_pct_std"], 10)
            with self.assertRaisesRegex(ValueError, "Seed set mismatch"):
                aggregate(runs[:2], "0,1,2", root / "missing")
            with self.assertRaisesRegex(ValueError, "Duplicate seed"):
                aggregate([runs[0], runs[0]], "0,1", root / "duplicate")

    def test_modified_metric_and_different_data_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = self.make_runs(root)
            metric = runs[0] / "results/fixture_metrics.json"
            original = metric.read_bytes()
            metric.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                aggregate(runs, "0,1,2", root / "tampered")
            metric.write_bytes(original)
            (runs[1] / "dataset_layout.json").write_text('{"sha256": "different"}')
            with self.assertRaisesRegex(ValueError, "data bytes"):
                aggregate(runs, "0,1,2", root / "different")


if __name__ == "__main__":
    unittest.main()
