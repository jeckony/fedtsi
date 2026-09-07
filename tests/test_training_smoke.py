"""Real CPU training through the public CLI, using temporary synthetic NPZ data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from fedtsi.config import ROOT, load_config


class TrainingSmokeTest(unittest.TestCase):
    def test_config_to_training_to_metrics_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data_root = directory / "data"
            dataset = data_root / "Cifar10_practical"
            rng = np.random.default_rng(14)
            for split in ("train", "val", "test"):
                (dataset / split).mkdir(parents=True)
                for client in range(2):
                    data = {"x": rng.normal(size=(20, 3, 32, 32)).astype(np.float32), "y": np.tile(np.arange(10), 2)}
                    np.savez_compressed(dataset / split / f"{client}.npz", data=data)
            (dataset / "config.json").write_text('{"num_clients": 2, "num_classes": 10}')
            config = load_config(ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml")
            config["name"] = "synthetic_smoke"
            config["data"].update(data_root=str(data_root), num_clients=2)
            config["runtime"].update(device="cpu", threads=1, seed=3)
            config["training"].update(global_rounds=2, local_epochs=1, batch_size=10)
            config["method"].update(vib_mask_warmup_rounds=0, vib_mask_anneal_rounds=0, vib_mask_threshold=100.0)
            config["evaluation"]["paper_protocol"] = False
            path = directory / "smoke.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            output = directory / "run"
            command = [sys.executable, "-m", "fedtsi", "run", "--config", str(path), "--run-dir", str(output), "--execute"]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
            log = (output / "console.log").read_text(encoding="utf-8") if (output / "console.log").exists() else ""
            self.assertEqual(completed.returncode, 0, completed.stderr + log[-6000:])
            self.assertEqual(json.loads((output / "status.json").read_text())["status"], "complete")
            metrics_files = list((output / "results").glob("*_metrics.json"))
            self.assertEqual(len(metrics_files), 1)
            metrics = json.loads(metrics_files[0].read_text())
            self.assertEqual(metrics["seed"], 3)
            self.assertEqual(metrics["global_rounds"], 2)
            self.assertEqual(metrics["ablation"], "full")
            self.assertTrue((output / "training_args.json").is_file())
            self.assertTrue((output / "dataset_layout.json").is_file())
            from fedtsi.evaluation.aggregate import aggregate
            summary = aggregate([output], "3", directory / "summary")
            self.assertEqual(summary["n_seeds"], 1)
            self.assertIsNone(summary["mean_accuracy_pct_std"])
            # Actual full-run diagnostics -> generated budget -> actual Top-K run.
            from fedtsi.controls import prepare_topk
            prepared = prepare_topk(output, directory / "topk_config")
            topk_output = directory / "topk_run"
            topk = subprocess.run([sys.executable, "-m", "fedtsi", "run", "--config",
                                   str(prepared / "experiment.json"), "--run-dir", str(topk_output), "--execute"],
                                  cwd=ROOT, capture_output=True, text=True, timeout=180)
            topk_log = (topk_output / "console.log").read_text(encoding="utf-8") if (topk_output / "console.log").exists() else ""
            self.assertEqual(topk.returncode, 0, topk.stderr + topk_log[-4000:])
            with np.load(prepared / "budget.npz", allow_pickle=False) as budget, np.load(next((topk_output / "results").glob("*_diagnostics.npz")), allow_pickle=False) as actual:
                self.assertTrue((budget["client_mask_history"].sum(axis=-1) < 64).any())
                np.testing.assert_array_equal(budget["client_mask_history"].sum(axis=-1), actual["client_mask_history"].sum(axis=-1))
            self.assertTrue((topk_output / "budget_input.json").exists())
            self.assertEqual(aggregate([topk_output], "3", directory / "topk_summary")["n_seeds"], 1)
            original_metrics = metrics_files[0].read_bytes()
            repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(metrics_files[0].read_bytes(), original_metrics)


if __name__ == "__main__":
    unittest.main()
