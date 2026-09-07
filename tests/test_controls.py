"""Control selection must reject incomparable runs and never optimize test scores."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from fedtsi.config import ROOT, load_config, training_values
from fedtsi.controls import plan_grid, prepare_topk, select_grid, verify_budget, read
from fedtsi.provenance import file_hash


class ControlsTest(unittest.TestCase):
    def fixture(self, directory, seed=0, threshold=1.0, payload=100, validation=0.6, algorithm="FedAdaMaskVIB"):
        (directory / "results").mkdir(parents=True)
        config = load_config(ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml")
        config["runtime"]["seed"] = seed
        config["data"]["num_clients"] = 2
        config["training"]["global_rounds"] = 2
        config["evaluation"]["paper_protocol"] = False
        config["method"].update(algorithm=algorithm, vib_mask_threshold=threshold)
        metrics = {"seed": seed, "dataset": config["data"]["dataset"], "algorithm": algorithm,
                   "global_rounds": 2, "eval_rounds": [0, 1, 2], "best_val_round": 2,
                   "validation_macro_accuracy": [0.1, 0.2, validation], "macro_accuracy": 1 - validation,
                   "communication": [{"uplink_bytes": payload / 4, "downlink_bytes": payload / 4}] * 2,
                   "communication_summary": {"total_bytes": payload}}
        files = {"resolved_config.json": config, "status.json": {"status": "complete"},
                 "source_sha256.json": {"source.py": "fixture"}, "dataset_layout.json": {"sha256": "data"},
                 "metadata.json": {"environment": {"packages": {}, "python": "fixture"}},
                 "torch_environment.json": {}, "results/fixture_metrics.json": metrics}
        for name, value in files.items():
            (directory / name).write_text(json.dumps(value), encoding="utf-8")
        np.savez_compressed(directory / "results/fixture_diagnostics.npz", client_mask_history=np.ones((2, 2, 64), dtype=np.uint8))
        (directory / "artifacts.json").write_text(json.dumps({p.relative_to(directory).as_posix(): file_hash(p) for p in (directory / "results").iterdir()}), encoding="utf-8")
        return directory

    def test_budget_selection_reports_unmatched_and_requires_exact_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = [self.fixture(root / f"c{t}_{s}", s, t, p) for t, p in ((0.5, 150), (1.0, 90)) for s in (0, 1)]
            references = [self.fixture(root / f"ref{s}", s, payload=100, algorithm="FedGH") for s in (0, 1)]
            report = select_grid(candidates, "method.vib_mask_threshold", "0,1", root / "selected", references)
            self.assertEqual(report["selected"]["value"], 1.0)
            self.assertFalse(report["within_tolerance"])
            self.assertFalse(report["test_accuracy_used_for_selection"])
            with self.assertRaisesRegex(ValueError, "exactly the declared seeds"):
                select_grid(candidates[:-1], "method.vib_mask_threshold", "0,1", root / "incomplete", references)
            (candidates[0] / "dataset_layout.json").write_text('{"sha256":"other"}')
            with self.assertRaisesRegex(ValueError, "different data"):
                select_grid(candidates, "method.vib_mask_threshold", "0,1", root / "mixed", references)

    def test_validation_selection_ignores_test_accuracy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = [self.fixture(root / "a", threshold=0.5, validation=0.8),
                          self.fixture(root / "b", threshold=1.0, validation=0.6)]
            report = select_grid(candidates, "method.vib_mask_threshold", "0", root / "selected")
            self.assertEqual(report["selected"]["value"], 0.5)
            self.assertEqual(report["criterion"], "validation_macro_accuracy")

    def test_budget_rejects_wrong_seed_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.fixture(root / "source")
            prepared = prepare_topk(source, root / "prepared")
            values = training_values(load_config(prepared / "experiment.json"))
            layout, sources, environment = {"sha256": "data"}, {"source.py": "fixture"}, {"packages": {}, "python": "fixture"}
            self.assertIsNotNone(verify_budget(values, layout, sources, environment))
            values["seed"] = 1
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify_budget(values, layout, sources, environment)
            values["seed"] = 0
            with (prepared / "budget.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "file changed"):
                verify_budget(values, layout, sources, environment)

    def test_grid_validates_before_writing_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = ROOT / "configs/experiments/ditto_cifar10_dirichlet.yaml"
            output = plan_grid(config, "method.mu", "[0.01,0.1,1.0]", "0,1", root / "grid")
            self.assertEqual(len(list(output.glob("trial_*.json"))), 6)
            with self.assertRaises(FileExistsError):
                plan_grid(config, "method.mu", "[0.01]", "0", output)
            with self.assertRaises(ValueError):
                plan_grid(config, "method.mu", '["bad"]', "0", root / "invalid")
            self.assertFalse((root / "invalid").exists())

    def test_capacity_control_has_active_parameters_and_fixed_interface(self):
        from fedtsi.training import build_parser
        from fedtsi.capacity import capacity_matched_sensor, trainable_count
        args = build_parser().parse_args(["--device", "cpu", "--num_classes", "18"])
        model = capacity_matched_sensor(args)
        self.assertLessEqual(model.capacity_report["relative_difference"], 0.01)
        self.assertEqual(trainable_count(model), model.capacity_report["matched_parameters"])
        self.assertEqual(model.bottleneck.out_features, 64)
        output = model(torch.randn(2, 6, 32))
        self.assertEqual(tuple(output.shape), (2, 18))
        output.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
