"""Matrix dependency, provenance and real short-training integration checks."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fedtsi.architectures import inspect_architectures, normalize_architectures
from fedtsi.config import ROOT, load_config, training_values
from fedtsi.matrix import execute_matrix, load_matrix
from fedtsi.evaluation.matrix import summarize_matrix
from fedtsi.provenance import file_hash
from test_mixed_training import synthetic_data


class MatrixTest(unittest.TestCase):
    def test_paper_matrix_has_nine_methods_three_seeds_and_budget_dependency(self):
        path = ROOT / "configs/matrices/heterogeneity_paper.yaml"
        document, configs, order = load_matrix(path)
        self.assertEqual(len(configs), 9)
        self.assertEqual(document["seeds"], [0, 1, 2])
        self.assertLess(order.index("fedtsi"), order.index("fedtopk"))
        for config in configs.values():
            receipt = inspect_architectures(training_values(config))
            self.assertEqual(receipt["clients"], ["cnn"] * 7 + ["light-cnn"] * 7 + ["resnet18"] * 6)
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            previous = Path.cwd()
            try:
                os.chdir(temporary)
                # Resource paths belong to the installed package/check-out,
                # independently of the caller's current working directory.
                self.assertEqual(len(inspect_architectures(training_values(configs["fedtsi"]))["clients"]), 20)
            finally:
                os.chdir(previous)
            output = Path(temporary) / "no_writes"
            self.assertEqual(execute_matrix(path, output), 0)
            self.assertFalse(output.exists())

    def test_architecture_count_and_weight_averaging_are_rejected(self):
        values = training_values(load_config(ROOT / "configs/experiments/fedtsi_mixed_cifar100_dirichlet.yaml"))
        values["num_clients"] = 3
        with self.assertRaisesRegex(ValueError, "count differs"):
            inspect_architectures(values)
        values["num_clients"], values["algorithm"] = 20, "FedAvg"
        with self.assertRaisesRegex(ValueError, "does not support"):
            inspect_architectures(values)
        with self.assertRaisesRegex(ValueError, "Unsupported client"):
            normalize_architectures(["unknown"])

    def test_raw_paper_partition_defaults_are_not_silently_replaced(self):
        from fedtsi.data.mixed import audit_mixed_paper_data
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Cifar100").mkdir()
            (root / "Cifar100/train").write_bytes(b"fixture")
            values = training_values(load_config(ROOT / "configs/experiments/fedtsi_mixed_cifar100_dirichlet.yaml"))
            values.update(dataset="Cifar100", data_root=str(root))
            with self.assertRaisesRegex(ValueError, "FEDVIB_PARTITION"):
                audit_mixed_paper_data(values, {})
            with self.assertRaisesRegex(ValueError, "FEDVIB_MIN_CLIENT_SAMPLES"):
                audit_mixed_paper_data(values, {"FEDVIB_PARTITION": "dirichlet"})
            environment = {"FEDVIB_PARTITION": "dirichlet", "FEDVIB_MIN_CLIENT_SAMPLES": "80"}
            with patch("fedtsi.data.audit.audit_full_data", return_value={"content_check": {"total_images": 60000}}) as audit:
                report = audit_mixed_paper_data(values, environment)
                self.assertEqual(report["audit"]["content_check"]["total_images"], 60000)
                audit.assert_called_once()
            self.assertEqual(environment, {"FEDVIB_PARTITION": "dirichlet", "FEDVIB_MIN_CLIENT_SAMPLES": "80"})

    def test_real_two_seed_matrix_budget_comparison_and_verified_resume(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            data, manifest = synthetic_data(root)
            config = load_config(ROOT / "configs/experiments/fedtsi_mixed_cifar100_dirichlet.yaml")
            config["data"].update(data_root=str(data), num_clients=3, num_classes=3)
            config["model"]["paper_arch_manifest"] = str(manifest)
            config["runtime"].update(device="cpu", threads=1)
            config["training"].update(global_rounds=1, local_epochs=1, batch_size=2, join_ratio=1.0)
            config["evaluation"]["paper_protocol"] = False
            config["method"].update(vib_mask_warmup_rounds=0, vib_mask_anneal_rounds=0, vib_mask_threshold=100.0)
            full = root / "full.json"
            full.write_text(json.dumps(config), encoding="utf-8")
            topk_config = copy.deepcopy(config)
            topk_config["name"] = "mixed_topk_fixture"
            topk_config["method"].update(vib_ablation="magnitude_topk", vib_budget_manifest=None)
            topk_config["evaluation"]["paper_variant"] = "FedTopK"
            topk = root / "topk.json"
            topk.write_text(json.dumps(topk_config), encoding="utf-8")
            matrix = root / "matrix.json"
            matrix.write_text(json.dumps({"schema_version": 1, "name": "synthetic_mixed", "seeds": [0, 1], "methods": [
                {"key": "topk", "config": str(topk), "budget_source": "full"}, {"key": "full", "config": str(full)}]}), encoding="utf-8")
            output = root / "matrix_run"
            from fedtsi.cli import environment_report
            environment_report()  # Populate Windows platform probing before mocking task launches.
            actual_run = subprocess.run
            def captured(command, **kwargs):
                if not isinstance(command, list) or "fedtsi" not in command:
                    return actual_run(command, **kwargs)
                result = actual_run(command, capture_output=True, text=True, timeout=180, **kwargs)
                if result.returncode:
                    run_dir = Path(command[command.index("--run-dir") + 1])
                    log = (run_dir / "console.log").read_text(encoding="utf-8") if (run_dir / "console.log").exists() else ""
                    self.fail(result.stdout[-2000:] + result.stderr + log[-5000:])
                return result
            with patch("fedtsi.matrix.subprocess.run", side_effect=captured) as launched:
                self.assertEqual(execute_matrix(matrix, output, execute=True), 0)
                self.assertEqual(launched.call_count, 4)
            comparison = summarize_matrix(output, root / "summary")
            self.assertEqual(len(comparison["methods"]), 2)
            self.assertTrue(all(row["n_seeds"] == 2 for row in comparison["methods"]))
            for suffix in ("json", "csv", "md", "tex"):
                self.assertTrue((root / f"summary/comparison.{suffix}").exists())
            with patch("fedtsi.matrix.subprocess.run") as launched:
                self.assertEqual(execute_matrix(matrix, output, execute=True, resume=True), 0)
                launched.assert_not_called()
            with patch.dict(os.environ, {"FEDVIB_SPLIT_SEED": "999"}):
                with self.assertRaisesRegex(ValueError, "partition environment changed"):
                    execute_matrix(matrix, output, execute=True, resume=True)
            # A rejected resume must not prevent a subsequent valid retry.
            self.assertEqual(execute_matrix(matrix, output, execute=True, resume=True), 0)
            # Even internally valid per-method sampling must agree across methods.
            changed_run = output / "runs/topk_seed0"
            metric_path = next((changed_run / "results").glob("*_metrics.json"))
            original_metric = metric_path.read_bytes()
            metric = json.loads(original_metric)
            metric["selection_history"][0] = metric["selection_history"][0][::-1]
            metric_path.write_text(json.dumps(metric), encoding="utf-8")
            artifacts_path = changed_run / "artifacts.json"
            original_artifacts = artifacts_path.read_bytes()
            artifacts = json.loads(original_artifacts)
            artifacts[metric_path.relative_to(changed_run).as_posix()] = file_hash(metric_path)
            artifacts_path.write_text(json.dumps(artifacts), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different selected clients"):
                summarize_matrix(output, root / "incomparable")
            self.assertFalse((root / "incomparable").exists())
            metric_path.write_bytes(original_metric)
            artifacts_path.write_bytes(original_artifacts)
            # Replacing an external architecture assignment must invalidate resume.
            manifest.write_text(json.dumps({"clients": ["cnn", "resnet18", "light-cnn"]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "architecture assignment changed"):
                execute_matrix(matrix, output, execute=True, resume=True)


if __name__ == "__main__":
    unittest.main()
