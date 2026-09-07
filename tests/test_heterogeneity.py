"""Regression checks for mixed models, method controls, accounting and launching."""

import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fedtsi.runners.mixed_backbones import build_args, construct_server
from fedtsi.runners.heterogeneity import (
    ROOT, METHODS, build_parser, execute_task, load_configuration, read_json, result_row,
    validate_production_protocol, summarize, digest, write_json,
)
from fedtsi.data.audit import audit_full_data, resolve_dataset
from flcore.trainmodel.models import BaseHeadSplit


class Table2Test(unittest.TestCase):
    def test_frozen_protocol_and_manifest(self):
        args = build_parser().parse_args([])
        self.assertTrue(args.execute)
        self.assertFalse(build_parser().parse_args(["--dry-run"]).execute)
        protocol, architectures = load_configuration(args)
        self.assertEqual(protocol["table"], "TABLE II")
        self.assertEqual(protocol["training"]["global_rounds"], 200)
        self.assertEqual(protocol["training"]["seeds"], [0])
        self.assertEqual(architectures, ["cnn"] * 7 + ["light-cnn"] * 7 + ["resnet18"] * 6)
        self.assertEqual([m["key"] for m in protocol["methods"]], list(METHODS))

    def test_worker_gpu_and_startup_seed_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args(["--output-dir", tmp])
            (Path(tmp) / "logs").mkdir()
            with patch("fedtsi.runners.heterogeneity.subprocess.Popen") as mocked:
                mocked.return_value.pid = 1234
                mocked.return_value.wait.return_value = 0
                mocked.return_value.returncode = 0
                self.assertEqual(execute_task(args, "fedtsi", "7"), 0)
                environment = mocked.call_args.kwargs["env"]
                self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "7")
                self.assertEqual(environment["PYTHONHASHSEED"], "0")
                self.assertEqual(environment["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")

    def test_production_refuses_five_round_configuration(self):
        protocol = read_json(ROOT / "configs/protocols/heterogeneity_legacy.json")
        protocol["training"]["global_rounds"] = 5
        with self.assertRaisesRegex(ValueError, "global_rounds=200"):
            validate_production_protocol(protocol)

    def test_auto_data_selection_and_explicit_choice(self):
        protocol = read_json(ROOT / "configs/protocols/heterogeneity_legacy.json")
        def audit(root, candidate):
            name = candidate["dataset"]["name"]
            if name == "Cifar100_practical":
                raise ValueError("wrong partition")
            return {"root": str(root / name), "sha256": "example-hash"}
        with patch("fedtsi.data.audit.audit_full_data", side_effect=audit) as mocked:
            name, report = resolve_dataset(Path("data"), protocol)
            self.assertEqual(name, "Cifar100")
            self.assertEqual(mocked.call_count, 2)
            self.assertIn("wrong partition", report["selection"]["rejected_candidates"][0])
            # An explicit choice must not silently switch to another partition.
            with self.assertRaisesRegex(RuntimeError, "No valid full"):
                resolve_dataset(Path("data"), protocol, "Cifar100_practical")

    def test_full_data_check_rejects_small_test_fixture(self):
        protocol = read_json(ROOT / "configs/protocols/heterogeneity_legacy.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                folder = root / "Cifar100" / split
                folder.mkdir(parents=True)
                for client in range(20):
                    np.savez_compressed(folder / f"{client}.npz", data={
                        "x": np.zeros((3, 3, 32, 32), dtype=np.float32),
                        "y": np.array([0, 1, 2], dtype=np.int64),
                    })
            audit = {"layout": "prepared_federated_npz", "config": {
                "Size of samples for labels in clients": [[[0, 3], [1, 3], [2, 3]]] * 20,
            }}
            with patch("fedtsi.data.partition_audit.dataset_audit", return_value=audit):
                with self.assertRaisesRegex(ValueError, "60,000"):
                    audit_full_data(root, protocol)

    def test_final_table_exports_200_round_run_with_best_checkpoint_five(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args(["--output-dir", tmp, "--dataset", "Cifar100"])
            protocol, architectures = load_configuration(args)
            for method in protocol["methods"]:
                folder = Path(tmp) / f"{method['key']}_seed0"
                folder.mkdir()
                metrics = {
                    "seed": 0, "global_rounds": 200, "algorithm": method["algorithm"],
                    "paper_table": "heterogeneity", "ablation": method.get("vib_ablation"),
                    "architecture_manifest": architectures, "eval_rounds": list(range(201)),
                    "validation_macro_accuracy": [0.8 if i == 5 else 0.5 for i in range(201)],
                    "best_val_round": 5, "selection_history": [list(range(10))] * 200,
                    "communication": [{"uplink_bytes": 10, "downlink_bytes": 10}] * 200,
                    "communication_summary": {"total_bytes": 4000},
                    "macro_accuracy": [0.6], "p10_accuracy": [0.4],
                }
                write_json(folder / "metrics.json", metrics)
                write_json(folder / "metadata.json", {
                    "protocol": protocol, "architectures": architectures,
                    "dataset_audit": {"sha256": "test-data"}, "code_sha256": {}, "environment": {},
                })
                write_json(folder / "status.json", {"status": "complete"})
                write_json(folder / "result.json", {
                    "row": result_row(metrics, method, protocol, architectures),
                    "metrics_file": "metrics.json", "metrics_sha256": digest(folder / "metrics.json"),
                })
                broken = copy.deepcopy(metrics)
                broken["eval_rounds"] = list(range(6))
                with self.assertRaisesRegex(ValueError, "Validation history"):
                    result_row(broken, method, protocol, architectures)
            args.dataset = "auto"  # Offline re-summary reads the saved dataset name.
            summarize(args, METHODS)
            table = (Path(tmp) / "table_ii_seed0.md").read_text(encoding="utf-8")
            self.assertIn("completed 200 training rounds", table)
            self.assertIn("validation-selected round 5", table)
            self.assertEqual(table.count("| 60.00 | 40.00 |"), 3)
            self.assertTrue((Path(tmp) / "table_ii_seed0.csv").is_file())
            self.assertTrue((Path(tmp) / "table_ii_seed0.tex").is_file())

    def test_all_methods_train_evaluate_and_account_with_three_architectures(self):
        # Synthetic, reduced CPU integration check; never used as Table II data.
        # All three architecture types participate and produce real artifacts.
        torch.set_num_threads(1)
        protocol = read_json(ROOT / "configs/protocols/heterogeneity_legacy.json")
        protocol["dataset"]["num_clients"] = 3
        protocol["training"].update(global_rounds=1, local_epochs=1, batch_size=2, join_ratio=1.0)
        architectures = ["cnn", "light-cnn", "resnet18"]
        histories = []
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            manifest = root / "architectures.json"
            manifest.write_text(json.dumps({"clients": architectures}), encoding="utf-8")
            rng = np.random.default_rng(42)
            for split in ("train", "val", "test"):
                directory = root / "Cifar100" / split
                directory.mkdir(parents=True)
                for client in range(3):
                    np.savez_compressed(directory / f"{client}.npz", data={
                        "x": rng.normal(size=(6, 3, 32, 32)).astype(np.float32),
                        "y": np.array([0, 1, 2, 0, 1, 2], dtype=np.int64),
                    })
            for method in protocol["methods"]:
                with self.subTest(method=method["key"]):
                    torch.manual_seed(0)
                    np.random.seed(0)
                    work = root / method["key"] / "work"
                    work.mkdir(parents=True)
                    args = build_args(protocol, method, root, manifest, work, "cpu")
                    self.assertEqual(args.paper_table, "heterogeneity")
                    previous = Path.cwd()
                    try:
                        os.chdir(work)
                        with redirect_stdout(io.StringIO()):
                            server = construct_server(args, method)
                            if method["key"] == "fedtopo":
                                for client in server.clients:
                                    self.assertIsInstance(client.model, BaseHeadSplit)
                                    parameter_ids = {id(p) for group in client.optimizer.param_groups for p in group["params"]}
                                    self.assertEqual(parameter_ids, {id(p) for p in client.model.parameters()})
                            else:
                                self.assertEqual(server.ablation, method["vib_ablation"])
                            server.train()
                        raw = list((work.parent / "results").glob("*_metrics.json"))
                        self.assertEqual(len(raw), 1)
                        metrics = read_json(raw[0])
                        row = result_row(metrics, method, protocol, architectures)
                        self.assertEqual(row["best_val_round"], 1)
                        self.assertGreater(row["payload_mib"], 0)
                        histories.append(metrics["selection_history"])
                        if method["key"] == "dense_semantic":
                            for client in server.clients:
                                self.assertEqual(int(client.active_mask.sum()), 64)
                        # Reject corrupted accounting instead of exporting it.
                        broken = copy.deepcopy(metrics)
                        broken["communication_summary"]["total_bytes"] += 100
                        with self.assertRaisesRegex(ValueError, "Cumulative payload"):
                            result_row(broken, method, protocol, architectures)
                    finally:
                        os.chdir(previous)
                    del server
            self.assertEqual(histories[0], histories[1])
            self.assertEqual(histories[1], histories[2])


if __name__ == "__main__":
    unittest.main()
