from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fedtsi.baselines.prototype import (
    _adaptive_margin,
    build_cps_masks,
    Table3FedTGP,
)
from fedtsi.runners.efficiency import (
    build_args,
    build_parser,
    canonical_hash,
    construct_server,
    core_hashes,
    dataset_audit,
    execute_task,
    load_protocol,
    method_by_key,
    parse_gpu_map,
    REPO_ROOT,
    DEFAULT_DATA_ROOT,
)
from fedtsi.evaluation.efficiency import first_target_round, validate_and_measure
from fedtsi.evaluation.timing import AggregationTimer
from flcore.trainmodel.models import BaseHeadSplit


class Table3ProtocolTest(unittest.TestCase):
    def test_protocol_has_exact_table_methods_and_valid_seeds(self):
        protocol = load_protocol()
        self.assertEqual(len(protocol["methods"]), 7)
        seeds = protocol["training"]["seeds"]
        self.assertEqual(seeds, [0])
        self.assertIsNone(build_parser().parse_args([]).seeds)
        self.assertEqual(build_parser().parse_args([]).device, "cuda")
        self.assertEqual(
            protocol["convergence"]["target_accuracy_pct"], 45.0
        )
        for path, digest in core_hashes().items():
            if not path.endswith("trainmodel/models.py"):
                self.assertEqual(digest, protocol["reference_core_sha256"][path])
        self.assertFalse(
            protocol["core_integrity"]["exact_reference_required"]
        )
        self.assertEqual(
            build_parser().parse_args([]).data_root,
            DEFAULT_DATA_ROOT,
        )
        self.assertEqual(
            DEFAULT_DATA_ROOT.as_posix().rstrip("/"),
            "/mnt/mydisk0/zhixinguangyu/jiang/federated-data",
        )
        self.assertEqual(protocol["dataset"]["name"], "Cifar100")

    def test_explicit_gpu_mapping(self):
        known = ["fedproto", "fedgh", "fedtgp"]
        self.assertEqual(
            parse_gpu_map("fedproto=7,fedgh:3,fedtgp=0", known),
            {"fedproto": "7", "fedgh": "3", "fedtgp": "0"},
        )
        with self.assertRaisesRegex(ValueError, "Duplicate method"):
            parse_gpu_map("fedproto=0,fedproto=1", known)
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            parse_gpu_map("fedproto=gpu0", known)

    def test_parallel_task_isolates_the_assigned_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(
                log_dir=Path(temporary),
                timeout_hours=1.0,
            )
            task = {
                "command": ["python", "worker.py"],
                "method": "fedtgp",
                "seed": 0,
                "gpu": "6",
            }
            with patch("fedtsi.runners.efficiency.subprocess.run") as mocked:
                mocked.return_value.returncode = 0
                code = execute_task(task, args, "parallel_gpu_map", 5)
            environment = mocked.call_args.kwargs["env"]
        self.assertEqual(code, 0)
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "6")
        self.assertEqual(environment["TABLE3_ASSIGNED_GPU"], "6")
        self.assertEqual(environment["TABLE3_PARALLEL_WIDTH"], "5")

    def test_dataset_audit_accepts_native_raw_cifar100_layout(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary)
            dataset_root = data_root / "Cifar100"
            dataset_root.mkdir()
            (dataset_root / "train").write_bytes(b"raw-train")
            (dataset_root / "test").write_bytes(b"raw-test")
            (dataset_root / "meta").write_bytes(b"raw-meta")
            audit = dataset_audit(data_root, protocol)
        self.assertEqual(audit["layout"], "raw_cifar100_python")
        self.assertEqual(audit["files_hashed"], 3)
        self.assertEqual(audit["config"]["data_seed"], 0)

    def test_dataset_audit_accepts_prepared_client_npz_layout(self):
        protocol = load_protocol()
        data = protocol["dataset"]
        config = {
            "num_clients": data["num_clients"],
            "num_classes": data["num_classes"],
            "partition": data["partition"],
            "alpha": data["dirichlet_alpha"],
            "train_ratio": data["train_ratio"],
            "val_ratio": data["validation_ratio"],
            "test_ratio": data["test_ratio"],
            "data_seed": data["partition_seed"],
            "Size of samples for labels in clients": [
                [((client_id * 5 + offset) % 100, 1) for offset in range(11)]
                for client_id in range(data["num_clients"])
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary)
            dataset_root = data_root / "Cifar100"
            dataset_root.mkdir()
            (dataset_root / "config.json").write_text(
                json.dumps(config), encoding="utf-8"
            )
            for split in ("train", "val", "test"):
                split_root = dataset_root / split
                split_root.mkdir()
                for client_id in range(data["num_clients"]):
                    (split_root / f"{client_id}.npz").write_bytes(b"npz")
            audit = dataset_audit(data_root, protocol)
        self.assertEqual(audit["layout"], "prepared_federated_npz")
        self.assertEqual(audit["files_hashed"], 61)

    def test_build_args_exports_frozen_raw_split_configuration(self):
        protocol = load_protocol()
        method = method_by_key(protocol, "fedproto")
        build_args(protocol, method, 0, Path("dataset"), "cpu")
        self.assertEqual(os.environ["FEDVIB_PARTITION"], "dir")
        self.assertEqual(os.environ["FEDVIB_ALPHA"], "0.1")
        self.assertEqual(os.environ["FEDVIB_SPLIT_SEED"], "0")

    def test_cps_masks_are_deterministic_and_exactly_sparse(self):
        left = build_cps_masks(12, 16, 8, 2026, pool_size=256)
        right = build_cps_masks(12, 16, 8, 2026, pool_size=256)
        self.assertTrue(left.equal(right))
        self.assertTrue((left.sum(dim=1) == 8).all())
        self.assertEqual(len(left.unique(dim=0)), 12)

    def test_fedtgp_single_class_round_uses_reference_threshold_fallback(self):
        margin = _adaptive_margin(
            {7: torch.zeros(8)},
            num_classes=100,
            threshold=100.0,
            device="cpu",
        )
        self.assertEqual(margin, 100.0)

    def test_fedtgp_nonfinite_prototype_is_not_hidden_by_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "non-finite prototype"):
            _adaptive_margin(
                {0: torch.zeros(8), 1: torch.full((8,), float("nan"))},
                num_classes=100,
                threshold=100.0,
                device="cpu",
            )

    def test_fedtgp_server_transaction_restores_finite_state(self):
        server = object.__new__(Table3FedTGP)
        server.tgp = torch.nn.Linear(3, 2)
        server.tgp_optimizer = torch.optim.SGD(server.tgp.parameters(), lr=0.1)
        server.server_update_rollback_rounds = []
        model_before = copy.deepcopy(server.tgp.state_dict())
        optimizer_before = copy.deepcopy(server.tgp_optimizer.state_dict())
        with torch.no_grad():
            next(server.tgp.parameters()).fill_(float("nan"))
        server._rollback_server_update(
            model_before,
            optimizer_before,
            round_idx=17,
            reason="unit-test non-finite parameter",
        )
        self.assertTrue(all(
            torch.isfinite(parameter).all()
            for parameter in server.tgp.parameters()
        ))
        self.assertEqual(server.server_update_rollback_rounds, [17])

    def test_first_target_round(self):
        self.assertEqual(
            first_target_round([0, 1, 2, 3], [0.1, 0.44, 0.45, 0.46], 0.45),
            2,
        )
        self.assertIsNone(
            first_target_round([0, 1, 2], [0.1, 0.2, 0.3], 0.45)
        )

    def test_complete_synthetic_run_set_passes_structural_gates(self):
        protocol = load_protocol()
        protocol_hash = canonical_hash(protocol)
        records = []
        selection = [
            [((round_idx + offset) % 20) for offset in range(10)]
            for round_idx in range(200)
        ]
        experiment_hashes = {
            "fedtsi/runners/efficiency.py": "a" * 64,
            "fedtsi/baselines/prototype.py": "b" * 64,
            "fedtsi/evaluation/timing.py": "c" * 64,
            "configs/protocols/efficiency_legacy.json": "d" * 64,
        }
        server_core_hashes = {
            path: "e" * 64 for path in protocol["reference_core_sha256"]
        }
        for method in protocol["methods"]:
            for seed in protocol["training"]["seeds"]:
                curve = [0.1 + 0.002 * round_idx for round_idx in range(201)]
                method_experiment_hashes = copy.deepcopy(experiment_hashes)
                if method["implementation"] == "local":
                    # Local methods do not execute the adapter implementation;
                    # their completed records remain valid after an adapter-only fix.
                    method_experiment_hashes["fedtsi/baselines/prototype.py"] = "f" * 64
                    method_experiment_hashes["fedtsi/runners/efficiency.py"] = "9" * 64
                elif method["key"] == "fedtopo":
                    # FedTopo does not execute the FedTGP/TinyProto classes and
                    # remains valid after a prototype-adapter-only repair.
                    method_experiment_hashes["fedtsi/baselines/prototype.py"] = "8" * 64
                    method_experiment_hashes["fedtsi/runners/efficiency.py"] = "7" * 64
                records.append({
                    "_source": f"{method['key']}_{seed}.json",
                    "status": "complete",
                    "method_key": method["key"],
                    "seed": seed,
                    "protocol_sha256": protocol_hash,
                    "environment_policy_passed": True,
                    "publication_environment_match": True,
                    "environment": {"gpu": "NVIDIA A100"},
                    "dataset_audit": {"sha256": "dataset"},
                    "protected_core_sha256": copy.deepcopy(
                        server_core_hashes
                    ),
                    "experiment_code_sha256": copy.deepcopy(
                        method_experiment_hashes
                    ),
                    "validation": {
                        "rounds": list(range(201)),
                        "macro_accuracy": curve,
                    },
                    "selection_history": copy.deepcopy(selection),
                    "aggregation_timing": {
                        "clock": "time.perf_counter_ns",
                        "cuda_synchronize": True,
                        "unit": "seconds",
                        "rounds": [
                            {
                                "round": round_idx,
                                "total_seconds": 0.001,
                                "components_seconds": {
                                    component: 0.001 / len(
                                        method["aggregation_components"]
                                    )
                                    for component in method[
                                        "aggregation_components"
                                    ]
                                },
                            }
                            for round_idx in range(1, 201)
                        ]
                    },
                })
        measured, summary, errors, _ = validate_and_measure(records, protocol)
        self.assertEqual(errors, [])
        self.assertEqual(
            len(measured),
            len(protocol["methods"]) * len(protocol["training"]["seeds"]),
        )
        self.assertEqual(len(summary), 7)
        self.assertTrue(all(row["n_seeds"] == 1 for row in summary))
        self.assertTrue(all(
            row["reporting_mode"] == "single_seed" for row in summary
        ))
        legacy_paths = {
            "fedtsi/runners/efficiency.py": "table3/run_table3.py",
            "fedtsi/baselines/prototype.py": "table3/baselines.py",
            "fedtsi/evaluation/timing.py": "table3/timing.py",
            "configs/protocols/efficiency_legacy.json": "table3/protocol.json",
        }
        archived = copy.deepcopy(records)
        for record in archived:
            record["experiment_code_sha256"] = {legacy_paths[key]: value for key, value in record["experiment_code_sha256"].items()}
        original_archive = copy.deepcopy(archived)
        self.assertEqual(validate_and_measure(archived, protocol)[2], [])
        self.assertEqual(archived, original_archive)

    def test_missing_baseline_adapters_complete_one_synthetic_update(self):
        protocol = copy.deepcopy(load_protocol())
        protocol["dataset"].update({"num_clients": 4, "num_classes": 4})
        protocol["training"].update({
            "global_rounds": 1,
            "join_ratio": 0.5,
            "local_epochs": 1,
            "batch_size": 4,
            "latent_dim": 8,
        })
        generator = torch.Generator().manual_seed(7)
        samples = [
            (torch.randn(3, 4, 4, generator=generator), torch.tensor(index % 4))
            for index in range(8)
        ]

        def fake_read_client_data(*_args, **_kwargs):
            return samples

        with patch(
            "flcore.servers.serverbase.read_client_data",
            side_effect=fake_read_client_data,
        ), patch(
            "flcore.clients.clientbase.read_client_data",
            side_effect=fake_read_client_data,
        ):
            for method_key in ("fedtgp", "tinyproto_ft", "fedtopo"):
                method = copy.deepcopy(method_by_key(protocol, method_key))
                method["server_epochs"] = 2
                if method_key == "tinyproto_ft":
                    method["cps_dimension"] = 4
                args = build_args(
                    protocol, method, seed=0, data_root=Path("."), device="cpu"
                )
                base = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(3 * 4 * 4, 8),
                    torch.nn.ReLU(),
                )
                args.model = BaseHeadSplit(base, torch.nn.Linear(8, 4))
                timer = AggregationTimer("cpu", 1)
                server, restorers = construct_server(args, method, timer)
                self.assertEqual(restorers, [])
                server.selected_clients = server.select_clients()
                if method_key in {"fedtgp", "tinyproto_ft"}:
                    for client in server.selected_clients:
                        client.set_protos(server.global_protos)
                        client.train()
                    if method_key == "fedtgp":
                        self.assertTrue(all(
                            len(client.optimizer.state) == 0
                            for client in server.selected_clients
                        ))
                    component = method["aggregation_components"][0]
                    with timer.measure(component):
                        server._receive_and_update()
                    self.assertEqual(len(server.global_protos), 4)
                    self.assertTrue(all(
                        torch.isfinite(value).all()
                        for value in server.global_protos.values()
                    ))
                else:
                    for client in server.selected_clients:
                        client.set_topology(
                            server.global_relation, server.global_confidence
                        )
                        client.train()
                    with timer.measure("aggregate_relation_topology"):
                        server._aggregate_relations()
                    self.assertTrue(torch.isfinite(server.global_relation).all())
                timer.finalize_round(1)
                self.assertEqual(len(timer.payload()["rounds"]), 1)
if __name__ == "__main__":
    unittest.main()
