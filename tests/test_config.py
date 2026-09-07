import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fedtsi.cli import command_for, main
from fedtsi.config import ConfigError, ROOT, as_argv, load_config, training_values
from fedtsi.data.preflight import inspect_layout
from fedtsi.options import build_parser


class ConfigurationTest(unittest.TestCase):
    def test_every_experiment_validates_and_compiles(self):
        for path in (ROOT / "configs/experiments").glob("*.yaml"):
            with self.subTest(config=path.name):
                config = load_config(path)
                command, _ = command_for(config, ROOT / "tmp/test_plan")
                if config.get("runner", "training") == "training":
                    args = build_parser().parse_args(command[3:])
                    self.assertEqual(args.global_rounds, 200)
                    self.assertFalse(args.auto_break)
                    self.assertTrue(args.paper_protocol)
                    self.assertEqual(args.vib_latent_dim, 64)

    def test_core_and_data_reader_contracts_preserved(self):
        import ast
        baseline = json.loads((ROOT / "docs/refactoring/baseline_sha256.json").read_text())
        for path, expected in baseline.items():
            if path.endswith("trainmodel/models.py"):
                continue
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)
        contracts = json.loads((ROOT / "docs/refactoring/paper_model_ast_sha256.json").read_text())
        tree = ast.parse((ROOT / "system/flcore/trainmodel/models.py").read_text(encoding="utf-8"))
        actual = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                  for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        self.assertEqual(actual, contracts)

    def test_inheritance_keeps_dataset_names_and_schedule(self):
        config = load_config(ROOT / "configs/experiments/fedtsi_cifar100_pathological.yaml")
        values = training_values(config)
        self.assertEqual(values["dataset"], "Cifar100_pathological")
        self.assertEqual(values["paper_partition"], "pathological")
        self.assertEqual(values["vib_gate_warmup_rounds"], 20)
        self.assertEqual(values["vib_mask_anneal_rounds"], 20)
        self.assertIsNone(values["data_root"])

    def test_rejects_typos_and_wrong_scalar_types(self):
        config_path = ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml"
        for override in ("runtime.seeed=1", "runtime.seed=true", "runtime.seed=-1", "training.auto_break='false'", "training.batch_size=0", "runtime.device=bogus"):
            with self.subTest(override=override), self.assertRaises(ConfigError):
                load_config(config_path, [override])

    def test_rejects_duplicate_keys_and_inheritance_cycles(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.yaml"
            path.write_text("name: a\nname: b\n")
            with self.assertRaisesRegex(ConfigError, "unique"):
                load_config(path)
            path.write_text("extends: bad.yaml\n")
            with self.assertRaisesRegex(ConfigError, "cycle"):
                load_config(path)

    def test_false_does_not_become_true_in_legacy_argparse(self):
        args = build_parser().parse_args(as_argv({"auto_break": False, "random_join_ratio": False, "paper_protocol": True}))
        self.assertFalse(args.auto_break)
        self.assertFalse(args.random_join_ratio)
        self.assertTrue(args.paper_protocol)

    def test_preview_is_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "never_created"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--config", str(ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml"), "--run-dir", str(output)]), 0)
            self.assertFalse(output.exists())

    def test_configuration_import_does_not_load_torch(self):
        completed = subprocess.run([sys.executable, "-c", "import fedtsi.config, sys; assert 'torch' not in sys.modules"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_seed_gpu_and_output_isolation(self):
        config = load_config(ROOT / "configs/experiments/fedtsi_cifar10_dirichlet.yaml", ["runtime.seed=7", 'runtime.device_id="3"'])
        run_dir = ROOT / "tmp/isolated"
        command, env = command_for(config, run_dir)
        self.assertEqual(env["PYTHONHASHSEED"], "7")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual(env["FEDTSI_WORK_DIR"], str(run_dir / "work"))
        self.assertEqual(build_parser().parse_args(command[3:]).seed, 7)

    def test_dataset_client_mismatch_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "WISDM").mkdir()
            (root / "WISDM/config.json").write_text('{"num_clients": 102}')
            with self.assertRaisesRegex(ValueError, "102 clients.*72"):
                inspect_layout({"data_root": str(root), "dataset": "WISDM", "num_clients": 72, "num_classes": 18})

    def test_legacy_modules_are_aliases_to_canonical_modules(self):
        import system.main as old
        import fedtsi.training as new
        self.assertIs(old, new)


if __name__ == "__main__":
    unittest.main()
