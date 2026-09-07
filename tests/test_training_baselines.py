"""Exercise existing and adapted baselines through the canonical training dispatcher."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fedtsi.config import ROOT, as_argv, load_config, training_values
from fedtsi.options import build_parser


class BaselineDispatchTest(unittest.TestCase):
    def test_cifar_baselines_train_and_emit_native_paper_metrics(self):
        from fedtsi.training import run
        threads = torch.get_num_threads()
        previous = Path.cwd()
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), contextlib.ExitStack() as cleanup:
                cleanup.callback(os.chdir, previous)
                root = Path(temporary)
                data_root = root / "data"
                dataset = data_root / "Cifar10_practical"
                rng = np.random.default_rng(9)
                for split in ("train", "val", "test"):
                    (dataset / split).mkdir(parents=True)
                    for client in range(2):
                        data = {"x": rng.normal(size=(20, 3, 32, 32)).astype(np.float32), "y": np.tile(np.arange(10), 2)}
                        np.savez_compressed(dataset / split / f"{client}.npz", data=data)
                os.environ["FEDVIB_DATA_ROOT"] = str(data_root)
                for method in ("local_ce", "fedavg", "ditto", "fedproto", "fedgh", "fedtgp", "tinyproto_ft", "fedtopo"):
                    with self.subTest(method=method):
                        config = load_config(ROOT / f"configs/experiments/{method}_cifar10_dirichlet.yaml")
                        values = training_values(config)
                        values.update(device="cpu", num_clients=2, global_rounds=2, local_epochs=1, batch_size=10,
                                      server_epochs=1, goal="synthetic_baseline", save_folder_name=str(root / method / "items"))
                        args = build_parser().parse_args(as_argv(values))
                        work = root / method / "work"
                        work.mkdir(parents=True)
                        os.chdir(work)
                        # Call the dispatcher directly with a reduced synthetic
                        # fixture, as the existing adapter tests do. Public
                        # paper-mode execution still requires 200 rounds.
                        run(args)
                        paths = list((work.parent / "results").glob("*_metrics.json"))
                        self.assertEqual(len(paths), 1)
                        metrics = json.loads(paths[0].read_text())
                        self.assertEqual(metrics["algorithm"], config["method"]["algorithm"])
                        self.assertEqual(len(metrics["communication"]), 2)
                        self.assertTrue(np.isfinite(metrics["macro_accuracy"]))
                        self.assertIn(metrics["best_val_round"], (1, 2))
        finally:
            os.chdir(previous)
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
