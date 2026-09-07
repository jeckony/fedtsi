"""Actual baseline updates with all three model architectures through one entry."""
import contextlib
import gc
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


def synthetic_data(root):
    dataset = root / "data/Cifar100_practical"
    rng = np.random.default_rng(17)
    for split in ("train", "val", "test"):
        (dataset / split).mkdir(parents=True)
        for client in range(3):
            np.savez_compressed(dataset / split / f"{client}.npz", data={
                "x": rng.normal(size=(6, 3, 32, 32)).astype(np.float32),
                "y": np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)})
    (dataset / "config.json").write_text('{"num_clients":3,"num_classes":3}', encoding="utf-8")
    manifest = root / "architectures.json"
    manifest.write_text(json.dumps({"clients": ["cnn", "light-cnn", "resnet18"]}), encoding="utf-8")
    return dataset.parent, manifest


class MixedTrainingTest(unittest.TestCase):
    def test_eight_methods_train_with_distinct_backbones_and_shared_sampling(self):
        from fedtsi.training import run
        previous, threads = Path.cwd(), torch.get_num_threads()
        histories = []
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), contextlib.ExitStack() as cleanup:
                cleanup.callback(os.chdir, previous)
                root = Path(temporary)
                data, manifest = synthetic_data(root)
                os.environ["FEDVIB_DATA_ROOT"] = str(data)
                for method in ("local_ce", "fedproto", "fedgh", "fedtgp", "tinyproto_ft", "fedtopo", "dense_semantic", "fedtsi"):
                    with self.subTest(method=method):
                        values = training_values(load_config(ROOT / f"configs/experiments/{method}_mixed_cifar100_dirichlet.yaml"))
                        work = root / method / "work"
                        work.mkdir(parents=True)
                        values.update(device="cpu", num_clients=3, num_classes=3, global_rounds=1, batch_size=2,
                                      local_epochs=1, join_ratio=1.0, server_epochs=1, paper_arch_manifest=str(manifest),
                                      goal="synthetic_mixed", save_folder_name=str(root / method / "items"))
                        args = build_parser().parse_args(as_argv(values))
                        os.chdir(work)
                        # Public paper validation still enforces 200 rounds and 7/7/6.
                        # This reduced fixture calls the same dispatcher directly.
                        run(args)
                        files = list((work.parent / "results").glob("*_metrics.json"))
                        self.assertEqual(len(files), 1)
                        metrics = json.loads(files[0].read_text())
                        self.assertEqual(metrics["architecture_manifest"], ["cnn", "light-cnn", "resnet18"])
                        self.assertEqual(len(metrics["communication"]), 1)
                        self.assertEqual(metrics["best_val_round"], 1)
                        histories.append(metrics["selection_history"])
                        if method == "local_ce":
                            self.assertEqual(metrics["communication_summary"]["total_bytes"], 0)
                        else:
                            self.assertGreater(metrics["communication_summary"]["total_bytes"], 0)
                        del args
                        gc.collect()
            self.assertTrue(all(history == histories[0] for history in histories))
        finally:
            os.chdir(previous)
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
