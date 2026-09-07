#!/usr/bin/env python
"""Prepare the frozen CIFAR-100 Dir(0.1), 20-client, 8:1:1 partition."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.environ.get(
    "FEDVIB_DATA_ROOT",
    "/mnt/mydisk0/zhixinguangyu/jiang/federated-data/",
))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=(
            "Root that will contain Cifar100; defaults to the "
            "server's /mnt/mydisk0/zhixinguangyu/jiang/federated-data/ directory."
        ),
    )
    parser.add_argument(
        "--rawdata-root",
        type=Path,
        default=None,
        help=(
            "Torchvision CIFAR-100 download/cache directory; defaults to "
            "<data-root>/raw/Cifar100."
        ),
    )
    args = parser.parse_args()
    dataset_dir = (args.data_root / "Cifar100").resolve()
    rawdata_root = (
        args.rawdata_root
        if args.rawdata_root is not None
        else args.data_root / "raw/Cifar100"
    ).resolve()
    command = [
        sys.executable,
        str(REPO_ROOT / "dataset/generate_Cifar100.py"),
        "noniid",
        "balance",
        "dir",
    ]
    env = os.environ.copy()
    env.update({
        "PFL_DATASET_DIR": str(dataset_dir),
        "PFL_RAWDATA_ROOT": str(rawdata_root),
        "PFL_NUM_CLIENTS": "20",
        "PFL_ALPHA": "0.1",
        "PFL_DATA_SEED": "0",
        "PFL_BATCH_SIZE": "64",
        "PFL_TRAIN_RATIO": "0.8",
        "PFL_VAL_RATIO": "0.1",
        "PFL_MIN_CLIENT_SAMPLES": "80",
        "PFL_DIRICHLET_MAX_RETRIES": "100",
    })
    print("Dataset directory:", dataset_dir)
    print("Raw CIFAR-100 cache:", rawdata_root)
    print("Command:", subprocess.list2cmdline(command))
    print(
        "Frozen environment: PFL_NUM_CLIENTS=20, PFL_ALPHA=0.1, "
        "PFL_DATA_SEED=0, split=0.8/0.1/0.1"
    )
    if not args.execute:
        print("Dry-run only; add --execute to download/partition CIFAR-100.")
        return 0
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
