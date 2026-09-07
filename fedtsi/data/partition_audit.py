"""Read-only protocol and partition-content audit, shared across runners."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Dict
import numpy as np
from fedtsi.provenance import file_hash

def dataset_audit(data_root: Path, protocol) -> Dict[str, object]:
    dataset = protocol["dataset"]
    root = data_root / dataset["name"]
    config_path = root / "config.json"
    expected = {
        "num_clients": dataset["num_clients"],
        "num_classes": dataset["num_classes"],
        "partition": dataset["partition"],
        "alpha": dataset["dirichlet_alpha"],
        "train_ratio": dataset["train_ratio"],
        "val_ratio": dataset["validation_ratio"],
        "test_ratio": dataset["test_ratio"],
        "data_seed": dataset["partition_seed"],
    }

    prepared_layout = (
        config_path.is_file()
        and all((root / split).is_dir() for split in ("train", "val", "test"))
    )
    raw_layout = (root / "train").is_file() and (root / "test").is_file()

    if prepared_layout:
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        mismatches = []
        for key, value in expected.items():
            actual = config.get(key)
            if isinstance(value, float):
                matches = actual is not None and np.isclose(float(actual), value)
            else:
                matches = actual == value
            if not matches:
                mismatches.append(f"{key}: expected {value!r}, got {actual!r}")
        label_statistics = config.get("Size of samples for labels in clients")
        unique_classes_per_client = None
        if (
            not isinstance(label_statistics, list)
            or len(label_statistics) != int(dataset["num_clients"])
        ):
            mismatches.append(
                "missing or invalid per-client label statistics in config.json"
            )
        else:
            unique_classes_per_client = [
                len({int(item[0]) for item in client_stats})
                for client_stats in label_statistics
            ]
            observed_classes = {
                int(item[0])
                for client_stats in label_statistics
                for item in client_stats
            }
            if len(observed_classes) != int(dataset["num_classes"]):
                mismatches.append(
                    "label statistics cover "
                    f"{len(observed_classes)} classes instead of "
                    f"{dataset['num_classes']}"
                )
            if (
                str(dataset["partition"]).lower() in {"dir", "dirichlet", "practical"}
                and unique_classes_per_client
                and all(count == 10 for count in unique_classes_per_client)
            ):
                mismatches.append(
                    "per-client label statistics contain exactly 10 classes "
                    "for every client, which is the repository's CIFAR-100 "
                    "pathological partition rather than Dirichlet alpha=0.1; "
                    "editing only config.json does not repartition the NPZ files"
                )
        paths = [config_path]
        for split in ("train", "val", "test"):
            for client_id in range(int(dataset["num_clients"])):
                path = root / split / f"{client_id}.npz"
                if not path.is_file():
                    mismatches.append(f"missing {path.relative_to(data_root)}")
                else:
                    paths.append(path)
        if mismatches:
            raise RuntimeError(
                "Dataset audit failed:\n- " + "\n- ".join(mismatches)
            )
        layout = "prepared_federated_npz"
    elif raw_layout:
        paths = [root / "train", root / "test"]
        meta_path = root / "meta"
        if meta_path.is_file():
            paths.append(meta_path)
        empty = [path for path in paths if path.stat().st_size == 0]
        if empty:
            raise RuntimeError(
                "Dataset audit failed; empty raw CIFAR-100 files:\n- "
                + "\n- ".join(str(path) for path in empty)
            )
        config = {
            **expected,
            "minimum_client_samples": dataset["minimum_client_samples"],
            "source_layout": "official_cifar100_python_files",
            "split_implementation": "system.utils.data_utils",
        }
        layout = "raw_cifar100_python"
    else:
        raise FileNotFoundError(
            "Cannot find CIFAR-100 under "
            f"{root}. Expected either prepared federated files "
            "Cifar100/config.json plus Cifar100/{train,val,test}/0.npz...19.npz, "
            "or official CIFAR-100 Python files Cifar100/train and "
            "Cifar100/test. See docs/REPRODUCIBILITY.md."
        )

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_hash(path)))
    return {
        "root": str(root.resolve()),
        "layout": layout,
        "config": config,
        "unique_classes_per_client": (
            unique_classes_per_client if prepared_layout else None
        ),
        "sha256": digest.hexdigest(),
        "files_hashed": len(paths),
    }


