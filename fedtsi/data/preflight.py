"""Read-only layout checks for the existing federated dataset directories."""
import hashlib
import json
import os
from pathlib import Path

# Kept equal to system/utils/data_utils.py; its implementation stays untouched.
DEFAULT_DATA_ROOT = "/mnt/mydisk0/zhixinguangyu/jiang/federated-data/"


def dataset_digest(dataset, paths):
    from fedtsi.provenance import file_hash
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(dataset).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def inspect_layout(values, environment=None):
    environment = os.environ if environment is None else environment
    root = Path(values.get("data_root") or environment.get("FEDVIB_DATA_ROOT") or DEFAULT_DATA_ROOT).resolve()
    dataset = root / values["dataset"]
    if not dataset.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset}. Existing data are never downloaded or moved automatically.")
    clients = values["num_clients"]
    if values["dataset"].lower() in {"cifar100", "cifar-100"} and (dataset / "train").is_file():
        if not (dataset / "test").is_file():
            raise ValueError("Raw CIFAR-100 requires both train and test files")
        return {"root": str(root), "dataset": str(dataset), "layout": "raw_cifar100_python", "num_clients": clients,
                "sha256": dataset_digest(dataset, [dataset / "train", dataset / "test"]),
                "note": "Raw partition follows the existing FEDVIB_* environment; no repartition performed by preflight"}
    config_file = dataset / "config.json"
    metadata = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else {}
    if "num_clients" in metadata and metadata["num_clients"] != clients:
        raise ValueError(f"Dataset has {metadata['num_clients']} clients but configuration requests {clients}; choose the matching configuration")
    if "num_classes" in metadata and metadata["num_classes"] != values["num_classes"]:
        raise ValueError("Dataset num_classes does not match the experiment")
    expected = {str(i) + ".npz" for i in range(clients)}
    for split in ("train", "val", "test"):
        actual = {path.name for path in (dataset / split).glob("*.npz")}
        if actual != expected:
            raise ValueError(f"{dataset / split}: expected exactly client IDs 0..{clients - 1}; missing={sorted(expected - actual)[:5]}, extra={sorted(actual - expected)[:5]}")
    return {"root": str(root), "dataset": str(dataset), "layout": "prepared_federated_npz", "num_clients": clients,
            "sha256": dataset_digest(dataset, [dataset / split / name for split in ("train", "val", "test") for name in expected]
                                     + ([config_file] if config_file.is_file() else [])),
            "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest() if config_file.is_file() else None,
            "note": "Layout checked; data content/source not certified by this check"}
