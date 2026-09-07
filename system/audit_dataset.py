#!/usr/bin/env python
"""Fail-fast audit for saved FedDFPA-style federated dataset partitions."""

import argparse
import json
from pathlib import Path

import numpy as np


def load_client(path):
    with path.open("rb") as handle:
        value = np.load(handle, allow_pickle=True)["data"].tolist()
    if not isinstance(value, dict) or "x" not in value or "y" not in value:
        raise ValueError(f"Invalid client NPZ payload: {path}")
    if len(value["x"]) != len(value["y"]):
        raise ValueError(f"Feature/label length mismatch: {path}")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument(
        "--partition", required=True,
        choices=["practical", "pathological", "natural"],
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    dataset_root = Path(args.data_root) / args.dataset
    config_path = dataset_root / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"Missing dataset config: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    errors = []
    warnings = []
    if int(config.get("num_clients", -1)) != args.num_clients:
        errors.append("config num_clients does not match the experiment")
    if int(config.get("num_classes", -1)) != args.num_classes:
        errors.append("config num_classes does not match the experiment")
    if args.partition == "practical":
        if config.get("partition") not in {"dir", "dirichlet", "practical"}:
            errors.append("practical partition is not marked Dirichlet")
        if not np.isclose(float(config.get("alpha", np.nan)), args.alpha):
            errors.append(f"Dirichlet alpha is not {args.alpha}")
    elif args.partition == "pathological":
        if config.get("partition") not in {"pat", "pathological", "path"}:
            errors.append("pathological partition is not marked pathological")

    expected_local_classes = 2 if args.num_classes == 10 else 10
    per_client = []
    total_samples = 0
    for client_id in range(args.num_clients):
        splits = {}
        for split in ("train", "val", "test"):
            path = dataset_root / split / f"{client_id}.npz"
            if not path.is_file():
                errors.append(f"missing {split} client file {client_id}")
                continue
            splits[split] = load_client(path)
        if len(splits) != 3:
            continue
        counts = {name: len(data["y"]) for name, data in splits.items()}
        if min(counts.values()) <= 0:
            errors.append(f"client {client_id} has an empty split")
        labels = {
            name: set(np.asarray(data["y"], dtype=np.int64).tolist())
            for name, data in splits.items()
        }
        if not labels["val"].issubset(labels["train"]):
            errors.append(f"client {client_id} has validation-only labels")
        if not labels["test"].issubset(labels["train"]):
            errors.append(f"client {client_id} has test-only labels")
        union = set().union(*labels.values())
        if (
            args.partition == "pathological"
            and len(union) != expected_local_classes
        ):
            errors.append(
                f"client {client_id} has {len(union)} classes; expected "
                f"{expected_local_classes}"
            )
        count = sum(counts.values())
        total_samples += count
        ratios = {name: value / count for name, value in counts.items()}
        # Stratification and integer rounding make exact 0.8/0.1/0.1
        # impossible for small class counts; deviations above 2 percentage
        # points indicate a mismatched split recipe.
        if max(
            abs(ratios["train"] - 0.8),
            abs(ratios["val"] - 0.1),
            abs(ratios["test"] - 0.1),
        ) > 0.02:
            warnings.append(
                f"client {client_id} split ratios are {ratios}"
            )
        per_client.append({
            "client_id": client_id,
            "counts": counts,
            "ratios": ratios,
            "num_classes": len(union),
            "labels": sorted(union),
        })

    normalized_dataset = args.dataset.lower().replace("-", "").replace("_", "")
    if normalized_dataset.startswith(("cifar10", "cifar100")):
        if total_samples != 60000:
            errors.append(
                f"CIFAR total sample count is {total_samples}, expected 60000"
            )

    report = {
        "status": "PASS" if not errors else "FAIL",
        "dataset_root": str(dataset_root.resolve()),
        "partition": args.partition,
        "num_clients": len(per_client),
        "total_samples": total_samples,
        "errors": errors,
        "warnings": warnings,
        "clients": per_client,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
