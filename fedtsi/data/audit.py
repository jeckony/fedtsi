"""Select and audit the full CIFAR-100 inputs used for the production table."""

import copy
import pickle

import numpy as np


def _labels(images, labels, path, raw=False):
    labels = np.asarray(labels)
    shape = (len(labels), 3072) if raw else (len(labels), 3, 32, 32)
    if labels.ndim != 1 or not len(labels) or np.shape(images) != shape:
        raise ValueError(f"Invalid CIFAR-100 image/label shapes: {path}")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= 100:
        raise ValueError(f"Invalid CIFAR-100 class labels: {path}")
    if not np.isfinite(images).all():
        raise ValueError(f"Non-finite CIFAR-100 image values: {path}")
    return np.bincount(labels, minlength=100)


def audit_full_data(data_root, protocol):
    from fedtsi.data.partition_audit import dataset_audit

    audit = dataset_audit(data_root, protocol)
    root = data_root / protocol["dataset"]["name"]
    totals = np.zeros(100, dtype=np.int64)
    split_sizes = {}
    client_class_counts = []
    if audit["layout"] == "raw_cifar100_python":
        if protocol["dataset"]["name"] != "Cifar100":
            raise ValueError("The existing raw-data loader requires the directory name Cifar100.")
        for split, expected in (("train", 50000), ("test", 10000)):
            path = root / split
            with path.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            images = payload.get("data", payload.get(b"data"))
            labels = payload.get("fine_labels", payload.get(b"fine_labels"))
            counts = _labels(images, labels, path, raw=True)
            split_sizes[split] = int(counts.sum())
            if split_sizes[split] != expected:
                raise ValueError(f"{path}: production run requires {expected} images, found {counts.sum()}.")
            totals += counts
            del payload, images, labels
    else:
        per_client = np.zeros((20, 100), dtype=np.int64)
        for split in ("train", "val", "test"):
            split_sizes[split] = 0
            for client in range(20):
                path = root / split / f"{client}.npz"
                with np.load(path, allow_pickle=True) as archive:
                    data = archive["data"].item()
                counts = _labels(data["x"], data["y"], path)
                totals += counts
                per_client[client] += counts
                split_sizes[split] += int(counts.sum())
                del data
        # Check the actual contents, not just the declared partition metadata.
        statistics = audit["config"]["Size of samples for labels in clients"]
        for client, declared in enumerate(statistics):
            declared_counts = np.zeros(100, dtype=np.int64)
            for label, count in declared:
                declared_counts[int(label)] += int(count)
            if not np.array_equal(declared_counts, per_client[client]):
                raise ValueError(f"Client {client}: NPZ class counts disagree with config.json.")
        client_class_counts = (per_client > 0).sum(axis=1).tolist()
        if all(count == 10 for count in client_class_counts):
            raise ValueError("Actual NPZ data has 10 classes on every client; this is the pathological partition.")
    if int(totals.sum()) != 60000 or not np.all(totals == 600):
        raise ValueError(
            f"Production Table II requires all 60,000 CIFAR-100 images (600 per class); "
            f"found {int(totals.sum())}. Reduced test data is not accepted."
        )
    audit["content_check"] = {
        "total_images": int(totals.sum()), "class_counts": totals.tolist(),
        "source_split_sizes": split_sizes, "client_class_counts": client_class_counts,
        "scope": "shape, finite values, full class/sample counts and prepared partition metadata; not image provenance",
    }
    return audit


def resolve_dataset(data_root, protocol, requested="auto"):
    # Prefer the user's already prepared Dirichlet partition used by old runs.
    # Do not rename, regenerate, download or overwrite any data here.
    names = ("Cifar100_practical", "Cifar100") if requested == "auto" else (requested,)
    failures = []
    for name in names:
        candidate = copy.deepcopy(protocol)
        candidate["dataset"]["name"] = name
        try:
            audit = audit_full_data(data_root, candidate)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
            failures.append(f"{data_root / name}: {exc}")
            print(f"DATA REJECTED {failures[-1]}", flush=True)
            continue
        print(f"DATA SELECTED {audit['root']} | 60000 images | Dir(0.1) | partition seed=0", flush=True)
        audit["selection"] = {"requested": requested, "selected": name, "rejected_candidates": failures}
        return name, audit
    raise RuntimeError("No valid full Table II dataset found.\n" + "\n".join(failures))
