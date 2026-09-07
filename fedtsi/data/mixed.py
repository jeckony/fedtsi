"""Keep the full-data and partition checks when using ordinary mixed runs."""
import json
import math
import os
from pathlib import Path


def audit_mixed_paper_data(values, environment=None):
    if not values.get("paper_protocol") or values.get("paper_table") != "heterogeneity":
        return None
    from fedtsi.config import ROOT
    from fedtsi.data.preflight import DEFAULT_DATA_ROOT
    from fedtsi.data.audit import audit_full_data
    environment = os.environ if environment is None else environment
    protocol = json.loads((ROOT / "configs/protocols/heterogeneity_paper.json").read_text(encoding="utf-8"))
    if values["dataset"] not in {"Cifar100_practical", "Cifar100"} or values.get("paper_partition") != "practical":
        raise ValueError("The mixed paper protocol requires existing CIFAR-100 Dirichlet data")
    for key, expected in {**protocol["training"], "num_clients": 20, "num_classes": 100}.items():
        if values.get(key) != expected:
            raise ValueError(f"Mixed paper protocol requires {key}={expected}")
    root = Path(values.get("data_root") or environment.get("FEDVIB_DATA_ROOT") or DEFAULT_DATA_ROOT).resolve()
    protocol["dataset"]["name"] = values["dataset"]
    if (root / values["dataset"] / "train").is_file():
        # The original loader defaults to a pathological partition. Do not
        # silently change it just because the new config says Dirichlet.
        if environment.get("FEDVIB_PARTITION", "pathological").lower() not in {"dir", "dirichlet", "practical"}:
            raise ValueError("Raw mixed runs require FEDVIB_PARTITION=dirichlet; original loader defaults are unchanged")
        fields = {"FEDVIB_NUM_CLIENTS": (20, 20), "FEDVIB_NUM_CLASSES": (100, 100),
                  "FEDVIB_SPLIT_SEED": (0, 0), "FEDVIB_ALPHA": (0.1, 0.1),
                  "FEDVIB_TRAIN_RATIO": (0.8, 0.8), "FEDVIB_VAL_RATIO": (0.1, 0.1),
                  "FEDVIB_MIN_CLIENT_SAMPLES": (80, 10)}
        for key, (expected, default) in fields.items():
            actual = float(environment.get(key, default))
            if not math.isfinite(actual) or actual != expected:
                raise ValueError(f"Raw mixed protocol requires {key}={expected}, got {actual}")
    return {"protocol": protocol, "audit": audit_full_data(root, protocol)}
