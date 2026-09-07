"""Read and verify ordered client architecture assignments without importing torch."""
from collections import Counter
import json
from pathlib import Path

from fedtsi.provenance import canonical_hash, file_hash

MIXED_ALGORITHMS = {"Local", "FedProto", "FedGH", "FedTGP", "TinyProto-FT", "FedTopo", "FedAdaMaskVIB"}


def record_legacy_selections(server):
    """Record short non-paper runs without changing the sampler or its RNG."""
    select = server.select_clients
    def recorded():
        before = len(server.paper_selection_history)
        clients = select()
        if len(server.paper_selection_history) == before:
            server.paper_selection_history.append([int(client.id) for client in clients])
        return clients
    server.select_clients = recorded


def normalize_architectures(document):
    entries = document.get("clients") if isinstance(document, dict) else document
    if not isinstance(entries, list) or not entries:
        raise ValueError("Architecture manifest requires a nonempty clients list")
    aliases = {"cnn": "cnn", "light-cnn": "light-cnn", "resnet": "resnet18", "resnet18": "resnet18"}
    result = []
    for entry in entries:
        value = entry.get("architecture") if isinstance(entry, dict) else entry
        if not isinstance(value, str) or value.lower().replace("_", "-") not in aliases:
            raise ValueError(f"Unsupported client architecture: {value!r}")
        result.append(aliases[value.lower().replace("_", "-")])
    return result


def inspect_architectures(values):
    path = values.get("paper_arch_manifest")
    if not path:
        if values.get("paper_table") == "heterogeneity":
            raise ValueError("Heterogeneity experiments require paper_arch_manifest")
        return None
    if values["algorithm"] not in MIXED_ALGORITHMS:
        raise ValueError(f"{values['algorithm']} does not support mixed client backbones")
    from fedtsi.config import ROOT
    path = (ROOT / path).resolve()
    clients = normalize_architectures(json.loads(path.read_text(encoding="utf-8")))
    if len(clients) != values["num_clients"]:
        raise ValueError("Architecture count differs from num_clients")
    if values.get("paper_protocol") and values.get("paper_table") == "heterogeneity":
        if Counter(clients) != Counter({"cnn": 7, "light-cnn": 7, "resnet18": 6}):
            raise ValueError("The paper requires 7 CNN, 7 Light-CNN and 6 ResNet-18 clients")
    return {"clients": clients, "sha256": canonical_hash(clients),
            "source_path": str(path), "source_sha256": file_hash(path)}


def verify_recorded_architectures(directory, config, metrics):
    """Validate an archived assignment against actual model and sampling records."""
    from fedtsi.config import training_values
    values = training_values(config)
    if not values.get("paper_arch_manifest"):
        if metrics.get("architecture_manifest"):
            raise ValueError("Unexpected mixed architectures in homogeneous run")
        return None
    directory = Path(directory)
    artifacts = json.loads((directory / "artifacts.json").read_text(encoding="utf-8"))
    for name in ("architecture_input.json", "architecture_manifest.json"):
        if artifacts.get(name) != file_hash(directory / name):
            raise ValueError("Architecture artifact changed or was not recorded")
    receipt = json.loads((directory / "architecture_input.json").read_text(encoding="utf-8"))
    clients = normalize_architectures(json.loads((directory / "architecture_manifest.json").read_text(encoding="utf-8")))
    if clients != receipt["clients"] or canonical_hash(clients) != receipt["sha256"]:
        raise ValueError("Architecture receipt and snapshot disagree")
    if normalize_architectures(metrics.get("architecture_manifest")) != clients or len(clients) != values["num_clients"]:
        raise ValueError("Actual client architectures disagree with the snapshot")
    if values.get("paper_protocol") and values.get("paper_table") == "heterogeneity" and Counter(clients) != Counter({"cnn": 7, "light-cnn": 7, "resnet18": 6}):
        raise ValueError("Recorded paper architecture counts differ from 7/7/6")
    if values.get("paper_protocol") and values.get("paper_table") == "heterogeneity":
        audit_path = directory / "mixed_data_audit.json"
        if artifacts.get("mixed_data_audit.json") != file_hash(audit_path):
            raise ValueError("Mixed full-data audit is missing or changed")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["audit"]["content_check"]["total_images"] != 60000:
            raise ValueError("Mixed paper run did not audit all 60,000 CIFAR-100 images")
    history = metrics.get("selection_history", [])
    count, joined = values["num_clients"], int(values["num_clients"] * values["join_ratio"])
    if len(history) != values["global_rounds"] or any(
        len(ids) != joined or len(set(ids)) != joined or any(type(i) is not int or not 0 <= i < count for i in ids)
        for ids in history
    ):
        raise ValueError("Invalid mixed-backbone client selection history")
    return receipt["sha256"]
