"""Measurement protocols, independent of the training runtime."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EFFICIENCY_PROTOCOL = ROOT / "configs/protocols/efficiency_legacy.json"


def load_protocol(path=None):
    path = Path(path or DEFAULT_EFFICIENCY_PROTOCOL)
    with path.open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    seeds = protocol["training"]["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Protocol seeds must be unique nonnegative integers")
    methods = [item["key"] for item in protocol["methods"]]
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Protocol methods must be nonempty and unique")
    return protocol
