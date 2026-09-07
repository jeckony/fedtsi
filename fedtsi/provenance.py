"""Shared source hashes and environment reporting."""
from __future__ import annotations
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import List
REPO_ROOT = Path(__file__).resolve().parents[1]

def canonical_hash(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_report() -> Dict[str, object]:
    import torch
    cudnn_version = torch.backends.cudnn.version()
    cudnn_text = None
    if cudnn_version:
        cudnn_text = f"{cudnn_version // 1000}.{(cudnn_version % 1000) // 100}"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn_major_minor": cudnn_text,
        "gpu": gpu_name,
        "git_commit": commit,
    }


def environment_mismatches(report, required) -> List[str]:
    if required.get("policy") == "record_only":
        return []
    checks = {
        "python": (
            "python" not in required
            or report["python"] == required["python"]
        ),
        "pytorch": (
            "pytorch_prefix" not in required
            or str(report["pytorch"]).startswith(required["pytorch_prefix"])
        ),
        "cuda": (
            "cuda" not in required or report["cuda"] == required["cuda"]
        ),
        "cudnn": (
            "cudnn_major_minor" not in required
            or report["cudnn_major_minor"] == required["cudnn_major_minor"]
        ),
        "gpu": (
            "gpu_name_contains" not in required
            or required["gpu_name_contains"].casefold()
            in str(report["gpu"]).casefold()
        ),
    }
    return [name for name, passed in checks.items() if not passed]


