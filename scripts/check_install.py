"""Check runtime imports and compile configurations without training or reading data."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import platform
import sys

# Keep a fresh source checkout unchanged by this diagnostic.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Check one config instead of every experiment preset")
    args = parser.parse_args()
    print(f"Python: {platform.python_version()} ({sys.executable})", flush=True)
    print(f"Source: {ROOT}", flush=True)
    try:
        for name in ("yaml", "numpy", "scipy", "sklearn", "matplotlib", "torch", "torchvision"):
            module = importlib.import_module(name)
            print(f"  {name}: {module.__version__}", flush=True)

        # Import the actual method/model dispatch path; never call main/run,
        # instantiate a server, load client data or construct an optimizer.
        importlib.import_module("fedtsi.training")
        from fedtsi.cli import command_for
        from fedtsi.config import load_config
        from fedtsi.options import build_parser

        paths = [args.config] if args.config else sorted((ROOT / "configs/experiments").glob("*.yaml"))
        if not paths:
            raise ValueError("No experiment configurations found in this source checkout")
        for path in paths:
            config = load_config(path)
            command, _ = command_for(config, ROOT / "results/install-check")
            if config.get("runner", "training") == "training":
                build_parser().parse_args(command[3:])

        torch = importlib.import_module("torch")
        print(f"CUDA runtime: {torch.version.cuda}; CUDA available: {torch.cuda.is_available()}")
        print(f"PASS: runtime imports and {len(paths)} experiment configuration(s).")
        print("No training, dataset inspection or output-directory creation performed.")
        print("Dataset layout and generated Top-K budgets are checked when a run is executed.")
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("See docs/ENVIRONMENT.md for dependency setup and docs/CONFIGURATION.md for YAML rules.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
