#!/usr/bin/env python
"""Compatibility entry for the canonical fedtsi.training implementation."""
import importlib
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    runpy.run_module("fedtsi.training", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("fedtsi.training")
