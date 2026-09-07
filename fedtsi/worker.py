"""Fresh-process training bootstrap: configure determinism before importing torch."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "system"))


def main():
    import torch
    if os.environ.get("FEDTSI_DETERMINISTIC", "1") == "1":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(int(os.environ.get("FEDTSI_THREADS", "4")))
    if os.environ.get("FEDTSI_WORK_DIR"):
        from fedtsi.cli import write_json
        torch_environment = {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "visible_gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "threads": torch.get_num_threads(),
        }
        run_dir = Path(os.environ["FEDTSI_WORK_DIR"]).parent
        write_json(run_dir / "torch_environment.json", torch_environment)
        if (run_dir / "budget_input.json").exists():
            import json
            budget_meta = json.loads((run_dir / "budget_metadata.json").read_text(encoding="utf-8"))
            if budget_meta["signature"]["torch"] != torch_environment:
                raise ValueError("Budget PyTorch/CUDA/hardware configuration mismatch")
    if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; select runtime.device=cpu for a smoke run")
    runpy.run_path(str(ROOT / "fedtsi/training.py"), run_name="__main__")


if __name__ == "__main__":
    main()
