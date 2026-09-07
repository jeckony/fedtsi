# Environment setup

The manuscript specifies Python 3.9.23, PyTorch 2.6.0, CUDA 12.4 and an
NVIDIA A100-SXM4-40GB. The matching torchvision version is 0.21.0; package
commands follow the [official PyTorch version matrix](https://pytorch.org/get-started/previous-versions/).

## Linux with an NVIDIA GPU

Run from the repository root using a Python 3.9 interpreter:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/check_install.py
python -m fedtsi list
```

Use a CUDA-capable NVIDIA driver for GPU execution. An existing working
environment can also be used directly.

## Windows PowerShell

Activation is optional when calling the virtual environment's interpreter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_install.py
$env:FEDVIB_DATA_ROOT = "F:/datasets/federated-data"
.\.venv\Scripts\python.exe -m fedtsi list
.\.venv\Scripts\python.exe -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml
```

Add `--execute` to start training after setting your actual data path.
In YAML, use forward slashes for Windows paths, for example `F:/datasets/federated-data`.

## CPU installation

In a new environment, replace the CUDA installation command with:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml --set runtime.device=cpu
```

CPU execution uses the same training configuration when `--execute` is added.
Paper-scale runs can be slow on the CPU. Optional software checks are documented
in the [README](../README.md).

## Dependencies and installation

`requirements.txt` contains shared Python dependencies. Install torch and
torchvision as a matched pair first. Optional historical HDF5 output utilities
require `python -m pip install h5py`; paper JSON/NPZ output does not require it.

The source entry is `python -m fedtsi`. Installing with
`python -m pip install -e . --no-deps` also provides the `fedtsi` command.
A wheel contains the runtime and configurations; dataset preparation scripts
and documentation are supplied in the source repository.

Dependency ranges describe the development environment, not a recovered lockfile
from the paper server. Software checks have used Python 3.9, torch 2.8.0 and
torchvision 0.23.0 locally; the CI workflow specifies the 2.6.0/0.21.0 CPU pair.
Every executed run records the installed packages, CUDA/GPU details and seeds.

## Troubleshooting

Run `python scripts/check_install.py` after installing dependencies. It checks
imports used by the training entry and compiles the experiment presets without
starting training or reading dataset files. To check a custom preset, add
`--config configs/experiments/my_run.yaml`.

| Symptom | What to check |
|---|---|
| `No module named fedtsi` | Run from the repository root, or install the package in the active environment. |
| Missing package or torch/torchvision import failure | Use the same interpreter for `python -m pip` and execution; install the matching pair shown above. |
| `CUDA available: False` | This is expected for a CPU installation. For GPU use, check the driver and installed torch build. Select `runtime.device: cpu` for CPU execution. |
| Dataset missing when adding `--execute` | Set `FEDVIB_DATA_ROOT` to the parent of the named dataset folders; see [data layout](DATASETS.md). Installation checks do not validate data. |
| WISDM client-count mismatch | Choose the 72- or 102-client preset matching your existing split; see [WISDM preparation](DATASETS.md#wisdm). |
| Top-K budget missing | Generate the budget from a completed FedTSI run as described in [controls](CONTROLS.md). |

After `--execute`, follow training progress in the printed run directory's
`console.log`; the controller waits for the worker instead of streaming its
training output to the terminal.
