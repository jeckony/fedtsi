# FedTSI

Code for **FedTSI: Sparse Task-Semantic Interface for Model-Heterogeneous
Federated Learning**.

[中文说明](README.zh-CN.md) · [Data preparation](docs/DATASETS.md) ·
[Configuration](docs/CONFIGURATION.md) · [Experiment notes](docs/REPRODUCIBILITY.md)

FedTSI lets clients with different local models exchange sparse task-semantic
representations. Experiments share one Python entry point and composable YAML
configurations. The core implementation retains the historical class name
`FedAdaMaskVIB`.

## 1. Install

Use Python 3.9 and run from the repository root. The CUDA package pair below
matches the manuscript's PyTorch 2.6 / CUDA 12.4 setup.
See [environment instructions](docs/ENVIRONMENT.md) for Windows and CPU setup.

```bash
git clone https://github.com/jeckony/fedtsi.git
cd fedtsi
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/check_install.py
```

The installation check imports the runtime and compiles all experiment presets.
It prints package versions and CUDA availability without training or reading data.
See [troubleshooting](docs/ENVIRONMENT.md#troubleshooting) if it fails.

An editable installation is optional: `python -m pip install -e . --no-deps`.
The commands below work directly from the source checkout.

## 2. Set the data location

Point `FEDVIB_DATA_ROOT` to the directory containing your prepared client splits:

```bash
export FEDVIB_DATA_ROOT="/absolute/path/to/federated-data"
```

```text
federated-data/
  Cifar10_practical/
  Cifar10_pathological/
  Cifar100_practical/
  Cifar100_pathological/
  WISDM/
```

Each dataset directory contains `config.json` and
`train/<client_id>.npz`, `val/<client_id>.npz`, `test/<client_id>.npz`.
Only the dataset selected by your configuration is needed. For fresh downloads
and partitioning, follow [Data preparation](docs/DATASETS.md).
Training reuses these files. An unset root retains the original loader default.

## 3. Start an experiment

```bash
# Show available experiment configurations.
python -m fedtsi list

# Check configuration syntax and preview the command without training.
python -m fedtsi validate --config configs/experiments/fedtsi_cifar100_dirichlet.yaml
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml

# Train one seed; add --execute explicitly.
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml --execute

# Train another seed with the same configuration.
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml --set runtime.seed=1 --execute
```

`validate` and command preview do not inspect dataset contents. Execution checks
the selected dataset layout before starting its training worker. Training logs
are written to `console.log` in the printed run directory.

Edit `runtime.device_id: "0"` to select a physical GPU, or
`runtime.device: cpu` to use the CPU. Keep GPU IDs quoted in YAML.
For a local preset, create `configs/experiments/my_run.yaml`:

```yaml
extends: fedtsi_cifar100_dirichlet.yaml
name: my_run
runtime:
  device_id: "1"
  seed: 0
data:
  data_root: /absolute/path/to/federated-data
```

Then pass `--config configs/experiments/my_run.yaml`. Inheritance paths resolve
relative to the YAML file. See [configuration rules](docs/CONFIGURATION.md).

## Experiment selection

| Task | Configuration or instructions |
|---|---|
| FedTSI on CIFAR-10 / CIFAR-100 | `configs/experiments/fedtsi_cifar{10,100}_{dirichlet,pathological}.yaml` |
| FedTSI on WISDM | `fedtsi_wisdm_paper.yaml` for prepared 72-client data; `fedtsi_wisdm_legacy.yaml` for 102 clients |
| Baselines | Select the method/dataset YAML shown by `python -m fedtsi list` |
| Mixed CNN / Light-CNN / ResNet-18 clients | [Mixed-backbone instructions](docs/HETEROGENEITY.md) |
| Ablations, Top-K and budget/capacity controls | [Controlled experiments](docs/CONTROLS.md) |
| Aggregation efficiency | `configs/experiments/efficiency_paper.yaml` |

WISDM's supplied raw-data generator produces 102 clients. The 72-client preset
requires an already prepared 72-client split; this release does not reconstruct
the manuscript's client-selection list. Original tuning records and seed IDs
are unavailable. Added comparison presets define explicit new reproduction
settings. See [experiment notes](docs/REPRODUCIBILITY.md) for these distinctions.

## Results

Runs are saved under `results/runs/<experiment>/<timestamp>/`. Each run contains
its resolved configuration, environment, data/source hashes, `console.log`,
status and native JSON/NPZ metrics. Use a new `--run-dir` to choose another location.

```bash
python -m fedtsi summarize --run-dir results/runs/EXPERIMENT/TIMESTAMP
python -m fedtsi aggregate --run-dirs /path/to/seed0 /path/to/seed1 /path/to/seed2 --seeds 0,1,2 --output-dir results/summary/my_experiment
```

Aggregation writes CSV/JSON means and sample standard deviations from compatible,
completed runs. Interrupted training starts again in a new run directory;
round-level optimizer checkpoint continuation is not implemented.

## Repository layout

```text
configs/     Base settings, datasets, methods, models, experiments and matrices
fedtsi/      CLI, configuration loading, training orchestration and evaluation
system/      Federated clients, servers and model implementations
dataset/     CIFAR-10, CIFAR-100 and WISDM preparation scripts
docs/        Setup, data formats and experiment instructions
tests/       Configuration and synthetic CPU regression checks
scripts/     Installation check and source-release export utilities
```

Core method: [client](system/flcore/clients/clientadamaskvib.py),
[server](system/flcore/servers/serveradamaskvib.py),
[models](system/flcore/trainmodel/models.py).
Optional developer checks: `python -m unittest discover -s tests -v`.
These checks use synthetic fixtures and do not rerun the manuscript experiments.

## Citation and acknowledgments

Please cite the manuscript using [CITATION.bib](CITATION.bib).
The framework builds on PFLlib and includes baseline adaptations.
See [third-party attribution and license scope](THIRD_PARTY.md).
