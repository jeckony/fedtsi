# Data preparation

Use existing client partitions directly, or prepare new ones with the supplied
scripts. Training does not download, filter or regenerate datasets. The source
release contains preparation code; dataset contents are not bundled.

## Existing partitions

Set the parent directory using `FEDVIB_DATA_ROOT` (Linux):

```bash
export FEDVIB_DATA_ROOT="/absolute/path/to/federated-data"
```

PowerShell equivalent:

```powershell
$env:FEDVIB_DATA_ROOT = "F:/datasets/federated-data"
```

Alternatively, set `data.data_root` in your YAML. An explicit YAML path takes
precedence. With `data_root: null`, the original loader uses `FEDVIB_DATA_ROOT`,
or its existing default `/mnt/mydisk0/zhixinguangyu/jiang/federated-data/`.

| Dataset preset | Directory | Clients / classes |
|---|---|---|
| CIFAR-10 Dirichlet | `Cifar10_practical` | 20 / 10 |
| CIFAR-10 pathological | `Cifar10_pathological` | 20 / 10 |
| CIFAR-100 Dirichlet | `Cifar100_practical` | 20 / 100 |
| CIFAR-100 pathological | `Cifar100_pathological` | 20 / 100 |
| WISDM paper | `WISDM` | 72 / 18 |
| WISDM legacy | `WISDM` | 102 / 18 |

Each directory has `config.json` and `train/`, `val/`, `test/`, with one
`<client_id>.npz` file per split and contiguous client IDs beginning at zero.
An NPZ contains a `data` dictionary with `x` and `y` arrays. Image input shape
is `[N, 3, 32, 32]`; sensor input is `[N, 6, T]`; labels are integer class IDs.
Use the generators to write the accompanying metadata. The mixed CIFAR-100
protocol additionally checks all 60,000 samples and partition metadata.

## New CIFAR partitions

The following Linux commands are for **new output directories**. Choose a data
root and run from the repository root. The unchanged generators download via
torchvision, combine the official train/test data, partition across clients,
and write per-client train/validation/test splits.

```bash
export FEDVIB_DATA_ROOT="/absolute/path/to/new-federated-data"
export PFL_NUM_CLIENTS=20
export PFL_DATA_SEED=0
export PFL_ALPHA=0.1
export PFL_TRAIN_RATIO=0.8
export PFL_VAL_RATIO=0.1
export PFL_BATCH_SIZE=64
export PFL_MIN_CLIENT_SAMPLES=80

PFL_DATASET_DIR="$FEDVIB_DATA_ROOT/Cifar10_practical" python dataset/generate_Cifar10.py noniid balance dir
PFL_DATASET_DIR="$FEDVIB_DATA_ROOT/Cifar100_practical" python dataset/generate_Cifar100.py noniid balance dir
PFL_DATASET_DIR="$FEDVIB_DATA_ROOT/Cifar10_pathological" python dataset/generate_Cifar10.py noniid balance pat
PFL_DATASET_DIR="$FEDVIB_DATA_ROOT/Cifar100_pathological" python dataset/generate_Cifar100.py noniid balance pat
```

Run only the commands for the datasets you need. CIFAR-10 pathological assigns
two classes per client; CIFAR-100 assigns ten. Image normalization uses mean
and standard deviation `(0.5, 0.5, 0.5)`. `PFL_DATA_SEED` determines data
partitioning; `runtime.seed` in the training YAML determines a training run.
Set `PFL_RAWDATA_ROOT` to reuse an existing torchvision download directory.
Otherwise downloads reside under each target's `rawdata/`.

For PowerShell, assign the same settings as environment variables before
invoking the script; for example, CIFAR-100 Dirichlet:

```powershell
$env:FEDVIB_DATA_ROOT = "F:/datasets/new-federated-data"
$env:PFL_NUM_CLIENTS = "20"
$env:PFL_DATA_SEED = "0"
$env:PFL_ALPHA = "0.1"
$env:PFL_TRAIN_RATIO = "0.8"
$env:PFL_VAL_RATIO = "0.1"
$env:PFL_BATCH_SIZE = "64"
$env:PFL_MIN_CLIENT_SAMPLES = "80"
$env:PFL_DATASET_DIR = "$env:FEDVIB_DATA_ROOT/Cifar100_practical"
python dataset/generate_Cifar100.py noniid balance dir
```

These explicit parameters define a fresh partition; they do not recover the
author's original data bytes. Existing data can continue to be used unchanged.

## WISDM

Download and extract the raw files from the
[UCI WISDM dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset).
Use the smartphone/smartwatch accelerometer and gyroscope raw files,
named `data_<subject>_<accel|gyro>_<phone|watch>.txt`. Supply a directory
containing these files, including nested folders:

```bash
python dataset/generate_WISDM.py --raw_root /path/to/wisdm/raw --output_root /path/to/new-federated-data/WISDM
```

The original generator requires 51 subjects and produces **102 subject-device
clients**, six channels and 18 activities. It uses chronological 8:1:1 splits,
20 Hz sampling, 10-second windows, 50% overlap and training-only normalization.
It refuses an existing populated output unless `--overwrite` is explicitly set.
Run this output with `configs/experiments/fedtsi_wisdm_legacy.yaml`.

The paper's **72-client** configuration requires its separately prepared
72-client data. The retained-client list is unavailable in this source release;
the generator does not implement or guess that selection. The startup check
rejects a 72/102 mismatch rather than silently dropping client files.

## Historical raw CIFAR-100 layout

The loader also retains support for existing `Cifar100/train` and
`Cifar100/test` raw files. Its `FEDVIB_*` partition settings remain unchanged.
For the mixed-model protocol, see the exact environment requirements in
[HETEROGENEITY.md](HETEROGENEITY.md). The prepared NPZ layout above is the
default used by the public experiment presets.
