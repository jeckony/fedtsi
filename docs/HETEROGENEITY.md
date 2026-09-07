# Mixed-backbone reproduction

The current mixed-backbone comparison uses the ordinary training entry,
configuration schema and result archives. The historical seed-0 specialized
runner and its protocol remain available as references.

`configs/matrices/heterogeneity_paper.yaml` declares nine methods and seeds
0, 1 and 2. These seeds define a fresh reproduction, not recovered historical
seed IDs. Client IDs 0–6 use CNN, 7–13 use Light-CNN, and 14–19 use ResNet-18.
FedAvg and Ditto are excluded because their parameter-sharing rules require
compatible model parameter shapes.

## Preview and execute

```bash
python -m fedtsi matrix --config configs/matrices/heterogeneity_paper.yaml --output-dir results/mixed_comparison
python -m fedtsi matrix --config configs/matrices/heterogeneity_paper.yaml --output-dir results/mixed_comparison --gpus 0,1 --execute
```

Preview creates no directories and starts no training. Execution creates 27
isolated ordinary training runs. Each physical GPU has a sequential seed queue.
FedTopK depends on the completed full FedTSI run with the same seed; the
controller generates and verifies its per-client/per-round budget automatically.
It never substitutes an independent budget or copies seed 0's budget to other seeds.

The default dataset is the existing `Cifar100_practical` directory. A common
`--set data.data_root=...` override is available when your existing data root
differs. The controller does not silently switch datasets, filter clients or
generate partitions. Follow the recorded raw-data environment requirements if
explicitly selecting the existing raw `Cifar100` layout.

Paper-mode mixed runs retain the full 60,000-image/class-count and Dirichlet
partition-metadata audit used by the historical runner. The current rules live
in `configs/protocols/heterogeneity_paper.json`. Raw mode also requires the
original loader environment to agree: `FEDVIB_PARTITION=dirichlet`,
`FEDVIB_MIN_CLIENT_SAMPLES=80`, 20 clients, 100 classes, alpha 0.1, partition
seed 0 and train/validation ratios 0.8/0.1. The loader itself is unchanged.
Unset raw partition/minimum-sample settings retain their old defaults and are
rejected for this specific paper protocol instead of silently being changed.

Individual method configurations are also runnable:

```bash
python -m fedtsi run --config configs/experiments/fedtgp_mixed_cifar100_dirichlet.yaml --set runtime.seed=1 --execute
```

Client models are split into feature extractor and classifier before their
optimizers are created. The FedTGP, TinyProto-FT and FedTopo adapters use this
same initialization path for mixed models. Optimizer updates then use the
existing baseline implementations.

## Archives and continuation

The matrix saves its expanded configurations, method dependencies, seeds,
source hashes, environment and status. Each ordinary run additionally saves
the ordered architecture manifest, its original hash, actual client model
assignments and client selection history. Architecture inputs are snapshotted
before training and checked again afterward. Top-K archives include budget
metadata, so aggregation does not depend on the original budget file location.

```bash
python -m fedtsi matrix --config configs/matrices/heterogeneity_paper.yaml --output-dir results/mixed_comparison --gpus 0,1 --execute --resume
```

Resume verifies and skips completed tasks. It checks the recorded matrix,
configuration, sources, software, current data bytes and architecture assignment.
It does not resume optimizer state inside an interrupted training run and does
not overwrite failed or incomplete run directories. Preserve those directories
for inspection and choose a new matrix output directory for a fresh attempt.
A controller lock prevents two controllers using the same output directory.

## Export the comparison

```bash
python -m fedtsi compare --matrix-dir results/mixed_comparison --output-dir results/mixed_summary
```

The exporter requires every declared method/seed run to be complete. It checks
native metric hashes, validation checkpoint selection, total communication,
architecture assignments, common protocol, data/source/environment agreement,
and identical client selections across methods for each seed. It then writes
per-method seed summaries and `comparison.csv`, `.json`, `.md` and `.tex`.
Values are means and sample standard deviations computed from the archived
results. No manuscript result is used as an input value.

Short synthetic CPU fixtures test software execution, model compatibility and
archiving. They do not establish full-data paper accuracy or GPU performance.
