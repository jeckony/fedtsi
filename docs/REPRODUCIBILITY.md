# Experiment configuration notes

This repository provides executable configurations and instructions for the
FedTSI manuscript. Software checks cover configuration loading, startup,
packaging and synthetic CPU execution. They do not establish numerical equality
with manuscript results or reproduce A100 timing measurements.

## Configuration map

| Experiment | Entry |
|---|---|
| Common training settings | `configs/base.yaml` plus `configs/datasets/` and `configs/methods/` |
| Homogeneous CIFAR comparisons | Method/dataset presets in `configs/experiments/` |
| Mixed CNN / Light-CNN / ResNet-18, 7/7/6 clients | `configs/matrices/heterogeneity_paper.yaml`; [instructions](HETEROGENEITY.md) |
| WISDM | Method-specific `*_wisdm_paper.yaml` presets |
| Efficiency | `configs/experiments/efficiency_paper.yaml` |
| Ablations and matched budget/capacity controls | [Controlled experiments](CONTROLS.md) |

Configurations are organized by method and dataset, independent of table
numbering. Paper settings use 200 rounds and the shared validation-based
checkpoint protocol; changing protocol-constrained values can be rejected.

## Settings with distinct provenance

- **WISDM:** the manuscript specifies 72 retained subject-device clients. The
  supplied original generator creates 102 clients (51 subjects, two devices).
  Both configurations use the directory name `WISDM`. Choose the preset matching
  the prepared data; mismatched counts are rejected. The original 72-client
  selection list is unavailable and is not inferred by filtering the first 72
  clients. See [data instructions](DATASETS.md).
- **Seeds and tuning:** original tuning files and exact manuscript seed IDs are
  unavailable. Multi-seed presets explicitly choose 0, 1 and 2. Added baseline
  grids, Top-K budgets and capacity controls define new reproducible procedures.
  They are not recovered historical settings.
- **Efficiency:** `efficiency_paper.yaml` uses a 50% validation Mean Acc. target,
  a complete five-evaluation trailing average and five consecutive qualifying
  evaluations, reporting the confirmation round. `efficiency_legacy.yaml`
  retains the separate 45% first-crossing, seed-0 convention. Legacy results
  should be interpreted with their own protocol. The historical exporter now
  applies its declared first-crossing rule without the old implicit smoothing.
- **Environment:** package installation instructions follow the manuscript's
  PyTorch/CUDA versions. Dependency ranges are not an exact historical lockfile;
  device and software differences can affect numerical results.

## Run records

Training uses existing partitions and records effective arguments, source/data
hashes, environment, seeds, native metrics and completion status. Aggregation
checks these records before combining compatible runs. Mixed-model runs also
record client architecture assignments; budget-controlled runs retain their
budget inputs. See [configuration and output details](CONFIGURATION.md).

The FedTSI client/server and original dataset reader retain their recorded
source bytes. Unrelated model classes were removed while retaining the paper
classes' syntax trees. Regression checks preserve these implementation contracts.
