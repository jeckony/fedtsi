# Configuration contract

Use YAML mappings with `schema_version: 1`. Runnable configurations have a
lowercase `name`, a `runner`, and sections for that runner. Inheritance uses
`extends: relative/path.yaml` or an ordered list. Paths in `extends` resolve
relative to the declaring file. Later layers override earlier ones; dictionaries
merge recursively and lists replace completely. Duplicate keys and cycles are
errors. Dataset/model/manifest paths in argument values resolve from the
repository root; absolute paths retain their location.

The `training` runner accepts `data`, `model`, `training`, `method`, `evaluation`
and `parameters` mappings using the exact argument destination names from
`fedtsi/options.py`. An argument can appear in only one section. Runtime fields
are `device`, `device_id`, `seed`, `deterministic` and `threads`. Seeds are
nonnegative integers; booleans must be actual YAML booleans, not quoted strings.
GPU IDs are strings. Configuration validation is dependency-light and does not
import torch or access datasets.

```yaml
extends:
  - ../base.yaml
  - ../datasets/cifar100_dirichlet.yaml
  - ../methods/fedtsi.yaml
name: my_fedtsi_experiment
runtime:
  seed: 2
  device_id: "4"
```

`--set section.key=value` changes an existing key after inheritance. Unknown keys
are rejected. The process wrapper manages `goal`, `save_folder_name`, `prev` and
`times`; one configuration execution means one selected seed. The original
200-round paper-mode checks still run in `fedtsi/training.py` (also reached by
the compatible `system/main.py`). Set
`evaluation.paper_protocol: false` explicitly for a short synthetic smoke test;
its outputs must not be treated as paper results.

`heterogeneity` and `efficiency` are specialized runner types. Their configurations
use `launcher`, not training/runtime sections, because they preserve existing
frozen protocols and method registries. The legacy presets support seed 0 only.
The current efficiency preset selects `configs/protocols/efficiency_paper.json`
and seeds 0/1/2. A run snapshots the selected protocol to its own `protocol.json`;
workers and the summary consume that snapshot. `configs/protocols/*_legacy.json`
documents the preserved historical protocols.
Changing generic training arguments has no effect on these runners and is rejected.

Before execution, the common training runner checks the existing NPZ split IDs
and client/class metadata, and computes a content hash over the files actually
used. Hashing is repeated after successful training to detect data changes.
It never creates partitions. Byte equality does not establish the origin or
scientific validity of the images/windows. Runtime state includes the effective data root and existing
`FEDVIB_*` settings. Do not reuse a historical raw-data environment with a
different partition while assuming the dataset name alone fixes the partition.

Training output records contain:

- `resolved_config.json`: merged explicit configuration after overrides.
- `training_args.json`: full argparse namespace including defaults and output paths.
- `source_sha256.json`: Python implementation and configuration hashes.
- `dataset_layout.json`: effective dataset location, layout, metadata and content hash.
- `metadata.json`, `torch_environment.json`: software and launch environment.
- `status.json`: process result and whether source/configuration files remained unchanged.
- `budget_input.json` and `budget_metadata.json`: verified per-client/round budget
  provenance for Top-K controls; the metadata snapshot is included in artifact hashes.
- `work/capacity_report.json`: measured parameter counts, selected hidden width and
  relative mismatch for WISDM FedGH-CM, included in artifact hashes.
- `architecture_input.json` and `architecture_manifest.json`: ordered mixed
  client assignment, original input hash and training snapshot, both included
  in artifact hashes. Aggregation verifies the actual model assignment.
- `mixed_data_audit.json`: full-data and partition audit for paper-mode mixed
  CIFAR-100 runs, including the fixed protocol and image/class counts.

Budget preparation, fresh hyperparameter grids and measured budget/capacity
controls are documented in [CONTROLS.md](CONTROLS.md). Grid plans produce JSON
configurations accepted by the same loader as YAML; no separate training entry
or table-numbered directory is needed.

Method/seed matrices use a separate schema under `configs/matrices/`: a name,
explicit seeds and method entries with `key`, `config` and optional
`budget_source`. `matrix` previews or executes dependencies; `compare` validates
and exports completed runs. See [HETEROGENEITY.md](HETEROGENEITY.md).
- `console.log`, `results/`, `work/`, `items/`: logs, metrics and isolated native artifacts.
- `artifacts.json`: hashes of native result files, checked by cross-seed aggregation.

Specialized runners additionally retain per-method protocol, data hashes,
architecture assignments, progress and timing metadata. Their output filenames
retain historical names for downstream compatibility.

`aggregate --run-dirs ... --seeds ... --output-dir ...` accepts ordinary training
runs of one configuration, with differing seeds and physical GPU IDs. Source
hashes, data bytes and recorded software/GPU types must agree. It refuses
missing/duplicate seeds, edited metrics, inconsistent communication totals and
incorrect validation-selected checkpoints. A single-seed standard deviation is
`null`, never a fabricated zero. It does not label a new seed selection as the
original manuscript's seed provenance.
