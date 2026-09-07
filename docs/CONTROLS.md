# Fresh reproduction controls

The author has no original tuning configuration files. The procedures below
define explicit new experiments. They do not certify the numerical values in
the manuscript. No command moves or regenerates data. Run commands from the
repository root; replace example run paths with completed runs on your machine.

## FedTopK and Random Top-K

First complete a full FedTSI run for each intended seed with the ordinary
`python -m fedtsi run ... --execute` entry. Then prepare a budget for that seed:

```bash
python -m fedtsi prepare-topk --source-run results/runs/full_seed0 --output-dir results/controls/topk_seed0
python -m fedtsi run --config results/controls/topk_seed0/experiment.json --run-dir results/runs/topk_seed0 --execute
```

Use `--selection random` and a new output directory for Random Top-K. The
default is magnitude selection, labeled FedTopK. Preparation saves
`budget.npz`, a provenance sidecar and the complete runnable configuration.
The budget contains exactly the full run's active coordinate count for every
client and communication round. It is not a guarantee of identical byte
payload: class support and other message contents can differ.

Execution checks the seed, dataset, client/class count, horizon, model,
latent dimension, batch/epoch/participation settings, data/source hashes and
Python/package/PyTorch/CUDA environment. Budget bytes are checked before and
after training. Generate from full runs produced by the same code revision.
The `fedtopk_*.yaml` files are templates: an absent generated budget is rejected
at execution. Do not reuse seed 0's budget for seed 1 or 2.

## FedTSI-BM threshold selection

Generate a threshold grid without launching training:

```bash
python -m fedtsi plan-grid --config configs/experiments/fedtsi_cifar100_dirichlet.yaml --parameter method.vib_mask_threshold --values "[0.5,0.75,1.0,1.25,1.5,2.0]" --seeds 0,1,2 --output-dir results/controls/threshold_grid
python -m fedtsi run --config results/controls/threshold_grid/trial_000.json --run-dir results/runs/threshold_000 --execute
```

Run each generated `trial_*.json` in its own directory. Train the FedGH
reference with the corresponding dataset and the same three seeds. Select
from the complete trial directories:

```bash
python -m fedtsi select-budget --run-dirs RUN_000 RUN_001 RUN_002 RUN_003 RUN_004 RUN_005 --reference-runs FEDGH_SEED0 FEDGH_SEED1 FEDGH_SEED2 --seeds 0,1,2 --tolerance 0.01 --output-dir results/controls/budget_selection
```

The abbreviated example supplies two candidate thresholds × three seeds;
include all completed trial directories for the actual grid. Selection
minimizes absolute distance between mean total bidirectional bytes and the
FedGH reference. Ties choose the smaller threshold. Test accuracy does not
enter this decision. The default 1% payload tolerance is an explicitly new
reporting convention; the paper says "as closely as possible" without that
tolerance. `selection.json` records every candidate and the attained error.
An unmatched result is labeled `FedTSI-nearest-budget`, not `FedTSI-BM`.

If the best candidate misses the tolerance, extend the threshold grid and
measure the new candidates; include the prior candidates when selecting again.
Payload need not vary monotonically with threshold during learned training,
so this procedure does not assume a binary-search guarantee. A selected
configuration contains the smallest declared seed; repeat it with explicit
`--set runtime.seed=...` values for the reported seed set.

## Ditto and other method hyperparameters

Ditto's new initial preset is `mu=0.1`. The personalized optimizer uses the
common local learning rate; the old `p_learning_rate` flag had no effect.
A validation-only grid makes the choice reviewable:

```bash
python -m fedtsi plan-grid --config configs/experiments/ditto_cifar10_dirichlet.yaml --parameter method.mu --values "[0.01,0.1,1.0]" --seeds 0,1,2 --output-dir results/controls/ditto_grid
python -m fedtsi select-validation --run-dirs TRIAL_RUN_0 TRIAL_RUN_1 TRIAL_RUN_2 --parameter method.mu --seeds 0 --output-dir results/controls/ditto_selection
```

The second command illustrates three candidates with seed 0 only; for the
three-seed grid supply all nine run directories and `--seeds 0,1,2`. Every
candidate must contain exactly the declared seeds and differ only in the
swept parameter. Selection maximizes mean best-validation Macro accuracy;
ties choose the smaller numeric parameter. Test accuracy is ignored even when
present in native artifacts. Freeze the selected configuration before using
test results to assess the method; this code does not justify repeatedly
changing the search after observing test results.

## WISDM FedGH-CM and component ablations

`configs/experiments/fedgh_cm_wisdm_paper.yaml` widens the local hidden layer.
It counts all FedTSI model parameters plus 64 separately optimized gate logits,
then chooses the nearest integer hidden width, verifies the error is at most
1%, and retains the 64-D bottleneck and FedGH server/client collaboration.
All added parameters participate in the forward pass; none are padding.
The run saves `work/capacity_report.json` and hashes it with the result artifacts.
This is a fresh capacity-matching construction, not a recovered architecture.

The `ablation_*_cifar100_dirichlet.yaml` configurations cover deterministic
bottleneck, standard VIB, zero-fill aggregation and no continuous gate. Dense
Semantic has a separate configuration. Random/magnitude Top-K use the verified
budget workflow above. The paper's 72-client WISDM setting remains separate
from the historical 102-client setting; capacity matching does not alter data.
