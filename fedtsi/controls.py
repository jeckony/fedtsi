"""Auditable preparation and selection of fresh reproduction controls.

Selection uses validation accuracy or communication bytes only. Original paper
hyperparameter records are unavailable; generated settings are new experiments.
"""
import copy
import itertools
import json
import math
from pathlib import Path
import statistics

import numpy as np

from fedtsi.config import load_config, validate_config, training_values
from fedtsi.provenance import file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def artifact(directory, suffix):
    entries = read(directory / "artifacts.json")
    names = [name for name in entries if name.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected exactly one {suffix} artifact")
    path = (directory / names[0]).resolve()
    if directory not in path.parents or file_hash(path) != entries[names[0]]:
        raise ValueError("Native artifact changed or points outside its run")
    return path


def load_run(directory):
    directory = Path(directory).resolve()
    if read(directory / "status.json").get("status") != "complete":
        raise ValueError(f"Incomplete run: {directory}")
    for name, digest in read(directory / "artifacts.json").items():
        path = (directory / name).resolve()
        if directory not in path.parents or file_hash(path) != digest:
            raise ValueError("Native artifact changed or points outside its run")
    config = load_config(directory / "resolved_config.json")
    if config.get("runner", "training") != "training":
        raise ValueError("Controls require ordinary training runs")
    metrics = read(artifact(directory, "_metrics.json"))
    values = training_values(config)
    for field in ("seed", "dataset", "algorithm", "global_rounds"):
        if metrics.get(field) != values[field]:
            raise ValueError(f"Metric {field} disagrees with configuration")
    rounds = values["global_rounds"]
    records = metrics["communication"]
    if len(records) != rounds:
        raise ValueError("Incomplete communication history")
    payload = sum(float(row[k]) for row in records for k in ("uplink_bytes", "downlink_bytes"))
    if any(not math.isfinite(float(row[k])) or float(row[k]) < 0 for row in records for k in ("uplink_bytes", "downlink_bytes")):
        raise ValueError("Invalid communication history")
    if not math.isclose(payload, float(metrics["communication_summary"]["total_bytes"]), rel_tol=1e-9):
        raise ValueError("Communication total disagrees with history")
    validation = metrics.get("validation_macro_accuracy")
    if validation is None:
        validation = [item["macro_accuracy"] for item in metrics["validation"]]
    if len(validation) != rounds + 1 or metrics["eval_rounds"] != list(range(rounds + 1)):
        raise ValueError("Incomplete validation history")
    if any(not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for v in validation):
        raise ValueError("Invalid validation accuracy")
    best = max(range(1, rounds + 1), key=lambda i: validation[i])
    if metrics["best_val_round"] != best:
        raise ValueError("Checkpoint selection does not follow validation accuracy")
    metadata = read(directory / "metadata.json")
    from fedtsi.architectures import verify_recorded_architectures
    architecture_hash = verify_recorded_architectures(directory, config, metrics)
    signature = {"data": read(directory / "dataset_layout.json")["sha256"],
                 "architectures": architecture_hash,
                 "source": read(directory / "source_sha256.json"),
                 "packages": metadata["environment"]["packages"],
                 "python": metadata["environment"]["python"],
                 "torch": read(directory / "torch_environment.json"),
                 "data_environment": metadata.get("data_environment", {})}
    return {"directory": directory, "config": config, "values": values, "signature": signature,
            "payload": payload, "validation": float(validation[best]), "metrics": metrics}


def budget_contract(values):
    keys = ("dataset", "num_clients", "num_classes", "vib_latent_dim", "seed", "global_rounds",
            "local_epochs", "batch_size", "join_ratio", "model")
    return {key: values[key] for key in keys}


def prepare_topk(source_run, output_dir, selection="magnitude"):
    if selection not in {"magnitude", "random"}:
        raise ValueError("Top-K selection must be magnitude or random")
    run = load_run(source_run)
    values = run["values"]
    if values["algorithm"] != "FedAdaMaskVIB" or values.get("vib_ablation") != "full":
        raise ValueError("The budget source must be a complete full FedTSI run")
    diagnostics = artifact(run["directory"], "_diagnostics.npz")
    with np.load(diagnostics, allow_pickle=False) as data:
        masks = data["client_mask_history"]
    expected = (values["global_rounds"], values["num_clients"], values["vib_latent_dim"])
    if masks.shape != expected or not np.isin(masks, (0, 1)).all() or (masks.sum(axis=-1) < 1).any():
        raise ValueError(f"Invalid per-client masks; expected nonempty binary masks of shape {expected}")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    budget = output / "budget.npz"
    np.savez_compressed(budget, client_mask_history=masks.astype(np.uint8))
    write(output / "budget.json", {"schema_version": 1, "contract": budget_contract(values),
          "signature": run["signature"], "budget_sha256": file_hash(budget),
          "source_config": run["config"],
          "source_run": str(run["directory"]), "source_diagnostics_sha256": file_hash(diagnostics)})
    config = copy.deepcopy(run["config"])
    config["name"] = f"{selection}_topk_{config['name']}"
    config["description"] = f"{selection.title()} Top-K using full FedTSI per-client, per-round coordinate budgets"
    config["method"].update(vib_ablation=f"{selection}_topk", vib_budget_manifest=str(budget))
    if run["signature"]["architectures"]:
        # Preserve the verified assignment even if the original external file moves.
        for group in ("model", "parameters", "evaluation", "method"):
            if "paper_arch_manifest" in config.get(group, {}):
                config[group]["paper_arch_manifest"] = str(run["directory"] / "architecture_manifest.json")
    config["evaluation"]["paper_variant"] = "FedTopK" if selection == "magnitude" else "Random Top-K"
    config["provenance"] = {"status": "fresh reproduction; budget inherited from recorded full FedTSI run"}
    validate_config(config)
    write(output / "experiment.json", config)
    return output


def verify_budget(values, layout, sources, environment):
    """Verify generated budget metadata before any public Top-K training starts."""
    if values.get("vib_ablation") not in {"magnitude_topk", "random_topk"}:
        return None
    if not values.get("vib_budget_manifest"):
        raise ValueError("Top-K controls require a generated budget; use prepare-topk first")
    path = Path(values["vib_budget_manifest"]).resolve()
    metadata = read(path.with_suffix(".json"))
    if metadata.get("schema_version") != 1 or metadata["contract"] != budget_contract(values):
        raise ValueError("Budget dataset, seed, horizon, model or client count mismatch")
    if metadata["budget_sha256"] != file_hash(path):
        raise ValueError("Budget file changed")
    signature = metadata["signature"]
    from fedtsi.architectures import inspect_architectures
    architecture = inspect_architectures(values)
    if signature.get("architectures") != (architecture["sha256"] if architecture else None):
        raise ValueError("Budget architecture assignment mismatch")
    if signature["data"] != layout["sha256"] or signature["source"] != sources:
        raise ValueError("Budget data or source provenance mismatch")
    if signature["packages"] != environment["packages"] or signature["python"] != environment["python"]:
        raise ValueError("Budget software environment mismatch")
    with np.load(path, allow_pickle=False) as data:
        masks = data["client_mask_history"]
        expected = tuple(values[k] for k in ("global_rounds", "num_clients", "vib_latent_dim"))
        if masks.shape != expected or not np.isin(masks, (0, 1)).all() or (masks.sum(axis=-1) < 1).any():
            raise ValueError("Invalid budget mask contents")
    return {"path": str(path), "sha256": file_hash(path), "metadata_sha256": file_hash(path.with_suffix(".json"))}


def plan_grid(config_path, parameter, values_text, seed_text, output_dir):
    config = load_config(config_path)
    parts = parameter.split(".")
    if len(parts) != 2 or parts[0] not in {"method", "training"} or parts[1] not in config.get(parts[0], {}):
        raise ValueError("Grid parameter must be an existing method/training field")
    candidates = json.loads(values_text)
    seeds = parse_seeds(seed_text)
    if not isinstance(candidates, list) or not candidates or len({json.dumps(v) for v in candidates}) != len(candidates):
        raise ValueError("Grid values must be a nonempty JSON list of unique values")
    planned = []
    for index, (value, seed) in enumerate(itertools.product(candidates, seeds)):
        trial = copy.deepcopy(config)
        trial[parts[0]][parts[1]] = value
        trial["runtime"]["seed"] = seed
        trial["name"] = f"{config['name']}_grid{index:03d}_seed{seed}"
        trial["provenance"] = {"status": "fresh reproduction grid; original tuning records unavailable"}
        validate_config(trial)
        planned.append(trial)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for index, trial in enumerate(planned):
        write(output / f"trial_{index:03d}.json", trial)
    write(output / "grid.json", {"parameter": parameter, "values": candidates, "seeds": seeds,
                                 "base_config": config, "n_trials": len(planned)})
    return output


def parse_seeds(text):
    seeds = [int(v) for v in text.split(",")]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Seeds must be unique nonnegative integers")
    return seeds


def normalized_config(config, parameter=None):
    config = copy.deepcopy(config)
    for key in ("name", "description", "provenance"):
        config.pop(key, None)
    config["runtime"].pop("seed", None)
    config["runtime"].pop("device_id", None)
    if parameter:
        section, key = parameter.split(".")
        config[section].pop(key)
    return config


def select_grid(run_dirs, parameter, seed_text, output_dir, reference_dirs=(), tolerance=0.01):
    seeds = set(parse_seeds(seed_text))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    runs = [load_run(path) for path in run_dirs]
    if not runs:
        raise ValueError("No candidates supplied")
    if parameter.count(".") != 1 or parameter.split(".")[0] not in {"method", "training"}:
        raise ValueError("Selection parameter must be a method/training field")
    section, key = parameter.split(".")
    if any(key not in r["config"].get(section, {}) for r in runs):
        raise ValueError("Selection parameter is absent from a candidate")
    signature = runs[0]["signature"]
    normalized = normalized_config(runs[0]["config"], parameter)
    groups = {}
    for run in runs:
        if run["signature"] != signature or normalized_config(run["config"], parameter) != normalized:
            raise ValueError("Candidates differ beyond the swept parameter and seeds, or use different data/source/environment")
        value = run["config"][section][key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Selection supports finite numeric grid values")
        group = groups.setdefault(value, {})
        seed = run["values"]["seed"]
        if seed in group:
            raise ValueError("Duplicate candidate seed")
        group[seed] = run
    if any(set(group) != seeds for group in groups.values()):
        raise ValueError("Each candidate must have exactly the declared seeds")
    reference = [load_run(path) for path in reference_dirs]
    target = None
    if reference:
        if parameter != "method.vib_mask_threshold" or any(r["values"]["algorithm"] != "FedAdaMaskVIB" or r["values"].get("vib_ablation") != "full" for r in runs):
            raise ValueError("Budget matching requires full FedTSI threshold candidates")
        if len(reference) != len(seeds) or {r["values"]["seed"] for r in reference} != seeds:
            raise ValueError("Reference seed set mismatch")
        for run in reference:
            if run["values"]["algorithm"] != "FedGH" or run["signature"] != signature:
                raise ValueError("Budget reference must be FedGH with identical data/source/environment")
            for field in ("dataset", "num_clients", "num_classes", "global_rounds", "batch_size", "local_epochs", "join_ratio", "vib_latent_dim"):
                if run["values"][field] != runs[0]["values"][field]:
                    raise ValueError(f"Budget reference protocol mismatch: {field}")
        target = statistics.mean(r["payload"] for r in reference)
        if target <= 0:
            raise ValueError("Reference payload must be positive")
    rows = [{"value": value, "mean_validation_macro_accuracy": statistics.mean(r["validation"] for r in group.values()),
             "mean_payload_bytes": statistics.mean(r["payload"] for r in group.values()),
             "runs": [str(group[s]["directory"]) for s in sorted(seeds)]}
            for value, group in sorted(groups.items())]
    if target is None:
        selected = min(rows, key=lambda row: (-row["mean_validation_macro_accuracy"], row["value"]))
    else:
        for row in rows:
            row["relative_payload_error"] = abs(row["mean_payload_bytes"] - target) / target
        selected = min(rows, key=lambda row: (row["relative_payload_error"], row["value"]))
    report = {"parameter": parameter, "seeds": sorted(seeds), "candidates": rows, "selected": selected,
              "criterion": "validation_macro_accuracy" if target is None else "mean_bidirectional_payload_distance",
              "test_accuracy_used_for_selection": False, "original_paper_settings_recovered": False}
    if target is not None:
        report.update(reference_payload_bytes=target, tolerance=tolerance,
                      within_tolerance=selected["relative_payload_error"] <= tolerance,
                      reference_runs=[str(r["directory"]) for r in reference])
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "selection.json", report)
    chosen = copy.deepcopy(groups[selected["value"]][min(seeds)]["config"])
    if target is not None:
        chosen["evaluation"]["paper_variant"] = "FedTSI-BM" if report["within_tolerance"] else "FedTSI-nearest-budget"
    chosen["name"] = runs[0]["config"]["name"].split("_grid")[0] + "_selected"
    chosen["provenance"] = {"status": "fresh selection; see selection.json; test accuracy not used"}
    write(output / "selected_config.json", chosen)
    return report
