"""Cross-seed statistics from complete, immutable ordinary-training artifacts."""
import copy
import csv
import json
import math
from pathlib import Path
import statistics

from fedtsi.provenance import file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fraction(value):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Expected one final test evaluation")
        value = value[0]
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Accuracy must be finite and in [0, 1]")
    return value


def aggregate(run_dirs, seed_text, output_dir):
    expected = [int(value) for value in seed_text.split(",")]
    if not expected or len(expected) != len(set(expected)) or any(s < 0 for s in expected):
        raise ValueError("Expected seeds must be unique nonnegative integers")
    rows, seen, reference = [], set(), None
    for directory in run_dirs:
        directory = Path(directory).resolve()
        if read(directory / "status.json").get("status") != "complete":
            raise ValueError(f"Run did not complete: {directory}")
        config = read(directory / "resolved_config.json")
        if config.get("runner", "training") != "training":
            raise ValueError("aggregate accepts ordinary training runs; specialized runners have separate exporters")
        seed = config["runtime"]["seed"]
        if seed in seen:
            raise ValueError(f"Duplicate seed {seed}")
        seen.add(seed)
        from fedtsi.architectures import verify_recorded_architectures
        from fedtsi.controls import artifact
        native_metrics = read(artifact(directory, "_metrics.json"))
        architecture_hash = verify_recorded_architectures(directory, config, native_metrics)
        normalized = copy.deepcopy(config)
        if architecture_hash:
            for group in ("model", "parameters", "evaluation", "method"):
                if "paper_arch_manifest" in normalized.get(group, {}):
                    normalized[group]["paper_arch_manifest"] = "sha256:" + architecture_hash
        normalized["runtime"].pop("seed", None)
        normalized["runtime"].pop("device_id", None)
        budget_policy = None
        if config.get("method", {}).get("vib_ablation") in {"magnitude_topk", "random_topk"}:
            from fedtsi.controls import budget_contract, normalized_config
            from fedtsi.config import training_values
            artifacts = read(directory / "artifacts.json")
            budget_path = directory / "budget_metadata.json"
            if artifacts.get("budget_metadata.json") != file_hash(budget_path):
                raise ValueError("Budget metadata artifact changed")
            budget = read(budget_path)
            if budget["contract"] != budget_contract(training_values(config)):
                raise ValueError("Budget metadata does not match this seed's configuration")
            if budget["signature"]["data"] != read(directory / "dataset_layout.json")["sha256"] or budget["signature"]["source"] != read(directory / "source_sha256.json"):
                raise ValueError("Budget data/source provenance does not match run")
            budget_policy = normalized_config(budget["source_config"])
            normalized["method"].pop("vib_budget_manifest", None)
        metadata = read(directory / "metadata.json")
        signature = {
            "config": normalized, "source": read(directory / "source_sha256.json"),
            "data": read(directory / "dataset_layout.json")["sha256"],
            "data_environment": metadata.get("data_environment", {}),
            "packages": metadata["environment"]["packages"],
            "python": metadata["environment"]["python"],
            "torch_environment": read(directory / "torch_environment.json"),
            "budget_source_configuration": budget_policy,
            "architectures": architecture_hash,
        }
        if reference is not None and signature != reference:
            raise ValueError("Runs differ in configuration, data bytes, source files, or environment")
        reference = signature
        artifacts = read(directory / "artifacts.json")
        metric_files = [name for name in artifacts if name.endswith("_metrics.json")]
        if len(metric_files) != 1:
            raise ValueError("Expected exactly one native metric artifact per seed")
        name = metric_files[0]
        metric_path = (directory / name).resolve()
        if directory not in metric_path.parents or file_hash(metric_path) != artifacts[name]:
            raise ValueError("Native metric artifact changed or points outside its run")
        metrics = read(metric_path)
        if metrics["seed"] != seed or metrics["global_rounds"] != config["training"]["global_rounds"]:
            raise ValueError("Metric seed or training horizon does not match the resolved config")
        if metrics["dataset"] != config["data"]["dataset"] or metrics["algorithm"] != config["method"]["algorithm"]:
            raise ValueError("Metric dataset or algorithm does not match the resolved config")
        horizon = metrics["global_rounds"]
        validation = metrics.get("validation_macro_accuracy")
        if validation is None:
            validation = [item["macro_accuracy"] for item in metrics["validation"]]
        if len(validation) != horizon + 1 or metrics["eval_rounds"] != list(range(horizon + 1)):
            raise ValueError("Incomplete validation history")
        validation = [fraction(value) for value in validation]
        if metrics["best_val_round"] != max(range(1, horizon + 1), key=lambda i: validation[i]):
            raise ValueError("Checkpoint was not selected by validation accuracy with earliest ties")
        if len(metrics["communication"]) != horizon:
            raise ValueError("Communication history does not cover the entire run")
        transferred = 0.0
        for record in metrics["communication"]:
            values = [float(record["uplink_bytes"]), float(record["downlink_bytes"])]
            if any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("Invalid communication byte count")
            transferred += sum(values)
        if not math.isclose(transferred, float(metrics["communication_summary"]["total_bytes"]), rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Communication total does not agree with the per-round history")
        row = {"seed": seed, "mean_accuracy_pct": 100 * fraction(metrics["macro_accuracy"]),
               "p10_accuracy_pct": 100 * fraction(metrics["p10_accuracy"]),
               "payload_mib": transferred / 2**20, "best_val_round": metrics["best_val_round"],
               "source": str(metric_path), "metrics_sha256": artifacts[name]}
        if "macro_f1" in metrics:
            row["macro_f1_pct"] = 100 * fraction(metrics["macro_f1"])
        rows.append(row)
    if seen != set(expected):
        raise ValueError(f"Seed set mismatch: expected {sorted(expected)}, observed {sorted(seen)}")
    rows.sort(key=lambda row: row["seed"])
    if any("macro_f1_pct" in row for row in rows) and not all("macro_f1_pct" in row for row in rows):
        raise ValueError("Macro-F1 availability differs across runs")
    summary = {"experiment": reference["config"]["name"], "seeds": sorted(seen), "n_seeds": len(rows),
               "paper_protocol": reference["config"].get("evaluation", {}).get("paper_protocol", False),
               "original_paper_seed_provenance_verified": False}
    fields = ["mean_accuracy_pct", "p10_accuracy_pct", "payload_mib"]
    if all("macro_f1_pct" in row for row in rows):
        fields.append("macro_f1_pct")
    for field in fields:
        values = [row[field] for row in rows]
        summary[field + "_mean"] = statistics.mean(values)
        summary[field + "_std"] = statistics.stdev(values) if len(rows) > 1 else None
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, records in (("seeds.csv", rows), ("summary.csv", [summary])):
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Validated {len(rows)} seeds: {output}")
    return summary
