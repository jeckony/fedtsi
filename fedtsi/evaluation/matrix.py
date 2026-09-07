"""Export a method comparison from validated seed runs, never hand-entered scores."""
import copy
import csv
import json
from pathlib import Path

from fedtsi.controls import load_run, normalized_config
from fedtsi.evaluation.aggregate import aggregate
from fedtsi.provenance import canonical_hash, file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def comparable_protocol(values):
    keys = ("dataset", "num_clients", "num_classes", "global_rounds", "local_epochs", "batch_size",
            "local_learning_rate", "join_ratio", "eval_gap", "paper_protocol", "paper_table",
            "paper_partition", "vib_latent_dim", "baseline_sgd_momentum", "baseline_weight_decay")
    return {key: values.get(key) for key in keys}


def task_configuration(config):
    config = normalized_config(config)
    config.get("method", {}).pop("vib_budget_manifest", None)
    # Content is validated separately from a machine-specific manifest path.
    for section in ("model", "parameters", "method", "evaluation"):
        config.get(section, {}).pop("paper_arch_manifest", None)
    return config


def summarize_matrix(matrix_dir, output_dir):
    directory = Path(matrix_dir).resolve()
    if read(directory / "status.json").get("status") != "complete":
        raise ValueError("Only complete matrices can be exported")
    snapshot = read(directory / "matrix.json")
    document = snapshot["matrix"]
    seeds = document["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Invalid recorded matrix seeds")
    methods = document["methods"]
    keys = [item["key"] for item in methods]
    if len(set(keys)) != len(keys) or set(keys) != set(snapshot["configs"]):
        raise ValueError("Recorded matrix method set mismatch")
    runs, reference, selections = {}, None, {}
    evidence = []
    for method in methods:
        key = method["key"]
        runs[key] = []
        for seed in seeds:
            run_path = directory / "runs" / f"{key}_seed{seed}"
            if directory not in run_path.resolve().parents:
                raise ValueError("Matrix run path escapes its directory")
            run = load_run(run_path)
            if run["values"]["seed"] != seed or task_configuration(run["config"]) != task_configuration(snapshot["configs"][key]):
                raise ValueError("Run does not match the declared matrix task")
            if run["signature"]["source"] != read(directory / "source_sha256.json"):
                raise ValueError("Run source differs from the matrix snapshot")
            comparable = {"signature": run["signature"], "protocol": comparable_protocol(run["values"])}
            if reference is not None and comparable != reference:
                raise ValueError("Methods used different data, architectures, source, environment or common training protocol")
            reference = comparable
            selection = run["metrics"].get("selection_history")
            if selection is None or len(selection) != run["values"]["global_rounds"]:
                raise ValueError("Missing client selection history")
            if seed in selections and selection != selections[seed]:
                raise ValueError("Methods used different selected clients for the same seed")
            selections[seed] = selection
            runs[key].append(run_path)
            evidence.append({"method": key, "seed": seed, "run": str(run_path),
                             "artifacts_sha256": file_hash(run_path / "artifacts.json"),
                             "selection_sha256": canonical_hash(selection)})
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for method in methods:
        key = method["key"]
        summary = aggregate(runs[key], ",".join(map(str, seeds)), output / key)
        summary["method"] = snapshot["configs"][key].get("evaluation", {}).get("paper_variant", key)
        summary["method_key"] = key
        rows.append(summary)
    fields = [("mean_accuracy_pct", "Mean Acc. (%)"), ("p10_accuracy_pct", "P10 (%)"), ("payload_mib", "Payload (MiB)")]
    if all("macro_f1_pct_mean" in row for row in rows):
        fields.insert(1, ("macro_f1_pct", "Macro-F1 (%)"))
    raw_rows = [{"method": row["method"], "n_seeds": len(seeds),
                 **{field + suffix: row[field + suffix] for field, _ in fields for suffix in ("_mean", "_std")}}
                for row in rows]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    def formatted(row, field):
        mean, std = row[field + "_mean"], row[field + "_std"]
        return f"{mean:.2f}" if std is None else f"{mean:.2f} ± {std:.2f}"
    headers = ["Method", *[label for _, label in fields]]
    values = [[row["method"], *[formatted(row, field) for field, _ in fields]] for row in rows]
    markdown = [f"{document['name']} — seeds {seeds}; n={len(seeds)}.", "",
                "Mean and sample standard deviation across declared seeds; single-seed SD is undefined.",
                "Original manuscript seed provenance remains unverified. Values below come from the recorded runs.", "",
                "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    markdown += ["| " + " | ".join(row) + " |" for row in values]
    (output / "comparison.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    def latex(value):
        return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")
    lines = ["% Generated from validated runs; sample standard deviation; no manual scores.",
             r"\begin{tabular}{l" + "r" * len(fields) + "}", r"\hline",
             " & ".join(map(latex, headers)) + r" \\", r"\hline"]
    lines += [" & ".join(map(latex, row)) + r" \\" for row in values]
    lines += [r"\hline", r"\end{tabular}"]
    (output / "comparison.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {"matrix": document, "methods": rows, "evidence": evidence,
              "common_protocol": reference, "original_paper_seed_provenance_verified": False}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
