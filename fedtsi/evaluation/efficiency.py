"""Validate raw Table III runs and export manuscript-ready values."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fedtsi.provenance import canonical_hash  # noqa: E402
from fedtsi.protocols import load_protocol  # noqa: E402


def load_records(input_dir: Path) -> List[Dict[str, object]]:
    records = []
    for path in sorted(input_dir.glob("*_seed*.json")):
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["_source"] = str(path.resolve())
        records.append(record)
    return records


def moving_average(values: Iterable[float], window: int) -> List[float]:
    """Trailing moving average used only for convergence detection."""
    values = [float(v) for v in values]
    smoothed: List[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        smoothed.append(statistics.mean(values[start:index + 1]))
    return smoothed


def detect_target_round(
    rounds: Iterable[int],
    values: Iterable[float],
    *,
    target_accuracy_pct: float,
    smooth_window: int = 5,
    consecutive: int = 5,
    report_at: str = "start",
    require_full_window: bool = False,
) -> int | None:
    """Return the first sustained round reaching one common validation target.

    All methods use the same absolute validation macro-accuracy threshold.
    Accuracy is smoothed only for robust crossing detection; the target itself
    is not method-specific.
    """
    rounds = list(map(int, rounds))
    values = [float(v) for v in values]
    if len(rounds) != len(values) or not rounds:
        return None
    if report_at not in {"start", "confirmation"}:
        raise ValueError("report_at must be start or confirmation")
    if require_full_window:
        pairs = [(r, v) for r, v in zip(rounds, values) if r > 0]
        rounds, values = [r for r, _ in pairs], [v for _, v in pairs]

    smooth_window = max(1, int(smooth_window))
    consecutive = max(1, int(consecutive))
    target = float(target_accuracy_pct)
    if target > 1.0:
        target /= 100.0
    if not 0.0 < target <= 1.0:
        raise ValueError(f"target_accuracy_pct must be in (0, 100], got {target_accuracy_pct}")

    smoothed = moving_average(values, smooth_window)
    # Skip round 0 because it precedes federated training.
    for index in range(len(rounds)):
        if rounds[index] <= 0 or (require_full_window and index < smooth_window - 1):
            continue
        window = smoothed[index:index + consecutive]
        if len(window) < consecutive:
            break
        if all(value >= target for value in window):
            return rounds[index + consecutive - 1] if report_at == "confirmation" else rounds[index]
    return None


def sample_mean_std(values: Iterable[float]) -> Tuple[float, float]:
    values = [float(value) for value in values]
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def first_target_round(rounds, values, target):
    """Compatibility helper for the historical unsmoothed threshold rule."""
    return detect_target_round(rounds, values, target_accuracy_pct=target,
                               smooth_window=1, consecutive=1)


def validate_and_measure(records, protocol):
    errors: List[str] = []
    warnings: List[str] = []
    methods = {item["key"]: item for item in protocol["methods"]}
    seeds = list(map(int, protocol["training"]["seeds"]))
    expected = {(method, seed) for method in methods for seed in seeds}
    indexed = {}
    for record in records:
        identity = (record.get("method_key"), int(record.get("seed", -1)))
        if identity in indexed:
            errors.append(f"duplicate run {identity}: {record['_source']}")
        indexed[identity] = record
    missing = sorted(expected - set(indexed))
    extra = sorted(set(indexed) - expected)
    if missing:
        errors.append(f"missing runs: {missing}")
    if extra:
        errors.append(f"unexpected runs: {extra}")

    expected_protocol_hash = canonical_hash(protocol)
    dataset_hashes = set()
    core_hashes = set()
    shared_experiment_hashes = set()
    all_experiment_hashes = set()
    adapter_baseline_hashes = set()
    adapter_runner_hashes = set()
    environment_reports = set()
    git_commits = set()
    selection_by_seed = defaultdict(dict)
    measured = []
    # One common absolute validation-accuracy target for every method.
    convergence_cfg = protocol.get("convergence_detection", protocol["convergence"])
    default_window = 1 if convergence_cfg.get("rule") == "first_round_at_or_above_target" else 5
    smooth_window = int(convergence_cfg.get("smooth_window", default_window))
    convergence_consecutive = int(convergence_cfg.get("consecutive_evaluations", 5))
    target_accuracy_pct = float(protocol["convergence"]["target_accuracy_pct"])
    global_rounds = int(protocol["training"]["global_rounds"])

    for identity in sorted(expected & set(indexed)):
        method_key, seed = identity
        record = indexed[identity]
        prefix = f"{method_key}/seed{seed}"
        if record.get("status") != "complete":
            errors.append(f"{prefix}: status is not complete")
        if record.get("protocol_sha256") != expected_protocol_hash:
            (errors if protocol.get("strict_reproduction", False) else warnings).append(
                f"{prefix}: protocol hash mismatch "
                "(strict protocols reject mismatched runs)"
            )
        environment_policy_passed = record.get(
            "environment_policy_passed",
            record.get("publication_environment_match"),
        )
        if not environment_policy_passed:
            errors.append(f"{prefix}: configured environment policy mismatch")
        numeric_stability = record.get("numeric_stability", {})
        server_rollbacks = numeric_stability.get(
            "server_update_rollback_rounds", []
        )
        client_rollbacks = int(numeric_stability.get(
            "client_update_rollback_count", 0
        ))
        if server_rollbacks or client_rollbacks:
            warnings.append(
                f"{prefix}: numerical guard restored "
                f"{len(server_rollbacks)} server updates and "
                f"{client_rollbacks} client updates"
            )
        dataset_hash = record.get("dataset_audit", {}).get("sha256")
        if not dataset_hash:
            errors.append(f"{prefix}: missing dataset hash")
        else:
            dataset_hashes.add(dataset_hash)
        protected_core = record.get("protected_core_sha256", {})
        required_core_files = set(protocol["reference_core_sha256"])
        if set(protected_core) != required_core_files or any(
            not isinstance(value, str) or len(value) != 64
            for value in protected_core.values()
        ):
            errors.append(f"{prefix}: missing or invalid protected-core hashes")
        protected = json.dumps(protected_core, sort_keys=True)
        core_hashes.add(protected)
        experiment_code = record.get("experiment_code_sha256", {})
        legacy_paths = {
            "table3/run_table3.py": "fedtsi/runners/efficiency.py",
            "table3/baselines.py": "fedtsi/baselines/prototype.py",
            "table3/timing.py": "fedtsi/evaluation/timing.py",
            "table3/protocol.json": "configs/protocols/efficiency_legacy.json",
        }
        if set(experiment_code) == set(legacy_paths):
            # Normalize comparison keys only; never mutate archived record bytes.
            experiment_code = {legacy_paths[key]: value for key, value in experiment_code.items()}
        all_experiment_hashes.add(json.dumps(experiment_code, sort_keys=True))
        required_experiment_files = {
            "fedtsi/runners/efficiency.py",
            "fedtsi/baselines/prototype.py",
            "fedtsi/evaluation/timing.py",
            "configs/protocols/efficiency_legacy.json",
        }
        if record.get("experiment_hash_schema") == 2:
            required_experiment_files = {
                "fedtsi/runners/efficiency.py", "fedtsi/baselines/prototype.py",
                "fedtsi/evaluation/timing.py", "fedtsi/runners/factory.py",
                "fedtsi/data/partition_audit.py", "fedtsi/provenance.py",
                "fedtsi/protocols.py", "protocol",
            }
        elif protocol.get("strict_reproduction", False):
            errors.append(f"{prefix}: strict protocol requires experiment hash schema 2")
        if set(experiment_code) != required_experiment_files or any(
            not isinstance(value, str) or len(value) != 64
            for value in experiment_code.values()
        ):
            errors.append(f"{prefix}: missing or invalid experiment-code hashes")
        shared_experiment_hashes.add(json.dumps({
            key: value for key, value in experiment_code.items()
            if key not in {"fedtsi/baselines/prototype.py", "fedtsi/runners/efficiency.py"}
        }, sort_keys=True))
        if method_key in {"fedtgp", "tinyproto_ft"}:
            adapter_baseline_hashes.add(
                experiment_code.get("fedtsi/baselines/prototype.py")
            )
            adapter_runner_hashes.add(
                experiment_code.get("fedtsi/runners/efficiency.py")
            )
        environment = record.get("environment", {})
        environment_signature = {
            key: environment.get(key)
            for key in (
                "platform", "python", "pytorch", "cuda",
                "cudnn_major_minor", "gpu",
            )
        }
        environment_reports.add(json.dumps(environment_signature, sort_keys=True))
        if environment.get("git_commit"):
            git_commits.add(environment["git_commit"])

        selection = record.get("selection_history")
        expected_selected = int(
            protocol["dataset"]["num_clients"]
            * protocol["training"]["join_ratio"]
        )
        if (
            not isinstance(selection, list)
            or len(selection) != global_rounds
            or any(
                not isinstance(item, list)
                or len(item) != expected_selected
                or len(set(item)) != expected_selected
                or any(
                    not isinstance(client_id, int)
                    or not 0 <= client_id < protocol["dataset"]["num_clients"]
                    for client_id in item
                )
                for item in selection
            )
        ):
            errors.append(f"{prefix}: invalid client selection history")

        validation = record.get("validation", {})
        rounds = validation.get("rounds", [])
        values = validation.get("macro_accuracy", [])
        if rounds != list(range(0, global_rounds + 1)):
            errors.append(
                f"{prefix}: validation rounds must be exactly 0..{global_rounds}"
            )
        if len(values) != len(rounds) or any(
            not math.isfinite(float(value)) or not 0 <= float(value) <= 1
            for value in values
        ):
            errors.append(f"{prefix}: invalid validation curve")
            continue

        convergence_round = detect_target_round(
            rounds,
            values,
            target_accuracy_pct=target_accuracy_pct,
            smooth_window=smooth_window,
            consecutive=convergence_consecutive,
            report_at=convergence_cfg.get("report_at", "start"),
            require_full_window=convergence_cfg.get("require_full_window", False),
        )
        if convergence_round is None:
            warnings.append(
                f"{prefix}: target validation accuracy {target_accuracy_pct:.2f}% "
                f"was not reached within {global_rounds} rounds"
            )
        if convergence_round is not None and convergence_round < 5:
            warnings.append(
                f"{prefix}: convergence detected before round 5; inspect the initial validation curve"
            )
        maximum_validation = max(map(float, values))
        if maximum_validation > 0.90:
            warnings.append(
                f"{prefix}: maximum validation accuracy exceeds 90% on CIFAR-100; inspect labels/split leakage"
            )
        if maximum_validation - float(values[-1]) > 0.10:
            warnings.append(
                f"{prefix}: final validation accuracy is >10 points below its maximum; inspect instability"
            )

        timing_rounds = record.get("aggregation_timing", {}).get("rounds", [])
        timing_meta = record.get("aggregation_timing", {})
        if (
            timing_meta.get("clock") != protocol["timing"]["clock"]
            or timing_meta.get("cuda_synchronize") is not True
            or timing_meta.get("unit") != "seconds"
        ):
            errors.append(f"{prefix}: invalid aggregation timing metadata")
        timing_indices = [item.get("round") for item in timing_rounds]
        if timing_indices != list(range(1, global_rounds + 1)):
            errors.append(
                f"{prefix}: aggregation timing rounds must be exactly 1..{global_rounds}"
            )
            continue
        expected_components = set(methods[method_key]["aggregation_components"])
        for item in timing_rounds:
            components = item.get("components_seconds", {})
            if set(components) != expected_components:
                errors.append(f"{prefix}: unexpected aggregation timing components")
                break
            component_sum = sum(float(value) for value in components.values())
            if not math.isclose(
                component_sum,
                float(item.get("total_seconds", float("nan"))),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                errors.append(f"{prefix}: timing component total mismatch")
                break
        timing_values = [float(item.get("total_seconds", float("nan"))) for item in timing_rounds]
        if any(not math.isfinite(value) or value <= 0 for value in timing_values):
            errors.append(f"{prefix}: non-positive or non-finite aggregation timing")
            continue
        # Average only the explicitly instrumented server aggregation/update
        # components. This is not end-to-end round runtime and excludes local
        # client training and validation.
        average_aggregation_ms = 1000.0 * statistics.mean(timing_values)
        measured.append({
            "method_key": method_key,
            "method_label": methods[method_key]["label"],
            "seed": seed,
            "rounds_to_target": convergence_round,
            "target_validation_accuracy_pct": target_accuracy_pct,
            "average_aggregation_ms": average_aggregation_ms,
            "max_validation_pct": 100.0 * max(map(float, values)),
            "final_validation_pct": 100.0 * float(values[-1]),
            "source": record["_source"],
        })
        selection_by_seed[seed][method_key] = selection

    if len(dataset_hashes) > 1:
        errors.append("dataset hashes differ across runs")
    if protocol.get("strict_reproduction", False) and len(all_experiment_hashes) > 1:
        errors.append("strict protocol requires identical complete experiment-code hashes across runs")
    if len(core_hashes) > 1:
        errors.append("protected core hashes differ across runs")
    if len(shared_experiment_hashes) > 1:
        (errors if protocol.get("strict_reproduction", False) else warnings).append("shared experiment-code hashes differ across runs")
    if len(adapter_baseline_hashes) > 1:
        (errors if protocol.get("strict_reproduction", False) else warnings).append("baseline-adapter hashes differ across adapter runs")
    if len(adapter_runner_hashes) > 1:
        (errors if protocol.get("strict_reproduction", False) else warnings).append("runner hashes differ across adapter runs")
    if len(environment_reports) > 1:
        errors.append("environment reports differ across runs")
    if len(git_commits) > 1:
        warnings.append(
            "runs came from multiple Git commits, but data/core/experiment hashes agree"
        )
    for seed, histories in selection_by_seed.items():
        fingerprints = {
            json.dumps(history, separators=(",", ":"))
            for history in histories.values()
        }
        if len(fingerprints) > 1:
            errors.append(f"seed {seed}: client selection histories differ across methods")

    grouped = defaultdict(list)
    for row in measured:
        grouped[row["method_key"]].append(row)
    summary = []
    for method in protocol["methods"]:
        rows = sorted(grouped.get(method["key"], []), key=lambda item: item["seed"])
        if len(rows) != len(seeds):
            continue
        reached_rows = [item for item in rows if item["rounds_to_target"] is not None]
        all_reached = len(reached_rows) == len(rows)
        if all_reached:
            round_mean, round_std = sample_mean_std(
                item["rounds_to_target"] for item in reached_rows
            )
        else:
            round_mean, round_std = float("nan"), float("nan")
        avg_mean, avg_std = sample_mean_std(
            item["average_aggregation_ms"] for item in rows
        )
        max_mean, max_std = sample_mean_std(
            item["max_validation_pct"] for item in rows
        )
        timing_values = [item["average_aggregation_ms"] for item in rows]
        if min(timing_values) > 0 and max(timing_values) / min(timing_values) > 3:
            warnings.append(
                f"{method['key']}: average aggregation time differs by >3x across seeds; inspect background load"
            )
        summary.append({
            "method_key": method["key"],
            "method": method["label"],
            "n_seeds": len(rows),
            "reporting_mode": (
                "single_seed" if len(rows) == 1 else "multi_seed"
            ),
            "convergence_definition": (
                f"first {convergence_consecutive} consecutive smoothed evaluations "
                f"at >= {target_accuracy_pct:.2f}% validation macro accuracy"
            ),
            "target_accuracy_pct": target_accuracy_pct,
            "all_seeds_reached_target": all_reached,
            "rounds_mean": round_mean,
            "rounds_std": round_std,
            "average_aggregation_ms_mean": avg_mean,
            "average_aggregation_ms_std": avg_std,
            "max_validation_pct_mean": max_mean,
            "max_validation_pct_std": max_std,
        })
    return measured, summary, errors, warnings


def fmt(mean: float, std: float, digits: int, include_std: bool) -> str:
    value = f"{mean:.{digits}f}"
    return f"{value} ± {std:.{digits}f}" if include_std else value


def write_seed_csv(path: Path, rows) -> None:
    fields = list(rows[0]) if rows else ["method_key", "seed"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows) -> None:
    fields = list(rows[0]) if rows else ["method_key", "method", "n_seeds"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows, seeds) -> None:
    seed_text = ", ".join(map(str, seeds))
    include_std = len(seeds) > 1
    if include_std:
        reporting_text = (
            f"Values are mean ± sample standard deviation over seeds {seed_text}."
        )
    else:
        reporting_text = (
            f"Values are the single observed run for seed {seed_text}; "
            "no between-seed standard deviation is reported."
        )

    definition = (
        rows[0]["convergence_definition"] if rows else
        "curve-derived convergence"
    )

    lines = [
        "# Convergence and server aggregation efficiency",
        "",
        f"Convergence definition: **{definition}**. {reporting_text}",
        "",
        "| Method | Rounds to target validation accuracy | Avg. server aggregation/update time per round (ms) |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {rounds} | {average} |".format(
                method=row["method"],
                rounds=(
                    fmt(row["rounds_mean"], row["rounds_std"],
                        1 if include_std else 0, include_std)
                    if row["all_seeds_reached_target"] else "N/R"
                ),
                average=fmt(
                    row["average_aggregation_ms_mean"],
                    row["average_aggregation_ms_std"],
                    2, include_std,
                ),
            )
        )
    lines.extend([
        "",
        (
            "Timing averages only the explicitly instrumented server-side "
            "aggregation/update components over the complete run. Because "
            "different methods implement aggregation differently (e.g., direct "
            "prototype averaging versus server-head optimization), the manuscript "
            "should call this 'server aggregation/update time per round'."
        ),
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument(
        "--input-dir", type=Path, default=REPO_ROOT / "results/table3_raw"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "results/table3"
    )
    parser.add_argument(
        "--write-invalid",
        action="store_true",
        help="Write diagnostic artifacts even when publication gates fail.",
    )
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    records = load_records(args.input_dir)
    measured, summary, errors, warnings = validate_and_measure(records, protocol)
    seeds = protocol["training"]["seeds"]
    target_accuracy_pct = float(protocol["convergence"]["target_accuracy_pct"])
    single_seed_only = len(seeds) == 1
    if single_seed_only:
        warnings.append(
            "single-seed preliminary result: no between-seed uncertainty is available"
        )
    report = {
        "schema_version": 1,
        "verification_status": (
            "REJECTED" if errors else (
                "VERIFIED_SINGLE_SEED" if single_seed_only else "VERIFIED"
            )
        ),
        "analysis_ready": not errors,
        "publication_ready": not errors and len(seeds) >= 3 and protocol.get("original_paper_seeds_verified", False),
        "original_paper_seeds_verified": protocol.get("original_paper_seeds_verified", False),
        "preliminary_single_seed": single_seed_only,
        "convergence_mode": "common_absolute_validation_target",
        "target_accuracy_pct": target_accuracy_pct,
        "expected_runs": len(protocol["methods"]) * len(protocol["training"]["seeds"]),
        "observed_files": len(records),
        "accepted_seed_runs": len(measured),
        "errors": errors,
        "warnings": warnings,
    }
    if errors and not args.write_invalid:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_seed_csv(args.output_dir / "table3_seed_results.csv", measured)
    write_summary_csv(args.output_dir / "table3_summary.csv", summary)
    write_seed_csv(args.output_dir / "seed_results.csv", measured)
    write_summary_csv(args.output_dir / "summary.csv", summary)
    write_markdown(args.output_dir / "summary.md", summary, seeds)
    write_markdown(
        args.output_dir / "table3.md",
        summary,
        protocol["training"]["seeds"],
    )
    (args.output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Table III: {args.output_dir / 'table3.md'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
