"""Public configuration-driven entry points for FedTSI experiments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from fedtsi.config import ConfigError, ROOT, as_argv, config_digest, load_config, training_values
from fedtsi.options import build_parser


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_hashes():
    files = sorted({p for folder in ("fedtsi", "system") for p in (ROOT / folder).rglob("*.py")})
    files += sorted(p for p in (ROOT / "configs").rglob("*") if p.suffix in {".yaml", ".json"})
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def environment_report():
    versions = {}
    for package in ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "matplotlib", "PyYAML", "h5py"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(), "packages": versions}


def command_for(config, run_dir):
    """Return a command array and a process environment; never launch through a shell."""
    env = os.environ.copy()
    runner = config.get("runner", "training")
    if runner == "training":
        values = training_values(config)
        seed = values.get("seed", 0)
        gpu = str(values.get("device_id", "0"))
        env.update({
            "PYTHONHASHSEED": str(seed),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "CUDA_VISIBLE_DEVICES": gpu,
            "FEDTSI_WORK_DIR": str(run_dir / "work"),
            "FEDTSI_DETERMINISTIC": "1" if config.get("runtime", {}).get("deterministic", True) else "0",
            "FEDTSI_THREADS": str(config.get("runtime", {}).get("threads", 4)),
        })
        # Native output paths are relative to work/; data_root is relative to the
        # repository, or retains the existing environment/default when omitted.
        if values.get("data_root"):
            values["data_root"] = str((ROOT / values["data_root"]).resolve())
        elif env.get("FEDVIB_DATA_ROOT"):
            env["FEDVIB_DATA_ROOT"] = str((ROOT / env["FEDVIB_DATA_ROOT"]).resolve())
        for key in ("paper_arch_manifest", "vib_budget_manifest"):
            if values.get(key):
                values[key] = str((ROOT / values[key]).resolve())
        values.update(goal=config["name"], prev=0, times=1, save_folder_name=str(run_dir / "items"))
        # main.py writes the same physical mapping again; retain that value.
        return [sys.executable, "-u", str(ROOT / "fedtsi/worker.py"), *as_argv(values)], env
    options = config.get("launcher", {}).copy()
    if runner == "efficiency":
        options["protocol"] = str(run_dir / "protocol.json")
    for key in ("data_root", "arch_manifest"):
        if options.get(key):
            options[key] = str((ROOT / options[key]).resolve())
    command = [sys.executable, "-u", str(ROOT / f"fedtsi/runners/{runner}.py"), "--execute", "--output-dir", str(run_dir / "results")]
    if runner == "efficiency":
        command += ["--log-dir", str(run_dir / "logs")]
    for key, value in options.items():
        command += ["--" + key.replace("_", "-"), str(value)]
    return command, env


def run(args):
    config = load_config(args.config, args.set)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = (args.run_dir or ROOT / "results/runs" / config["name"] / stamp).resolve()
    command, environment = command_for(config, run_dir)
    print("Config:", config["name"], "| SHA-256:", config_digest(config))
    print("Run directory:", run_dir)
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if not args.execute:
        print("Preview only. Add --execute to train. No files have been written.")
        return 0
    # Exclusive creation prevents overwriting a previous or concurrently started run.
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "work").mkdir()
    write_json(run_dir / "resolved_config.json", config)
    if config.get("runner") == "efficiency":
        from fedtsi.protocols import load_protocol
        protocol_path = config.get("launcher", {}).get("protocol")
        write_json(run_dir / "protocol.json", load_protocol(ROOT / protocol_path if protocol_path else None))
    write_json(run_dir / "source_sha256.json", source_hashes())
    if config.get("runner", "training") == "training":
        effective_args = vars(build_parser().parse_args(command[3:]))
        write_json(run_dir / "training_args.json", effective_args)
    metadata = {"config_sha256": config_digest(config), "command": command, "environment": environment_report(),
                "started_at": datetime.now(timezone.utc).isoformat(), "data_root": environment.get("FEDVIB_DATA_ROOT"),
                "config_file": str(Path(args.config).resolve()), "working_directory": str(ROOT),
                "data_environment": {key: value for key, value in environment.items() if key.startswith("FEDVIB_")}}
    write_json(run_dir / "metadata.json", metadata)
    write_json(run_dir / "status.json", {"status": "running", "controller_pid": os.getpid()})
    start = time.monotonic()
    budget_receipt = None
    architecture_receipt = None
    try:
        if config.get("runner", "training") == "training":
            from fedtsi.data.preflight import inspect_layout
            layout = inspect_layout(effective_args, environment)
            write_json(run_dir / "dataset_layout.json", layout)
            from fedtsi.data.mixed import audit_mixed_paper_data
            mixed_audit = audit_mixed_paper_data(effective_args, environment)
            if mixed_audit:
                write_json(run_dir / "mixed_data_audit.json", mixed_audit)
            from fedtsi.architectures import inspect_architectures
            architecture_values = effective_args.copy()
            architecture_receipt = inspect_architectures(architecture_values)
            if architecture_receipt:
                write_json(run_dir / "architecture_input.json", architecture_receipt)
                snapshot = run_dir / "architecture_manifest.json"
                write_json(snapshot, {"clients": architecture_receipt["clients"]})
                effective_args["paper_arch_manifest"] = str(snapshot)
                command[command.index("--paper_arch_manifest") + 1] = str(snapshot)
                write_json(run_dir / "training_args.json", effective_args)
                write_json(run_dir / "metadata.json", metadata)
            from fedtsi.controls import verify_budget
            budget_receipt = verify_budget(effective_args, layout, source_hashes(), metadata["environment"])
            if budget_receipt:
                write_json(run_dir / "budget_input.json", budget_receipt)
                write_json(run_dir / "budget_metadata.json", json.loads(Path(budget_receipt["path"]).with_suffix(".json").read_text(encoding="utf-8")))
        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        status = "complete" if code == 0 else "failed"
    except BaseException as exc:
        write_json(run_dir / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": str(exc)})
        raise
    before = json.loads((run_dir / "source_sha256.json").read_text(encoding="utf-8"))
    unchanged = source_hashes() == before
    if not unchanged and code == 0:
        code, status = 1, "source_changed"
    if config.get("runner", "training") == "training" and code == 0:
        from fedtsi.provenance import file_hash
        try:
            after_data = inspect_layout(effective_args, environment)
            if architecture_receipt and inspect_architectures(architecture_values) != architecture_receipt:
                raise ValueError("Architecture input changed during training")
            if budget_receipt:
                after_budget = verify_budget(effective_args, after_data, source_hashes(), metadata["environment"])
                if after_budget != budget_receipt:
                    raise ValueError("Budget input changed during training")
            if after_data["sha256"] != json.loads((run_dir / "dataset_layout.json").read_text(encoding="utf-8"))["sha256"]:
                code, status = 1, "data_changed"
            write_json(run_dir / "artifacts.json", {p.relative_to(run_dir).as_posix(): file_hash(p)
                       for p in [*sorted((run_dir / "results").glob("*")), run_dir / "work/capacity_report.json", run_dir / "budget_metadata.json",
                                 run_dir / "architecture_input.json", run_dir / "architecture_manifest.json", run_dir / "mixed_data_audit.json"] if p.is_file()})
        except (OSError, ValueError) as exc:
            write_json(run_dir / "status.json", {"status": "failed", "error": str(exc)})
            raise
    write_json(run_dir / "status.json", {"status": status, "returncode": code, "elapsed_seconds": time.monotonic() - start, "source_unchanged": unchanged})
    print(f"{status}: {run_dir} (training output: console.log)")
    return code


def summarize(args):
    run_dir = args.run_dir.resolve()
    config = load_config(run_dir / "resolved_config.json")
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise ConfigError("Only a completed run can be summarized")
    runner = config.get("runner", "training")
    if runner == "heterogeneity":
        command = [sys.executable, str(ROOT / "fedtsi/runners/heterogeneity.py"), "--summarize", "--output-dir", str(run_dir / "results")]
        if config.get("launcher", {}).get("methods"):
            command += ["--methods", config["launcher"]["methods"]]
        if config.get("launcher", {}).get("arch_manifest"):
            command += ["--arch-manifest", str((ROOT / config["launcher"]["arch_manifest"]).resolve())]
        return subprocess.run(command, cwd=ROOT).returncode
    if runner == "efficiency":
        command = [sys.executable, str(ROOT / "fedtsi/evaluation/efficiency.py"), "--input-dir", str(run_dir / "results"), "--output-dir", str(run_dir / "summary")]
        if (run_dir / "protocol.json").is_file():
            command += ["--protocol", str(run_dir / "protocol.json")]
        return subprocess.run(command, cwd=ROOT).returncode
    paths = sorted((run_dir / "results").glob("*_metrics.json"))
    if not paths:
        raise ConfigError("No native paper metrics found; inspect console.log")
    for path in paths:
        print(path)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="FedTSI configuration-driven experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List experiment configurations")
    for name in ("validate", "run"):
        item = sub.add_parser(name)
        item.add_argument("--config", type=Path, required=True)
        item.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        if name == "run":
            item.add_argument("--execute", action="store_true")
            item.add_argument("--run-dir", type=Path)
    item = sub.add_parser("summarize")
    item.add_argument("--run-dir", type=Path, required=True)
    item = sub.add_parser("aggregate", help="Validate and aggregate completed ordinary training runs across seeds")
    item.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    item.add_argument("--seeds", required=True, help="Exact expected seed IDs, comma separated")
    item.add_argument("--output-dir", type=Path, required=True)
    item = sub.add_parser("matrix", help="Preview or execute a method/seed matrix with budget dependencies")
    item.add_argument("--config", type=Path, required=True)
    item.add_argument("--output-dir", type=Path, required=True)
    item.add_argument("--execute", action="store_true")
    item.add_argument("--resume", action="store_true", help="Verify and skip complete runs; incomplete run directories are never overwritten")
    item.add_argument("--gpus", help="Physical GPU IDs, one seed queue per GPU")
    item.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    item = sub.add_parser("compare", help="Validate a complete method/seed matrix and export CSV/Markdown/LaTeX")
    item.add_argument("--matrix-dir", type=Path, required=True)
    item.add_argument("--output-dir", type=Path, required=True)
    item = sub.add_parser("prepare-topk", help="Generate verified per-client budgets and a FedTopK configuration")
    item.add_argument("--source-run", type=Path, required=True)
    item.add_argument("--selection", choices=["magnitude", "random"], default="magnitude")
    item.add_argument("--output-dir", type=Path, required=True)
    item = sub.add_parser("plan-grid", help="Write fresh hyperparameter/threshold configurations without training")
    item.add_argument("--config", type=Path, required=True)
    item.add_argument("--parameter", required=True)
    item.add_argument("--values", required=True, help="JSON array, for example [0.5,1.0,2.0]")
    item.add_argument("--seeds", default="0,1,2")
    item.add_argument("--output-dir", type=Path, required=True)
    for name in ("select-budget", "select-validation"):
        item = sub.add_parser(name, help="Select from completed grid runs, without using test accuracy")
        item.add_argument("--run-dirs", nargs="+", type=Path, required=True)
        item.add_argument("--seeds", required=True)
        item.add_argument("--output-dir", type=Path, required=True)
        if name == "select-budget":
            item.add_argument("--reference-runs", nargs="+", type=Path, required=True)
            item.add_argument("--tolerance", type=float, default=0.01)
        else:
            item.add_argument("--parameter", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "matrix":
            from fedtsi.matrix import execute_matrix
            return execute_matrix(args.config, args.output_dir, args.execute, args.resume, args.gpus, args.set)
        if args.command == "compare":
            from fedtsi.evaluation.matrix import summarize_matrix
            summarize_matrix(args.matrix_dir, args.output_dir)
            print(f"Validated comparison: {args.output_dir}")
            return 0
        if args.command in {"prepare-topk", "plan-grid", "select-budget", "select-validation"}:
            from fedtsi.controls import prepare_topk, plan_grid, select_grid
            if args.command == "prepare-topk":
                print(prepare_topk(args.source_run, args.output_dir, args.selection))
            elif args.command == "plan-grid":
                print(plan_grid(args.config, args.parameter, args.values, args.seeds, args.output_dir))
            else:
                report = select_grid(args.run_dirs, getattr(args, "parameter", "method.vib_mask_threshold"),
                                     args.seeds, args.output_dir, getattr(args, "reference_runs", ()),
                                     getattr(args, "tolerance", 0.01))
                print(json.dumps(report, indent=2))
            return 0
        if args.command == "list":
            for path in sorted((ROOT / "configs/experiments").glob("*.yaml")):
                config = load_config(path)
                print(f"{path.relative_to(ROOT).as_posix()}: {config.get('description', '')}")
            return 0
        if args.command == "validate":
            print(json.dumps(load_config(args.config, args.set), indent=2, ensure_ascii=False))
            return 0
        if args.command == "aggregate":
            from fedtsi.evaluation.aggregate import aggregate
            aggregate(args.run_dirs, args.seeds, args.output_dir)
            return 0
        return run(args) if args.command == "run" else summarize(args)
    except (ConfigError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
