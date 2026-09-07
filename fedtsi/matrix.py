"""Run resumable method/seed matrices through the ordinary public training entry."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml

from fedtsi.config import ROOT, UniqueLoader, load_config, training_values, validate_config
from fedtsi.controls import load_run, normalized_config, prepare_topk
from fedtsi.provenance import file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    from fedtsi.cli import write_json
    write_json(path, value)


def load_matrix(path):
    path = Path(path).resolve()
    document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(document, dict) or set(document) != {"schema_version", "name", "seeds", "methods"}:
        raise ValueError("Matrix requires schema_version, name, seeds and methods only")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("Matrix schema_version must be 1")
    if not isinstance(document["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", document["name"]):
        raise ValueError("Matrix name must be a simple identifier")
    seeds = document["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Matrix seeds must be unique nonnegative integers")
    methods = document["methods"]
    if not isinstance(methods, list) or not methods:
        raise ValueError("Matrix methods must be a nonempty list")
    configs, by_key = {}, {}
    for method in methods:
        if not isinstance(method, dict) or set(method) - {"key", "config", "budget_source"} or not {"key", "config"} <= set(method):
            raise ValueError("Each method requires key/config and optional budget_source")
        key = method["key"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in by_key:
            raise ValueError("Method keys must be unique simple identifiers")
        if not isinstance(method["config"], str):
            raise ValueError("Method config must be a path")
        by_key[key] = method
        configs[key] = load_config(path.parent / method["config"])
        if configs[key].get("runner", "training") != "training":
            raise ValueError("Matrix methods must use the ordinary training runner")
    order, active = [], set()
    def visit(key):
        if key in active:
            raise ValueError("Budget dependency cycle")
        if key in order:
            return
        active.add(key)
        source = by_key[key].get("budget_source")
        if source is not None and not isinstance(source, str):
            raise ValueError("budget_source must be a method key")
        values = training_values(configs[key])
        is_topk = values.get("vib_ablation") in {"magnitude_topk", "random_topk"}
        if is_topk != bool(source):
            raise ValueError("Top-K matrix methods require budget_source; other methods must not specify it")
        if source:
            if source not in by_key:
                raise ValueError("Unknown budget source method")
            source_values = training_values(configs[source])
            if source_values.get("algorithm") != "FedAdaMaskVIB" or source_values.get("vib_ablation") != "full":
                raise ValueError("Budget source must use full FedTSI")
            # A replay budget is meaningful only for a single changed selection rule.
            target = normalized_config(configs[key])
            original = normalized_config(configs[source])
            for item in (target, original):
                item.get("method", {}).pop("vib_ablation", None)
                item.get("method", {}).pop("vib_budget_manifest", None)
                item.get("evaluation", {}).pop("paper_variant", None)
            if target != original:
                raise ValueError("Budget control must share the full source configuration except selection and label")
            visit(source)
        active.remove(key)
        order.append(key)
    for key in by_key:
        visit(key)
    return document, configs, order


def execute_matrix(path, output_dir, execute=False, resume=False, gpus=None, overrides=()):
    from fedtsi.cli import command_for, environment_report, source_hashes
    from fedtsi.data.preflight import inspect_layout
    from fedtsi.config import as_argv
    from fedtsi.options import build_parser
    document, configs, order = load_matrix(path)
    # Apply ordinary strict --set overrides before making any output directories.
    for key, config in configs.items():
        for override in overrides:
            dotted, sep, raw = override.partition("=")
            parts = dotted.split(".")
            if not sep or len(parts) != 2 or parts[0] not in config or parts[1] not in config[parts[0]]:
                raise ValueError(f"Unknown matrix override {dotted}")
            if dotted == "runtime.seed":
                raise ValueError("Matrix seeds are declared in the matrix file")
            config[parts[0]][parts[1]] = yaml.load(raw, Loader=UniqueLoader)
        validate_config(config)
    devices = gpus.split(",") if gpus else [next(iter(configs.values()))["runtime"].get("device_id", "0")]
    if not devices or len(set(devices)) != len(devices) or any(not v.isdigit() for v in devices):
        raise ValueError("--gpus must be unique nonnegative device IDs")
    output = Path(output_dir).resolve()
    snapshot = {"matrix": document, "configs": configs, "order": order, "gpus": devices}
    for seed in document["seeds"]:
        print(f"seed {seed}: " + " -> ".join(order))
    print(f"{len(order) * len(document['seeds'])} training runs; output: {output}")
    if not execute:
        print("Preview only; --execute runs training. No files written.")
        return 0
    sources, environment = source_hashes(), environment_report()
    if resume:
        if read(output / "matrix.json") != snapshot or read(output / "source_sha256.json") != sources:
            raise ValueError("Resume requires identical matrix, resolved configurations and source files")
        prior_env = read(output / "environment.json")
        if any(prior_env[k] != environment[k] for k in ("python", "packages")):
            raise ValueError("Resume software environment differs")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(output / "matrix.json", snapshot)
        write(output / "source_sha256.json", sources)
        write(output / "environment.json", environment)
    lock = output / ".controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        import os
        stream.write(str(os.getpid()))
    try:
        write(output / "status.json", {"status": "running"})
        (output / "runs").mkdir(exist_ok=True)
        (output / "configs").mkdir(exist_ok=True)
        by_key = {item["key"]: item for item in document["methods"]}
        def run_seed(seed, gpu):
            for key in order:
                destination = output / "runs" / f"{key}_seed{seed}"
                config = copy.deepcopy(configs[key])
                config["runtime"].update(seed=seed, device_id=gpu)
                if destination.exists():
                    if not resume:
                        raise ValueError(f"Run already exists: {destination}")
                    archived = load_run(destination)
                    expected = normalized_config(config)
                    actual = normalized_config(archived["config"])
                    for item in (actual, expected):
                        item.get("method", {}).pop("vib_budget_manifest", None)
                        # Run snapshots may replace the original manifest path.
                        for group in ("model", "parameters", "evaluation", "method"):
                            item.get(group, {}).pop("paper_arch_manifest", None)
                    if actual != expected or archived["values"]["seed"] != seed or archived["signature"]["source"] != sources:
                        raise ValueError("Completed run does not match the requested task")
                    command, process_environment = command_for(config, destination)
                    effective = vars(build_parser().parse_args(command[3:]))
                    current_data_environment = {k: v for k, v in process_environment.items() if k.startswith("FEDVIB_")}
                    if current_data_environment != archived["signature"]["data_environment"]:
                        raise ValueError("Resume raw-data partition environment changed")
                    if inspect_layout(effective, process_environment)["sha256"] != archived["signature"]["data"]:
                        raise ValueError("Resume dataset bytes changed")
                    from fedtsi.architectures import inspect_architectures
                    assignment = inspect_architectures(effective)
                    if (assignment["sha256"] if assignment else None) != archived["signature"]["architectures"]:
                        raise ValueError("Resume architecture assignment changed")
                    print(f"Verified completed task: {key} seed {seed}", flush=True)
                    continue
                source = by_key[key].get("budget_source")
                if source:
                    prepared = output / "budgets" / f"{key}_seed{seed}"
                    if prepared.exists():
                        generated = load_config(prepared / "experiment.json")
                    else:
                        selection = "random" if config["method"]["vib_ablation"] == "random_topk" else "magnitude"
                        prepare_topk(output / "runs" / f"{source}_seed{seed}", prepared, selection)
                        generated = load_config(prepared / "experiment.json")
                    config["method"]["vib_budget_manifest"] = generated["method"]["vib_budget_manifest"]
                config_path = output / "configs" / f"{key}_seed{seed}.json"
                write(config_path, config)
                command = [sys.executable, "-m", "fedtsi", "run", "--config", str(config_path),
                           "--run-dir", str(destination), "--execute"]
                print(f"Training {key} seed {seed} on GPU mapping {gpu}", flush=True)
                result = subprocess.run(command, cwd=ROOT)
                if result.returncode:
                    raise RuntimeError(f"Task failed: {key} seed {seed}; inspect {destination}")
        queues = {gpu: [] for gpu in devices}
        for index, seed in enumerate(document["seeds"]):
            queues[devices[index % len(devices)]].append(seed)
        def run_queue(item):
            gpu, seeds = item
            for seed in seeds:
                run_seed(seed, gpu)
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(run_queue, queues.items()))
        write(output / "status.json", {"status": "complete"})
    except BaseException as exc:
        write(output / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": str(exc)})
        raise
    finally:
        lock.unlink()
    return 0
