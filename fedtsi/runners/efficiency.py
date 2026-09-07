#!/usr/bin/env python
"""Run the seven Table III methods without modifying ``system/flcore``.

The public entry point is dry-run by default. Add ``--execute`` explicitly to
start training. Each method/seed is launched in a fresh Python process so GPU
allocator state and imported-module state do not leak between runs.
"""

from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_ROOT = REPO_ROOT / "system"
DEFAULT_DATA_ROOT = Path(os.environ.get(
    "FEDVIB_DATA_ROOT",
    "/mnt/mydisk0/zhixinguangyu/jiang/federated-data/",
))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_ROOT))

from flcore.servers.serveradamaskvib import FedAdaMaskVIB  # noqa: E402
from flcore.servers.servergh import FedGH  # noqa: E402
from flcore.servers.serverproto import FedProto  # noqa: E402
import flcore.servers.serverproto as serverproto_module  # noqa: E402
from flcore.trainmodel.models import (  # noqa: E402
    BaseHeadSplit,
    FedAdaMaskVIBCNN,
    PaperBottleneckCNN,
)
from fedtsi.baselines.prototype import (  # noqa: E402
    Table3FedTGP,
    Table3FedTopo,
    Table3TinyProtoFT,
    build_cps_masks,
)
from fedtsi.evaluation.timing import (  # noqa: E402
    AggregationTimer,
    finalize_on_evaluation,
    timed_function,
    timed_method,
)


from fedtsi.provenance import canonical_hash, file_hash, environment_report, environment_mismatches
from fedtsi.data.partition_audit import dataset_audit
from fedtsi.runners.factory import deterministic_model, build_args
from fedtsi.protocols import load_protocol

PROTOCOL_PATH = REPO_ROOT / "configs/protocols/efficiency_legacy.json"
CORE_FILES = (
    REPO_ROOT / "system/flcore/clients/clientadamaskvib.py",
    REPO_ROOT / "system/flcore/servers/serveradamaskvib.py",
    REPO_ROOT / "system/flcore/trainmodel/models.py",
)
EXPERIMENT_FILES = (
    Path(__file__).resolve(),
    REPO_ROOT / "fedtsi/baselines/prototype.py",
    REPO_ROOT / "fedtsi/evaluation/timing.py",
    REPO_ROOT / "fedtsi/runners/factory.py",
    REPO_ROOT / "fedtsi/data/partition_audit.py",
    REPO_ROOT / "fedtsi/provenance.py",
    REPO_ROOT / "fedtsi/protocols.py",
)


def core_hashes() -> Dict[str, str]:
    return {
        path.relative_to(REPO_ROOT).as_posix(): file_hash(path)
        for path in CORE_FILES
    }


def experiment_hashes(protocol_path=PROTOCOL_PATH) -> Dict[str, str]:
    hashes = {
        path.relative_to(REPO_ROOT).as_posix(): file_hash(path)
        for path in EXPERIMENT_FILES
    }
    # A logical key also supports user protocols outside the source checkout.
    hashes["protocol"] = file_hash(Path(protocol_path))
    return hashes


def method_by_key(protocol, key: str) -> Dict[str, object]:
    for method in protocol["methods"]:
        if method["key"] == key:
            return method
    raise KeyError(f"Unknown method {key!r}.")


def construct_server(args, method, timer):
    restorers = []
    key = method["key"]
    if key == "fedproto":
        server = FedProto(args, 0)
        timed_method(server, "receive_protos", timer)
        restorers.append(
            timed_function(serverproto_module, "proto_aggregation", timer)
        )
        finalize_on_evaluation(server, "paper_evaluate_validation", timer)
    elif key == "fedgh":
        server = FedGH(args, 0)
        timed_method(server, "receive_protos", timer)
        timed_method(server, "train_head", timer)
        finalize_on_evaluation(server, "paper_evaluate_validation", timer)
    elif key == "fedtgp":
        server = Table3FedTGP(args, 0, timer)
    elif key == "fedtopo":
        server = Table3FedTopo(args, 0, timer)
    elif key in {"dense_semantic", "fedtsi"}:
        server = FedAdaMaskVIB(args, 0)
        for name in method["aggregation_components"]:
            timed_method(server, name, timer)
        finalize_on_evaluation(server, "_evaluate_validation_at_round", timer)
    elif key == "tinyproto_ft":
        server = Table3TinyProtoFT(args, 0, timer)
    else:
        raise KeyError(key)
    return server, restorers


def normalized_validation(server):
    if hasattr(server, "rs_val_macro_acc"):
        rounds = list(map(int, server.rs_eval_rounds))
        values = list(map(float, server.rs_val_macro_acc))
    else:
        rounds = list(map(int, server.paper_eval_rounds))
        values = [
            float(item["macro_accuracy"])
            for item in server.paper_validation_history
        ]
    return {"rounds": rounds, "macro_accuracy": values}


def run_one(args_cli) -> int:
    protocol = load_protocol(args_cli.protocol)
    if args_cli.seed not in protocol["training"]["seeds"]:
        raise ValueError("Worker seed is not declared in the selected protocol")
    method = method_by_key(protocol, args_cli.run_one)
    output = args_cli.output_dir / f"{method['key']}_seed{args_cli.seed}.json"
    if output.exists() and not args_cli.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}; use --overwrite.")
    report = environment_report()
    mismatches = environment_mismatches(
        report, protocol["required_environment"]
    )
    if mismatches and not args_cli.allow_environment_drift:
        raise RuntimeError(
            "The configured environment policy was not satisfied; mismatches: "
            + ", ".join(mismatches)
        )
    device = "cuda" if args_cli.device == "cuda" else "cpu"
    if (
        protocol["required_environment"].get("require_cuda_for_default_run")
        and device != "cuda"
    ):
        raise RuntimeError(
            "The Table III timing protocol requires --device cuda on the A100 server."
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. "
            "Activate the CUDA-enabled PyTorch environment on the A100 server."
        )
    dataset = dataset_audit(args_cli.data_root, protocol)
    before = core_hashes()

    seed = int(args_cli.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    run_args = build_args(protocol, method, seed, args_cli.data_root, device)
    task_dir = args_cli.output_dir.resolve() / "artifacts" / f"{method['key']}_seed{seed}"
    work_dir = task_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    run_args.save_folder_name = str(task_dir / "items")
    timer = AggregationTimer(device, protocol["training"]["global_rounds"])
    server, restorers = construct_server(run_args, method, timer)
    original_cwd = Path.cwd()
    try:
        os.chdir(work_dir)
        server.train()
    finally:
        os.chdir(original_cwd)
        for restore in reversed(restorers):
            restore()
    timing = timer.payload()
    after = core_hashes()
    if before != after:
        raise RuntimeError("One or more protected core files changed during the run.")
    payload = {
        "schema_version": 1,
        "status": "complete",
        "method_key": method["key"],
        "method_label": method["label"],
        "seed": seed,
        "protocol_sha256": canonical_hash(protocol),
        "protocol": protocol,
        "environment": report,
        "environment_mismatches": mismatches,
        "environment_policy": protocol["required_environment"],
        "environment_policy_passed": not mismatches,
        "publication_environment_match": not mismatches,
        "dataset_audit": dataset,
        "protected_core_sha256": after,
        "reference_core_sha256": protocol["reference_core_sha256"],
        "reference_core_match": after == protocol["reference_core_sha256"],
        "core_integrity_policy": protocol["core_integrity"],
        "launcher": {
            "mode": os.environ.get("TABLE3_LAUNCH_MODE", "direct"),
            "assigned_physical_gpu": os.environ.get("TABLE3_ASSIGNED_GPU"),
            "parallel_width": int(os.environ.get("TABLE3_PARALLEL_WIDTH", "1")),
        },
        "numeric_stability": {
            "server_update_rollback_rounds": list(getattr(
                server, "server_update_rollback_rounds", []
            )),
            "client_update_rollback_count": sum(
                int(getattr(client, "numeric_rollback_count", 0))
                for client in getattr(server, "clients", [])
            ),
        },
        "experiment_code_sha256": experiment_hashes(args_cli.protocol),
        "experiment_hash_schema": 2,
        "protocol_file": str(args_cli.protocol.resolve()),
        "validation": normalized_validation(server),
        "selection_history": server.paper_selection_history,
        "aggregation_timing": timing,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(output)
    print(f"Table III raw result: {output}")
    return 0


def parse_csv(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_gpu_map(text: str, known_methods) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not text.strip():
        return mapping
    known = set(known_methods)
    for item in parse_csv(text):
        separator = "=" if "=" in item else ":" if ":" in item else None
        if separator is None:
            raise ValueError(
                f"Invalid GPU mapping {item!r}; use method=gpu, e.g. fedtgp=2."
            )
        method, gpu = (part.strip() for part in item.split(separator, 1))
        if method not in known:
            raise ValueError(f"Unknown method in --gpu-map: {method!r}.")
        if method in mapping:
            raise ValueError(f"Duplicate method in --gpu-map: {method!r}.")
        try:
            gpu_index = int(gpu)
        except ValueError as exc:
            raise ValueError(
                f"GPU for {method!r} must be a non-negative integer, got {gpu!r}."
            ) from exc
        if gpu_index < 0:
            raise ValueError(f"GPU for {method!r} must be non-negative.")
        mapping[method] = str(gpu_index)
    return mapping


def execute_task(task, args, launch_mode: str, parallel_width: int) -> int:
    command = task["command"]
    method = task["method"]
    seed = task["seed"]
    gpu = task["gpu"]
    log_path = args.log_dir / f"{method}_seed{seed}.log"
    gpu_text = f" gpu={gpu}" if gpu is not None else ""
    print(f"[RUN]{gpu_text} method={method} seed={seed} log={log_path.resolve()}", flush=True)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(seed)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    environment["TABLE3_LAUNCH_MODE"] = launch_mode
    environment["TABLE3_PARALLEL_WIDTH"] = str(parallel_width)
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        environment["TABLE3_ASSIGNED_GPU"] = gpu
    else:
        environment.pop("TABLE3_ASSIGNED_GPU", None)
    try:
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                timeout=args.timeout_hours * 3600.0,
            )
    except subprocess.TimeoutExpired:
        print(
            f"[TIMEOUT]{gpu_text} {method}/seed{seed} exceeded "
            f"{args.timeout_hours:g} hours; inspect {log_path}.",
            file=sys.stderr,
            flush=True,
        )
        return 124
    if completed.returncode != 0:
        print(
            f"[FAILED]{gpu_text} {method}/seed{seed}; inspect {log_path}. "
            "No automatic retry was attempted.",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(f"[DONE]{gpu_text} method={method} seed={seed}", flush=True)
    return completed.returncode


def execute_gpu_queue(tasks, args, parallel_width: int) -> int:
    for task in tasks:
        return_code = execute_task(task, args, "parallel_gpu_map", parallel_width)
        if return_code != 0:
            return return_code
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--methods", default="all")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated run seeds; defaults to all seeds declared in the selected protocol.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=(
            "Root containing Cifar100 (raw files or prepared client NPZ files); "
            "defaults to /mnt/mydisk0/zhixinguangyu/jiang/federated-data/."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "results/table3_raw"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-environment-drift",
        action="store_true",
        help=(
            "Backward-compatible override for custom strict policies; the "
            "current A100 record-only policy does not require this flag."
        ),
    )
    parser.add_argument(
        "--log-dir", type=Path, default=REPO_ROOT / "results/table3_logs"
    )
    parser.add_argument("--timeout-hours", type=float, default=24.0)
    parser.add_argument(
        "--gpu-map",
        default="",
        help=(
            "Explicit method-to-GPU mapping, e.g. "
            "fedproto=0,fedgh=1,fedtgp=2. Different GPUs run in parallel; "
            "tasks mapped to the same GPU run sequentially."
        ),
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=8,
        help="Maximum number of GPU queues to run concurrently (default: 8).",
    )
    parser.add_argument("--run-one", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.run_one:
        if not args.execute or args.seed is None:
            raise SystemExit("Internal --run-one mode requires --execute and --seed.")
        return run_one(args)

    protocol = load_protocol(args.protocol)
    known = [method["key"] for method in protocol["methods"]]
    methods = known if args.methods == "all" else parse_csv(args.methods)
    if not methods or len(set(methods)) != len(methods):
        raise SystemExit("--methods must be nonempty and unique")
    unknown = sorted(set(methods) - set(known))
    if unknown:
        raise SystemExit(f"Unknown methods: {', '.join(unknown)}")
    seeds = ([int(value) for value in parse_csv(args.seeds)] if args.seeds is not None else protocol["training"]["seeds"])
    if not seeds or len(seeds) != len(set(seeds)) or any(seed not in protocol["training"]["seeds"] for seed in seeds):
        raise SystemExit("--seeds must be unique seeds declared in the selected protocol.")
    if not math.isfinite(args.timeout_hours) or args.timeout_hours <= 0:
        raise SystemExit("--timeout-hours must be positive.")
    if args.max_parallel <= 0:
        raise SystemExit("--max-parallel must be positive.")
    try:
        gpu_map = parse_gpu_map(args.gpu_map, known)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if gpu_map and args.device != "cuda":
        raise SystemExit("--gpu-map requires --device cuda.")

    tasks = []
    resume_audit = None
    for method in methods:
        for seed in seeds:
            output = args.output_dir / f"{method}_seed{seed}.json"
            if args.resume and output.is_file():
                previous = json.loads(output.read_text(encoding="utf-8"))
                if (previous.get("status") != "complete" or previous.get("protocol_sha256") != canonical_hash(protocol)
                        or previous.get("seed") != seed or previous.get("method_key") != method
                        or previous.get("protected_core_sha256") != core_hashes()
                        or previous.get("experiment_code_sha256") != experiment_hashes(args.protocol)):
                    raise SystemExit(f"Cannot resume incompatible or incomplete record: {output}; use a new output directory")
                if args.execute:
                    if resume_audit is None:
                        resume_audit = dataset_audit(args.data_root, protocol)
                    if previous.get("dataset_audit", {}).get("sha256") != resume_audit["sha256"]:
                        raise SystemExit(f"Cannot resume with different dataset bytes: {output}")
                    current_environment = environment_report()
                    if any(previous.get("environment", {}).get(key) != current_environment.get(key)
                           for key in ("python", "pytorch", "cuda", "cudnn_major_minor")):
                        raise SystemExit(f"Cannot resume under a different software environment: {output}")
                print(f"[SKIP] {output}")
                continue
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--protocol",
                str(args.protocol.resolve()),
                "--execute",
                "--run-one",
                method,
                "--seed",
                str(seed),
                "--data-root",
                str(args.data_root.resolve()),
                "--output-dir",
                str(args.output_dir.resolve()),
                "--device",
                args.device,
            ]
            if args.overwrite:
                command.append("--overwrite")
            if args.allow_environment_drift:
                command.append("--allow-environment-drift")
            tasks.append({
                "command": command,
                "method": method,
                "seed": seed,
                "gpu": gpu_map.get(method),
            })
    if gpu_map:
        missing_gpu = sorted({task["method"] for task in tasks} - set(gpu_map))
        if missing_gpu:
            raise SystemExit(
                "--gpu-map is missing pending methods: " + ", ".join(missing_gpu)
            )
    print(
        f"Selected {len(methods)} methods x {len(seeds)} seeds; "
        f"pending processes={len(tasks)}; mode={'execute' if args.execute else 'dry-run'}."
    )
    for task in tasks:
        gpu_text = f" [GPU {task['gpu']}]" if task["gpu"] is not None else ""
        print(gpu_text + " " + subprocess.list2cmdline(task["command"]))
    if not args.execute or not tasks:
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    if not gpu_map:
        for task in tasks:
            return_code = execute_task(task, args, "sequential", 1)
            if return_code != 0:
                return return_code
        return 0

    queues = {}
    for task in tasks:
        queues.setdefault(task["gpu"], []).append(task)
    parallel_width = min(args.max_parallel, len(queues))
    print(
        f"Launching {len(queues)} GPU queues with max_parallel={parallel_width}.",
        flush=True,
    )
    return_codes = []
    with ThreadPoolExecutor(max_workers=parallel_width) as executor:
        futures = {
            executor.submit(execute_gpu_queue, queue, args, parallel_width): gpu
            for gpu, queue in queues.items()
        }
        for future in as_completed(futures):
            return_codes.append(future.result())
    for return_code in return_codes:
        if return_code != 0:
            return return_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
