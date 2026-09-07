#!/usr/bin/env python3
"""Train the three Table II methods for 200 rounds; --dry-run only previews commands."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
METHODS = ("fedtopo", "dense_semantic", "fedtsi")
DEFAULT_DATA = "/mnt/mydisk0/zhixinguangyu/jiang/federated-data"


def validate_production_protocol(protocol):
    expected = {
        "dataset": {"num_clients": 20, "num_classes": 100, "partition": "dir",
                    "dirichlet_alpha": 0.1, "partition_seed": 0,
                    "train_ratio": 0.8, "validation_ratio": 0.1, "test_ratio": 0.1},
        "training": {"global_rounds": 200, "local_epochs": 2, "batch_size": 64,
                     "join_ratio": 0.5, "latent_dim": 64, "seeds": [0], "eval_gap": 1,
                     "learning_rate": 0.01, "momentum": 0.9, "weight_decay": 0.0005,
                     "deterministic_algorithms": True},
    }
    for section, fields in expected.items():
        for field, value in fields.items():
            if protocol.get(section, {}).get(field) != value:
                raise ValueError(f"Production Table II requires {section}.{field}={value!r}; "
                                 "reduced test settings cannot be used by this entrypoint.")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def code_hashes():
    paths = sorted(path for folder in ("system", "fedtsi")
                   for path in (ROOT / folder).rglob("*.py"))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def load_configuration(args):
    protocol = read_json(ROOT / "configs/protocols/heterogeneity_legacy.json")
    validate_production_protocol(protocol)
    protocol["dataset"]["name"] = args.dataset
    manifest = read_json(args.arch_manifest)
    architectures = manifest.get("clients") if isinstance(manifest, dict) else manifest
    if not isinstance(architectures, list):
        raise ValueError("Architecture manifest must contain a clients list.")
    aliases = {"cnn": "cnn", "light-cnn": "light-cnn", "resnet": "resnet18", "resnet18": "resnet18"}
    architectures = [item.get("architecture") if isinstance(item, dict) else item for item in architectures]
    architectures = [aliases[str(item).lower().replace("_", "-")] for item in architectures]
    if Counter(architectures) != Counter({"cnn": 7, "light-cnn": 7, "resnet18": 6}):
        raise ValueError("Table II requires exactly 7 CNN, 7 Light-CNN and 6 ResNet-18 clients.")
    return protocol, architectures


def metric_scalar(value):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Expected exactly one final test evaluation.")
        value = value[0]
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid accuracy: {value}")
    return value


def result_row(metrics, method, protocol, architectures):
    rounds = protocol["training"]["global_rounds"]
    if metrics["seed"] != 0 or metrics["global_rounds"] != rounds:
        raise ValueError("Unexpected seed/round budget in raw metrics.")
    if metrics["algorithm"] != method["algorithm"] or metrics["paper_table"] != "heterogeneity":
        raise ValueError("Wrong method or paper table in raw metrics.")
    if "vib_ablation" in method and metrics.get("ablation") != method["vib_ablation"]:
        raise ValueError("Dense Semantic / FEDTSI ablation configuration mismatch.")
    actual_arch = [str(x).lower().replace("_", "-").replace("resnet18", "resnet")
                   for x in metrics["architecture_manifest"]]
    expected_arch = [x.replace("resnet18", "resnet") for x in architectures]
    if actual_arch != expected_arch:
        raise ValueError("Actual client architectures differ from the manifest.")
    if metrics["eval_rounds"] != list(range(rounds + 1)):
        raise ValueError("Validation history must contain round 0 and every training round.")
    validation = metrics.get("validation_macro_accuracy")
    if validation is None:
        validation = [item["macro_accuracy"] for item in metrics["validation"]]
    if len(validation) != rounds + 1:
        raise ValueError("Incomplete validation metrics.")
    validation = [metric_scalar(value) for value in validation]
    best = max(range(1, rounds + 1), key=lambda i: validation[i])
    if metrics["best_val_round"] != best:
        raise ValueError("Checkpoint was not selected by maximum validation mean accuracy.")
    selection = metrics["selection_history"]
    count = protocol["dataset"]["num_clients"]
    joined = int(count * protocol["training"]["join_ratio"])
    if len(selection) != rounds or any(len(ids) != joined or len(set(ids)) != joined
                                       or any(i < 0 or i >= count for i in ids) for ids in selection):
        raise ValueError("Incomplete/invalid client selection history.")
    communication = metrics["communication"]
    if len(communication) != rounds:
        raise ValueError("Communication must cover all training rounds.")
    total = 0.0
    for record in communication:
        up, down = float(record["uplink_bytes"]), float(record["downlink_bytes"])
        if not all(math.isfinite(x) and x >= 0 for x in (up, down)):
            raise ValueError("Invalid communication payload.")
        total += up + down
    reported = float(metrics["communication_summary"]["total_bytes"])
    if not math.isfinite(reported) or total <= 0 or not math.isclose(total, reported, abs_tol=1e-6):
        raise ValueError("Cumulative payload does not match all-round uplink + downlink.")
    return {
        "method": method["label"], "seed": 0,
        "mean_accuracy_pct": 100 * metric_scalar(metrics["macro_accuracy"]),
        "p10_accuracy_pct": 100 * metric_scalar(metrics["p10_accuracy"]),
        "payload_mib": total / 2**20, "best_val_round": best,
        "status": "SINGLE_SEED_0",
    }


def run_one(args):
    # Parent sets these BEFORE Python startup / CUDA imports.
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Worker requires PYTHONHASHSEED=0 before interpreter startup.")
    import random
    import numpy as np
    import torch
    from fedtsi.runners.mixed_backbones import build_args, construct_server
    from fedtsi.data.partition_audit import dataset_audit
    from fedtsi.provenance import environment_report
    from fedtsi.data.audit import audit_full_data

    protocol, architectures = load_configuration(args)
    method = next(item for item in protocol["methods"] if item["key"] == args.run_one)
    run_dir = args.output_dir / f"{args.run_one}_seed0"
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "method": args.run_one, "seed": 0,
              "pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}
    write_json(run_dir / "status.json", status)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; activate your server's CUDA PyTorch environment.")
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        audit = audit_full_data(args.data_root, protocol)
        if args.expected_data_sha256 and audit["sha256"] != args.expected_data_sha256:
            raise RuntimeError("Dataset changed after the controller's preflight.")
        before = code_hashes()
        metadata = {"protocol": protocol, "architectures": architectures,
                    "dataset_audit": audit, "code_sha256": before,
                    "environment": environment_report(),
                    "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "threads": args.threads}
        write_json(run_dir / "metadata.json", metadata)
        snapshot = run_dir / "architecture_manifest.json"
        write_json(snapshot, {"clients": architectures})
        work_dir = run_dir / "work"
        work_dir.mkdir()
        run_args = build_args(protocol, method, args.data_root, snapshot, work_dir)
        if run_args.global_rounds != 200 or run_args.auto_break:
            raise RuntimeError("Production run must train all 200 rounds with early stopping disabled.")
        write_json(run_dir / "training_args.json",
                   {key: value for key, value in vars(run_args).items() if key != "model"})
        print(f"START {method['label']} seed=0 gpu={metadata['physical_gpu']} CNN/Light/ResNet=7/7/6 "
              "global_rounds=200 local_epochs=2 auto_break=False", flush=True)
        print(f"DATA {audit['root']} layout={audit['layout']} sha256={audit['sha256']}", flush=True)
        # Existing methods write ../results and models relative to cwd.
        # Give each task its own working directory to isolate every artifact.
        previous = Path.cwd()
        try:
            os.chdir(work_dir)
            server = construct_server(run_args, method)
            evaluation_name = ("paper_evaluate_validation" if method["key"] == "fedtopo"
                               else "_evaluate_validation_at_round")
            original_evaluation = getattr(server, evaluation_name)
            def record_progress(round_idx, *positional, **keywords):
                value = original_evaluation(round_idx, *positional, **keywords)
                write_json(run_dir / "progress.json", {
                    "method": method["key"], "completed_training_rounds": int(round_idx),
                    "total_training_rounds": 200, "phase": "training",
                })
                print(f"PROGRESS {method['label']} completed {round_idx}/200 rounds", flush=True)
                return value
            setattr(server, evaluation_name, record_progress)
            server.train()
        finally:
            os.chdir(previous)
        if code_hashes() != before or dataset_audit(args.data_root, protocol)["sha256"] != audit["sha256"]:
            raise RuntimeError("Code or input data changed during training.")
        files = list((run_dir / "results").glob("*_metrics.json"))
        if len(files) != 1:
            raise RuntimeError(f"Expected one raw metrics file, found {files}.")
        row = result_row(read_json(files[0]), method, protocol, architectures)
        write_json(run_dir / "result.json", {"row": row, "metrics_file": str(files[0].relative_to(run_dir)),
                                            "metrics_sha256": digest(files[0])})
        status.update(status="complete", completed_training_rounds=200,
                      best_val_round=row["best_val_round"], finished_at=datetime.now(timezone.utc).isoformat())
        write_json(run_dir / "status.json", status)
        write_json(run_dir / "progress.json", {"method": method["key"], "completed_training_rounds": 200,
                                              "total_training_rounds": 200, "phase": "complete"})
        print(f"COMPLETE trained 200/200 rounds; selected checkpoint round={row['best_val_round']}; {row}", flush=True)
        return 0
    except BaseException as exc:
        status.update(status="failed", error=str(exc), finished_at=datetime.now(timezone.utc).isoformat())
        write_json(run_dir / "status.json", status)
        raise


def summarize(args, methods):
    if args.dataset == "auto":
        metadata = read_json(args.output_dir / f"{methods[0]}_seed0" / "metadata.json")
        args.dataset = metadata["protocol"]["dataset"]["name"]
    protocol, architectures = load_configuration(args)
    rows, reference = [], None
    for key in methods:
        folder = args.output_dir / f"{key}_seed0"
        if read_json(folder / "status.json")["status"] != "complete":
            raise ValueError(f"Incomplete run: {folder}")
        metadata = read_json(folder / "metadata.json")
        result = read_json(folder / "result.json")
        metrics_path = folder / result["metrics_file"]
        if digest(metrics_path) != result["metrics_sha256"]:
            raise ValueError(f"Raw metrics changed: {metrics_path}")
        if metadata["protocol"] != protocol or metadata["architectures"] != architectures:
            raise ValueError(f"Protocol/architecture mismatch: {folder}")
        metrics = read_json(metrics_path)
        method = next(item for item in protocol["methods"] if item["key"] == key)
        row = result_row(metrics, method, protocol, architectures)
        if row != result["row"]:
            raise ValueError(f"Summary and raw metrics disagree: {folder}")
        comparable = {
            "data": metadata["dataset_audit"]["sha256"],
            "code": metadata["code_sha256"],
            "environment": {k: v for k, v in metadata["environment"].items()
                            if k not in ("gpu", "platform")},
            "selection": metrics["selection_history"],
        }
        if reference is not None and comparable != reference:
            raise ValueError("Methods used different data, code, software or client selections.")
        reference = comparable
        rows.append(row)
    name = "summary" if tuple(methods) == METHODS else "summary_" + "_".join(methods)
    destination = args.output_dir / f"{name}.csv"
    with destination.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Single-seed summary: {destination}", flush=True)
    for row in rows:
        print(f"{row['method']}: Mean={row['mean_accuracy_pct']:.4f}% P10={row['p10_accuracy_pct']:.4f}% "
              f"payload={row['payload_mib']:.4f} MiB best_round={row['best_val_round']}", flush=True)
    if set(methods) == set(METHODS):
        export_paper_table(args.output_dir, rows)


def export_paper_table(output_dir, rows):
    columns = ["Method", "Mean Acc. (%)", "P10 (%)", "Payload (MiB)"]
    values = [[row["method"], f"{row['mean_accuracy_pct']:.2f}", f"{row['p10_accuracy_pct']:.2f}",
               f"{row['payload_mib']:.2f}"] for row in rows]
    with (output_dir / "table_ii_seed0.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(values)
    note = "Table II — CIFAR-100 Dir(0.1), CNN/Light-CNN/ResNet-18 = 7/7/6; seed=0."
    markdown = [note, "", "All three methods completed 200 training rounds. Single-seed observations; no across-seed SD.",
                "", "| " + " | ".join(columns) + " |", "| :--- | ---: | ---: | ---: |"]
    markdown.extend("| " + " | ".join(value) + " |" for value in values)
    markdown.extend(["", "Checkpoint selection (after training all 200 rounds):"])
    markdown.extend(f"- {row['method']}: validation-selected round {row['best_val_round']}." for row in rows)
    (output_dir / "table_ii_seed0.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    latex = ["% Seed 0 only; each method completed all 200 rounds.", r"\begin{tabular}{lrrr}", r"\hline",
             r"Method & Mean Acc. (\%) & P10 (\%) & Payload (MiB) \\", r"\hline"]
    latex.extend(" & ".join(value) + r" \\" for value in values)
    latex.extend([r"\hline", r"\end{tabular}"])
    (output_dir / "table_ii_seed0.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    print(f"FINAL TABLE: {output_dir / 'table_ii_seed0.csv'}", flush=True)
    print(f"READABLE TABLE: {output_dir / 'table_ii_seed0.md'}", flush=True)


def execute_task(args, method, gpu):
    command = worker_command(args, method)
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    log_path = args.output_dir / "logs" / f"{method}_seed0.log"
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        write_json(args.output_dir / "logs" / f"{method}_seed0.process.json",
                   {"pid": process.pid, "gpu": gpu, "command": command})
        print(f"STARTED {method} gpu={gpu} pid={process.pid} log={log_path}", flush=True)
        started = time.monotonic()
        code = None
        try:
            while True:
                try:
                    code = process.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    print(f"ALIVE {method} gpu={gpu} pid={process.pid} hours={elapsed / 3600:.2f}", flush=True)
                    if elapsed >= args.timeout_hours * 3600:
                        print(f"TIMEOUT {method}; stopping after {args.timeout_hours}h", flush=True)
                        process.terminate()
                        try:
                            process.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        code = 124
                        status_path = args.output_dir / f"{method}_seed0" / "status.json"
                        if status_path.is_file():
                            status = read_json(status_path)
                            status.update(status="timed_out", timeout_hours=args.timeout_hours,
                                          finished_at=datetime.now(timezone.utc).isoformat())
                            write_json(status_path, status)
                        break
        finally:
            write_json(args.output_dir / "logs" / f"{method}_seed0.exit.json",
                       {"returncode": process.returncode, "scheduler_exit_code": code,
                        "elapsed_seconds": time.monotonic() - started})
    print(f"{'DONE' if code == 0 else 'FAILED'} {method} exit={code}; log={log_path}", flush=True)
    return code


def worker_command(args, method):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--run-one", method,
            "--data-root", str(args.data_root), "--dataset", args.dataset,
            "--arch-manifest", str(args.arch_manifest), "--output-dir", str(args.output_dir),
            "--threads", str(args.threads)]
    if args.expected_data_sha256:
        command.extend(["--expected-data-sha256", args.expected_data_sha256])
    return command


def preflight(args, protocol, gpus):
    from fedtsi.data.audit import resolve_dataset

    # Probe each physical device in a fresh process with the exact worker mask.
    # The parent never initializes a CUDA context shared with training workers.
    probe_code = (
        "import torch; "
        "assert torch.cuda.is_available() and torch.cuda.device_count()==1, 'CUDA device unavailable'; "
        "x=torch.zeros(1,device='cuda'); torch.cuda.synchronize(); "
        "print(torch.cuda.get_device_name(0))"
    )
    def probe(gpu):
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        result = subprocess.run([sys.executable, "-c", probe_code], env=environment,
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f"GPU {gpu} preflight failed:\n{result.stderr}")
        print(f"GPU CHECK {gpu}: {result.stdout.strip()}", flush=True)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(probe, gpus))
    args.dataset, audit = resolve_dataset(args.data_root, protocol, args.dataset)
    args.expected_data_sha256 = audit["sha256"]
    protocol["dataset"]["name"] = args.dataset
    return audit


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", dest="execute", action="store_true", default=True,
                      help="Run the complete production experiment (default)")
    mode.add_argument("--dry-run", dest="execute", action="store_false", help="Only preview commands; no training")
    parser.add_argument("--check", action="store_true", help="Audit data/dependencies/CUDA without training")
    parser.add_argument("--summarize", action="store_true", help="Validate completed runs and export CSV")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--gpus", default="1,2,4", help="Physical GPU IDs; one queue per GPU, e.g. 4,5,6 or 7")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("FEDVIB_DATA_ROOT", DEFAULT_DATA)))
    parser.add_argument("--dataset", choices=["auto", "Cifar100", "Cifar100_practical"], default="auto",
                        help="Auto: prefer valid full Cifar100_practical, then Cifar100")
    parser.add_argument("--arch-manifest", type=Path, default=ROOT / "configs/models/mixed_backbones_20.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/table2_seed0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout-hours", type=float, default=72.0)
    parser.add_argument("--run-one", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--expected-data-sha256", help=argparse.SUPPRESS)
    return parser


def main():
    args = build_parser().parse_args()
    for field in ("data_root", "arch_manifest", "output_dir"):
        setattr(args, field, getattr(args, field).resolve())
    if args.threads < 1 or not math.isfinite(args.timeout_hours) or args.timeout_hours <= 0:
        raise ValueError("threads and timeout-hours must be positive.")
    protocol, architectures = load_configuration(args)
    if args.run_one:
        if not args.execute or args.dataset == "auto":
            raise ValueError("Worker requires --execute and a resolved dataset from the controller.")
        return run_one(args)
    methods = args.methods.split(",")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose unique methods from {METHODS}.")
    if args.summarize:
        summarize(args, methods)
        return 0
    gpus = args.gpus.split(",")
    if not gpus or any(not gpu.isdigit() for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus must contain unique non-negative GPU indices, e.g. 0,1,2.")
    audit = None
    if args.execute or args.check:
        print("PREPARING PRODUCTION TABLE II: checking CUDA and full CIFAR-100 data...", flush=True)
        audit = preflight(args, protocol, gpus[:len(methods)])
    queues = {gpu: [] for gpu in gpus}
    for index, method in enumerate(methods):
        gpu = gpus[index % len(gpus)]
        queues[gpu].append(method)
        print(f"GPU {gpu}: {shlex.join(worker_command(args, method))}")
    print(f"Table II: CIFAR-100 Dir(0.1), 7/7/6 mixed backbones; seed 0; 200 rounds. Output: {args.output_dir}")
    if args.check:
        print(json.dumps(audit, indent=2))
        print("Data and CUDA preflight passed; no training started.")
        return 0
    if not args.execute:
        print("Explicit --dry-run: no training. Omit this flag to run all 200 rounds.")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.output_dir / ".controller.lock"
    descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        for method in methods:
            if (args.output_dir / f"{method}_seed0").exists() or (args.output_dir / "logs" / f"{method}_seed0.log").exists():
                raise FileExistsError("Run artifacts already exist. Use a new --output-dir; old results are preserved.")
        (args.output_dir / "logs").mkdir(exist_ok=True)
        write_json(args.output_dir / "run_config.json", {
            "protocol": protocol, "architectures": architectures, "dataset_audit": audit,
            "gpu_queues": queues, "seed": 0, "global_rounds": 200,
        })
        def run_queue(gpu, items):
            # Different cards run concurrently; same-card tasks are sequential.
            return [execute_task(args, method, gpu) for method in items]
        active = [(gpu, items) for gpu, items in queues.items() if items]
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            futures = [pool.submit(run_queue, gpu, items) for gpu, items in active]
            codes = [code for future in futures for code in future.result()]
        if any(codes):
            print("One or more tasks failed; inspect logs. No automatic retry or combined table.")
            return 1
        summarize(args, methods)
        return 0
    finally:
        lock.unlink()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
