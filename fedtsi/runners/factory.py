"""Shared model and argument construction for controlled CIFAR experiments."""
from __future__ import annotations
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "system"))
from flcore.trainmodel.models import BaseHeadSplit, FedAdaMaskVIBCNN, PaperBottleneckCNN
from fedtsi.baselines.prototype import build_cps_masks

def deterministic_model(num_classes: int, latent_dim: int, device: str):
    model = PaperBottleneckCNN(
        in_features=3,
        num_classes=num_classes,
        dim=1600,
        latent_dim=latent_dim,
    ).to(device)
    head = copy.deepcopy(model.fc)
    model.fc = torch.nn.Identity()
    return BaseHeadSplit(model, head).to(device)


def build_args(protocol, method, seed: int, data_root: Path, device: str):
    data = protocol["dataset"]
    training = protocol["training"]
    algorithm = method["algorithm"]
    os.environ.update({
        "FEDVIB_DATA_ROOT": str(data_root.resolve()),
        "FEDVIB_NUM_CLIENTS": str(data["num_clients"]),
        "FEDVIB_NUM_CLASSES": str(data["num_classes"]),
        "FEDVIB_CLASSES_PER_CLIENT": "10",
        "FEDVIB_PARTITION": str(data["partition"]),
        "FEDVIB_ALPHA": str(data["dirichlet_alpha"]),
        "FEDVIB_TRAIN_RATIO": str(data["train_ratio"]),
        "FEDVIB_VAL_RATIO": str(data["validation_ratio"]),
        "FEDVIB_SPLIT_SEED": str(data["partition_seed"]),
        "FEDVIB_MIN_CLIENT_SAMPLES": str(data["minimum_client_samples"]),
    })
    if algorithm == "FedAdaMaskVIB":
        model = FedAdaMaskVIBCNN(
            in_features=3,
            num_classes=data["num_classes"],
            dim=1600,
            latent_dim=training["latent_dim"],
            logvar_init=-4.0,
        ).to(device)
    else:
        model = deterministic_model(
            data["num_classes"], training["latent_dim"], device
        )
    values = {
        "device": device,
        "device_id": "0",
        "dataset": data["name"],
        "num_classes": data["num_classes"],
        "global_rounds": training["global_rounds"],
        "local_epochs": training["local_epochs"],
        "batch_size": training["batch_size"],
        "local_learning_rate": training["learning_rate"],
        "model": model,
        "num_clients": data["num_clients"],
        "join_ratio": training["join_ratio"],
        "random_join_ratio": False,
        "few_shot": 0,
        "algorithm": algorithm,
        "time_select": False,
        "goal": f"table3_{method['key']}_seed{seed}",
        "time_threthold": 10000.0,
        "save_folder_name": str((REPO_ROOT / "tmp/table3_state").resolve()),
        "top_cnt": 100,
        "auto_break": False,
        "eval_gap": training["eval_gap"],
        "client_drop_rate": 0.0,
        "train_slow_rate": 0.0,
        "send_slow_rate": 0.0,
        "dlg_eval": False,
        "dlg_gap": 100,
        "batch_num_per_client": 2,
        "num_new_clients": 0,
        "fine_tuning_epoch_new": 0,
        "paper_protocol": True,
        "paper_calibration_bins": 15,
        "paper_table": "efficiency",
        "paper_variant": method["label"],
        "paper_partition": "practical",
        "paper_cache_mode": "cached_sparse",
        "paper_offline_fraction": 0.0,
        "paper_offline_start_round": 61,
        "paper_offline_rounds": 0,
        "paper_arch_manifest": None,
        "current_seed": seed,
        "current_run": 0,
        "seed": seed,
        "learning_rate_decay": False,
        "learning_rate_decay_gamma": 0.99,
        "baseline_sgd_momentum": training["momentum"],
        "baseline_weight_decay": training["weight_decay"],
        "baseline_head_learning_rate": None,
        "lamda": float(method.get("lamda", 1.0)),
        "server_learning_rate": 0.01,
        "server_epochs": int(method.get("server_epochs", 100)),
        "margin_threshold": float(method.get("margin_threshold", 100.0)),
        "topology_lambda": float(method.get("lamda", 1.0)),
        "topology_scale": float(method.get("topology_scale", 1.0)),
        "topology_topk": int(method.get("topology_topk", 3)),
        "topology_warmup_rounds": int(method.get("warmup_rounds", 3)),
        "relation_ema": float(method.get("relation_ema", 0.7)),
        "cps_dimension": int(method.get("cps_dimension", 32)),
        "aps_scale": float(method.get("aps_scale", 0.0015)),
        "vib_latent_dim": training["latent_dim"],
        "vib_beta": 1e-4,
        "vib_gate_lambda": 0.01,
        "vib_mask_threshold": 1.0,
        "vib_benefit_momentum": 0.9,
        "vib_eps": 1e-8,
        "vib_eps_support": 1e-6,
        "vib_gate_learning_rate": 1e-3,
        "vib_latent_learning_rate": 1e-2,
        "vib_logvar_learning_rate": 1e-2,
        "vib_sgd_momentum": 0.9,
        "vib_weight_decay": 5e-4,
        "vib_gate_steps": 1,
        "vib_benefit_estimator": "signed_ema",
        "vib_utility_audit_rounds": "",
        "vib_utility_audit_max_batches": 0,
        "vib_proto_min_samples": 1.0,
        "vib_proto_min_clients": 1,
        "vib_proto_momentum": 0.9,
        "vib_gate_init": 0.95,
        "vib_logvar_init": -4.0,
        "vib_pa_warmup_rounds": 0,
        "vib_pa_anneal_rounds": 20,
        "vib_gate_warmup_rounds": 20,
        "vib_gate_anneal_rounds": 40,
        "vib_mask_warmup_rounds": 40,
        "vib_mask_anneal_rounds": 20,
        "vib_schedule_clock": "global",
        "vib_calibration_bins": 15,
        "vib_budget_manifest": None,
        "vib_ablation": method.get("vib_ablation", "full"),
        "vib_coordinate_permutation": "identity",
        "vib_new_client_gate_init": "global",
    }
    if method["key"] == "tinyproto_ft":
        values["cps_masks"] = build_cps_masks(
            data["num_classes"],
            training["latent_dim"],
            method["cps_dimension"],
            method["cps_mask_seed"],
        )
    return SimpleNamespace(**values)


