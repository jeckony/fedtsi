import torch
import os
import numpy as np
try:
    import h5py
except ImportError:  # Unified paper runs write JSON and do not need HDF5.
    h5py = None
import copy
import time
import random
import json
import math
from utils.data_utils import read_client_data
from utils.dlg import DLG


class Server(object):
    def __init__(self, args, times):
        # Set up the main attributes
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.few_shot = args.few_shot
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.save_folder_name = args.save_folder_name
        self.top_cnt = args.top_cnt
        self.auto_break = args.auto_break

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []

        self.rs_test_acc = []
        self.rs_test_auc = []
        self.rs_train_loss = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate

        self.dlg_eval = args.dlg_eval
        self.dlg_gap = args.dlg_gap
        self.batch_num_per_client = args.batch_num_per_client

        self.num_new_clients = args.num_new_clients
        self.new_clients = []
        self.eval_new_clients = False
        self.fine_tuning_epoch_new = args.fine_tuning_epoch_new

        self.paper_protocol = getattr(args, "paper_protocol", False)
        self.paper_calibration_bins = getattr(
            args, "paper_calibration_bins", 15
        )
        self.paper_eval_rounds = []
        self.paper_validation_history = []
        self.paper_best_val_macro = -float("inf")
        self.paper_best_val_round = None
        self.paper_best_checkpoint = None
        self.paper_final_metrics = None
        self.paper_client_groups = self._load_paper_client_groups()
        self.paper_data_audit = None
        self.paper_selection_round = 0
        self.paper_selection_history = []
        self.paper_communication = []
        self.paper_table = getattr(args, "paper_table", "")
        self.paper_variant = getattr(args, "paper_variant", "")
        self.paper_partition = getattr(args, "paper_partition", "")
        self.paper_cache_mode = getattr(args, "paper_cache_mode", "cached_sparse")
        self.paper_offline_fraction = getattr(args, "paper_offline_fraction", 0.0)
        self.paper_offline_start_round = getattr(
            args, "paper_offline_start_round", 61
        )
        self.paper_offline_rounds = getattr(args, "paper_offline_rounds", 0)
        self.paper_offline_client_ids = self._paper_offline_clients()
        self.paper_architectures = self._load_paper_architectures()

    def _load_paper_client_groups(self):
        data_root = os.environ.get("FEDVIB_DATA_ROOT")
        if not data_root:
            return {}
        config_path = os.path.join(data_root, self.dataset, "config.json")
        if not os.path.isfile(config_path):
            return {}
        try:
            with open(config_path, "r", encoding="utf-8") as file:
                config = json.load(file)
        except (OSError, ValueError):
            return {}
        clients = config.get("clients")
        if not isinstance(clients, list):
            return {}
        groups = {}
        for client_id, item in enumerate(clients[:self.num_clients]):
            if not isinstance(item, dict) or "device" not in item:
                continue
            groups.setdefault(str(item["device"]), []).append(client_id)
        return groups

    def _paper_offline_clients(self):
        if self.paper_offline_rounds <= 0 or self.paper_offline_fraction <= 0:
            return []
        count = int(round(self.num_clients * self.paper_offline_fraction))
        count = max(1, min(self.num_clients, count))
        seed = int(getattr(
            self.args, "current_seed", getattr(self.args, "seed", 0)
        ))
        rng = np.random.default_rng(seed + 32452843)
        return sorted(rng.choice(
            self.num_clients, count, replace=False
        ).astype(int).tolist())

    def _load_paper_architectures(self):
        path = getattr(self.args, "paper_arch_manifest", None)
        if not path:
            return []
        with open(path, "r", encoding="utf-8") as file:
            manifest = json.load(file)
        if isinstance(manifest, dict):
            manifest = manifest.get("clients")
        if not isinstance(manifest, list) or len(manifest) != self.num_clients:
            raise ValueError(
                "--paper_arch_manifest must be a JSON list (or a dict with "
                f"a 'clients' list) containing exactly {self.num_clients} entries."
            )
        architectures = []
        for item in manifest:
            if isinstance(item, dict):
                item = item.get("architecture")
            if not isinstance(item, str):
                raise ValueError(
                    "Every architecture-manifest entry must be a string or "
                    "an object with an 'architecture' string."
                )
            architectures.append(item)
        return architectures

    def paper_rejoin_round(self):
        if not self.paper_offline_client_ids:
            return None
        return self.paper_offline_start_round + self.paper_offline_rounds

    def is_paper_rejoin_round(self, round_idx):
        return self.paper_rejoin_round() == int(round_idx)

    def set_clients(self, clientObj):
        original_model = self.args.model
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            if self.paper_architectures:
                from flcore.trainmodel.models import build_paper_client_model
                split_head = self.algorithm in {
                    "FedProto", "FedGH", "FedSSA", "FedIC", "FedPAC",
                    "FedRep",
                }
                self.args.model = build_paper_client_model(
                    self.paper_architectures[i],
                    num_classes=self.num_classes,
                    latent_dim=getattr(self.args, "vib_latent_dim", 64),
                    logvar_init=getattr(self.args, "vib_logvar_init", -4.0),
                    probabilistic=self.algorithm == "FedAdaMaskVIB",
                    split_head=split_head,
                ).to(self.device)
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=train_slow, 
                            send_slow=send_slow)
            self.clients.append(client)
        self.args.model = original_model
        if self.dataset.lower() == "wisdm" and self.paper_data_audit is None:
            self.paper_data_audit = self._audit_natural_terminal_data()
            if self.paper_data_audit["clients_with_unseen_test_labels"] > 0:
                raise RuntimeError(
                    "Invalid WISDM split: "
                    f"{self.paper_data_audit['clients_with_unseen_test_labels']} "
                    "clients contain test labels absent from their local "
                    "training split. Regenerate WISDM with the current "
                    "dataset/generate_WISDM.py before training."
                )

    def _audit_natural_terminal_data(self):
        """Summarize trainability and label support for natural terminals."""
        clients = []
        for client_id in range(self.num_clients):
            split_data = {
                split: read_client_data(
                    self.dataset,
                    client_id,
                    is_train=(split == "train"),
                    few_shot=self.few_shot,
                    split=split,
                )
                for split in ("train", "val", "test")
            }
            labels = {
                split: sorted({
                    int(label.item()) for _, label in samples
                })
                for split, samples in split_data.items()
            }
            train_labels = set(labels["train"])
            unseen_test_count = sum(
                int(label.item()) not in train_labels
                for _, label in split_data["test"]
            )
            train_count = len(split_data["train"])
            clients.append({
                "client_id": client_id,
                "train_samples": train_count,
                "val_samples": len(split_data["val"]),
                "test_samples": len(split_data["test"]),
                "effective_train_batches": int(
                    np.ceil(train_count / max(self.batch_size, 1))
                ),
                "train_labels": labels["train"],
                "val_labels": labels["val"],
                "test_labels": labels["test"],
                "unseen_test_labels": sorted(
                    set(labels["test"]) - train_labels
                ),
                "unseen_test_samples": unseen_test_count,
            })

        train_counts = np.asarray(
            [item["train_samples"] for item in clients], dtype=np.int64
        )
        test_count = sum(item["test_samples"] for item in clients)
        unseen_count = sum(item["unseen_test_samples"] for item in clients)
        summary = {
            "batch_size": int(self.batch_size),
            "drop_last": False,
            "num_clients": len(clients),
            "min_train_samples": int(train_counts.min()),
            "median_train_samples": float(np.median(train_counts)),
            "max_train_samples": int(train_counts.max()),
            "clients_below_nominal_batch": int(
                (train_counts < self.batch_size).sum()
            ),
            "clients_with_unseen_test_labels": int(sum(
                bool(item["unseen_test_labels"]) for item in clients
            )),
            "unseen_test_sample_ratio": float(
                unseen_count / max(test_count, 1)
            ),
            "clients": clients,
        }
        print(
            "Natural-terminal audit: "
            f"train samples min/median/max="
            f"{summary['min_train_samples']}/"
            f"{summary['median_train_samples']:.1f}/"
            f"{summary['max_train_samples']}; "
            f"clients below batch={summary['clients_below_nominal_batch']}; "
            f"clients with unseen test labels="
            f"{summary['clients_with_unseen_test_labels']}; "
            f"unseen test sample ratio="
            f"{summary['unseen_test_sample_ratio']:.4f}"
        )
        return summary

    # random select slow clients
    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_clients(self):
        if self.paper_protocol:
            if self.random_join_ratio:
                raise ValueError(
                    "--paper_protocol requires a fixed --join_ratio."
                )
            seed = int(getattr(
                self.args, "current_seed", getattr(self.args, "seed", 0)
            ))
            round_idx = self.paper_selection_round + 1
            rng = np.random.default_rng(seed + 104729 * self.paper_selection_round)
            offline = set(self.paper_offline_client_ids)
            rejoin_round = self.paper_rejoin_round()
            if rejoin_round is not None and round_idx == rejoin_round:
                if len(offline) > self.num_join_clients:
                    raise ValueError(
                        "The forced rejoin client count exceeds the per-round "
                        "client budget. Reduce --paper_offline_fraction or "
                        "increase --join_ratio."
                    )
                selected_ids = list(sorted(offline))
                remaining = self.num_join_clients - len(selected_ids)
                if remaining:
                    pool = [
                        client_id for client_id in range(self.num_clients)
                        if client_id not in offline
                    ]
                    selected_ids.extend(rng.choice(
                        pool, remaining, replace=False
                    ).astype(int).tolist())
            else:
                in_offline_window = (
                    offline
                    and self.paper_offline_start_round <= round_idx
                    < self.paper_offline_start_round + self.paper_offline_rounds
                )
                pool = [
                    client_id for client_id in range(self.num_clients)
                    if not in_offline_window or client_id not in offline
                ]
                if len(pool) < self.num_join_clients:
                    raise ValueError(
                        "The offline-client stress test leaves fewer eligible "
                        "clients than --join_ratio requires."
                    )
                selected_ids = rng.choice(
                    pool, self.num_join_clients, replace=False
                ).astype(int).tolist()
            self.paper_selection_round += 1
            self.current_num_join_clients = self.num_join_clients
            selected_ids = [int(index) for index in selected_ids]
            self.paper_selection_history.append(selected_ids)
            return [self.clients[index] for index in selected_ids]
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()
            
            client.set_parameters(self.global_model)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                        client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
            
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def save_global_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path))
        self.global_model = torch.load(model_path)

    def model_exists(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)
        
    def save_results(self):
        if h5py is None:
            raise RuntimeError("h5py is required for legacy .h5 result output.")
        algo = self.dataset + "_" + self.algorithm
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if (len(self.rs_test_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)

    def save_item(self, item, item_name):
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def paper_extra_checkpoint_state(self):
        """Subclass hook for non-model state needed by personalized methods."""
        state = {}
        for name in (
            "global_protos",
            "global_prototypes",
            "global_classifier",
        ):
            if hasattr(self, name):
                state[name] = copy.deepcopy(getattr(self, name))
        return state

    def paper_load_extra_checkpoint_state(self, state):
        for name, value in state.items():
            setattr(self, name, copy.deepcopy(value))
        if hasattr(self, "global_protos"):
            for client in self.clients:
                if hasattr(client, "global_protos"):
                    client.global_protos = copy.deepcopy(self.global_protos)
        if hasattr(self, "global_prototypes"):
            for client in self.clients:
                if hasattr(client, "global_prototypes"):
                    client.global_prototypes = copy.deepcopy(
                        self.global_prototypes
                    )

    def _paper_collect_metrics(self, split):
        client_metrics = [
            client.paper_metrics(
                split=split,
                calibration_bins=self.paper_calibration_bins,
            )
            for client in self.clients
        ]
        accuracies = np.asarray(
            [item["accuracy"] for item in client_metrics],
            dtype=np.float64,
        )
        counts = np.asarray(
            [item["count"] for item in client_metrics],
            dtype=np.float64,
        )
        total_count = float(counts.sum())
        client_ece = []
        for item in client_metrics:
            bin_count = item["bin_count"]
            nonempty = bin_count > 0
            value = np.sum(
                np.abs(
                    item["bin_correct"][nonempty] / bin_count[nonempty]
                    - item["bin_confidence"][nonempty] / bin_count[nonempty]
                )
                * bin_count[nonempty]
            ) / max(float(item["count"]), 1.0)
            client_ece.append(float(value))
        result = {
            "weighted_accuracy": float(
                sum(item["correct"] for item in client_metrics) / total_count
            ),
            "macro_accuracy": float(accuracies.mean()),
            "p10_accuracy": float(np.percentile(accuracies, 10)),
            "std_accuracy": float(accuracies.std()),
            "macro_f1": float(
                np.mean([item["macro_f1"] for item in client_metrics])
            ),
            "nll": float(np.mean([
                item["nll_sum"] / item["count"]
                for item in client_metrics
            ])),
            "ece": float(np.mean(client_ece)),
            "client_accuracy": accuracies.tolist(),
            "client_sample_count": counts.astype(int).tolist(),
        }
        if self.paper_client_groups:
            result["device_groups"] = {}
            for group, indices in self.paper_client_groups.items():
                group_items = [client_metrics[index] for index in indices]
                group_counts = np.asarray(
                    [item["count"] for item in group_items],
                    dtype=np.float64,
                )
                group_acc = np.asarray(
                    [item["accuracy"] for item in group_items],
                    dtype=np.float64,
                )
                result["device_groups"][group] = {
                    "num_clients": len(indices),
                    "weighted_accuracy": float(
                        sum(item["correct"] for item in group_items)
                        / group_counts.sum()
                    ),
                    "macro_accuracy": float(group_acc.mean()),
                    "p10_accuracy": float(
                        np.percentile(group_acc, 10)
                    ),
                    "std_accuracy": float(group_acc.std()),
                    "macro_f1": float(np.mean([
                        item["macro_f1"] for item in group_items
                    ])),
                    "nll": float(np.mean([
                        item["nll_sum"] / item["count"]
                        for item in group_items
                    ])),
                    "ece": float(np.mean([
                        client_ece[index] for index in indices
                    ])),
                }
        return result

    def paper_evaluate_validation(self, round_idx, allow_checkpoint=True):
        metrics_dict = self._paper_collect_metrics("val")
        self.paper_eval_rounds.append(int(round_idx))
        self.paper_validation_history.append(metrics_dict)
        print(
            "Validation weighted/macro accuracy: "
            f"{metrics_dict['weighted_accuracy']:.4f}/"
            f"{metrics_dict['macro_accuracy']:.4f}"
        )
        if (
            allow_checkpoint
            and metrics_dict["macro_accuracy"] > self.paper_best_val_macro
        ):
            self.paper_best_val_macro = metrics_dict["macro_accuracy"]
            self.paper_best_val_round = int(round_idx)
            global_state = (
                self.global_model.state_dict()
                if hasattr(self.global_model, "state_dict")
                else self.global_model
            )
            self.paper_best_checkpoint = {
                "global_model": copy.deepcopy(
                    global_state
                ),
                "client_models": [
                    copy.deepcopy(client.model.state_dict())
                    for client in self.clients
                ],
                "extra": self.paper_extra_checkpoint_state(),
            }
            print(
                f"Saved paper checkpoint at round {round_idx} "
                f"(validation macro={self.paper_best_val_macro:.4f})"
            )

    def paper_restore_best_checkpoint(self):
        if self.paper_best_checkpoint is None:
            raise RuntimeError("No paper-protocol validation checkpoint exists.")
        if hasattr(self.global_model, "load_state_dict"):
            self.global_model.load_state_dict(
                self.paper_best_checkpoint["global_model"]
            )
        else:
            self.global_model = copy.deepcopy(
                self.paper_best_checkpoint["global_model"]
            )
        for client, model_state in zip(
            self.clients, self.paper_best_checkpoint["client_models"]
        ):
            client.model.load_state_dict(model_state)
        self.paper_load_extra_checkpoint_state(
            self.paper_best_checkpoint["extra"]
        )

    def paper_finalize(self):
        self.paper_restore_best_checkpoint()
        self.paper_final_metrics = self._paper_collect_metrics("test")
        print(
            "Final paper test Macro/P10/Macro-F1/ECE: "
            f"{self.paper_final_metrics['macro_accuracy']:.4f}/"
            f"{self.paper_final_metrics['p10_accuracy']:.4f}/"
            f"{self.paper_final_metrics['macro_f1']:.4f}/"
            f"{self.paper_final_metrics['ece']:.4f}"
        )
        communication_summary = self._paper_communication_summary()
        print(
            "Paper communication uplink/downlink/total (MiB): "
            f"{communication_summary['average_uplink_bytes_per_round'] / 2**20:.4f}/"
            f"{communication_summary['average_downlink_bytes_per_round'] / 2**20:.4f}/"
            f"{communication_summary['total_bytes'] / 2**20:.4f}"
        )
        result_dir = os.path.join("..", "results")
        os.makedirs(result_dir, exist_ok=True)
        run_name = (
            f"{self.dataset}_{self.algorithm}_{self.goal}_{self.times}"
        )
        path = os.path.join(result_dir, run_name + "_metrics.json")
        payload = {
            "dataset": self.dataset,
            "algorithm": self.algorithm,
            "goal": self.goal,
            "run_index": self.times,
            "seed": getattr(
                self.args, "current_seed", getattr(self.args, "seed", 0)
            ),
            "paper_protocol": True,
            "paper_table": self.paper_table,
            "paper_variant": self.paper_variant,
            "paper_partition": self.paper_partition,
            "join_ratio": self.join_ratio,
            "global_rounds": self.global_rounds,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
            "selection_history": self.paper_selection_history,
            "architecture_manifest": self.paper_architectures,
            "cache_stress": {
                "mode": self.paper_cache_mode,
                "offline_client_ids": self.paper_offline_client_ids,
                "offline_start_round": self.paper_offline_start_round,
                "offline_rounds": self.paper_offline_rounds,
                "rejoin_round": self.paper_rejoin_round(),
            },
            "data_audit": self.paper_data_audit,
            "model": type(self.args.model).__name__,
            "latent_dim": getattr(self.args, "vib_latent_dim", None),
            "optimizer": {
                "name": "SGD",
                "backbone_learning_rate": self.learning_rate,
                "head_learning_rate": getattr(
                    self.args, "baseline_head_learning_rate", None
                ),
                "momentum": getattr(
                    self.args, "baseline_sgd_momentum", 0.0
                ),
            },
            "best_val_round": self.paper_best_val_round,
            "best_val_macro_accuracy": self.paper_best_val_macro,
            "eval_rounds": self.paper_eval_rounds,
            "validation": self.paper_validation_history,
            **self.paper_final_metrics,
            "round_time_seconds": getattr(self, "Budget", []),
            "average_time_per_round_seconds": (
                float(np.mean(self.Budget))
                if getattr(self, "Budget", []) else None
            ),
            "average_local_parameter_count": float(np.mean([
                sum(parameter.numel() for parameter in client.model.parameters())
                for client in self.clients
            ])),
            "communication": self.paper_communication,
            "communication_summary": communication_summary,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
        print("Paper metrics: " + path)

    def paper_record_communication(self, uplink_bytes, downlink_bytes):
        uplink_bytes = float(uplink_bytes)
        downlink_bytes = float(downlink_bytes)
        previous = (
            self.paper_communication[-1]["cumulative_total_bytes"]
            if self.paper_communication else 0.0
        )
        self.paper_communication.append({
            "round": len(self.paper_communication) + 1,
            "uplink_bytes": uplink_bytes,
            "downlink_bytes": downlink_bytes,
            "total_bytes": uplink_bytes + downlink_bytes,
            "cumulative_total_bytes": (
                previous + uplink_bytes + downlink_bytes
            ),
        })

    def _paper_communication_summary(self):
        if not self.paper_communication:
            return {
                "average_uplink_bytes_per_round": 0.0,
                "average_downlink_bytes_per_round": 0.0,
                "total_bytes": 0.0,
            }
        return {
            "average_uplink_bytes_per_round": float(np.mean([
                item["uplink_bytes"] for item in self.paper_communication
            ])),
            "average_downlink_bytes_per_round": float(np.mean([
                item["downlink_bytes"] for item in self.paper_communication
            ])),
            "total_bytes": self.paper_communication[-1][
                "cumulative_total_bytes"
            ],
        }

    @staticmethod
    def paper_model_bytes(model):
        return float(sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        ))

    def paper_record_full_model_round(
        self,
        uplink_models,
        downlink_models,
        model=None,
    ):
        if model is None:
            model = self.global_model
        model_bytes = self.paper_model_bytes(model)
        self.paper_record_communication(
            uplink_bytes=model_bytes * int(uplink_models),
            downlink_bytes=model_bytes * int(downlink_models),
        )

    def paper_prototype_payload_bytes(self, prototypes):
        """Logical bytes for class-indexed dense prototype vectors."""
        if prototypes is None:
            return 0.0
        values = (
            list(prototypes.values())
            if hasattr(prototypes, "values")
            else [value for value in prototypes if value is not None]
        )
        if not values:
            return 0.0
        value_bytes = sum(
            value.numel() * value.element_size() for value in values
        )
        index_bits = len(values) * max(
            1, math.ceil(math.log2(self.num_classes))
        )
        length_bits = 32
        return float(value_bytes + (index_bits + length_bits) / 8.0)

    def test_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            self.fine_tuning_new_clients()
            return self.test_metrics_new_clients()
        
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]
        
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl*1.0)

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    # evaluate selected clients
    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        stats_train = self.train_metrics()

        test_acc = sum(stats[2])*1.0 / sum(stats[1])
        test_auc = sum(stats[3])*1.0 / sum(stats[1])
        train_loss = sum(stats_train[2])*1.0 / sum(stats_train[1])
        accs = [a / n for a, n in zip(stats[2], stats[1])]
        aucs = [a / n for a, n in zip(stats[3], stats[1])]
        
        if acc == None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)
        
        if loss == None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        print("Averaged Train Loss: {:.4f}".format(train_loss))
        print("Averaged Test Accuracy: {:.4f}".format(test_acc))
        print("Averaged Test AUC: {:.4f}".format(test_auc))
        # self.print_(test_acc, train_acc, train_loss)
        print("Std Test Accuracy: {:.4f}".format(np.std(accs)))
        print("Std Test AUC: {:.4f}".format(np.std(aucs)))

    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accuracy: {:.4f}".format(test_acc))
        print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value is not None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True

    def call_dlg(self, R):
        # items = []
        cnt = 0
        psnr_val = 0
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:
                        break

                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)
                    target_inputs.append((x, output))

            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1
            
            # items.append((client_model, origin_grad, target_inputs))
                
        if cnt > 0:
            print('PSNR value is {:.2f} dB'.format(psnr_val / cnt))
        else:
            print('PSNR error')

        # self.save_item(items, f'DLG_{R}')

    def set_new_clients(self, clientObj):
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=False, 
                            send_slow=False)
            self.new_clients.append(client)

    # fine-tuning on new clients
    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    # evaluating on new clients
    def test_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc
