import copy
import json
import math
import os
import random
import time

import numpy as np
import torch

from flcore.clients.clientadamaskvib import clientAdaMaskVIB
from flcore.servers.serverbase import Server
from utils.schedule_utils import advance_schedule_progress


def build_coordinate_permutations(mode, num_clients, latent_dim, seed):
    """Return deterministic local-to-server coordinate maps."""
    identity = np.arange(latent_dim, dtype=np.int64)
    if mode == "identity":
        return np.repeat(identity[None, :], num_clients, axis=0)
    rng = np.random.default_rng(int(seed) + 49979687)
    if mode == "shared":
        shared = rng.permutation(latent_dim).astype(np.int64)
        return np.repeat(shared[None, :], num_clients, axis=0)
    if mode == "client_specific":
        return np.stack([
            rng.permutation(latent_dim).astype(np.int64)
            for _ in range(num_clients)
        ])
    raise ValueError(f"Unsupported coordinate permutation mode: {mode}")


def coordinate_alignment_statistics(
    client_prototypes,
    client_label_hist,
    local_to_server=None,
    min_shared_classes=3,
    eps=1e-12,
):
    """Compare class-response signatures for every pair of clients.

    A coordinate is represented by its prototype values over classes observed
    by both clients. Correlations are computed pairwise and then averaged into
    one local-coordinate-by-local-coordinate matrix in server coordinates.
    """
    prototypes = np.asarray(client_prototypes, dtype=np.float64)
    label_hist = np.asarray(client_label_hist, dtype=np.float64)
    if prototypes.ndim != 3:
        raise ValueError("client_prototypes must have shape [clients, classes, dim].")
    if label_hist.shape != prototypes.shape[:2]:
        raise ValueError("client_label_hist must match the first two prototype axes.")
    num_clients, _, latent_dim = prototypes.shape
    if local_to_server is None:
        local_to_server = np.repeat(
            np.arange(latent_dim, dtype=np.int64)[None, :],
            num_clients,
            axis=0,
        )
    local_to_server = np.asarray(local_to_server, dtype=np.int64)
    if local_to_server.shape != (num_clients, latent_dim):
        raise ValueError("local_to_server must have shape [clients, dim].")

    server_prototypes = np.empty_like(prototypes)
    for client_id in range(num_clients):
        mapping = local_to_server[client_id]
        if not np.array_equal(np.sort(mapping), np.arange(latent_dim)):
            raise ValueError("Each coordinate mapping must be a permutation.")
        server_prototypes[client_id][:, mapping] = prototypes[client_id]

    correlation_sum = np.zeros((latent_dim, latent_dim), dtype=np.float64)
    correlation_count = np.zeros_like(correlation_sum, dtype=np.int64)
    pair_count = 0
    shared_class_counts = []
    for left in range(num_clients):
        for right in range(left + 1, num_clients):
            common = (label_hist[left] > 0) & (label_hist[right] > 0)
            shared_count = int(common.sum())
            if shared_count < min_shared_classes:
                continue
            left_values = server_prototypes[left, common]
            right_values = server_prototypes[right, common]
            left_values = left_values - left_values.mean(axis=0, keepdims=True)
            right_values = right_values - right_values.mean(axis=0, keepdims=True)
            left_norm = np.linalg.norm(left_values, axis=0)
            right_norm = np.linalg.norm(right_values, axis=0)
            denominator = left_norm[:, None] * right_norm[None, :]
            valid = denominator > eps
            correlation = np.zeros_like(denominator)
            correlation[valid] = (
                left_values.T @ right_values
            )[valid] / denominator[valid]
            correlation_sum[valid] += correlation[valid]
            correlation_count[valid] += 1
            pair_count += 1
            shared_class_counts.append(shared_count)

    matrix = np.full_like(correlation_sum, np.nan)
    valid = correlation_count > 0
    matrix[valid] = correlation_sum[valid] / correlation_count[valid]
    diagonal = np.diag(matrix)
    off_diagonal_best = np.full(latent_dim, np.nan, dtype=np.float64)
    retrieved = []
    for dim_idx in range(latent_dim):
        row = matrix[dim_idx].copy()
        row[dim_idx] = np.nan
        if np.isfinite(row).any():
            off_diagonal_best[dim_idx] = np.nanmax(row)
        if np.isfinite(matrix[dim_idx, dim_idx]) and np.isfinite(matrix[dim_idx]).any():
            retrieved.append(
                int(np.nanargmax(matrix[dim_idx]) == dim_idx)
            )
    same = float(np.nanmean(diagonal)) if np.isfinite(diagonal).any() else None
    off = (
        float(np.nanmean(off_diagonal_best))
        if np.isfinite(off_diagonal_best).any()
        else None
    )
    retrieval = float(np.mean(retrieved)) if retrieved else None
    return {
        "same_coordinate_correlation": same,
        "best_other_coordinate_correlation": off,
        "coordinate_retrieval_rate": retrieval,
        "diagonal_advantage": (
            same - off if same is not None and off is not None else None
        ),
        "eligible_client_pairs": int(pair_count),
        "mean_shared_classes": (
            float(np.mean(shared_class_counts)) if shared_class_counts else None
        ),
        "min_shared_classes": int(min_shared_classes),
        "correlation_matrix": matrix,
        "correlation_pair_counts": correlation_count,
    }


class FedAdaMaskVIB(Server):
    """FedAdaMaskVIB with paper-aligned latent support aggregation."""

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientAdaMaskVIB)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        self.latent_dim = args.vib_latent_dim
        self.eps = args.vib_eps
        self.eps_support = args.vib_eps_support
        self.ablation = args.vib_ablation
        self.calibration_bins = args.vib_calibration_bins
        self.current_seed = getattr(args, "current_seed", args.seed)
        self.coordinate_permutation_mode = getattr(
            args, "vib_coordinate_permutation", "identity"
        )
        self.coordinate_permutations = build_coordinate_permutations(
            self.coordinate_permutation_mode,
            self.num_clients,
            self.latent_dim,
            self.current_seed,
        )
        self.new_client_gate_init = args.vib_new_client_gate_init
        self.gate_lambda = args.vib_gate_lambda
        self.mask_threshold = args.vib_mask_threshold
        self.gate_learning_rate = args.vib_gate_learning_rate
        self.latent_learning_rate = args.vib_latent_learning_rate
        self.logvar_learning_rate = args.vib_logvar_learning_rate
        self.sgd_momentum = args.vib_sgd_momentum
        self.gate_steps = args.vib_gate_steps
        self.benefit_estimator = args.vib_benefit_estimator
        self.utility_audit_rounds = {
            int(value.strip())
            for value in getattr(
                args, "vib_utility_audit_rounds", ""
            ).split(",")
            if value.strip()
        }
        self.utility_audit_max_batches = getattr(
            args, "vib_utility_audit_max_batches", 0
        )
        self.proto_min_samples = args.vib_proto_min_samples
        self.proto_min_clients = args.vib_proto_min_clients
        self.proto_momentum = args.vib_proto_momentum
        self.gate_init = args.vib_gate_init
        self.logvar_init = args.vib_logvar_init
        self.pa_warmup_rounds = args.vib_pa_warmup_rounds
        self.pa_anneal_rounds = args.vib_pa_anneal_rounds
        self.gate_warmup_rounds = args.vib_gate_warmup_rounds
        self.gate_anneal_rounds = args.vib_gate_anneal_rounds
        self.mask_warmup_rounds = args.vib_mask_warmup_rounds
        self.mask_anneal_rounds = args.vib_mask_anneal_rounds
        self.schedule_clock = args.vib_schedule_clock
        self.schedule_progress = 0.0
        legacy_training = (
            math.isclose(self.latent_learning_rate, self.learning_rate)
            and math.isclose(self.logvar_learning_rate, self.learning_rate)
            and math.isclose(self.sgd_momentum, 0.0)
            and self.gate_steps == 1
            and self.benefit_estimator == "batch_positive"
            and self.proto_min_samples <= self.eps_support
            and self.proto_min_clients == 1
        )
        support_filter_enabled = (
            self.proto_min_samples > self.eps_support
            or self.proto_min_clients > 1
        )
        if legacy_training:
            self.training_revision = (
                "unit_prior_legacy_v5_participation"
                if self.schedule_clock == "participation"
                else "unit_prior_legacy_v5_global"
            )
        elif not support_filter_enabled and self.benefit_estimator == "signed_ema":
            self.training_revision = (
                "prototype_unit_prior_v5_" + self.schedule_clock
            )
        elif not support_filter_enabled:
            self.training_revision = (
                "prototype_unit_prior_optimization_v5_" + self.schedule_clock
            )
        elif self.benefit_estimator == "signed_ema":
            self.training_revision = (
                "prototype_unit_prior_support_filtered_signed_v5_"
                + self.schedule_clock
            )
        else:
            self.training_revision = (
                "prototype_unit_prior_support_filtered_v5_"
                + self.schedule_clock
            )

        self.global_prototypes = torch.zeros(
            self.num_classes, self.latent_dim, device=self.device
        )
        self.prototype_initialized = torch.zeros(
            self.num_classes,
            self.latent_dim,
            dtype=torch.bool,
            device=self.device,
        )
        self.global_gate = torch.full(
            (self.latent_dim,), float(args.vib_gate_init), device=self.device
        )
        self.current_round_downlink_bits = 0.0

        self.rs_eval_rounds = []
        self.rs_val_weighted_acc = []
        self.rs_val_macro_acc = []
        self.rs_macro_acc = []
        self.rs_p10_acc = []
        self.rs_std_acc = []
        self.rs_ece = []
        self.rs_macro_f1 = []
        self.rs_nll = []
        self.rs_device_groups = []
        self.rs_alignment_error = []
        self.rs_semantic_separation = []
        self.rs_same_class_proto_cosine = []
        self.rs_interclass_proto_cosine = []
        self.rs_interclass_proto_distance = []
        self.rs_proto_cosine_margin = []
        self.rs_active_dims = []
        self.rs_comm = []
        self.rs_support = []
        self.rs_proto_client_count = []
        self.rs_proto_candidate_entries = []
        self.rs_proto_accepted_entries = []
        self.prototype_last_update_round = torch.full(
            (self.num_classes, self.latent_dim),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self.prototype_refresh_intervals = []
        self.rs_client_gates = []
        self.rs_client_masks = []
        self.rs_client_benefits = []
        self.rs_dimension_support_rate = []
        self.rs_latent_parameter_norm = []
        self.rs_train_diagnostics = []
        self.rs_utility_audit = []
        self.total_comm_bits = 0.0
        self.cumulative_comm_bytes = {
            "dense_uplink_bytes": 0.0,
            "latent_uplink_bytes": 0.0,
            "gate_uplink_bytes": 0.0,
            "prototype_uplink_bytes": 0.0,
            "index_uplink_bytes": 0.0,
            "uplink_bytes": 0.0,
            "downlink_bytes": 0.0,
            "total_bytes": 0.0,
        }
        self.new_client_metrics = None
        self.cache_mode = args.paper_cache_mode
        self.rejoin_metrics = {}
        self.cache_recovery = {
            "baseline_round": None,
            "baseline_client_accuracy": [],
            "trajectory": [],
            "recovery_rounds_per_client": [],
            "censored_clients": 0,
        }
        self.coordinate_alignment = {}
        self.best_val_round = None
        self.best_val_macro = -float("inf")
        self.best_checkpoint = None

        if self.num_new_clients > 0:
            self.set_new_clients(clientAdaMaskVIB)

    def train(self):
        # Round 0 is the untrained reference point and is not counted as a
        # communication/training round.
        self.send_global_state(
            self.clients,
            record_time=False,
            global_round=0,
        )
        self._evaluate_validation_at_round(0, allow_checkpoint=False)

        for round_idx in range(self.global_rounds):
            start = time.time()
            training_round = round_idx + 1
            self.selected_clients = self.select_clients()
            self.schedule_progress = advance_schedule_progress(
                clock=self.schedule_clock,
                current_progress=self.schedule_progress,
                global_round=training_round,
                selected_clients=len(self.selected_clients),
                total_clients=self.num_clients,
            )
            self.send_global_state(
                self.selected_clients,
                record_time=True,
                global_round=training_round,
            )

            for client in self.selected_clients:
                client.train()

            self.receive_adamaskvib()
            self.aggregate_adamaskvib()
            self.aggregate_prototypes()
            self.track_communication()
            self.record_mechanism_state()
            round_diagnostics = self.record_training_diagnostics()
            if training_round in self.utility_audit_rounds:
                self.record_utility_proxy_audit(training_round)

            if self.is_paper_rejoin_round(training_round):
                metrics = self._paper_collect_metrics("test")
                metrics["rejoin_downlink_bytes"] = float(
                    self.rs_comm[-1]["downlink_bytes"]
                )
                affected = self._cache_affected_client_accuracy()
                metrics["affected_client_mean_accuracy"] = float(
                    np.mean(affected)
                )
                metrics["affected_client_min_accuracy"] = float(
                    np.min(affected)
                )
                self.rejoin_metrics[str(self.paper_offline_rounds)] = metrics
                print(
                    "Rejoin-round test Macro/P10: "
                    f"{metrics['macro_accuracy']:.4f}/"
                    f"{metrics['p10_accuracy']:.4f}"
                )

            self._record_cache_recovery(training_round)

            elapsed = time.time() - start
            self.Budget.append(elapsed)
            completed_round = training_round
            print(
                f"Round {completed_round:04d} | time {elapsed:.2f}s | "
                f"active dims {self.rs_active_dims[-1]:.2f} | "
                f"gate {round_diagnostics['gate_upload_mean']:.4f} | "
                f"gate-client-std "
                f"{round_diagnostics['gate_cross_client_std']:.4f} | "
                f"progress {round_diagnostics['schedule_progress']:.2f} | "
                f"post-std {round_diagnostics['posterior_std_mean']:.3f} | "
                f"cls {round_diagnostics['classification_loss']:.3f} | "
                f"PA {round_diagnostics['pa_vib_loss']:.4f} | "
                f"gate-cost {round_diagnostics['gate_cost']:.4f} | "
                f"schedule {round_diagnostics['schedule_strength']:.2f} | "
                f"mask-thr "
                f"{round_diagnostics['effective_mask_threshold']:.2f} | "
                f"mask-flip {round_diagnostics['mask_flip_rate']:.3f} | "
                f"round comm {self.rs_comm[-1]['total_bytes'] / 2**20:.2f} MiB"
            )

            should_evaluate = (
                completed_round % self.eval_gap == 0
                or completed_round == self.global_rounds
            )
            if should_evaluate:
                self._evaluate_validation_at_round(completed_round)

            if (
                self.auto_break
                and should_evaluate
                and self.check_done(
                    acc_lss=[self.rs_val_macro_acc],
                    top_cnt=self.top_cnt,
                )
            ):
                break

        self.restore_best_checkpoint()
        self._finalize_cache_recovery()
        self.compute_coordinate_alignment()
        print(
            f"\nRestored best validation checkpoint at round "
            f"{self.best_val_round} (macro={self.best_val_macro:.4f})"
        )
        print("Final test evaluation at the selected checkpoint")
        self.evaluate()

        if self.num_new_clients > 0:
            self.evaluate_new_clients()

        print(
            "\nSelected-checkpoint weighted personalized accuracy: "
            "{:.4f}".format(self.rs_test_acc[-1])
        )
        if self.Budget:
            print("Average time cost per round: {:.2f}s".format(np.mean(self.Budget)))

        self.save_results()
        self.save_diagnostics()
        self.save_global_model()

    def _evaluate_validation_at_round(self, round_idx, allow_checkpoint=True):
        print(f"\n-------------Round number: {round_idx}-------------")
        print("Evaluate personalized models on validation data")
        correct_counts = [
            client.validation_metrics() for client in self.clients
        ]
        client_accuracies = np.asarray(
            [correct / count for correct, count in correct_counts],
            dtype=np.float64,
        )
        weighted = float(
            sum(correct for correct, _ in correct_counts)
            / sum(count for _, count in correct_counts)
        )
        macro = float(client_accuracies.mean())
        self.rs_eval_rounds.append(round_idx)
        self.rs_val_weighted_acc.append(weighted)
        self.rs_val_macro_acc.append(macro)
        print(f"Validation Weighted Accuracy: {weighted:.4f}")
        print(f"Validation Macro Accuracy: {macro:.4f}")
        if allow_checkpoint and macro > self.best_val_macro:
            self.best_val_macro = macro
            self.best_val_round = int(round_idx)
            self.best_checkpoint = {
                "model": copy.deepcopy(self.global_model.state_dict()),
                "prototypes": self.global_prototypes.detach().clone(),
                "prototype_initialized": self.prototype_initialized.detach().clone(),
                "global_gate": self.global_gate.detach().clone(),
                "schedule_progress": float(self.schedule_progress),
                "clients": [
                    client.export_personal_state() for client in self.clients
                ],
            }
            print(f"Saved new best validation checkpoint at round {round_idx}")

    def restore_best_checkpoint(self):
        if self.best_checkpoint is None:
            raise RuntimeError("No validation checkpoint was recorded.")
        self.global_model.load_state_dict(self.best_checkpoint["model"])
        self.global_prototypes = self.best_checkpoint[
            "prototypes"
        ].detach().clone().to(self.device)
        self.prototype_initialized = self.best_checkpoint[
            "prototype_initialized"
        ].detach().clone().to(self.device)
        self.global_gate = self.best_checkpoint[
            "global_gate"
        ].detach().clone().to(self.device)
        self.schedule_progress = float(
            self.best_checkpoint["schedule_progress"]
        )
        for client, state in zip(
            self.clients, self.best_checkpoint["clients"]
        ):
            client.load_personal_state(state)

    def _cache_affected_client_accuracy(self):
        accuracies = []
        for client_id in self.paper_offline_client_ids:
            correct, count, _ = self.clients[client_id].test_metrics()
            accuracies.append(float(correct / max(count, 1)))
        return np.asarray(accuracies, dtype=np.float64)

    def _record_cache_recovery(self, training_round):
        """Record the actually affected clients, not an all-client proxy."""
        if not self.paper_offline_client_ids:
            return
        baseline_round = self.paper_offline_start_round - 1
        rejoin_round = self.paper_rejoin_round()
        if training_round == baseline_round:
            baseline = self._cache_affected_client_accuracy()
            self.cache_recovery["baseline_round"] = int(baseline_round)
            self.cache_recovery["baseline_client_accuracy"] = baseline.tolist()
            return
        if rejoin_round is None or training_round < rejoin_round:
            return
        accuracies = self._cache_affected_client_accuracy()
        self.cache_recovery["trajectory"].append({
            "round": int(training_round),
            "client_accuracy": accuracies.tolist(),
            "mean_accuracy": float(np.mean(accuracies)),
            "min_accuracy": float(np.min(accuracies)),
        })

    def _finalize_cache_recovery(self):
        baseline = np.asarray(
            self.cache_recovery["baseline_client_accuracy"],
            dtype=np.float64,
        )
        trajectory = self.cache_recovery["trajectory"]
        if baseline.size == 0 or not trajectory:
            return
        recovered = []
        censored = 0
        for client_position, target in enumerate(0.95 * baseline):
            first = None
            for offset, item in enumerate(trajectory, start=1):
                if item["client_accuracy"][client_position] >= target:
                    first = offset
                    break
            if first is None:
                censored += 1
                first = len(trajectory) + 1
            recovered.append(int(first))
        self.cache_recovery["recovery_rounds_per_client"] = recovered
        self.cache_recovery["mean_recovery_rounds"] = float(np.mean(recovered))
        self.cache_recovery["censored_clients"] = int(censored)

    def compute_coordinate_alignment(self):
        stats = coordinate_alignment_statistics(
            np.stack([
                client.proto_mean.detach().cpu().numpy()
                for client in self.clients
            ]),
            np.stack([
                client.label_hist.detach().cpu().numpy()
                for client in self.clients
            ]),
            self.coordinate_permutations,
        )
        self.coordinate_alignment = {
            key: value
            for key, value in stats.items()
            if key not in {"correlation_matrix", "correlation_pair_counts"}
        }
        self.coordinate_alignment_matrix = stats["correlation_matrix"]
        self.coordinate_alignment_pair_counts = stats[
            "correlation_pair_counts"
        ]
        return self.coordinate_alignment

    def send_global_state(self, clients, record_time, global_round):
        assert len(clients) > 0
        if record_time:
            self.current_round_downlink_bits = 0.0
        for client in clients:
            start = time.time()
            local_active_indices = torch.nonzero(
                client.cached_active_mask > 0, as_tuple=False
            ).flatten()
            class_indices = client.cached_classes
            is_rejoin_client = (
                self.is_paper_rejoin_round(global_round)
                and client.id in self.paper_offline_client_ids
            )
            if is_rejoin_client and self.cache_mode == "dense_rejoin":
                local_active_indices = torch.arange(
                    self.latent_dim, device=self.device
                )
                class_indices = torch.nonzero(
                    client.label_hist > 0, as_tuple=False
                ).flatten()
            elif is_rejoin_client and self.cache_mode == "no_cache":
                client.reset_unrefreshed_cache(
                    local_active_indices, class_indices
                )
            mapping = torch.as_tensor(
                self.coordinate_permutations[client.id],
                dtype=torch.long,
                device=self.device,
            )
            # Round 0/1 use the canonical initialization. The first uplink is
            # mapped, so the server is in the chosen coordinate system before
            # the mapped round-2 downlink. This keeps initialization identical
            # across the three intervention rows.
            server_active_indices = (
                mapping.index_select(0, local_active_indices)
                if global_round >= 2
                else local_active_indices
            )
            client.set_global_state(
                self.global_model.fc.weight,
                self.global_model.fc.bias,
                self.global_prototypes,
                active_indices=local_active_indices,
                source_active_indices=server_active_indices,
                class_indices=class_indices,
                global_round=global_round,
                schedule_progress=self.schedule_progress,
            )
            if record_time:
                self.current_round_downlink_bits += self._downlink_bits(
                    int(local_active_indices.numel()), int(class_indices.numel())
                )
                client.send_time_cost["num_rounds"] += 1
                client.send_time_cost["total_cost"] += 2 * (time.time() - start)

    def receive_adamaskvib(self):
        assert len(self.selected_clients) > 0
        keep_count = max(
            1, int((1.0 - self.client_drop_rate) * len(self.selected_clients))
        )
        active_clients = random.sample(self.selected_clients, keep_count)

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.uploaded_payloads = []
        self.uploaded_masks = []

        for client in active_clients:
            rounds = max(client.train_time_cost["num_rounds"], 1)
            sends = max(client.send_time_cost["num_rounds"], 1)
            client_time = (
                client.train_time_cost["total_cost"] / rounds
                + client.send_time_cost["total_cost"] / sends
            )
            if self.time_select and client_time > self.time_threthold:
                continue

            self.uploaded_ids.append(client.id)
            self.uploaded_weights.append(client.train_samples)
            payload = client.build_upload_payload()
            local_active = payload["active_indices"].to(
                self.device, dtype=torch.long
            )
            mapping = torch.as_tensor(
                self.coordinate_permutations[client.id],
                dtype=torch.long,
                device=self.device,
            )
            payload["active_indices"] = mapping.index_select(
                0, local_active
            ).detach().clone()
            server_mask = torch.zeros_like(client.active_mask)
            server_mask.index_copy_(
                0, mapping, client.active_mask.detach().to(self.device)
            )
            self.uploaded_payloads.append(payload)
            self.uploaded_masks.append(server_mask.detach().clone())

        if not self.uploaded_payloads:
            raise RuntimeError(
                "No client update passed dropout/time filtering. Increase the "
                "time threshold or reduce client_drop_rate."
            )

        total_samples = float(sum(self.uploaded_weights))
        self.uploaded_weights = [w / total_samples for w in self.uploaded_weights]

    def aggregate_adamaskvib(self):
        sample_counts = torch.tensor(
            [self.clients[cid].train_samples for cid in self.uploaded_ids],
            dtype=torch.float32,
            device=self.device,
        )
        masks = torch.stack([mask.to(self.device) for mask in self.uploaded_masks])
        dim_weights = sample_counts.view(-1, 1) * masks
        classifier_biases = [
            payload["classifier_bias"].to(self.device)
            for payload in self.uploaded_payloads
        ]
        with torch.no_grad():
            new_weight = self.global_model.fc.weight.detach().clone()
            for dim_idx in range(self.latent_dim):
                numerator = torch.zeros(
                    self.num_classes, device=self.device
                )
                denominator = torch.zeros((), device=self.device)
                for client_idx, payload in enumerate(self.uploaded_payloads):
                    active = payload["active_indices"].to(self.device)
                    positions = torch.nonzero(
                        active == dim_idx, as_tuple=False
                    ).flatten()
                    if positions.numel() == 0:
                        continue
                    weight = sample_counts[client_idx]
                    numerator += (
                        payload["classifier_columns"][:, positions[0]]
                        .to(self.device) * weight
                    )
                    denominator += weight
                if self.ablation == "zero_fill":
                    denominator = sample_counts.sum()
                if denominator > self.eps_support:
                    new_weight[:, dim_idx] = numerator / (
                        denominator + self.eps
                    )
                elif self.ablation == "zero_fill":
                    new_weight[:, dim_idx].zero_()
            self.global_model.fc.weight.copy_(new_weight)
            self.global_model.fc.bias.copy_(self._sample_weighted_average(
                classifier_biases, sample_counts
            ))

        support_weights = sample_counts.view(-1, 1) * masks
        support_denom = support_weights.sum(dim=0)
        self.global_gate = torch.where(
            support_denom > self.eps_support,
            support_denom / (sample_counts.sum() + self.eps),
            self.global_gate,
        )

    def _sample_weighted_average(self, tensors, sample_counts):
        total = sample_counts.sum()
        result = torch.zeros_like(tensors[0])
        for tensor, weight in zip(tensors, sample_counts):
            result.add_(tensor * weight)
        return result / (total + self.eps)

    def _latent_denominator(self, dim_weights, sample_counts, dim_idx):
        if self.ablation == "zero_fill":
            # Inactive dimensions are treated as zero while every uploaded
            # client's sample count remains in the denominator.
            return sample_counts.sum()
        return dim_weights[:, dim_idx].sum()

    def _aggregate_rows(self, old_tensor, tensors, dim_weights, sample_counts):
        result = old_tensor.detach().clone().to(self.device)
        for dim_idx in range(self.latent_dim):
            support = dim_weights[:, dim_idx].sum()
            if support <= self.eps_support:
                if self.ablation == "zero_fill":
                    result[dim_idx].zero_()
                continue
            denominator = self._latent_denominator(
                dim_weights, sample_counts, dim_idx
            )
            numerator = sum(
                tensor[dim_idx] * dim_weights[client_idx, dim_idx]
                for client_idx, tensor in enumerate(tensors)
            )
            result[dim_idx] = numerator / (denominator + self.eps)
        return result

    def _aggregate_columns(self, old_tensor, tensors, dim_weights, sample_counts):
        result = old_tensor.detach().clone().to(self.device)
        for dim_idx in range(self.latent_dim):
            support = dim_weights[:, dim_idx].sum()
            if support <= self.eps_support:
                if self.ablation == "zero_fill":
                    result[:, dim_idx].zero_()
                continue
            denominator = self._latent_denominator(
                dim_weights, sample_counts, dim_idx
            )
            numerator = sum(
                tensor[:, dim_idx] * dim_weights[client_idx, dim_idx]
                for client_idx, tensor in enumerate(tensors)
            )
            result[:, dim_idx] = numerator / (denominator + self.eps)
        return result

    def aggregate_prototypes(self):
        total_support = torch.zeros(
            self.num_classes, self.latent_dim, device=self.device
        )
        total_sum = torch.zeros_like(total_support)
        client_count = torch.zeros_like(total_support)
        for payload in self.uploaded_payloads:
            active = payload["active_indices"].to(self.device, dtype=torch.long)
            classes = payload["class_indices"].to(
                self.device, dtype=torch.long
            )
            counts = payload["prototype_counts"].to(self.device)
            sums = payload["prototype_sums"].to(self.device)
            for class_position, class_idx in enumerate(classes):
                total_support[class_idx, active] += counts[class_position]
                total_sum[class_idx, active] += sums[class_position]
                client_count[class_idx, active] += 1.0

        weighted_mean = total_sum / (total_support + self.eps)
        enough = (
            (total_support >= self.proto_min_samples)
            & (client_count >= self.proto_min_clients)
        )
        candidate = client_count > 0
        self.rs_proto_candidate_entries.append(int(candidate.sum().item()))
        self.rs_proto_accepted_entries.append(int((enough & candidate).sum().item()))
        current_round = len(self.rs_support) + 1
        refreshed_before = enough & (self.prototype_last_update_round >= 0)
        if refreshed_before.any():
            intervals = (
                current_round - self.prototype_last_update_round[refreshed_before]
            )
            self.prototype_refresh_intervals.extend(
                intervals.detach().cpu().tolist()
            )
        self.prototype_last_update_round[enough] = current_round
        new_prototypes = self.global_prototypes.clone()
        first = enough & ~self.prototype_initialized
        later = enough & self.prototype_initialized
        new_prototypes[first] = weighted_mean[first]
        new_prototypes[later] = (
            self.proto_momentum * new_prototypes[later]
            + (1.0 - self.proto_momentum) * weighted_mean[later]
        )
        self.prototype_initialized |= enough

        self.global_prototypes = new_prototypes.detach()
        self.rs_support.append(total_support.detach().cpu().numpy())
        self.rs_proto_client_count.append(
            client_count.detach().cpu().numpy()
        )

    def track_communication(self):
        """Count the exact logical sparse payload described by the paper."""
        masks = torch.stack(
            [mask.to(self.device) for mask in self.uploaded_masks]
        )
        active_per_client = masks.sum(dim=1)
        active_total = active_per_client.sum().item()
        self.rs_active_dims.append(active_per_client.float().mean().item())

        classifier_uplink_bits = (
            active_total * self.num_classes * 32
            + len(self.uploaded_ids) * self.num_classes * 32
        )
        prototype_uplink_bits = 0.0
        index_bits_per_dim = max(1, math.ceil(math.log2(self.latent_dim)))
        index_bits_per_class = max(1, math.ceil(math.log2(self.num_classes)))
        index_uplink_bits = 0.0
        for payload in self.uploaded_payloads:
            active = int(payload["active_indices"].numel())
            classes = int(payload["class_indices"].numel())
            prototype_uplink_bits += (
                classes * active * 32 + classes * 32
            )
            index_uplink_bits += (
                active * index_bits_per_dim
                + classes * index_bits_per_class
                + 2 * 32
            )

        uplink_bits = (
            classifier_uplink_bits
            + prototype_uplink_bits
            + index_uplink_bits
        )
        downlink_bits = self.current_round_downlink_bits
        total_bits = (
            uplink_bits + downlink_bits
        )
        self.total_comm_bits += total_bits

        round_payload = {
            "dense_uplink_bytes": 0.0,
            "latent_uplink_bytes": classifier_uplink_bits / 8.0,
            "gate_uplink_bytes": 0.0,
            "prototype_uplink_bytes": prototype_uplink_bits / 8.0,
            "index_uplink_bytes": index_uplink_bits / 8.0,
            "uplink_bytes": uplink_bits / 8.0,
            "downlink_bytes": downlink_bits / 8.0,
            "total_bytes": total_bits / 8.0,
        }
        for key, value in round_payload.items():
            self.cumulative_comm_bytes[key] += value
        round_payload.update({
            "cumulative_" + key: value
            for key, value in self.cumulative_comm_bytes.items()
        })
        # Keep the sparse-method schema aligned with Server.paper_communication.
        # The plotting code remains backward compatible with older artifacts
        # where the 1-based round was implicit in the list position.
        round_payload["round"] = len(self.rs_comm) + 1
        self.rs_comm.append(round_payload)

    def _downlink_bits(self, active_dims, classes):
        index_bits_per_dim = max(1, math.ceil(math.log2(self.latent_dim)))
        index_bits_per_class = max(1, math.ceil(math.log2(self.num_classes)))
        value_bits = (
            self.num_classes * active_dims
            + self.num_classes
            + classes * active_dims
        ) * 32
        metadata_bits = (
            active_dims * index_bits_per_dim
            + classes * index_bits_per_class
            + 2 * 32
        )
        return float(value_bits + metadata_bits)

    def record_mechanism_state(self):
        """Persist every quantity needed by the two RQ4 diagnostic figures."""
        self.rs_client_gates.append(np.stack([
            client._gate().detach().cpu().numpy()
            for client in self.clients
        ]))
        self.rs_client_masks.append(np.stack([
            client.active_mask.detach().cpu().numpy()
            for client in self.clients
        ]))
        self.rs_client_benefits.append(np.stack([
            client.normalized_benefit.detach().cpu().numpy()
            for client in self.clients
        ]))

        sample_counts = torch.tensor(
            [self.clients[cid].train_samples for cid in self.uploaded_ids],
            dtype=torch.float32,
            device=self.device,
        )
        masks = torch.stack([
            mask.to(self.device) for mask in self.uploaded_masks
        ])
        support_rate = (
            sample_counts.view(-1, 1) * masks
        ).sum(dim=0) / (sample_counts.sum() + self.eps)
        self.rs_dimension_support_rate.append(
            support_rate.detach().cpu().numpy()
        )

        parameter_norm = torch.sqrt(
            self.global_model.fc.weight.detach().pow(2).sum(dim=0)
        )
        self.rs_latent_parameter_norm.append(
            parameter_norm.cpu().numpy()
        )

    def record_training_diagnostics(self):
        """Aggregate selected-client optimization diagnostics for one round."""
        keys = (
            "classification_loss",
            "pa_vib_loss",
            "gate_cost",
            "total_loss",
            "gate_mean",
            "gate_std",
            "posterior_std_mean",
            "schedule_progress",
            "schedule_strength",
            "gate_schedule_strength",
            "mask_schedule_strength",
            "effective_mask_threshold",
            "backbone_grad_norm",
            "latent_grad_norm",
            "logvar_grad_norm",
            "gate_grad_norm",
            "mask_flip_rate",
            "benefit_cv",
        )
        diagnostics = {}
        for key in keys:
            diagnostics[key] = float(sum(
                weight
                * self.clients[client_id].last_train_diagnostics[key]
                for client_id, weight in zip(
                    self.uploaded_ids,
                    self.uploaded_weights,
                )
            ))
        selected_gate_means = torch.tensor([
            self.clients[client_id].last_train_diagnostics["gate_mean"]
            for client_id in self.uploaded_ids
        ])
        diagnostics["gate_cross_client_std"] = float(
            selected_gate_means.std(unbiased=False).item()
        )
        diagnostics["gate_upload_mean"] = float(
            selected_gate_means.mean().item()
        )
        diagnostics["gate_min"] = float(selected_gate_means.min().item())
        diagnostics["gate_max"] = float(selected_gate_means.max().item())
        self.rs_train_diagnostics.append(diagnostics)
        return diagnostics

    def record_utility_proxy_audit(self, training_round):
        """Run the opt-in exact deletion audit on this round's participants."""
        print(
            f"Utility-proxy audit at round {training_round} for "
            f"{len(self.selected_clients)} selected clients"
        )
        for client in self.selected_clients:
            audit = client.utility_proxy_audit(
                max_batches=self.utility_audit_max_batches
            )
            audit.update({
                "round": int(training_round),
                "client_id": int(client.id),
            })
            self.rs_utility_audit.append(audit)

    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        train_stats = self.train_metrics()

        client_accs = np.asarray(
            [correct / count for correct, count in zip(stats[2], stats[1])],
            dtype=np.float64,
        )
        weighted_acc = sum(stats[2]) / sum(stats[1])
        train_loss = sum(train_stats[2]) / sum(train_stats[1])
        macro_acc = float(client_accs.mean())
        p10_acc = float(np.percentile(client_accs, 10))
        std_acc = float(client_accs.std())
        probabilistic_metrics = self._paper_collect_metrics("test")
        ece = probabilistic_metrics["ece"]
        macro_f1 = probabilistic_metrics["macro_f1"]
        nll = probabilistic_metrics["nll"]
        semantic_metrics = [
            client.semantic_metrics(self.global_prototypes)
            for client in self.clients
        ]
        alignment_error = float(np.mean([
            item["alignment_error"] for item in semantic_metrics
        ]))
        within_dispersion = float(np.mean([
            item["within_class_dispersion"] for item in semantic_metrics
        ]))
        observed_classes = torch.stack([
            client.label_hist for client in self.clients
        ]).sum(dim=0) > 0
        observed_prototypes = self.global_prototypes[observed_classes]
        if observed_prototypes.shape[0] > 1:
            interclass_distance = float(
                torch.pdist(observed_prototypes, p=2).mean().item()
            )
        else:
            interclass_distance = 0.0
        semantic_separation = (
            interclass_distance / max(within_dispersion, self.eps)
        )
        same_class_cosines = []
        for class_id in range(self.num_classes):
            vectors = [
                client.proto_mean[class_id]
                for client in self.clients
                if client.proto_count[class_id] > 0
            ]
            if len(vectors) < 2:
                continue
            vectors = torch.stack(vectors).to(self.device)
            vectors = torch.nn.functional.normalize(vectors, dim=1)
            similarities = vectors @ vectors.T
            upper = torch.triu_indices(
                len(vectors), len(vectors), offset=1, device=self.device
            )
            same_class_cosines.extend(
                similarities[upper[0], upper[1]].detach().cpu().tolist()
            )
        same_class_cosine = float(
            np.mean(same_class_cosines) if same_class_cosines else 0.0
        )
        if observed_prototypes.shape[0] > 1:
            normalized = torch.nn.functional.normalize(
                observed_prototypes, dim=1
            )
            similarities = normalized @ normalized.T
            upper = torch.triu_indices(
                observed_prototypes.shape[0],
                observed_prototypes.shape[0],
                offset=1,
                device=self.device,
            )
            interclass_cosine = float(
                similarities[upper[0], upper[1]].mean().item()
            )
        else:
            interclass_cosine = 0.0
        cosine_margin = same_class_cosine - interclass_cosine

        if acc is None:
            self.rs_test_acc.append(weighted_acc)
        else:
            acc.append(weighted_acc)
        if loss is None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)
        self.rs_macro_acc.append(macro_acc)
        self.rs_p10_acc.append(p10_acc)
        self.rs_std_acc.append(std_acc)
        self.rs_ece.append(ece)
        self.rs_macro_f1.append(macro_f1)
        self.rs_nll.append(nll)
        self.rs_device_groups.append(
            probabilistic_metrics.get("device_groups", {})
        )
        self.rs_alignment_error.append(alignment_error)
        self.rs_semantic_separation.append(semantic_separation)
        self.rs_same_class_proto_cosine.append(same_class_cosine)
        self.rs_interclass_proto_cosine.append(interclass_cosine)
        self.rs_interclass_proto_distance.append(interclass_distance)
        self.rs_proto_cosine_margin.append(cosine_margin)

        print(f"Averaged Train Loss: {train_loss:.4f}")
        print(f"Weighted Test Accuracy: {weighted_acc:.4f}")
        print(f"Macro Test Accuracy: {macro_acc:.4f}")
        print(f"P10 / Std Test Accuracy: {p10_acc:.4f} / {std_acc:.4f}")
        print(f"ECE ({self.calibration_bins} bins): {ece:.4f}")
        print(f"Macro-F1 / NLL: {macro_f1:.4f} / {nll:.4f}")
        print(
            "Prototype Align / Semantic Sep: "
            f"{alignment_error:.4f} / {semantic_separation:.4f}"
        )
        print(
            "Prototype same/inter cosine / margin / inter distance: "
            f"{same_class_cosine:.4f} / {interclass_cosine:.4f} / "
            f"{cosine_margin:.4f} / {interclass_distance:.4f}"
        )

    def _compute_ece(self, clients):
        counts = np.zeros(self.calibration_bins, dtype=np.float64)
        confidence = np.zeros_like(counts)
        correct = np.zeros_like(counts)
        for client in clients:
            c_count, c_confidence, c_correct = client.calibration_stats(
                self.calibration_bins
            )
            counts += c_count
            confidence += c_confidence
            correct += c_correct

        nonempty = counts > 0
        average_confidence = np.zeros_like(counts)
        average_accuracy = np.zeros_like(counts)
        average_confidence[nonempty] = confidence[nonempty] / counts[nonempty]
        average_accuracy[nonempty] = correct[nonempty] / counts[nonempty]
        return float(
            np.sum(
                counts
                * np.abs(average_accuracy - average_confidence)
            )
            / max(counts.sum(), 1.0)
        )

    def evaluate_new_clients(self):
        accuracies = []
        sample_counts = []
        for client in self.new_clients:
            client.set_global_state(
                self.global_model.fc.weight,
                self.global_model.fc.bias,
                self.global_prototypes,
                global_round=self.best_val_round,
                schedule_progress=self.schedule_progress,
            )
            if self.new_client_gate_init == "global":
                client.initialize_gate(self.global_gate)
            else:
                client.initialize_gate_for_new_client(
                    self.new_client_gate_init,
                    seed=self.current_seed,
                )
            client.adapt_gate_only(self.fine_tuning_epoch_new)
            correct, count, _ = client.test_metrics()
            accuracies.append(correct / count)
            sample_counts.append(count)

        self.new_client_metrics = {
            "weighted_accuracy": float(
                np.average(accuracies, weights=sample_counts)
            ),
            "macro_accuracy": float(np.mean(accuracies)),
            "p10_accuracy": float(np.percentile(accuracies, 10)),
            "num_clients": len(accuracies),
            "gate_adaptation_epochs": self.fine_tuning_epoch_new,
            "gate_initialization": self.new_client_gate_init,
        }
        print("\nNew-client gate-only adaptation:", self.new_client_metrics)

    def save_results(self):
        result_dir = os.path.join("..", "results")
        os.makedirs(result_dir, exist_ok=True)
        run_name = (
            f"{self.dataset}_{self.algorithm}_{self.goal}_{self.times}"
        )
        metrics = {
            "dataset": self.dataset,
            "algorithm": self.algorithm,
            "goal": self.goal,
            "run_index": self.times,
            "seed": self.current_seed,
            "ablation": self.ablation,
            "training_revision": self.training_revision,
            "paper_protocol": bool(self.paper_protocol),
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
                "mode": self.cache_mode,
                "offline_client_ids": self.paper_offline_client_ids,
                "offline_start_round": self.paper_offline_start_round,
                "offline_rounds": self.paper_offline_rounds,
                "rejoin_round": self.paper_rejoin_round(),
                "rejoin_metrics": self.rejoin_metrics,
                "recovery": self.cache_recovery,
            },
            "coordinate_intervention": {
                "mode": self.coordinate_permutation_mode,
                "local_to_server": self.coordinate_permutations.tolist(),
            },
            "coordinate_alignment": self.coordinate_alignment,
            "prototype_support_diagnostics": {
                "candidate_entries_per_round": self.rs_proto_candidate_entries,
                "accepted_entries_per_round": self.rs_proto_accepted_entries,
                "accept_ratio": float(
                    sum(self.rs_proto_accepted_entries)
                    / max(sum(self.rs_proto_candidate_entries), 1)
                ),
                "mean_refresh_interval_rounds": (
                    float(np.mean(self.prototype_refresh_intervals))
                    if self.prototype_refresh_intervals else None
                ),
                "refresh_interval_count": len(self.prototype_refresh_intervals),
            },
            "data_audit": self.paper_data_audit,
            "vib_configuration": {
                "prior": "class_conditional_unit_covariance",
                "prototype_payload": "sum_and_count",
                "latent_dim": self.latent_dim,
                "beta": self.clients[0].beta_vib,
                "gate_lambda": self.gate_lambda,
                "mask_threshold": self.mask_threshold,
                "coordinate_permutation": self.coordinate_permutation_mode,
                "gate_learning_rate": self.gate_learning_rate,
                "latent_learning_rate": self.latent_learning_rate,
                "logvar_learning_rate": self.logvar_learning_rate,
                "sgd_momentum": self.sgd_momentum,
                "gate_steps": self.gate_steps,
                "benefit_estimator": self.benefit_estimator,
                "utility_audit_rounds": sorted(self.utility_audit_rounds),
                "utility_audit_max_batches": self.utility_audit_max_batches,
                "proto_min_samples": self.proto_min_samples,
                "proto_min_clients": self.proto_min_clients,
                "proto_momentum": self.proto_momentum,
                "gate_init": self.gate_init,
                "logvar_init": self.logvar_init,
                "pa_warmup_rounds": self.pa_warmup_rounds,
                "pa_anneal_rounds": self.pa_anneal_rounds,
                "gate_warmup_rounds": self.gate_warmup_rounds,
                "gate_anneal_rounds": self.gate_anneal_rounds,
                "mask_warmup_rounds": self.mask_warmup_rounds,
                "mask_anneal_rounds": self.mask_anneal_rounds,
                "schedule_clock": self.schedule_clock,
                "gate_optimizer": "Adam",
                "mask_threshold_schedule": "independent_three_stage",
            },
            "selected_checkpoint_schedule_progress": self.schedule_progress,
            "eval_rounds": self.rs_eval_rounds,
            "validation_weighted_accuracy": self.rs_val_weighted_acc,
            "validation_macro_accuracy": self.rs_val_macro_acc,
            "best_val_round": self.best_val_round,
            "best_val_macro_accuracy": self.best_val_macro,
            "weighted_accuracy": self.rs_test_acc,
            "macro_accuracy": self.rs_macro_acc,
            "p10_accuracy": self.rs_p10_acc,
            "std_accuracy": self.rs_std_acc,
            "ece": self.rs_ece,
            "macro_f1": self.rs_macro_f1,
            "nll": self.rs_nll,
            "device_groups": self.rs_device_groups,
            "prototype_alignment_error": self.rs_alignment_error,
            "semantic_separation_ratio": self.rs_semantic_separation,
            "prototype_same_class_cosine": self.rs_same_class_proto_cosine,
            "prototype_interclass_cosine": self.rs_interclass_proto_cosine,
            "prototype_cosine_margin": self.rs_proto_cosine_margin,
            "prototype_interclass_distance": self.rs_interclass_proto_distance,
            "train_loss": self.rs_train_loss,
            "active_dims": self.rs_active_dims,
            "training_diagnostics": self.rs_train_diagnostics,
            "selected_checkpoint_active_dims": (
                self.rs_active_dims[self.best_val_round - 1]
                if self.best_val_round and self.rs_active_dims
                else float(self.latent_dim)
            ),
            "round_time_seconds": self.Budget,
            "average_time_per_round_seconds": (
                float(np.mean(self.Budget)) if self.Budget else None
            ),
            "average_local_parameter_count": float(np.mean([
                sum(parameter.numel() for parameter in client.model.parameters())
                + client.gate_logit.numel()
                for client in self.clients
            ])),
            "communication": self.rs_comm,
            "cumulative_communication_bytes": self.cumulative_comm_bytes,
            "communication_summary": {
                "average_uplink_bytes_per_round": float(np.mean([
                    item["uplink_bytes"] for item in self.rs_comm
                ])) if self.rs_comm else 0.0,
                "average_downlink_bytes_per_round": float(np.mean([
                    item["downlink_bytes"] for item in self.rs_comm
                ])) if self.rs_comm else 0.0,
                "total_bytes": float(
                    self.cumulative_comm_bytes["total_bytes"]
                ),
            },
            "new_client": self.new_client_metrics,
        }
        path = os.path.join(result_dir, run_name + "_metrics.json")
        with open(path, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2, ensure_ascii=False)
        print("Diagnostic metrics: " + path)

    def save_diagnostics(self):
        result_dir = os.path.join("..", "results")
        os.makedirs(result_dir, exist_ok=True)
        run_name = (
            f"{self.dataset}_{self.algorithm}_{self.goal}_{self.times}"
        )
        path = os.path.join(result_dir, run_name + "_diagnostics.npz")
        def audit_matrix(key):
            if not self.rs_utility_audit:
                return np.empty((0, self.latent_dim), dtype=np.float32)
            return np.stack([item[key] for item in self.rs_utility_audit])

        np.savez_compressed(
            path,
            client_gates=np.stack([
                client._gate().detach().cpu().numpy()
                for client in self.clients
            ]),
            client_masks=np.stack([
                client.active_mask.detach().cpu().numpy()
                for client in self.clients
            ]),
            client_benefits=np.stack([
                client.normalized_benefit.detach().cpu().numpy()
                for client in self.clients
            ]),
            client_label_hist=np.stack([
                client.label_hist.detach().cpu().numpy()
                for client in self.clients
            ]),
            client_prototypes=np.stack([
                client.proto_mean.detach().cpu().numpy()
                for client in self.clients
            ]),
            coordinate_local_to_server=self.coordinate_permutations,
            coordinate_alignment_matrix=self.coordinate_alignment_matrix,
            coordinate_alignment_pair_counts=(
                self.coordinate_alignment_pair_counts
            ),
            global_prototypes=self.global_prototypes.detach().cpu().numpy(),
            support_history=np.asarray(self.rs_support),
            prototype_client_count_history=np.asarray(
                self.rs_proto_client_count
            ),
            client_gate_history=np.asarray(self.rs_client_gates),
            client_mask_history=np.asarray(self.rs_client_masks),
            client_benefit_history=np.asarray(self.rs_client_benefits),
            dimension_support_rate_history=np.asarray(
                self.rs_dimension_support_rate
            ),
            latent_parameter_norm_history=np.asarray(
                self.rs_latent_parameter_norm
            ),
            active_dims=np.asarray(self.rs_active_dims),
            classification_loss_history=np.asarray([
                item["classification_loss"]
                for item in self.rs_train_diagnostics
            ]),
            pa_vib_loss_history=np.asarray([
                item["pa_vib_loss"]
                for item in self.rs_train_diagnostics
            ]),
            gate_cost_history=np.asarray([
                item["gate_cost"]
                for item in self.rs_train_diagnostics
            ]),
            gate_mean_history=np.asarray([
                item["gate_mean"]
                for item in self.rs_train_diagnostics
            ]),
            gate_upload_mean_history=np.asarray([
                item["gate_upload_mean"]
                for item in self.rs_train_diagnostics
            ]),
            gate_std_history=np.asarray([
                item["gate_std"]
                for item in self.rs_train_diagnostics
            ]),
            gate_cross_client_std_history=np.asarray([
                item["gate_cross_client_std"]
                for item in self.rs_train_diagnostics
            ]),
            gate_min_history=np.asarray([
                item["gate_min"]
                for item in self.rs_train_diagnostics
            ]),
            gate_max_history=np.asarray([
                item["gate_max"]
                for item in self.rs_train_diagnostics
            ]),
            posterior_std_mean_history=np.asarray([
                item["posterior_std_mean"]
                for item in self.rs_train_diagnostics
            ]),
            schedule_strength_history=np.asarray([
                item["schedule_strength"]
                for item in self.rs_train_diagnostics
            ]),
            gate_schedule_strength_history=np.asarray([
                item["gate_schedule_strength"]
                for item in self.rs_train_diagnostics
            ]),
            mask_schedule_strength_history=np.asarray([
                item["mask_schedule_strength"]
                for item in self.rs_train_diagnostics
            ]),
            schedule_progress_history=np.asarray([
                item["schedule_progress"]
                for item in self.rs_train_diagnostics
            ]),
            effective_mask_threshold_history=np.asarray([
                item["effective_mask_threshold"]
                for item in self.rs_train_diagnostics
            ]),
            backbone_grad_norm_history=np.asarray([
                item["backbone_grad_norm"]
                for item in self.rs_train_diagnostics
            ]),
            latent_grad_norm_history=np.asarray([
                item["latent_grad_norm"]
                for item in self.rs_train_diagnostics
            ]),
            logvar_grad_norm_history=np.asarray([
                item["logvar_grad_norm"]
                for item in self.rs_train_diagnostics
            ]),
            gate_grad_norm_history=np.asarray([
                item["gate_grad_norm"]
                for item in self.rs_train_diagnostics
            ]),
            mask_flip_rate_history=np.asarray([
                item["mask_flip_rate"]
                for item in self.rs_train_diagnostics
            ]),
            benefit_cv_history=np.asarray([
                item["benefit_cv"]
                for item in self.rs_train_diagnostics
            ]),
            utility_audit_rounds=np.asarray([
                item["round"] for item in self.rs_utility_audit
            ], dtype=np.int64),
            utility_audit_client_ids=np.asarray([
                item["client_id"] for item in self.rs_utility_audit
            ], dtype=np.int64),
            utility_audit_budgets=np.asarray([
                item["budget"] for item in self.rs_utility_audit
            ], dtype=np.int64),
            utility_audit_sample_counts=np.asarray([
                item["sample_count"] for item in self.rs_utility_audit
            ], dtype=np.int64),
            utility_audit_forward_passes=np.asarray([
                item["forward_passes"] for item in self.rs_utility_audit
            ], dtype=np.int64),
            utility_audit_exact_deletion=audit_matrix("exact_deletion"),
            utility_audit_signed_first_order_ema=audit_matrix(
                "signed_first_order_ema"
            ),
            utility_audit_absolute_first_order=audit_matrix(
                "absolute_first_order"
            ),
            utility_audit_gate_magnitude=audit_matrix("gate_magnitude"),
            eval_rounds=np.asarray(self.rs_eval_rounds),
            validation_macro_accuracy=np.asarray(self.rs_val_macro_acc),
            best_val_round=np.asarray(self.best_val_round),
        )
        print("Mechanism diagnostics: " + path)

    def save_global_model(self):
        model_dir = os.path.join("models", self.dataset)
        os.makedirs(model_dir, exist_ok=True)
        file_name = (
            f"{self.algorithm}_{self.goal}_{self.times}_server.pt"
        )
        model_path = os.path.join(model_dir, file_name)
        torch.save({
            "model_state_dict": self.global_model.state_dict(),
            "global_prototypes": self.global_prototypes.detach().cpu(),
            "global_gate": self.global_gate.detach().cpu(),
            "best_val_round": self.best_val_round,
            "best_val_macro": self.best_val_macro,
            "seed": self.current_seed,
            "ablation": self.ablation,
            "training_revision": self.training_revision,
            "vib_configuration": {
                "prior": "class_conditional_unit_covariance",
                "prototype_payload": "sum_and_count",
                "gate_lambda": self.gate_lambda,
                "mask_threshold": self.mask_threshold,
                "gate_learning_rate": self.gate_learning_rate,
                "latent_learning_rate": self.latent_learning_rate,
                "logvar_learning_rate": self.logvar_learning_rate,
                "sgd_momentum": self.sgd_momentum,
                "gate_steps": self.gate_steps,
                "benefit_estimator": self.benefit_estimator,
                "utility_audit_rounds": sorted(self.utility_audit_rounds),
                "utility_audit_max_batches": self.utility_audit_max_batches,
                "proto_min_samples": self.proto_min_samples,
                "proto_min_clients": self.proto_min_clients,
                "proto_momentum": self.proto_momentum,
                "gate_init": self.gate_init,
                "logvar_init": self.logvar_init,
                "pa_warmup_rounds": self.pa_warmup_rounds,
                "pa_anneal_rounds": self.pa_anneal_rounds,
                "gate_warmup_rounds": self.gate_warmup_rounds,
                "gate_anneal_rounds": self.gate_anneal_rounds,
                "mask_warmup_rounds": self.mask_warmup_rounds,
                "mask_anneal_rounds": self.mask_anneal_rounds,
                "schedule_clock": self.schedule_clock,
                "schedule_progress": self.schedule_progress,
                "gate_optimizer": "Adam",
                "mask_threshold_schedule": "independent_three_stage",
            },
        }, model_path)
        print("Selected checkpoint: " + model_path)
