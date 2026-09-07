"""Table III adapters for baselines absent from the frozen local core.

The adapters use the repository's common data/model/checkpoint protocol while
following the authors' published equations and public reference code:

* FedTGP: https://github.com/TsingZ0/FedTGP (Apache-2.0)
* TinyProto: https://github.com/regulationLee/TinyProto (Apache-2.0)
* FedTopo: https://github.com/Zhaoyang-Ma/FedTopo

They intentionally live outside ``system/flcore`` so the manuscript method
implementation remains untouched.
"""

from __future__ import annotations

import copy
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_ROOT = REPO_ROOT / "system"
if str(SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_ROOT))

from flcore.clients.clientbase import Client  # noqa: E402
from flcore.clients.clientproto import clientProto  # noqa: E402
from flcore.servers.serverbase import Server  # noqa: E402
from fedtsi.evaluation.timing import AggregationTimer  # noqa: E402


def _prototype_bytes(prototypes: Dict[int, torch.Tensor], dimensions: int) -> int:
    # float32 coordinates + int32 class id + int32 vector length.
    return len(prototypes) * (4 * int(dimensions) + 8)


class TrainableGlobalPrototypes(nn.Module):
    """The trainable prototype generator used by the FedTGP reference code."""

    def __init__(self, num_classes: int, feature_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, feature_dim)
        self.middle = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
        )
        self.fc = nn.Linear(feature_dim, feature_dim)

    def forward(self, class_id):
        return self.fc(self.middle(self.embedding(class_id)))


class Table3FedTGPClient(clientProto):
    """FedTGP client that uploads prototypes from the updated local model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.numeric_rollback_count = 0

    def train(self):
        # FedTGP's reference client creates a fresh plain-SGD optimizer in each
        # communication round. Reusing the repository-wide momentum optimizer
        # causes momentum to accumulate through the lambda=10 prototype MSE and
        # eventually makes CIFAR-100 representations overflow.
        model_before = copy.deepcopy(self.model.state_dict())
        trainloader = self.load_train_data()
        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.learning_rate
        )
        self.model.train()
        start = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)
        for _ in range(max_local_epochs):
            for x, y in trainloader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))
                representation = self.model.base(x)
                logits = self.model.head(representation)
                loss = self.loss(logits, y)
                if self.global_protos:
                    target = copy.deepcopy(representation.detach())
                    for row, label_tensor in enumerate(y):
                        label = int(label_tensor.item())
                        if (
                            label in self.global_protos
                            and torch.is_tensor(self.global_protos[label])
                        ):
                            target[row] = self.global_protos[label].data
                    loss = loss + self.loss_mse(
                        target, representation
                    ) * self.lamda
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.collect_protos()
        model_finite = all(
            torch.isfinite(parameter).all()
            for parameter in self.model.parameters()
        )
        prototypes_finite = all(
            torch.isfinite(prototype).all()
            for prototype in self.protos.values()
        )
        if not (model_finite and prototypes_finite):
            # A non-finite local update must not poison the next server round.
            # Restore the exact pre-update state and recollect finite prototypes;
            # finite updates follow the original FedTGP path unchanged.
            self.model.load_state_dict(model_before)
            self.collect_protos()
            if not all(
                torch.isfinite(prototype).all()
                for prototype in self.protos.values()
            ):
                raise RuntimeError(
                    f"FedTGP client {self.id} could not recover finite prototypes "
                    "after restoring its pre-update state."
                )
            self.numeric_rollback_count += 1
            print(
                f"[NUMERIC-ROLLBACK] FedTGP client {self.id} restored its "
                "pre-update model after a non-finite local update."
            )
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start



def _cluster_prototypes(
    local_prototypes: Iterable[Dict[int, torch.Tensor]],
) -> Dict[int, torch.Tensor]:
    grouped: Dict[int, List[torch.Tensor]] = defaultdict(list)
    for item in local_prototypes:
        for label, prototype in item.items():
            grouped[int(label)].append(prototype)
    return {
        label: torch.stack(values).mean(dim=0).detach()
        for label, values in grouped.items()
    }


def _adaptive_margin(
    clustered: Dict[int, torch.Tensor],
    num_classes: int,
    threshold: float,
    device: str,
) -> float:
    gap = torch.full((num_classes,), 1e9, device=device)
    labels = sorted(clustered)
    if len(labels) < 2:
        # Match the FedTGP reference implementation's single-class edge case.
        # With no inter-class pair its max_gap remains 1e9, so the published
        # code clips the margin to margin_threshold.
        return float(threshold)
    for label in labels:
        if not torch.isfinite(clustered[label]).all():
            raise RuntimeError(
                f"FedTGP received a non-finite prototype for class {label}."
            )
    for left_pos, left in enumerate(labels):
        for right in labels[left_pos + 1:]:
            distance = torch.norm(clustered[left] - clustered[right], p=2)
            if not torch.isfinite(distance):
                raise RuntimeError(
                    "FedTGP produced a non-finite prototype distance between "
                    f"classes {left} and {right}."
                )
            gap[left] = torch.minimum(gap[left], distance)
            gap[right] = torch.minimum(gap[right], distance)
    finite = gap < 1e8
    if not finite.any():
        raise RuntimeError("FedTGP could not compute any finite class margin.")
    gap[~finite] = gap[finite].min()
    return min(float(gap.max().item()), float(threshold))


class Table3FedTGP(Server):
    """FedTGP under the repository's fixed 200-round paper protocol."""

    def __init__(self, args, times: int, timer: AggregationTimer):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(Table3FedTGPClient)
        self.Budget = []
        self.timer = timer
        self.feature_dim = int(args.vib_latent_dim)
        self.server_epochs = int(args.server_epochs)
        self.margin_threshold = float(args.margin_threshold)
        self.global_protos: Dict[int, torch.Tensor] = {}
        self.tgp = TrainableGlobalPrototypes(
            self.num_classes, self.feature_dim
        ).to(self.device)
        self.tgp_optimizer = torch.optim.SGD(
            self.tgp.parameters(), lr=args.local_learning_rate
        )
        self.server_loss = nn.CrossEntropyLoss()
        self.server_update_rollback_rounds: List[int] = []

    def paper_extra_checkpoint_state(self):
        return {
            "tgp": copy.deepcopy(self.tgp.state_dict()),
            "global_protos": copy.deepcopy(self.global_protos),
        }

    def paper_load_extra_checkpoint_state(self, state):
        self.tgp.load_state_dict(state["tgp"])
        self.global_protos = copy.deepcopy(state["global_protos"])
        for client in self.clients:
            client.set_protos(self.global_protos)

    def _rollback_server_update(self, model_state, optimizer_state, round_idx, reason):
        self.tgp.load_state_dict(model_state)
        self.tgp_optimizer.load_state_dict(optimizer_state)
        self.tgp_optimizer.zero_grad(set_to_none=True)
        if round_idx is not None:
            self.server_update_rollback_rounds.append(int(round_idx))
        print(
            "[NUMERIC-ROLLBACK] FedTGP retained the previous finite server "
            f"state at round {round_idx}: {reason}."
        )

    def _receive_and_update(self, round_idx=None) -> None:
        local = [client.protos for client in self.selected_clients if client.protos]
        uploaded = [
            (prototype.detach(), int(label))
            for protos in local
            for label, prototype in protos.items()
        ]
        if not uploaded:
            raise RuntimeError("FedTGP received no client prototypes.")

        clustered = _cluster_prototypes(local)
        margin = _adaptive_margin(
            clustered,
            self.num_classes,
            self.margin_threshold,
            self.device,
        )

        loader = DataLoader(
            uploaded,
            batch_size=self.batch_size,
            drop_last=False,
            shuffle=True,
        )
        model_before = copy.deepcopy(self.tgp.state_dict())
        optimizer_before = copy.deepcopy(self.tgp_optimizer.state_dict())
        self.tgp.train()
        for _ in range(self.server_epochs):
            for prototypes, targets in loader:
                prototypes = prototypes.to(self.device)
                targets = targets.to(self.device, dtype=torch.long)
                generated = self.tgp(
                    torch.arange(self.num_classes, device=self.device)
                )
                distances = torch.cdist(prototypes, generated, p=2)
                distances = distances + F.one_hot(
                    targets, self.num_classes
                ) * margin
                loss = self.server_loss(-distances, targets)
                if not torch.isfinite(loss):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite server loss",
                    )
                    return
                self.tgp_optimizer.zero_grad()
                loss.backward()
                if any(
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                    for parameter in self.tgp.parameters()
                ):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite server gradient",
                    )
                    return
                self.tgp_optimizer.step()
                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in self.tgp.parameters()
                ):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite server parameter",
                    )
                    return
        self.tgp.eval()
        with torch.no_grad():
            generated = self.tgp(
                torch.arange(self.num_classes, device=self.device)
            )
        if not torch.isfinite(generated).all():
            self._rollback_server_update(
                model_before, optimizer_before, round_idx,
                "non-finite generated global prototype",
            )
            return
        self.global_protos = {
            label: generated[label].detach().clone()
            for label in range(self.num_classes)
        }

    def train(self):
        self.paper_evaluate_validation(0, allow_checkpoint=False)
        for round_idx in range(1, self.global_rounds + 1):
            start = time.time()
            self.selected_clients = self.select_clients()
            for client in self.selected_clients:
                client.set_protos(self.global_protos)
                client.train()
            with self.timer.measure("receive_protos_and_train_tgp"):
                self._receive_and_update(round_idx=round_idx)
            self.timer.finalize_round(round_idx)
            for client in self.clients:
                client.set_protos(self.global_protos)
            uplink = sum(
                _prototype_bytes(client.protos, self.feature_dim)
                for client in self.selected_clients
            )
            downlink = (
                _prototype_bytes(self.global_protos, self.feature_dim)
                * len(self.selected_clients)
            )
            self.paper_record_communication(uplink, downlink)
            self.Budget.append(time.time() - start)
            self.paper_evaluate_validation(round_idx)
        self.paper_finalize()


def build_cps_masks(
    num_classes: int,
    feature_dim: int,
    active_dim: int,
    seed: int,
    pool_size: int = 4096,
) -> torch.Tensor:
    """Build fixed class masks with greedy max-min Hamming separation."""

    if not 0 < active_dim <= feature_dim:
        raise ValueError("CPS active dimension must lie in [1, feature_dim].")
    if num_classes < 1:
        raise ValueError("CPS requires at least one class.")
    rng = np.random.default_rng(seed)
    candidates = np.zeros((max(pool_size, num_classes), feature_dim), dtype=np.uint8)
    for row in candidates:
        row[rng.choice(feature_dim, active_dim, replace=False)] = 1
    candidates = np.unique(candidates, axis=0)
    if len(candidates) < num_classes:
        raise RuntimeError("CPS candidate pool did not contain enough unique masks.")

    chosen = [0]
    available = np.ones(len(candidates), dtype=bool)
    available[0] = False
    min_distance = np.full(len(candidates), feature_dim + 1, dtype=np.int16)
    for _ in range(1, num_classes):
        distance = np.count_nonzero(
            candidates != candidates[chosen[-1]], axis=1
        )
        min_distance = np.minimum(min_distance, distance)
        scores = np.where(available, min_distance, -1)
        next_index = int(np.argmax(scores))
        if scores[next_index] < 0:
            raise RuntimeError("CPS mask selection exhausted the candidate pool.")
        chosen.append(next_index)
        available[next_index] = False
    return torch.from_numpy(candidates[chosen].astype(np.float32))


class TinyProtoFTClient(clientProto):
    """FedTGP client with fixed class-wise prototype masks and APS scaling."""

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.cps_masks = args.cps_masks.to(self.device)
        self.proto_counts: Dict[int, int] = {}

    def train(self):
        loader = self.load_train_data(drop_last=False)
        self.model.train()
        start = time.time()
        collected: Dict[int, List[torch.Tensor]] = defaultdict(list)
        counts: Dict[int, int] = defaultdict(int)
        for _ in range(self.local_epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                representation = self.model.base(x)
                logits = self.model.head(representation)
                loss = self.loss(logits, y)
                if self.global_protos:
                    regularizer = torch.zeros((), device=self.device)
                    valid = 0
                    for row, label_tensor in enumerate(y):
                        label = int(label_tensor.item())
                        if label not in self.global_protos:
                            continue
                        mask = self.cps_masks[label].bool()
                        target = self.global_protos[label].to(self.device)
                        regularizer = regularizer + F.mse_loss(
                            representation[row, mask], target[mask]
                        )
                        valid += 1
                    if valid:
                        loss = loss + self.lamda * regularizer / valid
                for row, label_tensor in enumerate(y):
                    label = int(label_tensor.item())
                    collected[label].append(representation[row].detach())
                    counts[label] += 1
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        # Counts must represent local samples rather than sample-epochs.
        divisor = max(self.local_epochs, 1)
        self.proto_counts = {
            label: int(value // divisor) for label, value in counts.items()
        }
        self.protos = {
            label: torch.stack(values).mean(dim=0).detach()
            for label, values in collected.items()
        }
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start

    def paper_forward(self, x):
        representation = self.model.base(x)
        if not self.global_protos:
            return self.model.head(representation)
        distances = torch.full(
            (representation.shape[0], self.num_classes),
            1e12,
            device=self.device,
        )
        for label, prototype in self.global_protos.items():
            mask = self.cps_masks[int(label)].bool()
            distances[:, int(label)] = torch.mean(
                (representation[:, mask] - prototype.to(self.device)[mask]) ** 2,
                dim=1,
            )
        return -distances


class Table3TinyProtoFT(Table3FedTGP):
    """TinyProto CPS+APS integrated into the FedTGP server."""

    def __init__(self, args, times: int, timer: AggregationTimer):
        Server.__init__(self, args, times)
        self.set_slow_clients()
        self.set_clients(TinyProtoFTClient)
        self.Budget = []
        self.timer = timer
        self.feature_dim = int(args.vib_latent_dim)
        self.cps_dimension = int(args.cps_dimension)
        self.cps_masks = args.cps_masks.to(self.device)
        self.aps_scale = float(args.aps_scale)
        self.server_epochs = int(args.server_epochs)
        self.margin_threshold = float(args.margin_threshold)
        self.global_protos: Dict[int, torch.Tensor] = {}
        self.tgp = TrainableGlobalPrototypes(
            self.num_classes, self.feature_dim
        ).to(self.device)
        self.tgp_optimizer = torch.optim.SGD(
            self.tgp.parameters(), lr=args.local_learning_rate
        )
        self.server_loss = nn.CrossEntropyLoss()
        self.server_update_rollback_rounds: List[int] = []

    def _receive_and_update(self, round_idx=None) -> None:
        uploaded: List[Tuple[torch.Tensor, int]] = []
        sparse_local: List[Dict[int, torch.Tensor]] = []
        for client in self.selected_clients:
            client_sparse: Dict[int, torch.Tensor] = {}
            for label, prototype in client.protos.items():
                mask = self.cps_masks[int(label)]
                scaled = (
                    prototype.detach()
                    * mask
                    * float(client.proto_counts[int(label)])
                )
                uploaded.append((scaled, int(label)))
                client_sparse[int(label)] = scaled
            sparse_local.append(client_sparse)
        if not uploaded:
            raise RuntimeError("TinyProto-FT received no compressed prototypes.")
        margin = _adaptive_margin(
            _cluster_prototypes(sparse_local),
            self.num_classes,
            self.margin_threshold,
            self.device,
        )
        loader = DataLoader(
            uploaded,
            batch_size=self.batch_size,
            drop_last=False,
            shuffle=True,
        )
        model_before = copy.deepcopy(self.tgp.state_dict())
        optimizer_before = copy.deepcopy(self.tgp_optimizer.state_dict())
        self.tgp.train()
        for _ in range(self.server_epochs):
            for prototypes, targets in loader:
                prototypes = prototypes.to(self.device)
                targets = targets.to(self.device, dtype=torch.long)
                generated = self.tgp(
                    torch.arange(self.num_classes, device=self.device)
                )
                masks = self.cps_masks[targets]
                diff = prototypes[:, None, :] - generated[None, :, :]
                distances = torch.sqrt(
                    torch.clamp(
                        ((diff ** 2) * masks[:, None, :]).sum(dim=2),
                        min=1e-12,
                    )
                )
                distances = distances + F.one_hot(
                    targets, self.num_classes
                ) * margin
                loss = self.server_loss(-distances, targets)
                if not torch.isfinite(loss):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite TinyProto-FT server loss",
                    )
                    return
                self.tgp_optimizer.zero_grad()
                loss.backward()
                if any(
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                    for parameter in self.tgp.parameters()
                ):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite TinyProto-FT server gradient",
                    )
                    return
                self.tgp_optimizer.step()
                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in self.tgp.parameters()
                ):
                    self._rollback_server_update(
                        model_before, optimizer_before, round_idx,
                        "non-finite TinyProto-FT server parameter",
                    )
                    return
        self.tgp.eval()
        with torch.no_grad():
            generated = self.tgp(
                torch.arange(self.num_classes, device=self.device)
            )
            generated = generated * self.cps_masks * self.aps_scale
        if not torch.isfinite(generated).all():
            self._rollback_server_update(
                model_before, optimizer_before, round_idx,
                "non-finite TinyProto-FT global prototype",
            )
            return
        self.global_protos = {
            label: generated[label].detach().clone()
            for label in range(self.num_classes)
        }

    def train(self):
        self.paper_evaluate_validation(0, allow_checkpoint=False)
        for round_idx in range(1, self.global_rounds + 1):
            start = time.time()
            self.selected_clients = self.select_clients()
            for client in self.selected_clients:
                client.set_protos(self.global_protos)
                client.train()
            with self.timer.measure("receive_sparse_protos_and_train_tgp"):
                self._receive_and_update(round_idx=round_idx)
            self.timer.finalize_round(round_idx)
            for client in self.clients:
                client.set_protos(self.global_protos)
            uplink = sum(
                _prototype_bytes(client.protos, self.cps_dimension)
                for client in self.selected_clients
            )
            downlink = (
                _prototype_bytes(self.global_protos, self.cps_dimension)
                * len(self.selected_clients)
            )
            self.paper_record_communication(uplink, downlink)
            self.Budget.append(time.time() - start)
            self.paper_evaluate_validation(round_idx)
        self.paper_finalize()


def topology_aware_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    relation: torch.Tensor,
    confidence: torch.Tensor,
    local_class_mask: torch.Tensor,
    scale: float,
    topk: int,
) -> torch.Tensor:
    guidance = relation[targets] * confidence[targets]
    valid = local_class_mask.view(1, -1).expand_as(guidance).clone()
    valid.scatter_(1, targets.view(-1, 1), 0.0)
    guidance = guidance * valid
    if 0 < topk < guidance.shape[1]:
        indices = torch.topk(guidance, k=topk, dim=1).indices
        mask = torch.zeros_like(guidance)
        mask.scatter_(1, indices, 1.0)
        guidance = guidance * mask
    return F.cross_entropy(logits + float(scale) * guidance, targets)


class Table3FedTopoClient(Client):
    """In-memory adaptation of the official FedTopo client equations."""

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.topology_lambda = float(args.topology_lambda)
        self.topology_scale = float(args.topology_scale)
        self.topology_topk = int(args.topology_topk)
        self.topology_warmup_rounds = int(args.topology_warmup_rounds)
        self.global_relation = None
        self.global_confidence = None
        self.local_relation = None
        self.local_class_counts = None

    def set_topology(self, relation, confidence):
        self.global_relation = relation
        self.global_confidence = confidence

    def train(self):
        loader = self.load_train_data(drop_last=False)
        self.model.train()
        start = time.time()
        counts = torch.zeros(self.num_classes, device=self.device)
        collected: Dict[int, List[torch.Tensor]] = defaultdict(list)
        # Count the actual local samples once, independent of local epochs.
        for _, y in loader:
            counts += torch.bincount(y.to(self.device), minlength=self.num_classes)
        local_mask = (counts > 0).float()
        for _ in range(self.local_epochs):
            for x, y in loader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)
                representation = self.model.base(x)
                logits = self.model.head(representation)
                loss_ce = self.loss(logits, y)
                loss = loss_ce
                if (
                    self.global_relation is not None
                    and self.global_confidence is not None
                    and self.train_time_cost["num_rounds"] >= self.topology_warmup_rounds
                ):
                    auxiliary = topology_aware_ce(
                        logits,
                        y,
                        self.global_relation.to(self.device),
                        self.global_confidence.to(self.device),
                        local_mask,
                        self.topology_scale,
                        self.topology_topk,
                    )
                    loss = loss_ce + self.topology_lambda * auxiliary
                for row, label_tensor in enumerate(y):
                    collected[int(label_tensor.item())].append(
                        representation[row].detach()
                    )
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        prototypes = {
            label: torch.stack(values).mean(dim=0)
            for label, values in collected.items()
        }
        feature_dim = next(iter(prototypes.values())).numel()
        matrix = torch.zeros(
            self.num_classes, feature_dim, device=self.device
        )
        for label, prototype in prototypes.items():
            matrix[label] = prototype
        normalized = F.normalize(matrix, p=2, dim=1)
        relation = (1.0 + normalized @ normalized.T) / 2.0
        pair_mask = local_mask[:, None] * local_mask[None, :]
        relation = relation * pair_mask
        eye = torch.eye(self.num_classes, device=self.device)
        self.local_relation = relation * (1.0 - eye) + eye * local_mask[:, None]
        self.local_class_counts = counts
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start


class Table3FedTopo(Server):
    """FedTopo reliability-aware relation aggregation under the common protocol."""

    def __init__(self, args, times: int, timer: AggregationTimer):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(Table3FedTopoClient)
        self.Budget = []
        self.timer = timer
        self.relation_ema = float(args.relation_ema)
        self.global_relation = torch.eye(self.num_classes, device=self.device)
        self.global_confidence = torch.zeros(
            self.num_classes, self.num_classes, device=self.device
        )

    def paper_extra_checkpoint_state(self):
        return {
            "global_relation": self.global_relation.detach().clone(),
            "global_confidence": self.global_confidence.detach().clone(),
        }

    def paper_load_extra_checkpoint_state(self, state):
        self.global_relation = state["global_relation"].to(self.device)
        self.global_confidence = state["global_confidence"].to(self.device)

    def _aggregate_relations(self) -> None:
        weighted = torch.zeros_like(self.global_relation)
        support = torch.zeros_like(self.global_relation)
        eps = 1e-12
        for client in self.selected_clients:
            counts = client.local_class_counts.float()
            left = counts[:, None]
            right = counts[None, :]
            present = ((left > 0) & (right > 0)).float()
            weights = (left * right) / (left + right + eps) * present
            weighted += client.local_relation * weights
            support += weights
        observed = support > 0
        new_relation = torch.where(
            observed, weighted / (support + eps), torch.zeros_like(weighted)
        )
        smoothed = (
            self.relation_ema * self.global_relation
            + (1.0 - self.relation_ema) * new_relation
        )
        self.global_relation = torch.where(
            observed, smoothed, self.global_relation
        )
        eye = torch.eye(self.num_classes, device=self.device)
        self.global_relation = self.global_relation * (1.0 - eye) + eye
        maximum = support.max()
        self.global_confidence = (
            support / (maximum + eps)
            if maximum > 0
            else torch.zeros_like(support)
        )

    def train(self):
        self.paper_evaluate_validation(0, allow_checkpoint=False)
        matrix_bytes = self.num_classes * self.num_classes * 4
        count_bytes = self.num_classes * 4
        for round_idx in range(1, self.global_rounds + 1):
            start = time.time()
            self.selected_clients = self.select_clients()
            for client in self.selected_clients:
                client.set_topology(
                    self.global_relation, self.global_confidence
                )
                client.train()
            with self.timer.measure("aggregate_relation_topology"):
                self._aggregate_relations()
            self.timer.finalize_round(round_idx)
            self.paper_record_communication(
                uplink_bytes=(matrix_bytes + count_bytes) * len(self.selected_clients),
                downlink_bytes=2 * matrix_bytes * len(self.selected_clients),
            )
            self.Budget.append(time.time() - start)
            self.paper_evaluate_validation(round_idx)
        self.paper_finalize()
