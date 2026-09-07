"""Reuse existing algorithms with the Table II architecture manifest."""

from __future__ import annotations

import copy
from contextlib import nullcontext

import torch

from fedtsi.baselines.prototype import Table3FedTopo
from fedtsi.runners.factory import build_args as common_build_args
from flcore.servers.serveradamaskvib import FedAdaMaskVIB
from flcore.trainmodel.models import BaseHeadSplit


class NoAggregationTiming:
    """Table II measures accuracy/payload; no Table III timing instrumentation."""

    def measure(self, component):
        return nullcontext()

    def finalize_round(self, round_idx):
        pass


class MixedBackboneFedTopo(Table3FedTopo):
    def set_clients(self, client_type):
        # Server.set_clients builds each architecture, but its split-head list
        # does not include FedTopo. Split BEFORE Client constructs its optimizer.
        def make_client(args, *positional, **keywords):
            local_args = copy.copy(args)
            if not isinstance(args.model, BaseHeadSplit):
                backbone = copy.deepcopy(args.model)
                head = backbone.fc
                backbone.fc = torch.nn.Identity()
                local_args.model = BaseHeadSplit(backbone, head)
            return client_type(local_args, *positional, **keywords)

        super().set_clients(make_client)


def build_args(protocol, method, data_root, arch_manifest, work_dir, device="cuda"):
    # Reuse the repository's explicit optimizer / PA-VIB / warm-up settings.
    # The protocol passed here is configs/protocols/heterogeneity_legacy.json, never configs/protocols/efficiency_legacy.json.
    args = common_build_args(protocol, method, 0, data_root, device)
    args.paper_table = "heterogeneity"
    args.paper_partition = "practical"
    args.paper_arch_manifest = str(arch_manifest.resolve())
    args.goal = f"table2_heterogeneous_{method['key']}_seed0"
    args.save_folder_name = str((work_dir / "state").resolve())
    args.baseline_head_learning_rate = 0.01
    return args


def construct_server(args, method):
    if method["key"] == "fedtopo":
        return MixedBackboneFedTopo(args, 0, NoAggregationTiming())
    return FedAdaMaskVIB(args, 0)
