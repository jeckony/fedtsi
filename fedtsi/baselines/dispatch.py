"""Use the shared baseline implementations through the ordinary training entry."""
import copy

import torch

from fedtsi.baselines.prototype import Table3FedTGP, Table3FedTopo, Table3TinyProtoFT, build_cps_masks
from fedtsi.evaluation.timing import NullAggregationTimer
from flcore.trainmodel.models import BaseHeadSplit

ADAPTED_ALGORITHMS = {"FedTGP", "TinyProto-FT", "FedTopo"}


class SplitMixedClients:
    """Split each manifest-built model before the client builds its optimizer."""

    def set_clients(self, client_type):
        def make_client(args, *positional, **keywords):
            local_args = copy.copy(args)
            if not isinstance(args.model, BaseHeadSplit):
                backbone = copy.deepcopy(args.model)
                head = backbone.fc
                backbone.fc = torch.nn.Identity()
                local_args.model = BaseHeadSplit(backbone, head)
            return client_type(local_args, *positional, **keywords)
        super().set_clients(make_client)


class MixedFedTGP(SplitMixedClients, Table3FedTGP):
    pass


class MixedTinyProtoFT(SplitMixedClients, Table3TinyProtoFT):
    pass


class MixedFedTopo(SplitMixedClients, Table3FedTopo):
    pass


def construct_baseline(args, run_index):
    if args.algorithm not in ADAPTED_ALGORITHMS:
        raise ValueError(f"Not an adapted baseline: {args.algorithm}")
    if not isinstance(args.model, BaseHeadSplit):
        head = copy.deepcopy(args.model.fc)
        args.model.fc = torch.nn.Identity()
        args.model = BaseHeadSplit(args.model, head)
    args.topology_lambda = args.lamda
    if args.algorithm == "TinyProto-FT":
        args.cps_masks = build_cps_masks(args.num_classes, args.vib_latent_dim,
                                        args.cps_dimension, args.cps_mask_seed)
    classes = {"FedTGP": Table3FedTGP, "TinyProto-FT": Table3TinyProtoFT, "FedTopo": Table3FedTopo}
    if getattr(args, "paper_arch_manifest", None):
        classes = {"FedTGP": MixedFedTGP, "TinyProto-FT": MixedTinyProtoFT, "FedTopo": MixedFedTopo}
    return classes[args.algorithm](args, run_index, NullAggregationTimer())
