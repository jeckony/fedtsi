"""Canonical training entry for the methods evaluated in the FedTSI paper."""
import copy
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "system"))

import numpy as np
import torch
from flcore.servers.serveravg import FedAvg
from flcore.servers.serverlocal import Local
from flcore.servers.serverditto import Ditto
from flcore.servers.serverproto import FedProto
from flcore.servers.servergh import FedGH
from flcore.servers.serveradamaskvib import FedAdaMaskVIB
from flcore.trainmodel.models import BaseHeadSplit
from fedtsi.baselines.dispatch import ADAPTED_ALGORITHMS, construct_baseline
from fedtsi.model_factory import build_model
from fedtsi.options import build_parser
from fedtsi.validation import validate_args

SERVERS = {"FedAvg": FedAvg, "Local": Local, "Ditto": Ditto,
           "FedProto": FedProto, "FedGH": FedGH, "FedAdaMaskVIB": FedAdaMaskVIB}


def run(args):
    durations = []
    model_name = args.model
    for index in range(args.prev, args.times):
        seed = args.seed + index
        args.current_seed, args.current_run = seed, index
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"Running repetition {index}, seed {seed}")
        start = time.time()
        args.model = build_model(args, model_name)
        if hasattr(args.model, "capacity_report"):
            import json
            Path("capacity_report.json").write_text(json.dumps(args.model.capacity_report, indent=2) + "\n", encoding="utf-8")
        if args.algorithm in ADAPTED_ALGORITHMS:
            server = construct_baseline(args, index)
        else:
            if args.algorithm not in SERVERS:
                raise ValueError(f"Unsupported paper algorithm: {args.algorithm}")
            if args.algorithm == "FedAdaMaskVIB" and not hasattr(args.model, "forward_vib"):
                raise ValueError("FedAdaMaskVIB requires an AdaMaskVIB model with explicit latent coordinates.")
            if args.algorithm in {"FedAvg", "FedProto", "FedGH"}:
                args.head = copy.deepcopy(args.model.fc)
                args.model.fc = torch.nn.Identity()
                args.model = BaseHeadSplit(args.model, args.head)
            server = SERVERS[args.algorithm](args, index)
        if getattr(args, "paper_arch_manifest", None) and not args.paper_protocol:
            from fedtsi.architectures import record_legacy_selections
            record_legacy_selections(server)
        server.train()
        durations.append(time.time() - start)
    print(f"Average time cost: {np.average(durations):.2f}s.")
    if not args.paper_protocol and args.algorithm != "FedAdaMaskVIB":
        from utils.result_utils import average_data
        average_data(dataset=args.dataset, algorithm=args.algorithm, goal=args.goal, times=args.times)
    print("All done!")


def main(argv=None):
    # Preserve the original relative output paths for system/main.py callers.
    os.chdir(os.environ.get("FEDTSI_WORK_DIR", str(ROOT / "system")))
    parser = build_parser()
    args = validate_args(parser.parse_args(argv), parser)
    if args.data_root:
        os.environ["FEDVIB_DATA_ROOT"] = os.path.abspath(args.data_root)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU for the legacy entry.")
        args.device = "cpu"
    for key, value in vars(args).items():
        print(f"{key} = {value}")
    run(args)


if __name__ == "__main__":
    main()
