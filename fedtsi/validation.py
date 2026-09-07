"""Shared numerical and paper-protocol argument checks."""
import numpy as np


def validate_args(args, parser):
    if args.vib_gate_lambda is None:
        args.vib_gate_lambda = (
            args.vib_comm_lambda
            if args.vib_comm_lambda is not None
            else 0.01
        )
    if not 0.0 < args.vib_gate_init < 1.0:
        parser.error("--vib_gate_init must lie strictly between 0 and 1.")
    if not 0.0 <= args.baseline_sgd_momentum < 1.0:
        parser.error("--baseline_sgd_momentum must lie in [0, 1).")
    if args.baseline_weight_decay < 0.0 or args.vib_weight_decay < 0.0:
        parser.error("Weight decay must be non-negative.")
    if (
        args.baseline_head_learning_rate is not None
        and args.baseline_head_learning_rate <= 0.0
    ):
        parser.error("--baseline_head_learning_rate must be positive.")
    if args.vib_gate_lambda < 0.0 or args.vib_mask_threshold < 0.0:
        parser.error("VIB gate regularization and mask threshold must be non-negative.")
    if (
        args.vib_latent_learning_rate <= 0.0
        or args.vib_logvar_learning_rate <= 0.0
        or args.vib_gate_learning_rate <= 0.0
    ):
        parser.error("FedAdaMaskVIB learning rates must be positive.")
    if not 0.0 <= args.vib_sgd_momentum < 1.0:
        parser.error("--vib_sgd_momentum must lie in [0, 1).")
    if args.vib_gate_steps < 1:
        parser.error("--vib_gate_steps must be at least 1.")
    if args.vib_utility_audit_max_batches < 0:
        parser.error("--vib_utility_audit_max_batches must be non-negative.")
    try:
        utility_audit_rounds = {
            int(value.strip())
            for value in args.vib_utility_audit_rounds.split(",")
            if value.strip()
        }
    except ValueError:
        parser.error("--vib_utility_audit_rounds must be comma-separated integers.")
    if any(value < 1 or value > args.global_rounds for value in utility_audit_rounds):
        parser.error(
            "--vib_utility_audit_rounds entries must lie within the training horizon."
        )
    if args.vib_proto_min_samples < 0.0 or args.vib_proto_min_clients < 1:
        parser.error("Prototype support thresholds must be non-negative/positive.")
    if not 0.0 <= args.vib_proto_momentum < 1.0:
        parser.error("--vib_proto_momentum must lie in [0, 1).")
    schedule_lengths = (
        args.vib_pa_warmup_rounds,
        args.vib_pa_anneal_rounds,
        args.vib_gate_warmup_rounds,
        args.vib_gate_anneal_rounds,
        args.vib_mask_warmup_rounds,
        args.vib_mask_anneal_rounds,
    )
    if any(value < 0 for value in schedule_lengths):
        parser.error("All schedule lengths must be non-negative.")
    if args.paper_protocol and args.auto_break:
        parser.error("--paper_protocol forbids early stopping (--auto_break).")
    if not 0.0 <= args.paper_offline_fraction <= 1.0:
        parser.error("--paper_offline_fraction must lie in [0, 1].")
    if args.paper_offline_start_round < 1 or args.paper_offline_rounds < 0:
        parser.error("Paper offline rounds/start must be non-negative/positive.")
    if args.paper_offline_rounds and not args.paper_protocol:
        parser.error("Cache/offline stress options require --paper_protocol.")
    if args.paper_cache_mode != "cached_sparse" and args.algorithm != "FedAdaMaskVIB":
        parser.error("Non-default cache modes are specific to FedAdaMaskVIB.")
    if (
        args.vib_coordinate_permutation != "identity"
        and args.algorithm != "FedAdaMaskVIB"
    ):
        parser.error("Coordinate permutations are specific to FedAdaMaskVIB.")
    if args.paper_arch_manifest and args.dataset.lower() not in {
        "cifar100", "cifar-100"
    } and "cifar100" not in args.dataset.lower():
        parser.error("--paper_arch_manifest is currently defined for CIFAR-100 only.")
    if args.paper_protocol:
        if args.global_rounds != 200:
            parser.error("The paper protocol requires exactly 200 communication rounds.")
        if args.batch_size != 64:
            parser.error("The paper protocol requires --batch_size 64.")
        expected_local_epochs = 1 if args.paper_partition == "natural" else 2
        if args.local_epochs != expected_local_epochs:
            parser.error(
                "The paper protocol requires 1 local epoch for natural WISDM "
                "and 2 local epochs for controlled CIFAR experiments."
            )
        if args.eval_gap != 1:
            parser.error("The paper protocol records every round and requires --eval_gap 1.")
        if args.random_join_ratio:
            parser.error("The paper protocol requires a fixed client participation ratio.")
        if any(value != 0.0 for value in (
            args.client_drop_rate,
            args.train_slow_rate,
            args.send_slow_rate,
        )) or args.time_select:
            parser.error(
                "Dropout/slow-client simulation is disabled in the fixed paper protocol."
            )
        if args.learning_rate_decay:
            parser.error("The fixed paper protocol disables learning-rate decay.")
        if args.paper_calibration_bins != 15 or args.vib_calibration_bins != 15:
            parser.error("The paper protocol requires 15-bin ECE.")
        if not np.isclose(args.baseline_sgd_momentum, 0.9):
            parser.error("The paper protocol requires baseline SGD momentum 0.9.")
        if not np.isclose(args.baseline_weight_decay, 5e-4):
            parser.error("The paper protocol requires baseline weight decay 5e-4.")
        if args.algorithm == "FedAdaMaskVIB":
            if args.vib_gate_steps != 1:
                parser.error("The paper fixes --vib_gate_steps to 1.")
            if args.vib_schedule_clock != "global":
                parser.error("Main paper runs require the global-round schedule clock.")
            if not np.isclose(args.vib_sgd_momentum, 0.9):
                parser.error("FedAdaMaskVIB paper runs require SGD momentum 0.9.")
            if not np.isclose(args.vib_weight_decay, 5e-4):
                parser.error("FedAdaMaskVIB paper runs require weight decay 5e-4.")
        fixed_half_tables = {
            "main", "efficiency", "ablation", "sensitivity",
            "heterogeneity", "dynamics", "alignment", "permutation",
            "support",
        }
        if (
            args.paper_table in fixed_half_tables
            and args.paper_partition != "natural"
            and not np.isclose(args.join_ratio, 0.5)
        ):
            parser.error(f"Table {args.paper_table!r} requires --join_ratio 0.5.")
        if args.paper_partition == "natural" and not np.isclose(args.join_ratio, 0.2):
            parser.error("The WISDM natural-terminal protocol requires --join_ratio 0.2.")
    return args
