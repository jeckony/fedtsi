"""Shared CLI options for the paper methods; no PyTorch import required."""
import argparse


def build_parser():
    parser = argparse.ArgumentParser(description="FedTSI paper training")
    parser.add_argument('-go', "--goal", type=str, default="test", 
                        help="The goal for this experiment")
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="MNIST")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help=(
            "Root containing Dataset/train, Dataset/val, and Dataset/test. "
            "Overrides FEDVIB_DATA_ROOT for this process."
        ),
    )
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model", type=str, default="CNN")
    parser.add_argument('-lbs', "--batch_size", type=int, default=10)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005,
                        help="Local learning rate")
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-gr', "--global_rounds", type=int, default=2000)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100, 
                        help="For auto_break")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1, 
                        help="Multiple update steps in one local epoch.")
    parser.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Ratio of clients per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Rounds gap for evaluation")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=bool, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    parser.add_argument(
        "--sensor_channels",
        type=int,
        default=6,
        help="Input channels for WISDM-style inertial models.",
    )
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed; run i uses seed+i.")
    parser.add_argument(
        "--paper_protocol",
        action="store_true",
        help=(
            "Use validation-Macro checkpointing and a single final test for "
            "the controlled paper baselines."
        ),
    )
    parser.add_argument("--paper_calibration_bins", type=int, default=15)
    parser.add_argument(
        "--paper_table",
        type=str,
        default="",
        choices=[
            "", "main", "efficiency", "ablation", "participation",
            "cache", "sensitivity", "wisdm", "heterogeneity", "dynamics",
            "alignment", "permutation", "support",
        ],
        help="Paper table/figure family recorded in the result JSON.",
    )
    parser.add_argument(
        "--paper_variant",
        type=str,
        default="",
        help="Human-readable method/ablation label recorded in result JSON.",
    )
    parser.add_argument(
        "--paper_partition",
        type=str,
        default="",
        choices=["", "practical", "pathological", "natural"],
    )
    parser.add_argument("--paper_offline_fraction", type=float, default=0.0)
    parser.add_argument("--paper_offline_start_round", type=int, default=61)
    parser.add_argument("--paper_offline_rounds", type=int, default=0)
    parser.add_argument(
        "--paper_cache_mode",
        type=str,
        default="cached_sparse",
        choices=["cached_sparse", "no_cache", "dense_rejoin"],
    )
    parser.add_argument(
        "--vib_coordinate_permutation",
        type=str,
        default="identity",
        choices=["identity", "shared", "client_specific"],
        help=(
            "Fixed mapping from each client's local latent coordinates to "
            "server coordinates. Non-identity modes are paper controls for "
            "coordinate compatibility."
        ),
    )
    parser.add_argument(
        "--paper_arch_manifest",
        type=str,
        default=None,
        help=(
            "JSON list assigning CNN, Light-CNN, or ResNet to each client "
            "for the controlled model-heterogeneity experiment."
        ),
    )
    parser.add_argument(
        "--baseline_sgd_momentum",
        type=float,
        default=0.9,
        help=(
            "SGD momentum for deterministic baselines. Set this explicitly "
            "for optimizer-controlled comparisons."
        ),
    )
    parser.add_argument(
        "--baseline_weight_decay",
        type=float,
        default=5e-4,
        help="Weight decay shared by deterministic paper baselines.",
    )
    parser.add_argument(
        "--baseline_head_learning_rate",
        type=float,
        default=None,
        help=(
            "Optional learning rate for deterministic bottleneck/classifier "
            "parameters; defaults to --local_learning_rate."
        ),
    )
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                        help="Rate for clients that train but drop out")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when training locally")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when sending global model")
    parser.add_argument('-ts', "--time_select", type=bool, default=False,
                        help="Whether to group and select clients at each round according to time cost")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000,
                        help="The threthold for droping slow clients")
    parser.add_argument('-lam', "--lamda", type=float, default=1.0,
                        help="Regularization weight")
    parser.add_argument('-mu', "--mu", type=float, default=0.0)
    parser.add_argument('-al', "--alpha", type=float, default=1.0)
    parser.add_argument('-pls', "--plocal_epochs", type=int, default=1)
    parser.add_argument('-se', "--server_epochs", type=int, default=1000)
    parser.add_argument('-slr', "--server_learning_rate", type=float, default=1.0)
    parser.add_argument(
        "--vib_latent_dim",
        type=int,
        default=64,
        help=(
            "Latent dimension. The current paper protocol fixes this value "
            "to 64; it is not part of the seed-0 tuning stage."
        ),
    )
    parser.add_argument("--vib_beta", type=float, default=1e-4)
    parser.add_argument(
        "--vib_gate_lambda",
        type=float,
        default=None,
        help="Coefficient of the dimension-averaged soft-gate regularizer.",
    )
    parser.add_argument(
        "--vib_mask_threshold",
        type=float,
        default=1.0,
        help="Threshold applied to normalized marginal benefits.",
    )
    parser.add_argument(
        "--vib_comm_lambda",
        type=float,
        default=None,
        help="Deprecated alias for --vib_gate_lambda.",
    )
    parser.add_argument("--vib_benefit_momentum", type=float, default=0.9)
    parser.add_argument("--vib_eps", type=float, default=1e-8)
    parser.add_argument("--vib_eps_support", type=float, default=1e-6)
    parser.add_argument(
        "--vib_gate_learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate of the client-local Adam gate optimizer.",
    )
    parser.add_argument(
        "--vib_latent_learning_rate",
        type=float,
        default=1e-2,
        help="SGD learning rate for the latent mean layer and classifier head.",
    )
    parser.add_argument(
        "--vib_logvar_learning_rate",
        type=float,
        default=1e-2,
        help="SGD learning rate for the posterior log-variance layer.",
    )
    parser.add_argument(
        "--vib_sgd_momentum",
        type=float,
        default=0.9,
        help="Momentum used by the FedAdaMaskVIB model optimizer.",
    )
    parser.add_argument(
        "--vib_weight_decay",
        type=float,
        default=5e-4,
        help="Weight decay for all non-gate FedAdaMaskVIB parameter groups.",
    )
    parser.add_argument(
        "--vib_gate_steps",
        type=int,
        default=1,
        help=(
            "Total gate updates per local batch. One update is performed with "
            "the joint model loss; values above one add gate-only updates."
        ),
    )
    parser.add_argument(
        "--vib_benefit_estimator",
        type=str,
        default="signed_ema",
        choices=["batch_positive", "signed_ema", "epoch_signed"],
        help=(
            "Estimator for marginal deletion benefit. 'batch_positive' "
            "reproduces the legacy rectified-per-batch estimator."
        ),
    )
    parser.add_argument(
        "--vib_utility_audit_rounds",
        type=str,
        default="",
        help=(
            "Comma-separated FedAdaMaskVIB rounds at which to audit the "
            "signed utility proxy against exact per-dimension validation-loss "
            "deletions. Empty disables the expensive audit."
        ),
    )
    parser.add_argument(
        "--vib_utility_audit_max_batches",
        type=int,
        default=0,
        help=(
            "Maximum validation batches per client used by a utility audit; "
            "0 uses the complete validation split."
        ),
    )
    parser.add_argument(
        "--vib_proto_min_samples",
        type=float,
        default=0.0,
        help="Minimum class-dimension sample support required to update a prototype.",
    )
    parser.add_argument(
        "--vib_proto_min_clients",
        type=int,
        default=1,
        help=(
            "Minimum number of supporting clients required to update a "
            "class-dimension prototype. Use 2 for a stricter reliability test."
        ),
    )
    parser.add_argument(
        "--vib_proto_momentum",
        type=float,
        default=0.9,
        help="EMA momentum after a class-dimension prototype is initialized.",
    )
    parser.add_argument("--vib_gate_init", type=float, default=0.95)
    parser.add_argument("--vib_logvar_init", type=float, default=-4.0)
    parser.add_argument("--vib_pa_warmup_rounds", type=int, default=0)
    parser.add_argument("--vib_pa_anneal_rounds", type=int, default=20)
    parser.add_argument("--vib_gate_warmup_rounds", type=int, default=20)
    parser.add_argument("--vib_gate_anneal_rounds", type=int, default=40)
    parser.add_argument("--vib_mask_warmup_rounds", type=int, default=40)
    parser.add_argument("--vib_mask_anneal_rounds", type=int, default=20)
    parser.add_argument(
        "--vib_schedule_clock",
        type=str,
        default="global",
        choices=["global", "participation"],
        help=(
            "Clock for VIB warm-up/annealing. 'global' reproduces legacy v2 "
            "semantics and is used by the fixed-200-round main protocol; "
            "'participation' advances by the selected-client fraction each "
            "round and is retained as a schedule-sensitivity control."
        ),
    )
    parser.add_argument("--vib_calibration_bins", type=int, default=15)
    parser.add_argument(
        "--vib_budget_manifest",
        type=str,
        default=None,
        help=(
            "Diagnostics NPZ from a full run. random_topk/magnitude_topk "
            "reuse its per-client, per-round active-dimension budgets."
        ),
    )
    parser.add_argument(
        "--vib_ablation",
        type=str,
        default="full",
        choices=[
            "full",
            "no_pa_vib",
            "no_conditional_prior",
            "no_participation",
            "no_soft_gate",
            "no_gate_participation",
            "random_mask",
            "random_topk",
            "magnitude_topk",
            "zero_fill",
            "mask_only_aggregation",
            "binary_support",
            "no_benefit_normalization",
            "stochastic_bottleneck",
            "deterministic_bottleneck",
        ],
        help="One paper ablation/mechanism-control setting per run.",
    )
    parser.add_argument(
        "--vib_new_client_gate_init",
        type=str,
        default="global",
        choices=["global", "random", "ones"],
        help="Held-out client gate initialization before gate-only adaptation.",
    )
    parser.add_argument("--margin_threshold", type=float, default=100.0)
    parser.add_argument("--topology_scale", type=float, default=1.0)
    parser.add_argument("--topology_topk", type=int, default=3)
    parser.add_argument("--topology_warmup_rounds", type=int, default=3)
    parser.add_argument("--relation_ema", type=float, default=0.7)
    parser.add_argument("--cps_dimension", type=int, default=32)
    parser.add_argument("--cps_mask_seed", type=int, default=2026)
    parser.add_argument("--aps_scale", type=float, default=0.0015)
    return parser
