"""Command-line argument parser for federated learning experiments."""

import argparse
import os


def args_parser(cfg_file="config.yaml"):
    """Parse command-line arguments for federated learning experiments."""
    args = argparse.ArgumentParser()

    path_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg_file)

    args.add_argument("--cfg", default=path_cfg, type=str, help="path to the config")
    args.add_argument("--alg", type=str, help="FL algorithm")
    args.add_argument("--server_lr", type=float, help="server-side CRAFT update scale")
    args.add_argument("--bs", type=int, help="size of local mini-batches")
    args.add_argument("--E", type=int, help="number of epochs")
    args.add_argument("--T", type=int, help="number of training rounds")
    args.add_argument("--lr", type=float, help="learning rate")
    args.add_argument("--seed", type=int, help="seed")
    args.add_argument("--dataset", type=str, help="name of the dataset")
    args.add_argument("--m", type=int, help="number of users")
    args.add_argument("--frac", type=float, help="active clients per round")
    args.add_argument("--partition", type=str, help="data partition: iid or dir (dirichlet)")
    args.add_argument("--dir_alpha", type=float, help="Dirichlet alpha for non-iid splits")
    args.add_argument("--balance", type=str2bool, help="balance dataset separation")
    args.add_argument("--model", type=str, help="name of the model")
    args.add_argument("--tag", type=str, help="tag for saving")
    args.add_argument("--debug", type=str2bool, help="debug mode")
    args.add_argument(
        "--wm_mode",
        type=str,
        choices=["match", "identity"],
        help="weight-matching behaviour for --alg wmed: 'match' (real alignment) or "
        "'identity' (forced identity permutation, used to prove the aggregator is "
        "exactly FedAvg in that limit)",
    )
    args.add_argument(
        "--expert_rho_mode",
        type=str,
        choices=["sample_count", "activation_count"],
        help="rho source for the expert CRAFT groups: 'sample_count' (train images, "
        "default) or 'activation_count' (tokens dispatched to that layer/expert in "
        "the round)",
    )
    args.add_argument(
        "--expert_strength_power", type=float,
        help="expert_craft post-solve energy allocation: 0 (disabled), "
        "0.5 (square root), 1 (linear), default 0",
    )
    args.add_argument(
        "--expert_strength_weight", type=str,
        choices=["sample_count", "activation_count"],
        help="weighting of the expert strength estimate used by the amplitude "
        "calibration: 'sample_count' (client training images, default) or "
        "'activation_count' (tokens this client routed to that expert). "
        "Independent of --expert_rho_mode, which stays the CRAFT target.",
    )
    args.add_argument(
        "--dump_rounds",
        type=str,
        help="comma separated rounds whose global model and client uploads are saved "
        "to <dir_res>/dumps/round_<t>.pt (used by the same-round counterfactual)",
    )
    args.add_argument(
        "--log_expert_dispatch",
        type=str2bool,
        help="record how many tokens each expert of each MoE block received, every "
        "round, to <dir_res>/expert_dispatch.csv (pooled) and "
        "<dir_res>/expert_dispatch_clients.csv (per client); default true",
    )
    args.add_argument(
        "--wolf_beta",
        type=float,
        help="EMA decay of the per-client routing-frequency history used by "
        "--alg expert_wolf_imq_fedavg (default 0.9)",
    )
    args.add_argument(
        "--wolf_imq_c",
        type=float,
        help="WoLF-IMQ scale c in q = 1 / (1 + (d/c)^2) for --alg "
        "expert_wolf_imq_fedavg (default 0.1)",
    )
    args.add_argument(
        "--router_server_lr",
        type=float,
        help="CRAFT server step applied to the router tensors of --alg router_craft / "
        "router_expert_craft (default: use --server_lr)",
    )
    args.add_argument(
        "--craft_diagnostics",
        type=str2bool,
        help="measure read-only CRAFT diagnostics (eta/gamma, singular spectrum, "
        "alignment error, routing-by-class stability, per-client direction "
        "stability) for any CRAFT-based algorithm; default false",
    )
    args.add_argument(
        "--fedavg_diagnostics",
        type=str2bool,
        help="measure per-parameter-group FedAvg update conflict/retention statistics "
        "(alg=fedavg only) into <dir_res>/diagnostics/; read-only, default false",
    )
    args.add_argument(
        "--fedavg_diag_rounds",
        type=str,
        help="comma separated rounds whose FedAvg diagnostics are recorded, "
        "e.g. '0,1,25,50,100,250,500'",
    )
    args.add_argument("--comprehensive_diagnostics", type=str2bool,
                      help="read-only comprehensive expert diagnostics for expert_craft")
    args.add_argument("--diagnostic_interval", type=int,
                      help="interval for leave-client-out probes (default 25)")
    args.add_argument("--diagnostic_folds", type=int,
                      help="number of disjoint held-out folds per probe (default 5)")
    args.add_argument("--diagnostic_memory", type=int,
                      help="number of historical fresh updates retained per group (default 20)")
    args.add_argument("--route_vr_diagnostics", type=str2bool,
                      help="read-only route-pair and partial-participation variance diagnostics")
    args.add_argument("--route_vr_scope", choices=["fc2", "all"],
                      help="diagnostic scope: FC2 or complete expert FFN (default fc2)")
    args.add_argument("--route_vr_beta", type=float, help="EMA decay of route exposure/update sufficient statistics")
    args.add_argument("--route_vr_pair_interval", type=int, help="pairwise geometry interval; other online metrics every round")
    args.add_argument("--route_vr_probe_rounds", type=str, help="pre-aggregate rounds for isolated full-population probe (comma separated)")
    args.add_argument("--route_vr_repeats", type=int, help="number of shared random cohorts per probe")
    args.add_argument("--route_vr_probe_lr", type=float, help="raw expert delta step in shadow probe models, not CRAFT server_lr")
    args.add_argument("--dir", type=str, default="cfgs", help="Directory for repeat cfg files")
    args.add_argument("--jobid", type=int, default=0, help="Cluster job ID")

    args = args.parse_args()
    return args


def str2bool(str):
    """Convert a string representation to a boolean value."""
    if isinstance(str, bool):
        return str

    if str.lower() in ["yes", "true", "t", "y", "1"]:
        return True
    elif str.lower() in ["no", "false", "f", "n", "0"]:
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

