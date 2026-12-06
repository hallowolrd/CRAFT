"""Flower ServerApp for CRAFT training and evaluation."""

from math import isnan
from time import monotonic, sleep
from typing import cast

import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid, ServerApp

from .dataset import DATASETS, federation, training_loss_loader
from .evaluation import EvaluationData
from .model import make_model
from .results import RunResults
from .strategy import Craft
from .utils import client_accuracy_metrics, resolve_device

app = ServerApp()


def _wait_for_nodes(grid: Grid, expected: int, deadline: float) -> list[int]:
    """Wait for the requested population without blocking startup indefinitely."""
    # Simulation registers nodes individually while the ServerApp is starting.
    while len(nodes := list(grid.get_node_ids())) < expected:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Expected {expected} SuperNodes, but only {len(nodes)} came online. "
                "Check num-supernodes in the simulation's federation config."
            )
        sleep(min(1.0, remaining))
    return nodes


def _query_partitions(
    grid: Grid, nodes: list[int], deadline: float
) -> dict[int, ConfigRecord]:
    """Read each requested node's partition metadata within the startup deadline."""
    requests = [
        Message(RecordDict(), message_type="query.partition_id", dst_node_id=node)
        for node in nodes
    ]
    replies = list(
        grid.send_and_receive(requests, timeout=max(0.0, deadline - monotonic()))
    )

    # Require one successful reply from each requested node.
    if len(replies) != len(nodes) or any(reply.has_error() for reply in replies):
        raise RuntimeError(
            "Partition discovery requires a successful reply from every node."
        )
    configs = {
        reply.metadata.src_node_id: reply.content.config_records["config"]
        for reply in replies
    }
    if configs.keys() != set(nodes):
        raise RuntimeError(
            "Partition discovery received replies from unexpected nodes."
        )
    return configs


def _discover_partitions(grid: Grid, expected: int) -> dict[int, int]:
    """Wait for the full simulation and map each partition to its node."""
    if expected < 0:
        raise ValueError("num-clients must be nonnegative.")

    # Learn the declared population from a client when using automatic sizing.
    deadline = monotonic() + 300
    if expected == 0:
        first_node = _wait_for_nodes(grid, 1, deadline)[0]
        config = _query_partitions(grid, [first_node], deadline)[first_node]
        expected = cast(int, config["num-partitions"])

    # Check the declared size as well as the snapshot in case nodes are still joining.
    nodes = _wait_for_nodes(grid, expected, deadline)
    configs = _query_partitions(grid, nodes, deadline)
    if len(nodes) != expected or any(
        config["num-partitions"] != expected for config in configs.values()
    ):
        raise ValueError(
            f"Expected {expected} SuperNodes, but the simulation population differs. "
            "Check num-supernodes in the simulation's federation config."
        )
    node_by_partition = {
        cast(int, config["partition-id"]): node for node, config in configs.items()
    }
    if node_by_partition.keys() != set(range(expected)):
        raise RuntimeError(
            "Partition discovery requires a unique node for each partition."
        )
    return node_by_partition


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run CRAFT training and evaluate the global model on client holdouts."""
    cfg = context.run_config
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    # Confirm the complete population before partitioning data or sampling clients.
    node_by_partition = _discover_partitions(grid, int(cfg["num-clients"]))
    count = len(node_by_partition)
    active = int(cfg["active-clients"])
    if not 1 <= active <= count:
        raise ValueError(
            "active-clients must be between 1 and the number of SuperNodes."
        )

    rounds = int(cfg["num-server-rounds"])
    every = int(cfg["eval-every"])
    merged_batch_size = int(cfg.get("eval-merged-batch-size", 1024))
    if rounds < 0 or min(every, int(cfg["local-epochs"])) < 1:
        raise ValueError(
            "Rounds must be nonnegative and evaluation interval and epochs positive."
        )
    if min(merged_batch_size, int(cfg["batch-size"])) < 0:
        raise ValueError("Training and evaluation batch sizes must be nonnegative.")

    name = str(cfg["dataset"])
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}.")
    if cfg["partition"] not in {"dir", "iid"}:
        raise ValueError("partition must be dir or iid.")
    if name != "femnist" and cfg["partition"] == "dir" and float(cfg["alpha"]) <= 0:
        raise ValueError("alpha must be positive for Dirichlet partitioning.")
    device = resolve_device(str(cfg["device"]))
    model = make_model(cfg)
    # Keep CRAFT's pseudoinverse on CPU when local training uses Apple MPS.
    if device.type == "cuda":
        model.to(device)
    strategy = Craft(
        model,
        server_lr=float(cfg["server-lr"]),
        node_by_partition=node_by_partition,
        active=active,
        seed=seed,
    )
    evaluator = make_model(cfg).to(device).eval()
    fds = federation(cfg, count)
    output_dir = str(cfg["output-dir"])
    results = RunResults(output_dir, cfg, device) if output_dir else None
    evaluation_data: EvaluationData | None = None
    train_batches = None
    stop = False

    @torch.no_grad()
    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        nonlocal evaluation_data, train_batches, stop
        if server_round not in (0, 1, rounds) and server_round % every:
            return None

        # Reuse the same preprocessed holdouts for all scheduled evaluations.
        if evaluation_data is None:
            evaluation_data = EvaluationData(fds, name, count, merged_batch_size)
            if results:
                train_batches = training_loss_loader(fds, name)
                results.set_split_sizes(
                    len(train_batches.dataset), sum(evaluation_data.client_sizes)
                )
        evaluator.load_state_dict(arrays.to_torch_state_dict())
        predictions = evaluation_data.predict(evaluator, device)
        correct = evaluation_data.correct_counts(predictions)
        # Give each client equal weight regardless of the size of its holdout.
        accuracies = [
            matches / size
            for matches, size in zip(correct, evaluation_data.client_sizes, strict=True)
        ]
        metrics = client_accuracy_metrics(accuracies)
        if results and train_batches is not None:
            total = 0.0
            # Keep evaluation augmentation from changing the training RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + server_round)
                for batch in train_batches:
                    logits = evaluator(batch["image"].to(device))
                    total += torch.nn.functional.cross_entropy(
                        logits, batch["label"].to(device), reduction="sum"
                    ).item()
            loss = total / len(train_batches.dataset)
            metrics["loss"] = loss
            results.evaluate(server_round, loss, accuracies)
            if isnan(loss):
                results.write(
                    f"Early stop due to the loss explosion at round {server_round}."
                )
                stop = True
        return metrics

    strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=rounds,
        train_config=ConfigRecord({"num-clients": count}),
        evaluate_fn=evaluate,
        should_stop=lambda _round, _result: stop,
    )
    if results:
        results.write("-----End training-----")
