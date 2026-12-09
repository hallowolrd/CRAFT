"""Per-round, per-expert token-dispatch (activation count) logging.

Every round the selected clients already count how many tokens their router sent
to each expert of each MoE block (``res_clients["expert_token_counts"]``).  This
module turns those raw counters into two append-only tables plus one log line
per round, without touching any aggregation maths:

``expert_dispatch.csv``
    one row per ``(round, block, expert)`` with the pooled token count, the share
    inside its block, how many clients used it, the dominant client and the
    spread across clients.

``expert_dispatch_clients.csv``
    one row per ``(round, client, block, expert)`` with the raw count and the
    client's own routing frequency, so ``c_i`` can be compared against ``n_i``.

A single ``[dispatch]`` line per round is written to the main log, carrying the
absolute count of every expert of every block.

Counting is on by default (``log_expert_dispatch: true``); it can be switched off
with ``--log_expert_dispatch false``.  Algorithms that already need the counts
for their own weighting (``expert_act_fedavg``, ``expert_wolf_imq_fedavg``,
``expert_craft`` with ``expert_rho_mode=activation_count``) keep collecting them
even when the logging is off -- only the tables are skipped.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional

import numpy as np

GLOBAL_COLUMNS = [
    "round",
    "block",
    "expert",
    "tokens",
    "block_tokens",
    "share",
    "active_clients",
    "clients_using",
    "top1_client",
    "top1_share",
    "per_client_mean",
    "per_client_std",
    "per_client_min",
    "per_client_max",
]

CLIENT_COLUMNS = [
    "round",
    "client",
    "sample_count",
    "block",
    "expert",
    "tokens",
    "client_block_tokens",
    "freq_in_client",
    "tokens_per_sample",
]


def dispatch_logging_enabled(cfg) -> bool:
    """Return True when the per-round dispatch tables should be written."""
    return bool(getattr(cfg, "log_expert_dispatch", True))


class DispatchLogger:
    """Accumulate one round of dispatch counts into tables and a log line."""

    def __init__(self, cfg, log, dataset):
        self.cfg = cfg
        self.log = log
        self.enabled = dispatch_logging_enabled(cfg)
        self.global_path = os.path.join(cfg.dir_res, "expert_dispatch.csv")
        self.client_path = os.path.join(cfg.dir_res, "expert_dispatch_clients.csv")
        self._global_header = False
        self._client_header = False
        self.sample_counts: Dict[int, int] = {}
        self.rounds_written = 0
        if not self.enabled:
            return

        train_split = dataset["split_dict"]["train"]
        self.sample_counts = {int(k): int(len(v)) for k, v in train_split.items()}
        for path in (self.global_path, self.client_path):
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            # Truncate so a rerun never appends to a stale table; the header is
            # written by the first _append call.
            with open(path, "w", newline=""):
                pass

    def record(self, round_t: int, res_clients) -> Optional[List[int]]:
        """Write this round's dispatch tables; return pooled counts of block 1.

        ``res_clients["expert_token_counts"]`` maps ``client_id -> {block: counts}``
        where ``counts`` is the token count per expert of that block.  Missing or
        empty statistics simply skip the round.
        """
        if not self.enabled:
            return None
        counts = res_clients.get("expert_token_counts") or {}
        if not counts:
            return None

        # client_id -> {block: np.ndarray(num_experts)}
        per_client: Dict[int, Dict[int, np.ndarray]] = {}
        for client_id, layer_counts in counts.items():
            if not layer_counts:
                continue
            per_client[int(client_id)] = {
                int(block): np.asarray(values, dtype=np.int64) for block, values in layer_counts.items()
            }
        if not per_client:
            return None

        blocks = sorted({block for layers in per_client.values() for block in layers})
        if not blocks:
            return None
        num_experts = max(len(layers[b]) for layers in per_client.values() for b in layers)
        active_clients = [int(c) for c in res_clients.get("selected_clients", [])] or sorted(per_client)

        global_rows = []
        client_rows = []
        log_parts = []
        block1_counts = None

        for block in blocks:
            # Stack the per-client vectors; absent clients count as zero tokens.
            matrix = np.zeros((len(active_clients), num_experts), dtype=np.int64)
            for row_index, client_id in enumerate(active_clients):
                vector = per_client.get(client_id, {}).get(block)
                if vector is not None:
                    width = min(len(vector), num_experts)
                    matrix[row_index, :width] = vector[:width]
            pooled = matrix.sum(axis=0)
            block_tokens = int(pooled.sum())
            per_expert_client_counts = (matrix > 0).sum(axis=0)

            if block1_counts is None and block == blocks[0]:
                block1_counts = [int(v) for v in pooled]

            for expert in range(num_experts):
                column = matrix[:, expert]
                tokens = int(pooled[expert])
                clients_using = int(per_expert_client_counts[expert])
                used = column[column > 0]
                top_index = int(np.argmax(column)) if column.size else -1
                top_tokens = int(column[top_index]) if column.size else 0
                has_top = top_index >= 0 and top_tokens > 0
                global_rows.append(
                    [
                        int(round_t),
                        int(block),
                        int(expert),
                        tokens,
                        block_tokens,
                        f"{tokens / block_tokens:.6f}" if block_tokens else "",
                        len(active_clients),
                        clients_using,
                        active_clients[top_index] if has_top else "",
                        f"{top_tokens / tokens:.6f}" if tokens else "",
                        f"{used.mean():.2f}" if used.size else "",
                        f"{used.std():.2f}" if used.size else "",
                        int(used.min()) if used.size else "",
                        int(used.max()) if used.size else "",
                    ]
                )

            for row_index, client_id in enumerate(active_clients):
                client_block_tokens = int(matrix[row_index].sum())
                sample_count = self.sample_counts.get(client_id, "")
                for expert in range(num_experts):
                    tokens = int(matrix[row_index, expert])
                    client_rows.append(
                        [
                            int(round_t),
                            client_id,
                            sample_count,
                            int(block),
                            int(expert),
                            tokens,
                            client_block_tokens,
                            f"{tokens / client_block_tokens:.6f}" if client_block_tokens else "",
                            (
                                f"{tokens / sample_count:.4f}"
                                if isinstance(sample_count, int) and sample_count > 0
                                else ""
                            ),
                        ]
                    )

            log_parts.append(
                f"b{block}[" + " ".join(f"{int(v):>7d}" for v in pooled) + "]"
            )

        self._append(self.global_path, GLOBAL_COLUMNS, global_rows, "_global_header")
        self._append(self.client_path, CLIENT_COLUMNS, client_rows, "_client_header")
        self.rounds_written += 1

        self.log.info(
            f"[dispatch] round {int(round_t):>4d} | "
            + " | ".join(log_parts)
            + f" | active {len(active_clients)}"
        )
        return block1_counts

    def _append(self, path, columns, rows, header_flag) -> None:
        if not rows:
            return
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if not getattr(self, header_flag):
                writer.writerow(columns)
                setattr(self, header_flag, True)
            writer.writerows(rows)
