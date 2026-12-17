"""Read-only Top-2 probes. All layer and expert labels in CSV are one-based."""

import copy
import csv
import json
import random
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

import base
import numpy as np
import torch
from torch.nn import functional as F

PAIRS = list(combinations(range(4), 2))
INC = np.array([[e in p for e in range(4)] for p in PAIRS], float)
EPS = 1e-12


@contextmanager
def isolated(device):
    py, np_state = random.getstate(), np.random.get_state()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def jsd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)

    def normalize(x):
        s = x.sum(-1, keepdims=True)
        return x / np.where(s > 0, s, np.nan)

    a, b = normalize(a), normalize(b)

    def entropy(x):
        return -(x * np.log2(x.clip(min=1e-300))).sum(-1)

    return np.clip(entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2, 0, 1)


def mean(x):
    x = np.asarray(x)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None


def rank(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n + 1) / 2)[inv]


def corr(x, y, *controls):
    rows = np.column_stack((x, y, *controls))
    rows = rows[np.isfinite(rows).all(1)]
    if len(rows) < 4:
        return None
    a, b, *z = map(rank, rows.T)
    design = np.column_stack([np.ones(len(a)), *z])
    if len(a) <= np.linalg.matrix_rank(design) + 1:
        return None

    def residual(v):
        return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]

    a, b = residual(a), residual(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return (
        float(a @ b / denom)
        if min(np.linalg.norm(a), np.linalg.norm(b)) > 1e-8
        else None
    )


def cosine(gram):
    n = np.sqrt(np.maximum(gram.diagonal(), 0))
    return gram / np.outer(np.where(n > EPS, n, np.nan), np.where(n > EPS, n, np.nan))


def dot(x, y):
    return (x @ y.T).cpu().double().numpy()


def rate(out, key, event, eligible):
    n = int(eligible.sum())
    k = int((event & eligible).sum())
    out.update({key: k / n if n else None, key + "_num": k, key + "_den": n})


def signs(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    out = {
        "valid": int(valid.sum()),
        "param_cos": mean(a[valid]),
        "func_cos": mean(b[valid]),
    }
    for t, suffix in [(0, ""), (0.05, "_05")]:
        rate(out, "param_conflict" + suffix, a < -t, valid)
        rate(out, "func_conflict" + suffix, b < -t, valid)
        rate(out, "false_conflict" + suffix, b > t, valid & (a < -t))
        rate(out, "hidden_conflict" + suffix, b < -t, valid & (a > t))
    return out


def interaction(d, j, ix):
    # D is the Gram matrix of concatenated outputs, J of their sum.
    a, b = cosine(d)[ix], cosine(j)[ix]
    valid = np.isfinite(a) & np.isfinite(b)
    row = {
        "diagonal_inner": mean(d[ix][valid]),
        "cross_inner": mean((j - d)[ix][valid]),
        "joint_cos": mean(b[valid]),
        "diagonal_cos": mean(a[valid]),
        "valid": int(valid.sum()),
    }
    for t, suffix in [(0, ""), (0.05, "_05")]:
        rate(row, "compensation" + suffix, b > t, valid & (a < -t))
        rate(row, "cross_conflict" + suffix, b < -t, valid & (a > t))
    return row


def parameter_grams(states, start, prefix):
    grams = {}
    for fc in ["fc1", "fc2"]:
        keys = [prefix + fc + "." + k for k in ["weight", "bias"]]
        x = torch.stack(
            [torch.cat([(s[k] - start[k]).flatten() for k in keys]) for s in states]
        )
        grams[fc] = dot(x, x)
        del x
    grams["full"] = grams["fc1"] + grams["fc2"]
    return grams


def probe_sets(dataset, count, seed):
    train = dataset["train"]
    labels = np.asarray(train.labels)
    rng = np.random.default_rng(seed)
    groups = [
        rng.permutation(np.flatnonzero(labels == v)).tolist() for v in np.unique(labels)
    ]
    if count < 1 or min(map(len, groups)) < 2 * (
        (count + len(groups) - 1) // len(groups)
    ):
        raise ValueError("Not enough training examples for two balanced probe splits")
    view = base.ArrayDataset(
        train.data, labels, transform=dataset["server_test"].transform
    )

    def build():
        ids = [groups[i % len(groups)].pop() for i in range(count)]
        return (
            ids,
            torch.stack([view[i][0] for i in ids]),
            torch.tensor(labels[ids]).long(),
        )

    return build(), build()


class Diagnostics:
    def __init__(self, cfg, dataset, model):
        self.layers = [
            i for i, b in enumerate(model.blocks) if isinstance(b.ffn, base.MoEFFN)
        ]
        if (
            cfg.alg != "expert_craft"
            or not self.layers
            or "server_test" not in dataset
            or any(
                (model.blocks[l].ffn.num_experts, model.blocks[l].ffn.top_k) != (4, 2)
                for l in self.layers
            )
        ):
            raise ValueError(
                "Diagnostics require official ExpertCRAFT with four experts and Top-2"
            )
        self.device = next(model.parameters()).device
        self.every = int(getattr(cfg, "diag_every", 10))
        self.cap = int(getattr(cfg, "diag_cap", 512))
        self.minimum = int(getattr(cfg, "diag_min", 8))
        if not 0 < self.minimum <= self.cap or self.every < 1:
            raise ValueError("Invalid diagnostic limits")
        self.seed = int(cfg.seed) + 913
        self.path = Path(cfg.dir_res) / "diagnostics"
        self.path.mkdir(exist_ok=True)
        self.routes = {}
        self.depth = len(model.blocks)
        labels = np.asarray(dataset["train"].labels)
        self.labels = {
            i: np.bincount(
                labels[np.asarray(ids, int)].astype(int), minlength=cfg.num_classes
            )
            for i, ids in dataset["split_dict"]["train"].items()
        }
        with isolated(self.device):
            self.probe, self.loss_probe = probe_sets(
                dataset, int(getattr(cfg, "diag_images", 256)), self.seed
            )
        (self.path / "probes.json").write_text(
            json.dumps(
                {
                    "seed": self.seed,
                    "feature": self.probe[0],
                    "loss": self.loss_probe[0],
                    "every": self.every,
                    "cap": self.cap,
                    "minimum": self.minimum,
                }
            )
        )

    def write(self, name, rows):
        if not rows:
            return
        path = self.path / (name + ".csv")
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)

    def observe(self, model, cid):
        # Hook only the disposable local model. Store two integer IDs per token.
        for l in self.layers:
            batches = self.routes[cid, l] = []

            def save(ids, target=batches):
                target.append(ids.detach().to(torch.uint8))

            model.blocks[l].ffn.route_observer = save

    def before(self, t, server, res):
        self.heavy = t in (1, 2, 5) or t % self.every == 0
        self.ids = res["selected_clients"]
        self.ix = np.triu_indices(len(self.ids), 1)
        self.states = [res["models"][i] for i in self.ids]
        with isolated(self.device):
            self.start = server.state
            self.params = {}
            if self.heavy:
                for l in self.layers:
                    for e in range(4):
                        self.params[l, e] = parameter_grams(
                            self.states, self.start, f"blocks.{l}.ffn.experts.{e}."
                        )
                self.ref = copy.deepcopy(server.model).eval()
                self.start = self.ref.state_dict()
            self.routing(t)
            self.routes.clear()
            if not self.heavy:
                self.start = None
                self.states = []

    def routing(self, t):
        i, j = self.ix
        labels = np.stack([self.labels[c] for c in self.ids])
        label = jsd(labels[i], labels[j])
        rows = []
        for l in self.layers:
            splits = []
            for c in self.ids:
                ids = torch.cat(self.routes[c, l]).cpu().numpy()
                a, b = np.sort(ids, axis=-1).transpose(2, 0, 1)
                pairs = a * (7 - a) // 2 + b - a - 1
                # First local epoch, shuffled by the training loader, for split-half noise.
                first = pairs[: int(self.labels[c].sum())]
                splits.append((pairs, first[::2], first[1::2]))
            for scope in ("all", "cls"):

                def counts(x, scope=scope):
                    return np.bincount(
                        (x if scope == "all" else x[:, :1]).ravel(), minlength=6
                    )

                p, u, v = np.array(
                    [[counts(x) for x in triple] for triple in splits]
                ).transpose(1, 0, 2)
                m = p @ INC
                exp = jsd(m[i], m[j])
                pair = jsd(p[i], p[j])
                for e in range(4):
                    mask = INC[:, e] > 0

                    def partner(arr, mask=mask):
                        return arr[:, mask]

                    h = partner(p)
                    dist = jsd(h[i], h[j])
                    sim = (
                        cosine(self.params[l, e]["full"])[self.ix]
                        if self.heavy
                        else np.full_like(pair, np.nan)
                    )
                    rows.append(
                        {
                            "round": t,
                            "layer": l + 1,
                            "scope": scope,
                            "expert": e + 1,
                            "label_jsd": mean(label),
                            "expert_jsd": mean(exp),
                            "pair_jsd": mean(pair),
                            "partner_jsd": mean(dist),
                            "within_pair_jsd": mean(jsd(u, v)),
                            "within_partner_jsd": mean(jsd(partner(u), partner(v))),
                            "half_between_pair_jsd": mean(jsd(u[i], v[j])),
                            "half_between_partner_jsd": mean(
                                jsd(partner(u)[i], partner(v)[j])
                            ),
                            "partner_pairs": int(np.isfinite(dist).sum()),
                            "update_pairs": int(np.isfinite(dist + sim).sum()),
                            "label_pair_corr": corr(label, pair),
                            "expert_update_corr": corr(exp, sim),
                            "pair_update_corr": corr(pair, sim),
                            "pair_partial_corr": corr(pair, sim, label, exp),
                            "partner_update_corr": corr(dist, sim),
                            "partner_partial_corr": corr(dist, sim, label, exp),
                        }
                    )
        self.write("routing_diagnostics", rows)

    def candidates(self, server, res):
        craft = server.state
        avg = base.sample_weighted_fedavg_state(
            self.start,
            res["models"],
            self.ids,
            server.cfg.sample_weights,
            1.0,
            only_names=server.algorithm.expert_names,
        )
        matched = dict(craft)
        missing = 0
        for gid in server.algorithm.expert_group_ids:
            keys = [spec[0] for spec in server.algorithm.groups[gid]["specs"]]

            def norm(s, keys=keys):
                return torch.linalg.vector_norm(
                    torch.cat([(s[k] - self.start[k]).flatten() for k in keys])
                )

            n = norm(avg)
            target = norm(craft)
            if n <= EPS and target > EPS:
                missing += 1
            scale = target / n if n > EPS else 0.0
            for k in keys:
                matched[k] = self.start[k] + scale * (avg[k] - self.start[k])
        for k in craft:
            if k not in server.algorithm.expert_names:
                avg[k] = craft[k]
        return {"craft": craft, "avg": avg, "matched": matched}, missing

    def features(self):
        collected = {l: [] for l in self.layers}
        hooks = []
        for l in self.layers:

            def capture(module, args, index=l):
                collected[index].append(args[0].detach())

            hooks.append(self.ref.blocks[l].ffn.register_forward_pre_hook(capture))
        try:
            for x in self.probe[1].split(32):
                self.ref(x.to(self.device))
        finally:
            for hook in hooks:
                hook.remove()
        return {l: torch.cat(values) for l, values in collected.items()}

    def after(self, t, server, res):
        if not self.heavy:
            return
        with isolated(self.device):
            candidates, missing = self.candidates(server, res)
            features = self.features()
            functional, co = [], []
            for l, x in features.items():
                router = self.ref.blocks[l].ffn.router
                prob = router(x).float().softmax(-1)
                ids = prob.topk(2, dim=-1).indices.sort(-1).values
                for scope in ("cls", "all"):
                    self.layer(t, l, x, prob, ids, scope, candidates, functional, co)
            self.write("functional_diagnostics", functional)
            self.write("coactivation_diagnostics", co)
            row = {"round": t, "unmatchable_groups": missing}
            # Reuse the disposable copy only after all reference features are consumed.
            _, images, y = self.loss_probe
            for name, state in candidates.items():
                self.ref.load_state_dict(state)
                scores = torch.cat(
                    [self.ref(z.to(self.device)) for z in images.split(32)]
                )
                row[name + "_loss"] = F.cross_entropy(scores, y.to(self.device)).item()
            self.write("candidate_losses", [row])
            self.ref = self.start = None
            self.states = []
            self.params.clear()

    def layer(self, t, l, x, prob, ids, scope, candidates, functional, co):
        if scope == "cls":
            x, prob, ids = x[:, :1], prob[:, :1], ids[:, :1]
        x, prob, ids = [v.flatten(0, 1) for v in (x, prob, ids)]
        n = len(self.ids)
        states = self.states + list(candidates.values())
        grams = np.zeros((4, n, n))
        used = np.zeros(4, int)
        rng = np.random.default_rng(self.seed + l)
        for e, f in PAIRS:
            positions = torch.where((ids[:, 0] == e) & (ids[:, 1] == f))[0]
            total = len(positions)
            if total > self.cap:
                positions = positions[
                    rng.choice(total, self.cap, replace=False).tolist()
                ]
            ok = total >= self.minimum
            row = {
                "round": t,
                "layer": l + 1,
                "scope": scope,
                "pair": f"{e + 1}-{f + 1}",
                "available": total,
                "used": len(positions) if ok else 0,
            }
            if ok:
                tokens = x[positions]

                def deltas(k, tokens=tokens, positions=positions):
                    prefix = f"blocks.{l}.ffn.experts.{k}."

                    def output(s):
                        def fc(z, layer_name):
                            return F.linear(
                                z,
                                s[prefix + layer_name + ".weight"],
                                s[prefix + layer_name + ".bias"],
                            )

                        return fc(F.gelu(fc(tokens, "fc1")), "fc2")

                    y = output(self.start)
                    w = prob[positions, k, None]
                    return torch.stack(
                        [((output(s) - y) * w).flatten() for s in states]
                    )

                a, b = deltas(e), deltas(f)
                aa, bb = dot(a, a), dot(b, b)
                grams[e] += aa[:n, :n]
                grams[f] += bb[:n, :n]
                used[[e, f]] += len(positions)
                joint = a + b
                j = dot(joint, joint)
                del a, b, joint
                d = aa + bb
            else:
                d = j = np.zeros((len(states), len(states)))
            row.update(interaction(d, j, self.ix))
            row["first_cos"] = mean(cosine(aa)[self.ix]) if ok else None
            row["second_cos"] = mean(cosine(bb)[self.ix]) if ok else None
            sim = cosine(j)
            for offset, name in enumerate(candidates):
                row[name + "_joint_cos"] = mean(sim[:n, n + offset])
                row[name + "_clients"] = int(np.isfinite(sim[:n, n + offset]).sum())
            # Same valid client pairs across candidates. A client can occur in many pairs.
            i, k = self.ix
            per_pair = (sim[i, n:] + sim[k, n:]) / 2
            independent, joint_score = cosine(d)[self.ix], sim[self.ix]
            common = np.isfinite(per_pair).all(1) & np.isfinite(joint_score)
            for group, mask in [
                ("compensated", (independent < 0) & (joint_score > 0)),
                ("unresolved", (independent < 0) & (joint_score < 0)),
            ]:
                keep = common & mask
                row[group + "_pairs"] = int(keep.sum())
                for offset, name in enumerate(candidates):
                    row[group + "_" + name] = mean(per_pair[keep, offset])
            co.append(row)
        for e in range(4):
            func = cosine(grams[e])[self.ix]
            for part, g in self.params[l, e].items():
                functional.append(
                    dict(
                        round=t,
                        layer=l + 1,
                        scope=scope,
                        expert=e + 1,
                        part=part,
                        used=int(used[e]),
                        **signs(cosine(g)[self.ix], func),
                    )
                )
