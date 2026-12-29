"""CRAFT/acg b190fe6 · One-file motivation diagnostics on the original ExpertFedAvg path.

Place THIS file in algorithms/ beside base.py and expert_fedavg.py. No new packages.
    python algorithms/motivation.py --dataset subj --T 500 --seed 77 --run_name motivation_subj
    python algorithms/motivation.py --summary outputs/motivation_subj
    python algorithms/motivation.py --summary outputs/motivation_subj --csv impact > impact.csv

Only motivation.sqlite is added to the normal run directory. Every completed aggregation
is one transaction. The source code and the table guide are embedded in the database.
No raw texts or parameter vectors are persisted. Client-level records are for offline
simulation. Treat them as sensitive. Do not count FC rows as independent experiments.
Use --probe_every 0 to skip forward replays, --no_pairs to omit raw current pairs,
--lags 10 --absent_window 10 to halve the default history cache. --summary works
with just this Python file and SQLite, even on a machine without PyTorch.
Training-specific extra flags should be supplied on the CLI, not in a YAML file.
T follows upstream's inclusive convention. Only valid token positions are counted.

All signed vectors use global minus local. The model applies theta - server_lr*d.
Only the parent's sample-weighted update is committed. Extra gradient statistics use
the same split task/aux backward as E7. Tiny rounding differences versus a single
backward are possible. Probe samples are fixed local training samples, not held out.
"""

import argparse
import csv
import json
import math
import random
import sqlite3
import sys
from collections import defaultdict, deque
from pathlib import Path

DB = "motivation.sqlite"


def describe(path, table=None):
    path = Path(path)
    if path.is_dir():
        path = path / DB
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        names = [
            r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
        ]
        if table:
            if table not in names or not table.isidentifier():
                raise ValueError("Available: " + ", ".join(names))
            cursor = db.execute(f'SELECT * FROM "{table}"')
            out = csv.writer(sys.stdout, lineterminator="\n")
            out.writerow([c[0] for c in cursor.description])
            out.writerows(cursor)
            return
        for k, v in db.execute("SELECT key,value FROM metadata WHERE key NOT IN ('source','config')"):
            print(k, v)
        for name, desc in db.execute("SELECT * FROM guide"):
            if not name.isidentifier():
                raise ValueError("Unexpected table name")
            print(name, db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0], desc)
        print(
            "按组计算后平均。by_age 按记录汇总，按轮汇总可导出 by_age_round。比例采用 0 到 1，差异采用 0 到 2。"
        )
        for query in [
            "SELECT criterion,sum(matched) AS n,avg(median_task_gap) AS mean_group_median,avg(order_agreement) AS agreement FROM matches GROUP BY criterion",
            "SELECT rule,avg(cancellation),avg(negative_frac),avg(q4_negative),avg(absent_negative) FROM by_round GROUP BY rule",
            "SELECT * FROM by_age ORDER BY age",
            "SELECT cohort,direction,sum(records),avg(mean_delta),avg(increase_rate),avg(above_noise) FROM by_impact GROUP BY cohort,direction",
        ]:
            cur = db.execute(query)
            print("\n" + "  ".join(c[0] for c in cur.description))
            for row in cur:
                print("  ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row))
    finally:
        db.close()


if __name__ == "__main__" and "--summary" in sys.argv[1:]:
    reader = argparse.ArgumentParser(description="Inspect a motivation.sqlite run")
    reader.add_argument("--summary", required=True)
    reader.add_argument("--csv")
    opt = reader.parse_args()
    describe(opt.summary, opt.csv)
    sys.exit(0)


import base
import numpy as np
import torch
import torch.nn.functional as F
from expert_fedavg import ExpertFedAvg

EPS = 1e-12
RULES = ("sample", "activation", "gate", "task", "uniform")
# Column names without an explicit type are REAL. id = client id, b = block,
# e = expert, k = FC group id, t = zero-based round.
SCHEMA = {
    "clients": "id:i n:i majority:i purity label_entropy label_tv label_hist:s",
    "groups_fc": "k:i b:i e:i fc:s name:s width:i",
    "local": "t:i id:i last_gap:i n_seen:i batches:i valid_tokens:i accuracy_pct task_loss aux_loss",
    "signals": """t:i b:i e:i id:i n:i a:i r task grad grad_fc1 grad_fc2 gate_mean gate_sd
                 task_per_gate task_per_token token_share task_share active_examples:i
                 activation_batches:i route_label_entropy route_label_hist:s""",
    "experts": """t:i b:i e:i selected:i activated:i total_a:i total_r total_task coverage
                mass_ess task_ess max_task_share top_client:i prev_top_changed:i
                prev_active_jaccard label_tv prev_label_tv""",
    "ranking": """t:i b:i e:i metric:s active:i rho_task rho_grad top1_grad_hit:i topk_grad_overlap""",
    "matches": """t:i b:i e:i criterion:s matched:i median_task_gap mean_task_gap p90_task_gap
                 median_grad_gap order_agreement""",
    "fc": """t:i k:i nonzero:i idle:i active_fraction pair_mean_cos pair_negative_frac
             aggregate_norm step_norm prev_aggregate_cos current_negative_frac
             prev_nonzero_jaccard latest_absent:i absent_mean_cos absent_negative_frac
             absent_negative_rms weighted_negative_sq hidden_conflict_frac history_ess""",
    "updates": """t:i k:i id:i norm task_rank:i task_quartile:i aggregate_cos prev_aggregate_cos
                peer_mean_cos peer_negative_frac""",
    "pairs": "t:i k:i i:i j:i cosine",
    "cancellation": """t:i k:i id:i rule:s weight own projection cross_term ratio capped negative:i
                      severe:i cosine""",
    "candidates": """t:i k:i rule:s norm cos_fedavg norm_ratio retained_norm negative_frac
                    mean_capped own_weighted_capped severe_frac q4_negative_frac
                    task_projection_tv absent_negative_frac absent_negative_sq""",
    "temporal": """t:i k:i id:i age:i peer:i same other same_label_peer:i same_label_other
                norm_ratio task_ratio intervening_return:i""",
    "history": """t:i k:i id:i age:i old_norm old_task weight cosine prev_cosine
                conflict_sq hidden:i step_dot""",
    "impact": """t:i k:i id:i cohort:s age:i cosine step_norm samples:i routed_tokens:i
               routed_examples:i before_loss after_loss delta increase:i acc_before
               acc_after flipped:i wrong_to_right:i right_to_wrong:i kl mean_logit_change""",
}
GUIDE = {
    "clients": "训练集划分。id 为仿真客户端，n 为样本数，majority 并列时为空。label_tv 为相对全局标签分布的总变差。所有熵使用自然对数。",
    "groups_fc": "k 映射到零起始层 b、专家 e 和 FC 参数组。每个专家的 FC1、FC2 分开记录。",
    "local": "本轮参与者。last_gap 为距上次入选的轮次。accuracy_pct 为百分数，aux_loss 已乘系数。n_seen 含各本地 epoch。",
    "signals": "每轮每专家每客户端一次。n 样本量，a 分派数，r 原始门控总量，task 为 E7 的 T，grad 为逐批 B×专家任务梯度范数之和。后者是代理量。active_examples 计入重复 epoch，标签直方图按 token 计。",
    "experts": "专家覆盖、贡献集中度及组成变化。ESS=1/sum(p²)。Jaccard 比较相邻两轮的活跃客户端集合。label_tv 相对本轮该层全部 token 标签，prev_label_tv 对比上一轮同专家。",
    "ranking": "同轮同专家有分派的客户端中，候选指标与任务强度、参数梯度的 Spearman 相关。topk 为前 25% 集合重合率，排名并列时用稳定顺序。常量相关为空。",
    "matches": "同轮同专家双方有分派时按 n/a/r 分别匹配。gap=2|x-y|/(x+y)，两者同零缺失。order_agreement 为 task 与 grad 排序同向比例，不计并列。可从 signals 重算任意阈值。",
    "fc": "一个 FC 一行，含无更新组。absent_negative_rms 为负部余弦均方根，weighted_negative_sq 为加权负部平方均值。hidden_conflict_frac 为上一轮聚合与当前非负时，缺席者中和当前冲突的比例，其他情况空。",
    "updates": "当前每个客户端的 FC 更新，含零向量。task_rank 从强到弱，quartile=4 为最强，仅对非零更新分组。绝对范数未乘服务器步长。",
    "pairs": "非零客户端更新的两两余弦，i,j 为客户端编号。可与 updates.norm 重建 Gram 矩阵，或用 clients 做标签距离分组。",
    "cancellation": "五种候选仅统计正自身贡献且至少两名非零更新。own=w||g||，projection=u·d，cross_term=projection-own，ratio=max(0,1-projection/own)，capped=min(1,ratio)，severe 表示 ratio>0.5。",
    "candidates": "每种普通加权的几何指标。retained_norm=||sum(wg)||/sum(w||g||)。task_projection_tv 为正投影份额与有效任务份额的总变差。缺席冲突按每人等权，每组以同一批上传计算。",
    "temporal": "真实历史间隔 age。same 为同一人，other 为同轮同 FC 的随机其他人，same_label_other 另匹配唯一多数标签。ratio 为当前除以历史，intervening_return 标记其间该 FC 有非零更新。",
    "history": "所有本轮未参与且窗口内有有效方向者，每人只取最近一次。weight 按旧任务量×decay^age 归一化。cosine 为当前聚合与旧方向余弦，prev_cosine 为上一轮聚合与旧方向余弦，hidden=当前与上一轮非负但与该人冲突。step_dot 含专家步长。",
    "impact": "固定本地训练样本、eval 模式、仅改变一个 FC。absent 的 cosine 用最近历史，current 用本轮自身方向。delta=after_loss-before_loss，正为变差。kl=KL(前||后)，mean_logit_change 为逐样本 logits L2 差的平均值。不能据此推断长期遗忘。",
}


def columns(name):
    return [x.split(":")[0] for x in SCHEMA[name].split()]


def open_db(folder):
    db = sqlite3.connect(Path(folder) / DB)
    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
    db.execute("CREATE TABLE guide(table_name TEXT PRIMARY KEY,description TEXT)")
    db.executemany("INSERT INTO guide VALUES(?,?)", GUIDE.items())
    types = {"i": "INTEGER", "s": "TEXT", "": "REAL"}
    for name, spec in SCHEMA.items():
        definitions = [
            f'"{token.partition(":")[0]}" {types[token.partition(":")[2]]}' for token in spec.split()
        ]
        db.execute(f'CREATE TABLE "{name}" ({",".join(definitions)})')
    db.execute("""CREATE VIEW by_round AS SELECT t, rule, count(*) AS groups_used,
      avg(mean_capped) AS cancellation, avg(negative_frac) AS negative_frac,
      avg(q4_negative_frac) AS q4_negative, avg(retained_norm) AS retained_norm,
      avg(absent_negative_frac) AS absent_negative FROM candidates GROUP BY t,rule""")
    db.execute("""CREATE VIEW by_age AS SELECT age,count(*) AS records,count(DISTINCT t) AS rounds,
      avg(same) AS same,avg(other) AS other,avg(same-other) AS gap,
      avg(same-same_label_other) AS same_label_gap FROM temporal GROUP BY age""")
    db.execute("""CREATE VIEW by_impact AS SELECT t,cohort,
      CASE WHEN cosine<0 THEN 'negative' WHEN cosine>0 THEN 'positive' ELSE 'zero' END AS direction,
      count(*) AS records,avg(delta) AS mean_delta,avg(increase) AS increase_rate,
      avg(delta>1e-7) AS above_noise,avg(routed_tokens>0) AS exposure
      FROM impact GROUP BY t,cohort,direction""")
    db.execute("""CREATE VIEW by_quartile AS
      SELECT c.t,c.rule,u.task_quartile,count(*) AS records,
             avg(c.capped) AS cancellation,avg(c.negative) AS negative_frac,avg(c.severe) AS severe_frac
      FROM cancellation c JOIN updates u USING(t,k,id)
      GROUP BY c.t,c.rule,u.task_quartile""")
    db.execute("""CREATE VIEW by_exposure AS
      SELECT t, cohort, (routed_tokens>0) AS exposed, (cosine<0) AS conflict, count(*) AS records,
             avg(delta) AS mean_delta, avg(increase) AS increase_rate,avg(acc_after-acc_before) AS accuracy_change,
             avg(kl) AS mean_kl FROM impact GROUP BY t,cohort,exposed,conflict""")
    db.execute("""CREATE VIEW by_age_round AS
      SELECT t,age,count(*) AS records,avg(same) AS same,avg(other) AS other,
             avg(same-other) AS gap,avg(same-same_label_other) AS same_label_gap,
             avg(CASE WHEN intervening_return=0 THEN same-other END) AS latest_gap
      FROM temporal GROUP BY t,age""")
    return db


def write(db, name, rows):
    if rows:
        marks = ",".join(["?"] * len(columns(name)))
        db.executemany(f'INSERT INTO "{name}" VALUES ({marks})', rows)


def dist(x):
    s = x.sum()
    return x / s if s > 0 else np.zeros_like(x, dtype=float)


def entropy(x):
    p = dist(x)
    p = p[p > 0]
    return -float(p @ np.log(p)) if len(p) else None


def tv(p, q):
    return float(abs(dist(p) - dist(q)).sum() / 2) if p.sum() > 0 and q.sum() > 0 else None


def ess(x):
    p = dist(x)
    return float(1 / (p @ p)) if p.sum() > 0 else None


def jaccard(a, b):
    return len(a & b) / len(a | b) if b is not None and a | b else None


def rank(x):
    _, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[inv]


def corr(x, y):
    a, b = rank(x), rank(y)
    a -= a.mean()
    b -= b.mean()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / n) if n else None


def mean(a):
    return float(np.mean(a)) if len(a) else None


def ratio(a, b):
    return float(a / b) if b > EPS else None


def gap(x, i, j):
    den = x[i] + x[j]
    return np.divide(2 * abs(x[i] - x[j]), den, out=np.full(len(i), np.nan), where=den > 0)


class LocalStats:
    """Keep the upstream task hook, count raw gates, examples and FC task gradients separately."""

    def __init__(self, cfg):
        self.classes = cfg.num_classes

    def prepare_round(self, model):
        pass

    def begin_client(self, model):
        self.layers = {}
        self.handles = []
        self.batch_n = self.batches = self.valid_tokens = 0
        for b, block in enumerate(model.blocks):
            layer = block.ffn
            if not isinstance(layer, base.MoEFFN):
                continue
            e = layer.num_experts
            # gate, gate^2, examples, batches, G, G1, G2, token counts by label
            a = torch.zeros((7 + self.classes, e), device=layer.router.weight.device)
            sq = torch.zeros_like(a[:2])
            self.layers[b] = (layer, a, sq)

            def observe(idx, p, a=a, e=e):
                idx = idx.flatten()
                gate = p.detach().float().flatten()
                a[0].scatter_add_(0, idx, gate)
                a[1].scatter_add_(0, idx, gate.square())
                mask = gate.new_zeros(self.batch_n * e)
                mask.scatter_(0, self.owner * e + idx, 1.0)
                seen = mask.view(self.batch_n, e).sum(0)
                a[2].add_(seen)
                a[3].add_(seen > 0)
                a[7:].view(-1).scatter_add_(0, self.token_label * e + idx, torch.ones_like(gate))

            layer.route_observer = observe
            for j, expert in enumerate(layer.experts):
                for f, fc in enumerate((expert.fc1, expert.fc2)):

                    def hook(g, j=j, f=f, layer=layer, sq=sq):
                        if not layer.skip_route_gradient:
                            sq[f, j].add_(g.detach().float().square().sum())

                    for param in fc.parameters():
                        self.handles.append(param.register_hook(hook))

    def flush(self):
        if self.batch_n:
            for _, a, sq in self.layers.values():
                a[4].add_(sq.sum(0).sqrt(), alpha=self.batch_n)
                a[5:7].add_(sq.sqrt(), alpha=self.batch_n)
                sq.zero_()

    def begin_batch(self, data, labels):
        self.flush()
        self.batch_n = len(labels)
        self.batches += 1
        valid = data.ne(0).reshape(self.batch_n, -1)
        self.owner = valid.nonzero(as_tuple=True)[0]
        self.valid_tokens += len(self.owner)
        self.token_label = labels[self.owner]

    def penalty(self, model, global_model):
        return 0.0

    def finish_client(self, model, cid, res):
        self.flush()
        for h in self.handles:
            h.remove()
        values = {}
        for b, (layer, a, _) in self.layers.items():
            layer.route_observer = None
            values[b] = a.cpu().numpy().astype(float)
        res.setdefault("diagnostics", {})[cid] = (self.batches, self.valid_tokens, values)
        self.layers.clear()
        self.owner = self.token_label = None


@torch.no_grad()
def probe(model, dataset, group, delta, ids, seed, limit):
    """Only override this FC. Reuse the same batch, local examples and padding."""
    params = dict(model.named_parameters())
    mapping = {}
    offset = 0
    for name, shape, count in group["specs"]:
        mapping[name] = params[name] - delta[offset : offset + count].view(shape)
        offset += count
    if offset != delta.numel():
        raise ValueError(group["key"])
    sizes, examples = [], []
    for cid in ids:
        ds = base.DatasetSplit(dataset, cid)
        order = random.Random(seed * 1000003 + cid).sample(range(len(ds)), min(limit, len(ds)))
        sizes.append(len(order))
        examples.extend(ds[j] for j in order)
    x, y = base.move_batch_to_device(base._pad_text(examples), delta.device)
    b, e = base.parse_expert_group_key(group["key"])
    layer = model.blocks[b].ffn
    old, training = layer.route_observer, model.training
    hits = []

    def observe(idx, p):
        hits.append(idx.flatten().eq(e))

    try:
        model.eval()
        layer.route_observer = observe
        before = model(x)
        layer.route_observer = old
        after = torch.func.functional_call(model, mapping, (x,), strict=False)
    finally:
        layer.route_observer = old
        model.train(training)
    routed = torch.zeros_like(x)
    routed[x.ne(0)] = hits[0].long()
    routed = routed.view(len(y), -1).sum(1).cpu()
    # Double precision on CPU for very small loss changes, same logits as training architecture.
    before, after, y = before.cpu().double(), after.cpu().double(), y.cpu()
    if not torch.isfinite(before).all() or not torch.isfinite(after).all():
        raise FloatingPointError("non-finite replay logits")
    l0, l1 = [F.cross_entropy(z, y, reduction="none") for z in (before, after)]
    y0, y1 = before.argmax(1), after.argmax(1)
    kl = F.kl_div(after.log_softmax(1), before.log_softmax(1), log_target=True, reduction="none").sum(1)
    norm = (after - before).norm(dim=1)
    rows = []
    start = 0
    for n in sizes:
        sl = slice(start, start + n)
        start += n
        a, z = float(l0[sl].mean()), float(l1[sl].mean())
        ok0, ok1 = y0[sl] == y[sl], y1[sl] == y[sl]
        rows.append(
            (
                n,
                int(routed[sl].sum()),
                int((routed[sl] > 0).sum()),
                a,
                z,
                z - a,
                int(z > a),
                float(ok0.double().mean()),
                float(ok1.double().mean()),
                int((y0[sl] != y1[sl]).sum()),
                int((~ok0 & ok1).sum()),
                int((ok0 & ~ok1).sum()),
                float(kl[sl].mean()),
                float(norm[sl].mean()),
            )
        )
    return rows


class Diagnostics(ExpertFedAvg):
    requires_activation_counts = True

    def __init__(self, cfg, model, dataset):
        super().__init__(cfg, model)
        cfg.collect_route_mass = True
        cfg.route_mode = "gradient"
        cfg.trajectory = "ExpertFedAvg"
        self.local_policy = LocalStats(cfg)
        self.dataset, self.model = dataset, model
        self.key_id = {self.groups[k]["key"]: i for i, k in enumerate(self.expert_group_ids)}
        self.keys = list(self.key_id)
        random.Random(cfg.seed + 310).shuffle(self.keys)
        self.peer_rng = random.Random(cfg.seed + 311)
        self.probe_rng = random.Random(cfg.seed + 312)
        self.cache = defaultdict(lambda: deque(maxlen=cfg.lags))
        self.last_seen = {}
        self.previous_experts = {}
        self.previous_active = {}
        self.sizes = {}
        self.label = {}
        self.db = open_db(cfg.dir_res)
        labels = np.asarray(dataset["train"].labels)
        global_hist = np.bincount(labels, minlength=cfg.num_classes)
        with self.db:
            self.db.executemany(
                "INSERT INTO metadata VALUES(?,?)",
                [
                    ("source", Path(__file__).read_text(encoding="utf8")),
                    ("config", base.OmegaConf.to_yaml(cfg)),
                    ("dataset", cfg.dataset),
                    ("seed", str(cfg.seed)),
                    ("trajectory", cfg.trajectory),
                    ("partition_sha256", base.partition_digest(dataset, cfg.m)[0]),
                    ("units", "fractions unless marked pct; gaps in [0,2]; t=0 is an update"),
                ],
            )
            for cid, idx in dataset["split_dict"]["train"].items():
                cid = int(cid)
                hist = np.bincount(labels[idx], minlength=cfg.num_classes)
                self.sizes[cid] = len(idx)
                maj = int(hist.argmax()) if (hist == hist.max()).sum() == 1 else None
                self.label[cid] = maj
                write(
                    self.db,
                    "clients",
                    [
                        (
                            cid,
                            len(idx),
                            maj,
                            float(hist.max() / len(idx)),
                            entropy(hist),
                            tv(hist, global_hist),
                            json.dumps(hist.tolist()),
                        )
                    ],
                )
            for key, k in self.key_id.items():
                b, e = base.parse_expert_group_key(key)
                group = self.groups[self.expert_group_ids[k]]
                write(self.db, "groups_fc", [(k, b, e, key.split(".")[-1], key, group["numel"])])
        print("Diagnostics:", Path(cfg.dir_res) / DB, flush=True)

    def signals(self, t, res):
        ids = res["selected_clients"]
        for cid in ids:
            m = res["client_train_metrics"][cid]
            batches, tokens, _ = res["diagnostics"][cid]
            gap_t = t - self.last_seen[cid] if cid in self.last_seen else None
            self.logs["local"].append(
                (
                    t,
                    cid,
                    gap_t,
                    m["num_samples"],
                    batches,
                    tokens,
                    m["train_acc"],
                    m.get("train_task_loss", m["train_loss"]),
                    m.get("train_aux_loss", 0.0),
                )
            )
            self.last_seen[cid] = t
        self.features = {}
        n = np.array([self.sizes[i] for i in ids], dtype=float)
        for b in self.cfg.moe_layers:
            matrix = np.stack([res["diagnostics"][i][2][b] for i in ids])
            counts = np.array([res["expert_token_counts"][i][b] for i in ids], dtype=float)
            masses = np.array([res["expert_route_mass"][i][b] for i in ids], dtype=float)
            if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(masses)):
                raise FloatingPointError((t, b))
            if not np.array_equal(matrix[:, 7:].sum(1), counts):
                raise ValueError("Top-1 token count mismatch")
            total = counts.sum(1)
            layer_labels = matrix[:, 7:].sum((0, 2))
            for e in range(self.cfg.num_experts):
                a, task = counts[:, e], masses[:, e]
                stats = matrix[:, :, e]
                r, grad = stats[:, 0], stats[:, 4]
                self.features[b, e] = np.stack([n, a, r, task, np.ones_like(n)])
                share = dist(task)
                active = {cid for j, cid in enumerate(ids) if a[j] > 0}
                top = (
                    ids[int(task.argmax())]
                    if task.sum() > 0 and (task == task.max()).sum() == 1
                    else None
                )
                prev, oldtop, oldhist = self.previous_experts.get((b, e), (None, None, None))
                hist = stats[:, 7:].sum(0)
                self.logs["experts"].append(
                    (
                        t,
                        b,
                        e,
                        len(ids),
                        len(active),
                        int(a.sum()),
                        float(r.sum()),
                        float(task.sum()),
                        len(active) / len(ids),
                        ess(r),
                        ess(task),
                        float(share.max()) if task.sum() else None,
                        top,
                        int(top != oldtop) if None not in (top, oldtop) else None,
                        jaccard(active, prev),
                        tv(hist, layer_labels),
                        tv(hist, oldhist) if oldhist is not None else None,
                    )
                )
                self.previous_experts[b, e] = (active, top, hist)
                for j, cid in enumerate(ids):
                    row = stats[j]
                    avg = ratio(r[j], a[j])
                    sd = math.sqrt(max(0, row[1] / a[j] - avg**2)) if avg is not None else None
                    self.logs["signals"].append(
                        (
                            t,
                            b,
                            e,
                            cid,
                            int(n[j]),
                            int(a[j]),
                            float(r[j]),
                            float(task[j]),
                            *map(float, row[4:7]),
                            avg,
                            sd,
                            ratio(task[j], r[j]),
                            ratio(task[j], a[j]),
                            ratio(a[j], total[j]),
                            float(share[j]) if task.sum() else None,
                            int(row[2]),
                            int(row[3]),
                            entropy(row[7:]),
                            json.dumps(row[7:].astype(int).tolist(), separators=(",", ":")),
                        )
                    )
                if len(active) >= 2:
                    self.compare_signals(t, b, e, n[a > 0], a[a > 0], r[a > 0], task[a > 0], grad[a > 0])

    def compare_signals(self, t, b, e, n, a, r, task, grad):
        count = len(n)
        i, j = np.triu_indices(count, 1)
        dt, dg = gap(task, i, j), gap(grad, i, j)
        agree = (task[i] - task[j]) * (grad[i] - grad[j])
        top = math.ceil(count / 4)
        target = np.argsort(-grad, kind="stable")
        for name, x in [("n", n), ("a", a), ("r", r), ("task", task)]:
            order = np.argsort(-x, kind="stable")
            self.logs["ranking"].append(
                (
                    t,
                    b,
                    e,
                    name,
                    count,
                    corr(x, task),
                    corr(x, grad),
                    int(order[0] == target[0]) if grad.max() > 0 else None,
                    len(set(order[:top]) & set(target[:top])) / top if grad.max() > 0 else None,
                )
            )
            if name == "task":
                continue
            match = (gap(x, i, j) <= self.cfg.match_tol) & np.isfinite(dt)
            z = dt[match]
            xg = dg[match & np.isfinite(dg)]
            sign = agree[match & (agree != 0)]
            self.logs["matches"].append(
                (
                    t,
                    b,
                    e,
                    name,
                    len(z),
                    float(np.median(z)) if len(z) else None,
                    mean(z),
                    float(np.quantile(z, 0.9)) if len(z) else None,
                    float(np.median(xg)) if len(xg) else None,
                    mean(sign > 0),
                )
            )

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        t = self.round_id
        self.logs = defaultdict(list)
        self.replay = set()
        if self.cfg.probe_every and t and t % self.cfg.probe_every == 0:
            n = min(self.cfg.probe_groups, len(self.keys))
            start = (t // self.cfg.probe_every - 1) * n
            self.replay = {self.keys[(start + j) % len(self.keys)] for j in range(n)}
        self.signals(t, res_clients)
        super().aggregate(server, res_clients)
        with self.db:
            for name, rows in self.logs.items():
                write(self.db, name, rows)
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES('last_aggregation',?)", (str(t),))
        if t % 10 == 0 or t == self.cfg.T:
            print(f"[diagnostics] t={t}", {k: len(v) for k, v in self.logs.items()}, flush=True)
        self.logs.clear()

    def temporal(self, t, k, active, u, ns, ts, ring):
        # Store all lags, not just the last observation. Read before appending.
        seen = set()
        past = []
        indexes = []
        labels = []
        for then, old in reversed(ring):
            for j, cid in enumerate(active):
                if cid not in old:
                    continue
                direction, old_norm, old_task = old[cid]
                peers = [p for p in old if p != cid]
                same = [
                    p for p in peers if self.label[cid] is not None and self.label[cid] == self.label[p]
                ]
                other = self.peer_rng.choice(peers) if peers else None
                matched = self.peer_rng.choice(same) if same else None
                labels.append(
                    (
                        cid,
                        t - then,
                        other,
                        matched,
                        ratio(ns[j], old_norm),
                        ratio(ts[j], old_task),
                        int(cid in seen),
                    )
                )
                seen.add(cid)
                indexes.append(j)
                past.extend(
                    (
                        direction,
                        old[other][0] if other is not None else direction,
                        old[matched][0] if matched is not None else direction,
                    )
                )
        if past:
            v = F.normalize(torch.stack(past).to(u), dim=1).reshape(-1, 3, u.size(1))
            sims = (v * u[indexes, None, :]).sum(2).clamp(-1, 1).tolist()
            for (cid, age, peer, mate, nr, tr, repeat), (x, y, z) in zip(labels, sims, strict=True):
                self.logs["temporal"].append(
                    (
                        t,
                        k,
                        cid,
                        age,
                        peer,
                        x,
                        y if peer is not None else None,
                        mate,
                        z if mate is not None else None,
                        nr,
                        tr,
                        repeat,
                    )
                )

    def absent(self, t, k, ids, ring, vectors, valid, step, prev_cos):
        latest = {}
        for then, old in reversed(ring):
            if t - then > self.cfg.absent_window:
                break
            for cid, (direction, n, task) in old.items():
                if cid not in ids and cid not in latest:
                    latest[cid] = (t - then, direction, n, task)
        eligible = {}
        if not latest:
            return eligible, None, (0, None, None, None, None, None, None)
        # Bounded temporary memory. One column per candidate, last column = prior aggregate.
        all_rows = list(latest.values())
        pieces = []
        for start in range(0, len(all_rows), 64):
            v = torch.stack([x[1] for x in all_rows[start : start + 64]]).to(vectors)
            pieces.append(F.normalize(v, dim=1) @ vectors.T)
        scores = torch.cat(pieces).clamp(-1, 1).cpu().numpy().astype(float)
        scores[:, ~valid] = np.nan
        weight = dist(np.array([task * self.cfg.decay**age for age, _, _, task in all_rows]))
        for j, (cid, (age, _, n, task)) in enumerate(latest.items()):
            s = float(scores[j, 0]) if valid[0] else None
            prev = float(scores[j, -1]) if valid[-1] else None
            hidden = int(prev_cos >= 0 and s < 0) if prev_cos is not None and s is not None else None
            self.logs["history"].append(
                (
                    t,
                    k,
                    cid,
                    age,
                    n,
                    task,
                    float(weight[j]) if weight.sum() else None,
                    s,
                    prev,
                    min(s, 0) ** 2 if s is not None else None,
                    hidden,
                    step * s if s is not None else None,
                )
            )
            eligible[cid] = (age, s)
        x = scores[:, 0]
        if not valid[0]:
            return eligible, scores, (len(latest), None, None, None, None, None, ess(weight))
        loss = np.minimum(x, 0) ** 2
        info = (
            len(latest),
            mean(x),
            mean(x < 0),
            float(np.sqrt(loss.mean())),
            float(loss @ weight) if weight.sum() else None,
            mean(x < 0) if prev_cos is not None and prev_cos >= 0 else None,
            ess(weight),
        )
        return eligible, scores, info

    def aggregate_expert(self, ctx):
        d = super().aggregate_expert(ctx)
        g, ids, key, t = ctx.client_updates, ctx.client_ids, ctx.group_key, ctx.round_id
        k = self.key_id[key]
        raw = self.features[ctx.block_id, ctx.expert_id]
        lengths = g.norm(dim=1).cpu().numpy().astype(float)
        if not np.isfinite(lengths).all():
            raise FloatingPointError(key)
        pos = np.flatnonzero(lengths > EPS)
        active = [ids[j] for j in pos]
        u = F.normalize(g, dim=1)
        weights = np.stack([dist(x) for x in raw])
        prev = ctx.previous_update
        # Use actual FedAvg for the first candidate, matching upstream accumulation order.
        aggs = torch.cat(
            (
                d[None],
                g.new_tensor(weights[1:]) @ g,
                (prev if prev is not None else torch.zeros_like(d))[None],
            )
        )
        sizes = aggs.norm(dim=1).cpu().numpy().astype(float)
        valid = sizes > EPS
        vectors = F.normalize(aggs, dim=1)
        sim = (vectors @ vectors[0]).clamp(-1, 1).tolist()
        pc = sim[-1] if valid[0] and valid[-1] else None
        # One compact CPU transfer instead of synchronizing for every client.
        scores = (u @ torch.cat([u, vectors]).T).clamp(-1, 1).cpu().numpy().astype(float)
        gram, cos = scores[:, : len(ids)], scores[:, len(ids) :]
        step = float(sizes[0] * self.expert_step_size)
        n = len(active)
        peers = gram[np.ix_(pos, pos)]
        pairs = peers[np.triu_indices(n, 1)]
        if not self.cfg.get("no_pairs", False):
            self.logs["pairs"].extend(
                (t, k, active[i], active[j], float(peers[i, j]))
                for i in range(n)
                for j in range(i + 1, n)
            )
        order = np.zeros(len(ids), dtype=int)
        quartile = np.zeros(len(ids), dtype=int)
        if n:
            task = raw[3, pos]
            order[pos] = n + 1 - rank(task).astype(int)
            quartile[pos] = 1 + np.floor(4 * (rank(task) - 0.5) / n).astype(int)
        for j, cid in enumerate(ids):
            ok = lengths[j] > EPS
            other = gram[j, pos[pos != j]] if ok else np.empty(0)
            self.logs["updates"].append(
                (
                    t,
                    k,
                    cid,
                    float(lengths[j]),
                    int(order[j]) if ok else None,
                    int(quartile[j]) if ok else None,
                    float(cos[j, 0]) if ok and valid[0] else None,
                    float(cos[j, -1]) if ok and valid[-1] else None,
                    mean(other),
                    mean(other < 0),
                )
            )
        jac = jaccard(set(active), self.previous_active.get(k))
        self.previous_active[k] = set(active)
        ring = self.cache[k]
        self.temporal(t, k, active, u[pos.tolist()], lengths[pos], raw[3, pos], ring)
        eligible, history, stats = self.absent(t, k, set(ids), ring, vectors, valid, step, pc)
        self.logs["fc"].append(
            (
                t,
                k,
                n,
                len(ids) - n,
                n / len(ids),
                mean(pairs),
                mean(pairs < 0),
                float(sizes[0]),
                step,
                pc,
                mean(cos[pos, 0] < 0) if valid[0] else None,
                jac,
                *stats,
            )
        )
        for m, rule in enumerate(RULES):
            if weights[m].sum() == 0:
                continue
            own = weights[m] * lengths
            projection = cos[:, m] * sizes[m]
            eligible_rows = (own > EPS) & (lengths > EPS) & (n >= 2)
            idx = np.flatnonzero(eligible_rows)
            ratios = np.maximum(0, 1 - projection[idx] / own[idx])
            capped = np.minimum(1, ratios)
            for j, cr, clip in zip(idx, ratios, capped, strict=True):
                p = float(projection[j])
                self.logs["cancellation"].append(
                    (
                        t,
                        k,
                        ids[j],
                        rule,
                        float(weights[m, j]),
                        float(own[j]),
                        p,
                        float(p - own[j]),
                        float(cr),
                        float(clip),
                        int(p < 0),
                        int(cr > 0.5),
                        float(cos[j, m]) if valid[m] else None,
                    )
                )
            hc = history[:, m] if history is not None and valid[m] else np.empty(0)
            self.logs["candidates"].append(
                (
                    t,
                    k,
                    rule,
                    float(sizes[m]),
                    sim[m] if valid[m] and valid[0] else None,
                    ratio(sizes[m], sizes[0]),
                    ratio(sizes[m], own.sum()),
                    mean(projection[idx] < 0),
                    mean(capped),
                    ratio(capped @ own[idx], own[idx].sum()),
                    mean(ratios > 0.5),
                    mean(projection[idx[quartile[idx] == 4]] < 0),
                    tv(projection[pos].clip(min=0), raw[3, pos]),
                    mean(hc < 0),
                    mean(np.minimum(hc, 0) ** 2),
                )
            )
        if key in self.replay and valid[0]:
            current = {ids[j]: (0, float(cos[j, 0])) for j in pos}
            for cohort, pop, size in [
                ("absent", eligible, self.cfg.probe_clients),
                ("current", current, self.cfg.current_clients),
            ]:
                chosen = self.probe_rng.sample(sorted(pop), min(len(pop), size))
                for start in range(0, len(chosen), self.cfg.probe_chunk):
                    batch = chosen[start : start + self.cfg.probe_chunk]
                    values = probe(
                        self.model,
                        self.dataset,
                        self.groups[self.expert_group_ids[k]],
                        d * self.expert_step_size,
                        batch,
                        self.cfg.seed,
                        self.cfg.probe_samples,
                    )
                    for cid, row in zip(batch, values, strict=True):
                        age, s = pop[cid]
                        self.logs["impact"].append((t, k, cid, cohort, age, s, step, *row))
        rows = u[pos.tolist()].to("cpu", dtype=torch.float16).unbind()
        ring.append(
            (
                t,
                {
                    ids[j]: (v, float(lengths[j]), float(raw[3, j]))
                    for j, v in zip(pos, rows, strict=True)
                },
            )
        )
        return d


def main():
    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument("--summary", help="Read a run folder or motivation.sqlite without training")
    extra.add_argument("--csv", help="With --summary, stream one table or view to stdout")
    for name, value in {
        "lags": 20,
        "absent_window": 10,
        "probe_every": 5,
        "probe_groups": 6,
        "probe_clients": 20,
        "current_clients": 10,
        "probe_samples": 8,
        "probe_chunk": 20,
        "decay": 0.9,
        "match_tol": 0.05,
    }.items():
        extra.add_argument("--" + name, type=type(value), default=value, help=f"default {value}")
    extra.add_argument("--no_pairs", action="store_true", help="omit the detailed pairwise cosine table")
    opts, rest = extra.parse_known_args()
    if opts.summary:
        if rest:
            extra.error("Unexpected summary options: " + " ".join(rest))
        return describe(opts.summary, opts.csv)
    if opts.csv:
        extra.error("--csv requires --summary")
    if not (
        1 <= opts.absent_window <= opts.lags
        and 0 < opts.decay <= 1
        and 0 <= opts.match_tol <= 2
        and min(opts.probe_every, opts.current_clients) >= 0
        and min(opts.probe_groups, opts.probe_clients, opts.probe_samples, opts.probe_chunk) > 0
    ):
        extra.error("Check positive windows, probe settings, decay in (0,1], match_tol in [0,2]")
    if "--help" in rest or "-h" in rest:
        extra.print_help()
    sys.argv[1:] = rest
    cli = base.args_parser("motivation")
    user = base.OmegaConf.load(cli.cfg) if cli.cfg else {}
    for key, value in [("dataset", "subj"), ("server_lr", 0.1), ("shared_server_lr", 1.0)]:
        if getattr(cli, key) is None and key not in user:
            setattr(cli, key, value)
    cfg = base.load_cfg(cli, "motivation")
    if cfg.dataset not in base.TEXT_LENGTHS or cfg.expert_rho_mode != "sample_count":
        raise ValueError("Use a SwitchSmall8 text dataset with sample_count FedAvg")
    if cfg.server_lr <= 0 or cfg.T < 0 or cfg.E < 1:
        raise ValueError("Require a positive expert step, T>=0 and E>=1")
    for key, val in vars(opts).items():
        if key not in ("summary", "csv"):
            cfg[key] = val
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, lambda c, m: Diagnostics(c, m, dataset))
    clients = base.Clients(cfg, dataset)
    clients.local_policy = server.algorithm.local_policy
    try:
        base.FL_train(cfg, server, clients, dataset)
    finally:
        server.algorithm.db.close()


if __name__ == "__main__":
    main()
