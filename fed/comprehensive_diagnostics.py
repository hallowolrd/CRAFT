"""Read-only diagnostics for expert-only CRAFT.

All updates use CRAFT's sign convention (theta_global - theta_client).
Shadow candidates never enter the live model, optimizer, or history. The
leave-client-out score is a held-out UPDATE proxy, not validation accuracy.
No validation or test samples are used by these probes.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

EPS = 1e-12
LAGS = (1, 2, 3, 5, 10, 20)
LAMBDAS = (0., .5, 1., 1.5)


def norm(x):
    return torch.linalg.vector_norm(x)


def unit(x):
    return x / norm(x).clamp_min(EPS)


def cosine(a, b):
    if float(norm(a)) <= EPS or float(norm(b)) <= EPS:
        return float("nan")
    return float(torch.dot(unit(a), unit(b)))


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return x / x.sum() if x.sum() > 0 else np.zeros_like(x)


def js(a, b):
    a, b = normalize(a), normalize(b)
    if not a.sum() or not b.sum():
        return float("nan")
    m = (a + b) / 2
    return float(.5 * sum(np.sum(t[t > 0] * np.log2(t[t > 0] / m[t > 0])) for t in (a, b)))


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if len(a) < 3 or np.std(a) <= EPS or np.std(b) <= EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def entropy(p):
    p = normalize(p)
    return float(-np.sum(p[p > 0] * np.log2(p[p > 0]))) if p.sum() else float("nan")


def equal_norm(x, ref):
    return unit(x) * norm(ref)


def weights(x, like):
    x = torch.as_tensor(x, dtype=like.dtype, device=like.device)
    return x / x.sum() if float(x.sum()) > 0 else torch.full_like(x, 1 / len(x))


class ClientMeasurements:
    """Batch CE gradients (before SGD), actual labels, CLS/patch dispatch and gate mass."""
    def __init__(self, model, classes):
        self.classes = classes
        self.model = model
        self.labels = torch.zeros(classes, dtype=torch.long)
        self.n = self.batches = 0
        self.params = defaultdict(list)
        self.routes = {}
        for name, p in model.named_parameters():
            if ".ffn.experts." in name or ".ffn.router." in name or name.startswith("head."):
                self.params[name.rsplit(".", 1)[0]].append(p)
                if ".ffn.experts." in name:
                    self.params[name.rsplit(".", 2)[0]].append(p)
        for name, module in model.named_modules():
            if hasattr(module, "diagnostic_routes"):
                module.diagnostic_routes = torch.zeros(2, 2, module.num_experts, classes, dtype=torch.float64)
                self.routes[int(name.split(".")[1])] = module
        device = next(model.parameters()).device
        self.grad = torch.zeros(len(self.params), 3, device=device)
        self.loss = torch.zeros((), device=device)

    @torch.no_grad()
    def observe(self, labels, loss):
        n = int(labels.numel())
        self.batches += 1
        self.n += n
        self.labels += torch.bincount(labels.detach().cpu(), minlength=self.classes)
        self.loss += loss.detach() * n
        sq = []
        for params in self.params.values():
            terms = [p.grad.detach().float().square().sum() for p in params if p.grad is not None]
            sq.append(torch.stack(terms).sum() if terms else self.grad.new_zeros(()))
        v = torch.stack(sq).sqrt()
        self.grad[:, 0] += v * n   # sample-weighted mean norm
        self.grad[:, 1] += v.square() * n
        self.grad[:, 2] += (v > 0).float()

    def finish(self):
        g = self.grad.cpu().numpy()
        result = dict(labels=self.labels.numpy(), samples=self.n, batches=self.batches,
                      loss=float(self.loss.cpu()) / max(1, self.n),
                      gradients={k: (float(a / max(1, self.n)), float(np.sqrt(b / max(1, self.n))),
                                     float(c / max(1, self.batches)), float(a))
                                 for k, (a, b, c) in zip(self.params, g)},
                      routes={l: m.diagnostic_routes.numpy().copy() for l, m in self.routes.items()})
        for module in self.routes.values():
            module.diagnostic_routes = None
        return result


class ComprehensiveDiagnostics:
    def __init__(self, cfg, algorithm):
        if (getattr(cfg, "alg", "") != "expert_craft"
                or str(getattr(cfg, "model", "")).lower() not in ("switch_vit", "switchvit")
                or algorithm.expert_strength_power != 0
                or algorithm.expert_rho_mode != "sample_count"
                or float(getattr(cfg, "aux_loss_coef", 0)) != 0):
            raise ValueError("Comprehensive diagnostics require SwitchViT expert_craft, power=0, sample_count, CE-only")
        self.cfg = cfg
        self.algorithm = algorithm
        self.step = algorithm.expert_step_size
        self.interval = int(getattr(cfg, "diagnostic_interval", 25))
        self.memory_size = int(getattr(cfg, "diagnostic_memory", 20))
        self.folds = int(getattr(cfg, "diagnostic_folds", 5))
        if self.interval < 1 or self.memory_size < 20 or self.folds < 1:
            raise ValueError("diagnostic_interval >= 1, diagnostic_memory >= 20, diagnostic_folds >= 1 required")
        self.root = Path(cfg.dir_res) / "diagnostics" / "comprehensive"
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory = defaultdict(lambda: deque(maxlen=self.memory_size))
        self.written = set()
        (self.root / "settings.json").write_text(json.dumps(dict(
            interval=self.interval, memory=self.memory_size, folds=self.folds, validation="client_proxy",
            sign="global-minus-client", history="fresh current-only CRAFT updates, prior rounds only",
            candidate_norm="native or equal to baseline group's norm",
            client_proxy="rotating held-out current-client update; not an independent validation metric",
        ), indent=2))

    def emit(self, table, **row):
        self.rows[table].append(dict(round=self.t, **row))

    def flush(self):
        for table, rows in self.rows.items():
            if not rows:
                continue
            path = self.root / (table + ".csv")
            with path.open("a" if table in self.written else "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                if table not in self.written:
                    w.writeheader()
                w.writerows(rows)
            self.written.add(table)

    def begin(self, res, ids):
        self.t = int(res["round"])
        self.ids = list(map(int, ids))
        self.clients = [res["comprehensive_clients"][c] for c in self.ids]
        self.sample = np.asarray([float(self.cfg.rho[c]) for c in self.ids])
        self.global_labels = np.stack([c["labels"] for c in self.clients])
        self.rows = defaultdict(list)
        self.proxy_groups = defaultdict(dict)
        self.summaries = defaultdict(list)
        self.expert_routes = {}
        self.probe = self.t % self.interval == 0 or self.t in (1, int(self.cfg.T))
        self.held_folds=[]
        if self.probe and len(ids) >= 3:
            order=sorted(range(len(ids)),key=lambda k:self.ids[k])
            # Rotate deterministically, so a one-fold probe does not always
            # hold out the smallest client IDs. No training RNG is consumed.
            start=self.t % len(ids)
            order=order[start:]+order[:start]
            width=max(1,len(ids)//5)
            for start in range(0,len(ids),width):
                held=np.zeros(len(ids),dtype=bool)
                held[order[start:start+width]]=True
                if len(self.held_folds)>=self.folds:
                    break
                self.held_folds.append(held)
                for i,cid in enumerate(self.ids):
                    self.emit("proxy_splits", fold=len(self.held_folds)-1, client=cid,
                              role="held" if held[i] else "fit")
        for cid, c in zip(self.ids, self.clients):
            self.emit("clients", client=cid, samples=c["samples"], batches=c["batches"],
                      local_ce=c["loss"])
            for k, n in enumerate(c["labels"]):
                self.emit("client_classes", client=cid, cls=k, count=int(n))
            for name, (mean, rms, active, mass) in c["gradients"].items():
                self.emit("gradients", client=cid, group=name, mean_ce_grad_norm=mean,
                          rms_ce_grad_norm=rms, nonzero_batch_fraction=active, grad_mass=mass)
            for layer, arr in c["routes"].items():
                for part, token in enumerate(("cls", "patch")):
                    for e in range(arr.shape[2]):
                        for k in range(arr.shape[3]):
                            self.emit("routing", client=cid, layer=layer+1, expert=e, token=token,
                                      cls=k, count=int(arr[part, 0, e, k]), gate_mass=float(arr[part, 1, e, k]))
        for layer in self.clients[0]["routes"]:
            arr = np.stack([c["routes"][layer] for c in self.clients]).sum(0)
            for part, token in enumerate(("cls", "patch")):
                for k in range(arr.shape[3]):
                    p = normalize(arr[part, 0, :, k])
                    for e, v in enumerate(p):
                        self.emit("class_coverage", layer=layer+1, token=token, cls=k, expert=e,
                                  count=int(arr[part, 0, e, k]), gate_mass=float(arr[part, 1, e, k]),
                                  fraction_of_class=float(v), class_expert_entropy=entropy(p))

    def context(self, group_key, p, gp):
        hist = self.memory[group_key]
        if not hist:
            return np.zeros_like(p), {}, -1, float("nan")
        def retrieve(distribution, column):
            q = normalize(np.sum([entry[column] for entry in hist], axis=0))
            deficit = np.maximum(q - distribution, 0)
            scores = [float(np.dot(deficit, np.maximum(entry[column]-distribution, 0)) /
                            max(EPS, np.linalg.norm(deficit)*np.linalg.norm(np.maximum(entry[column]-distribution, 0))))
                      for entry in hist]
            ix = max(range(len(hist)), key=lambda i: (scores[i], hist[i][0]))
            return q, hist[ix][1] if scores[ix]>EPS else None, hist[ix][0] if scores[ix]>EPS else -1, scores[ix]
        q, best, best_t, best_score = retrieve(p, 2)
        _, global_best, _, _ = retrieve(gp, 3)
        similar = min(hist, key=lambda entry: (js(p,entry[2]), -entry[0]))[1] if p.sum() else None
        refs = {"semantic_history":best, "global_semantic_history":global_best,
                "similar_semantic_history":similar, "fresh_recent_history":hist[-1][1],
                "fresh_mean_history":torch.stack([x[1] for x in hist]).mean(0)}
        for entry in hist:
            lag=self.t-entry[0]
            if self.probe and lag in LAGS:
                refs[f"fresh_lag_{lag}"]=entry[1]
        return q, {k:v for k,v in refs.items() if v is not None}, best_t, best_score

    @staticmethod
    def shadow_geometry(raw, w, previous):
        mask = torch.linalg.vector_norm(raw, dim=1) > 0
        if not bool(mask.any()):
            return raw.new_zeros(raw.shape[1]), None, None, None
        used = raw[mask]
        if len(used) == 1:
            return used[0], None, None, None
        U = used / torch.linalg.vector_norm(used, dim=1)[:, None]
        pinv = torch.linalg.pinv(U)
        rho = weights(w[mask], raw)
        return pinv @ rho, U, pinv, mask

    def candidate_set(self, raw, sample, previous, geo, p, gp, key, alternatives):
        # Exact solver decomposition g = v + (I-U^+U)h (for >=2 active clients).
        if geo:
            U, pinv, rho, h = geo["U"], geo["pinv"], geo["rho"], geo["history"]
            mask = geo["mask"]
            v = pinv @ rho
        else:
            v, U, pinv, mask = self.shadow_geometry(raw, sample, previous)
            h = unit(previous.to(raw)) if previous is not None else torch.zeros_like(v)
        r = h - pinv @ (U @ h) if U is not None else torch.zeros_like(v)
        candidates = {f"history_{lam:g}": v + lam * r for lam in LAMBDAS}
        q, refs, best_t, best_score = self.context(key, p, gp)
        if U is not None:
            target = rho if geo else weights(sample[mask], raw)
            candidates["history_1"] = h + pinv @ (target - U @ h)
            def projected(old):
                old = unit(old.to(raw))
                return old - pinv @ (U @ old)
            for name, old in refs.items():
                candidates[name] = v + projected(old)
            if self.probe:
                # Alternative numerical rank threshold; the live solver still uses its default.
                tight = torch.linalg.pinv(U, rtol=1e-6)
                candidates["pinv_rtol_1e-6"] = h + tight @ (target-U@h)
            for name, w in alternatives.items():
                candidates["target_" + name] = pinv @ weights(w[mask], raw) + r
        candidates["fedavg"] = weights(sample, raw) @ raw
        candidates["no_expert"] = torch.zeros_like(v)
        return candidates, v, r, q, best_t, best_score

    @torch.no_grad()
    def group(self, group, raw, actual_weights, previous, solved, geo, state):
        key = group["key"]
        parts = key.split(".")
        layer, e = int(parts[1]), int(parts[4])
        arr = np.stack([c["routes"][layer][:, :, e] for c in self.clients])
        counts = arr[:, :, 0, :].sum(1)
        gates = arr[:, :, 1, :].sum((1, 2))
        cls_counts = arr[:, 0, 0].sum(1)
        cls_gate = arr[:, 0, 1].sum(1)
        grad = np.asarray([c["gradients"][key][3] for c in self.clients])
        expert_key=key.rsplit(".",1)[0]
        expert_grad=np.asarray([c["gradients"].get(expert_key,c["gradients"][key])[3] for c in self.clients])
        sample = torch.as_tensor(self.sample, device=raw.device, dtype=raw.dtype)
        alt = {name: torch.as_tensor(w, device=raw.device, dtype=raw.dtype) for name, w in
               dict(equal=np.ones(len(self.ids)), activation=counts.sum(1), gate=gates,
                    cls_activation=cls_counts, cls_gate=cls_gate, ce_grad=grad, expert_ce_grad=expert_grad).items()}
        local_norm = torch.linalg.vector_norm(raw, dim=1)
        usable = local_norm > 0
        for name,w in {"sample":sample, **alt}.items():
            normalized=weights(w,raw)
            effective=torch.zeros_like(w)
            fallback=int(bool(usable.any()) and float(w[usable].sum())<=0)
            if bool(usable.any()):
                effective[usable]=weights(w[usable],raw)
            for i,cid in enumerate(self.ids):
                self.emit("alignment_weights", group=key, candidate=name, client=cid,
                          raw_weight=float(w[i]), normalized_weight=float(normalized[i]),
                          effective_solver_weight=float(effective[i]), uniform_fallback=fallback)
        raw_cpu = local_norm.cpu().numpy()
        direction = raw / local_norm.clamp_min(EPS)[:, None]
        gram = (direction @ direction.T).cpu().numpy()
        p = normalize(counts.sum(0))
        gp = normalize(self.global_labels.sum(0))
        cand, v, r, q, best_t, best_score = self.candidate_set(raw, sample, previous, geo, p, gp, key, alt)
        ref = unit(previous.to(raw)) if previous is not None else torch.zeros_like(solved)
        weighted = cand["fedavg"]
        den = float(torch.dot(weights(sample, raw), local_norm))
        par_norm = math.sqrt(sum(float(state[n].detach().float().square().sum()) for n in group["names"]))
        pn, rn, sn = float(norm(v)), float(norm(r)), float(norm(solved))
        valid = raw_cpu > EPS
        pair_cos, pair_js, global_js = [], [], []
        for i, cid in enumerate(self.ids):
            pp = normalize(counts[i])
            self.emit("group_clients", group=key, layer=layer+1, expert=e, client=cid,
                      raw_norm=float(raw_cpu[i]), raw_over_parameter=float(raw_cpu[i])/max(par_norm, EPS),
                      rho=float(actual_weights[i]), activation=int(counts[i].sum()), gate_mass=float(gates[i]),
                      cls_activation=int(cls_counts[i]), cls_gate_mass=float(cls_gate[i]), ce_gradient_mass=float(grad[i]),
                      cos_history=cosine(raw[i], ref), cos_solution=cosine(raw[i], solved),
                      cos_fedavg=cosine(raw[i], weighted), js_to_round=js(pp,p), js_to_history=js(pp,q))
            for j in range(i):
                gj, ej = js(self.global_labels[i], self.global_labels[j]), js(counts[i], counts[j])
                cc = float(gram[i,j]) if valid[i] and valid[j] else float("nan")
                pair_cos.append(cc); pair_js.append(ej); global_js.append(gj)
                self.emit("pairs", group=key, client_i=cid, client_j=self.ids[j],
                          cosine=cc, expert_class_js=ej, client_class_js=gj,
                          negative=int(cc < 0) if np.isfinite(cc) else "")
        finite = np.asarray(pair_cos)[np.isfinite(pair_cos)]
        # Partial correlation after regressing both variables on client-level JS.
        x,y,z = map(np.asarray,(pair_js,pair_cos,global_js))
        ok = np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
        partial=float("nan")
        if ok.sum() >= 4:
            Z=np.column_stack([np.ones(ok.sum()), z[ok]])
            partial=corr(x[ok]-Z@np.linalg.lstsq(Z,x[ok],rcond=None)[0],
                         y[ok]-Z@np.linalg.lstsq(Z,y[ok],rcond=None)[0])
        self.emit("groups", group=key, layer=layer+1, expert=e, active_clients=int(valid.sum()),
                  parameter_norm=par_norm, raw_weighted_norm_mean=den, fedavg_norm=float(norm(weighted)),
                  solved_norm=sn, server_step_norm=self.step*sn, relative_server_step=self.step*sn/max(par_norm,EPS),
                  fresh_norm=pn, retained_history_norm=rn, reference_norm=float(norm(ref)),
                  history_energy_fraction=rn**2/max(EPS,pn**2+rn**2),
                  history_outside_fraction=rn**2/max(EPS,float(norm(ref))**2),
                  decomposition_relative_error=float(norm(solved-v-r))/max(sn, EPS),
                  cancellation=1-float(norm(weighted))/den if den>EPS else float("nan"),
                  pair_cos_mean=float(finite.mean()) if len(finite) else float("nan"),
                  negative_pair_fraction=float((finite<0).mean()) if len(finite) else float("nan"),
                  semantic_corr=corr(pair_js,pair_cos), client_label_corr=corr(global_js,pair_cos),
                  semantic_partial_corr=partial, class_entropy=entropy(p), js_history=js(p,q),
                  activation=float(counts.sum()), gate_mass=float(gates.sum()), ce_gradient_mass=float(grad.sum()),
                  semantic_best_round=best_t, semantic_match=best_score)
        for k in range(len(p)):
            self.emit("expert_classes", group=key, cls=k, count=int(counts[:,k].sum()),
                      p=float(p[k]), historical_q=float(q[k]), deficit=float(max(q[k]-p[k],0)))
        for t, old, oldp, oldgp in self.memory[key]:
            lag=self.t-t
            if lag in LAGS:
                self.emit("history_lags", group=key, lag=lag, cos_fresh=cosine(old.to(v),v),
                          cos_solution=cosine(old.to(v),solved), js=js(p,oldp), global_js=js(gp,oldgp))
        for name, vec in {"baseline":solved, **cand}.items():
            vn=float(norm(vec))
            err=own_err=float("nan")
            negative=float("nan")
            if geo:
                aligned=geo["U"]@vec
                err=float(norm(aligned-geo["rho"]))
                own=geo["rho"]
                if name.startswith("target_"):
                    own=weights(alt[name[7:]][geo["mask"]],raw)
                own_err=float(norm(aligned-own))
                negative=float((aligned < 0).float().mean())
            self.emit("candidate_geometry", group=key, candidate=name, norm=vn, cos_baseline=cosine(vec,solved),
                      cos_fedavg=cosine(vec,weighted), native_alignment_error=err,
                      native_own_target_error=own_err, negative_alignment_fraction=negative,
                      matched_norm_alignment_error=float(norm(geo["U"]@equal_norm(vec,solved)-geo["rho"])) if geo else float("nan"))
        for fold, held in enumerate(self.held_folds):
            train=torch.as_tensor(~held,device=raw.device)
            test=~train
            train_cand, _, _, _, fit_best_t, fit_best_score = self.candidate_set(
                raw[train], sample[train], previous, None, normalize(counts[~held].sum(0)),
                normalize(self.global_labels[~held].sum(0)), key,
                {n:w[train] for n,w in alt.items()})
            target=weights(sample[test], raw)@raw[test]
            baseline=train_cand["history_1"]
            self.emit("heldout_context", fold=fold, group=key,
                      semantic_best_round=fit_best_t, semantic_match=fit_best_score)
            self.proxy_groups[fold][key] = (layer, e, {})
            for name, vec in {"baseline": baseline, **train_cand}.items():
                matched = equal_norm(vec,baseline)
                native_dot = float(torch.dot(vec,target))
                matched_dot = float(torch.dot(matched,target))
                self.emit("heldout_updates", fold=fold, group=key, candidate=name,
                          fit_clients=int(train.sum()), held_clients=int(test.sum()),
                          held_norm=float(norm(target)), candidate_norm=float(norm(vec)),
                          cosine=cosine(vec,target), native_dot=native_dot,
                          equal_norm_dot=matched_dot)
                for i in np.flatnonzero(held):
                    self.emit("heldout_clients", fold=fold, group=key, candidate=name, client=self.ids[i],
                              held_norm=float(local_norm[i]), cosine=cosine(vec,raw[i]),
                              native_dot=float(torch.dot(vec,raw[i])),
                              equal_norm_dot=float(torch.dot(matched,raw[i])))
                self.proxy_groups[fold][key][2][name] = (native_dot, float(norm(vec))**2,
                                                   float(norm(target))**2, matched_dot, float(norm(matched))**2)
        # Whole expert and layer summaries: energy is aggregated, not means of norms.
        self.summaries[(layer,e)].append((sn**2,pn**2,rn**2,float(norm(weighted))**2,par_norm**2))
        self.expert_routes[(layer,e)]=(float(counts.sum()),float(gates.sum()),float(cls_counts.sum()),
                                       float(cls_gate.sum()),float(expert_grad.sum()))
        # Append *after* all current-round comparisons to exclude look-ahead.
        if pn > EPS and p.sum():
            self.memory[key].append((self.t, v.detach().cpu(), p.copy(), gp.copy()))

    def finish(self, server, current, next_state):
        for (layer,e), terms in self.summaries.items():
            a=np.sqrt(np.sum(terms,axis=0))
            activation,gate,cls,cls_gate,grad_mass=self.expert_routes[(layer,e)]
            same_layer=[np.sum(v,axis=0) for (l,_),v in self.summaries.items() if l==layer]
            layer_energy=np.sum(same_layer,axis=0)
            self.emit("experts", layer=layer+1, expert=e, solved_norm=a[0], fresh_norm=a[1],
                      retained_history_norm=a[2], fedavg_norm=a[3], parameter_norm=a[4],
                      server_step_norm=self.step*a[0], relative_step=self.step*a[0]/max(EPS,a[4]),
                      solved_energy_share=a[0]**2/max(EPS,layer_energy[0]),
                      fedavg_energy_share=a[3]**2/max(EPS,layer_energy[3]),
                      gradient_mass=grad_mass,
                      gradient_mass_share=grad_mass/max(EPS,sum(v[4] for (l,_),v in self.expert_routes.items() if l==layer)),
                      activation=activation, gate_mass=gate, cls_activation=cls, cls_gate_mass=cls_gate)
        for layer in sorted({l for l,e in self.summaries}):
            a=np.sqrt(np.sum([np.sum(v,axis=0) for (l,e),v in self.summaries.items() if l==layer],axis=0))
            self.emit("layers", layer=layer+1, solved_norm=a[0], fresh_norm=a[1],
                      retained_history_norm=a[2], fedavg_norm=a[3], parameter_norm=a[4],
                      server_step_norm=self.step*a[0], relative_step=self.step*a[0]/max(EPS,a[4]))
        for fold, groups in self.proxy_groups.items():
            self.aggregate_proxy(fold, groups)
        self.flush()

    def aggregate_proxy(self, fold, groups):
        """Combine inner products and squared norms across disjoint groups.
        This gives true concatenated-vector cosine, not a mean of group cosines.
        Layer/expert ablations leave all other groups at the fit-only baseline.
        """
        keys=list(groups)
        names=sorted({n for _,_,d in groups.values() for n in d})
        layers=sorted({l for l,_,_ in groups.values()})
        experts=sorted({(l,e) for l,e,_ in groups.values()})
        def report(scope, name, subset, select):
            values=[]
            explicit=0
            for k in subset:
                l,e,d=groups[k]
                requested=select(l,e)
                explicit+=int(requested in d)
                values.append(d.get(requested,d["baseline"]))
            dot,nsq,tsq,mdot,msq=np.sum(values,axis=0)
            base_dot,base_nsq,_,base_mdot,_=np.sum([groups[k][2]["baseline"] for k in subset],axis=0)
            base_cos=base_dot/np.sqrt(base_nsq*tsq) if base_nsq*tsq>EPS else float("nan")
            candidate_cos=dot/np.sqrt(nsq*tsq) if nsq*tsq>EPS else float("nan")
            self.emit("heldout_summary", fold=fold, scope=scope, candidate=name,
                      groups=len(subset), explicit_groups=explicit,
                      native_dot=dot, equal_norm_dot=mdot, native_dot_delta=dot-base_dot,
                      equal_norm_dot_delta=mdot-base_mdot, cosine_delta=candidate_cos-base_cos,
                      candidate_norm=np.sqrt(nsq), held_norm=np.sqrt(tsq),
                      cosine=dot/np.sqrt(nsq*tsq) if nsq*tsq>EPS else float("nan"),
                      equal_norm_cosine=mdot/np.sqrt(msq*tsq) if msq*tsq>EPS else float("nan"))
        for name in names:
            report("all_experts",name,keys,lambda l,e: name)
            for layer in layers:
                report(f"layer_{layer+1}",name,[k for k in keys if groups[k][0]==layer],lambda l,e: name)
            for layer,expert in experts:
                report(f"expert_{layer+1}_{expert}",name,[k for k in keys if groups[k][:2]==(layer,expert)],lambda l,e: name)
        for layer in layers:
            report("all_experts",f"only_layer_{layer+1}",keys,lambda l,e: "baseline" if l==layer else "no_expert")
            report("all_experts",f"without_layer_{layer+1}",keys,lambda l,e: "no_expert" if l==layer else "baseline")
        for layer,expert in experts:
            report("all_experts",f"without_expert_{layer+1}_{expert}",keys,
                   lambda l,e: "no_expert" if (l,e)==(layer,expert) else "baseline")
