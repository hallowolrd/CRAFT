"""Three read-only experiments: route-pair geometry, prequential prediction,
and fixed-checkpoint finite-population variance/accuracy probes.

No candidate, oracle upload, or prediction is used by the real aggregator.
"""
import copy
import csv
import os
import random
from contextlib import contextmanager
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from fed.route_pair_collector import expert_groups, flatten_update
from fed.route_vr_math import (RouteCache, METHODS, PREDICTORS, EPS, norm,
                               cosine, errors, ht_estimates, sample_fedavg)


@contextmanager
def isolated_rng(device):
    """Restore every RNG used by the real clients and their selection."""
    py, np_state = random.getstate(), np.random.get_state()
    dev = torch.device(device)
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda):
        try:
            yield cuda
        finally:
            random.setstate(py)
            np.random.set_state(np_state)


def seed_shadow(seed, cuda):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.random.default_generator.manual_seed(seed)
    for i in cuda:
        torch.cuda.default_generators[i].manual_seed(seed)


def _mean(xs):
    good = [x for x in xs if np.isfinite(x)]
    return float(np.mean(good)) if good else float('nan')


def _corr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0,1]) if ok.sum() > 2 and np.std(x[ok]) > EPS and np.std(y[ok]) > EPS else float('nan')


def _age_bin(a):
    if a < 0: return 'cold'
    if a <= 5: return '1-5'
    if a <= 10: return '6-10'
    if a <= 20: return '11-20'
    return '21+'


class CSVs:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def write(self, table, rows):
        if not rows:
            return
        path = os.path.join(self.root, table+'.csv')
        exists = os.path.isfile(path) and os.path.getsize(path) > 0
        with open(path, 'a', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if not exists:
                writer.writeheader()
            writer.writerows(rows)


class RouteVRDiagnostics:
    def __init__(self, cfg, model):
        self.cfg = cfg
        if str(cfg.alg) != 'expert_craft':
            raise ValueError('route_vr_diagnostics requires expert_craft')
        if str(getattr(cfg,'data_protocol','')) != 'cifar10_official':
            raise ValueError('route_vr_diagnostics requires the official CIFAR-10 protocol')
        if float(getattr(cfg,'momentum',0)) or float(getattr(cfg,'weight_decay',0)):
            raise ValueError('exact route decomposition requires plain SGD (momentum=weight_decay=0)')
        if torch.device(cfg.device).type not in ('cpu','cuda'):
            raise ValueError('RNG-isolated route VR probe supports CPU or CUDA')
        self.groups = expert_groups(model, cfg.route_vr_scope)
        self.cache = {g.key: RouteCache(g.dim,g.partners,float(cfg.route_vr_beta)) for g in self.groups}
        self.p = np.asarray(cfg.rho, dtype=np.float64)
        if len(self.p) != int(cfg.m) or not np.all(self.p>0):
            raise ValueError('requires positive data mass for all clients')
        self.p = (self.p / self.p.sum()).astype(np.float32)
        self.wanted = {int(x) for x in str(cfg.route_vr_probe_rounds or '').split(',') if x.strip()}
        if any(t < 0 for t in self.wanted):
            raise ValueError('negative probe rounds are invalid')
        self.repeats = int(cfg.route_vr_repeats)
        self.interval = int(cfg.route_vr_pair_interval)
        self.probe_lr = float(cfg.route_vr_probe_lr)
        if self.repeats < 2 or self.interval < 1 or not np.isfinite(self.probe_lr) or self.probe_lr <= 0:
            raise ValueError('invalid route VR repeat count, interval or raw probe step')
        self.csv = CSVs(os.path.join(cfg.dir_res,'diagnostics','route_variance'))
        self.fresh = {}
        self.last_round = -1

    def before_aggregate(self, t, server, clients, res, dataset, log):
        if t <= self.last_round:
            raise RuntimeError('route VR diagnostics called twice or out of order')
        # Oracle and online predictions must use exactly the same pre-round cache.
        if t in self.wanted:
            log.info(f'[route-vr] pre-aggregate round {t}: isolated all-client probe ({self.repeats} subsets)')
            self.probe(t, server, clients, len(res['selected_clients']), dataset, log)
        self.observe(t, server.state, res)
        self.last_round = t

    def observe(self, t, global_state, res):
        """R1/R2: score all true uploads BEFORE updating any cache/template."""
        names = ('combinations','decomposition','prediction','combination_similarity',
                 'client_similarity','template_temporal','residual_summary','prediction_summary')
        rows = {name: [] for name in names}
        ids = [int(x) for x in res['selected_clients']]
        measured = res['route_pair_clients']
        global_state = {k:v.detach().cpu() for k,v in global_state.items()}
        before = {k:c.templates() for k,c in self.cache.items()}
        records_all = {}
        for g in self.groups:
            cache = self.cache[g.key]
            recs = {}
            raw_res = {name: [] for name in METHODS}
            for cid in ids:
                r = dict(measured[cid][g.key])
                d = flatten_update(g, res['models'][cid],global_state)
                r['delta'] = d
                recs[cid] = r
                part_sum = r['parts'].sum(axis=0)
                err = errors(part_sum,d)
                rows['decomposition'].append(dict(round=t,group=g.key,client=cid,**err,
                    total_tokens=int(r['counts'].sum()), total_gate=float(r['gate'].sum()),
                    total_exposure=float(r['exposure'].sum()), route_exposure=float(r['route_exposure'].sum()),
                    task_tokens=int(r['task_counts'].sum()), task_gate=float(r['task_gate'].sum())))
                for j, partner in enumerate(g.partners):
                    rows['combinations'].append(dict(round=t,group=g.key,layer=g.layer,expert=g.expert,
                        partner=partner,client=cid,count=int(r['counts'][j]),gate_mass=float(r['gate'][j]),
                        route_exposure=float(r['route_exposure'][j]),task_count=int(r['task_counts'][j]),
                        task_gate=float(r['task_gate'][j]),exposure=float(r['exposure'][j]),update_norm=norm(r['parts'][j]),
                        update_per_exposure=norm(r['parts'][j])/r['exposure'][j] if r['exposure'][j]>EPS else float('nan'),
                        gate_fraction=float(r['gate'][j]/r['gate'].sum()) if r['gate'].sum()>EPS else float('nan')))
                predictions = cache.predict(cid, before[g.key])
                old = cache.last.get(cid)
                age = t-old['round'] if old else -1
                raw_res['ht_raw'].append(len(self.p)*self.p[cid]*d)
                for method,pred in predictions.items():
                    raw_res[method].append(len(self.p)*self.p[cid]*(d-pred))
                    rows['prediction'].append(dict(round=t,group=g.key,layer=g.layer,expert=g.expert,
                        client=cid,method=method,history_round=old['round'] if old else -1,age=age,
                        age_bin=_age_bin(age),seen=int(old is not None),**errors(pred,d),
                        correction_norm=norm(pred-predictions['cache_last']),
                        route_temporal_cos=cosine(r['exposure'],old['exposure']) if old else float('nan')))
            for method,rv in raw_res.items():
                rmat = np.stack(rv)
                center = rmat-rmat.mean(axis=0)
                rows['residual_summary'].append(dict(round=t,group=g.key,method=method,clients=len(ids),
                    residual_mean_norm=norm(rmat.mean(axis=0)),
                    residual_mean_sq=float(np.einsum('ij,ij->',rmat,rmat,dtype=np.float64)/len(ids)),
                    sample_trace_cov=float(np.einsum('ij,ij->',center,center,dtype=np.float64)/max(1,len(ids)-1))))
            if t % self.interval == 0 or t in (0,1,self.cfg.T):
                self.geometry(t,g,ids,recs,rows)
            records_all[g.key] = recs
        # Pool predicted/true vector contributions across groups without
        # averaging undefined zero-vector cosines. Keep cold starts separate.
        for method in PREDICTORS:
            mrows=[r for r in rows['prediction'] if r['method']==method]
            for age_bin in ('cold','1-5','6-10','11-20','21+','all_seen'):
                rs=[r for r in mrows if (r['seen'] if age_bin=='all_seen' else r['age_bin']==age_bin)]
                if not rs:
                    continue
                sse=sum(r['squared_error'] for r in rs)
                a2=sum(r['actual_norm']**2 for r in rs); b2=sum(r['pred_norm']**2 for r in rs)
                dot=sum(r['cosine']*r['actual_norm']*r['pred_norm'] for r in rs if np.isfinite(r['cosine']))
                rows['prediction_summary'].append(dict(round=t,method=method,age_bin=age_bin,observations=len(rs),
                    mean_squared_error=sse/len(rs),pooled_relative_error=np.sqrt(sse/a2) if a2>EPS else float('nan'),
                    pooled_cos=dot/np.sqrt(a2*b2) if a2*b2>EPS else float('nan'),
                    mean_norm_relative_error=_mean([r['norm_relative_error'] for r in rs])))
        # Only ordinary participants enter history; oracle uploads never do.
        for g in self.groups:
            recs = records_all[g.key]
            old,v = self.cache[g.key].update(t,recs,self.p)
            for j, partner in enumerate((-1,)+g.partners):
                if j == 0:
                    total = sum(float(self.p[c])*r['exposure'].sum() for c,r in recs.items())
                    fresh = sum((self.p[c]*r['delta'] for c,r in recs.items()), np.zeros(g.dim,np.float32))
                else:
                    total = sum(float(self.p[c])*r['exposure'][j-1] for c,r in recs.items())
                    fresh = sum((self.p[c]*r['parts'][j-1] for c,r in recs.items()), np.zeros(g.dim,np.float32))
                key=(g.key,partner)
                previous=self.fresh.get(key)
                current=fresh/total if total>EPS else None
                rows['template_temporal'].append(dict(round=t,group=g.key,partner=partner,
                    current_exposure=total,ema_exposure=self.cache[g.key].mass[j],
                    old_template_norm=norm(old[j]),new_template_norm=norm(v[j]),
                    ema_cos=cosine(old[j],v[j]),ema_change_norm=norm(v[j]-old[j]),
                    fresh_previous_round=previous[0] if previous else -1,
                    fresh_cos=cosine(current,previous[1]) if current is not None and previous else float('nan')))
                if current is not None:
                    self.fresh[key]=(t,current)
        for name,table in rows.items():
            self.csv.write(name,table)

    def geometry(self,t,g,ids,recs,rows):
        # Gram over normalized pair updates. Cross-client same/different pair
        # and same-client different pair are kept separate, not conflated.
        k=len(g.partners)
        x=np.concatenate([recs[c]['parts'] for c in ids],axis=0)
        norms=np.linalg.norm(x,axis=1)
        unit=x/np.maximum(norms[:,None],EPS)
        gram=unit@unit.T
        bins=defaultdict(list)
        for a in range(len(x)):
            for b in range(a+1,len(x)):
                if norms[a]<=EPS or norms[b]<=EPS:
                    continue
                ia,ja=divmod(a,k); ib,jb=divmod(b,k)
                if ia==ib:
                    bins['within_client_different_pair'].append(float(gram[a,b]))
                elif ja==jb:
                    bins['cross_client_same_pair'].append(float(gram[a,b]))
                    bins[f'cross_client_same_partner_{g.partners[ja]}'].append(float(gram[a,b]))
                else:
                    bins['cross_client_different_pair'].append(float(gram[a,b]))
        for metric in ['within_client_different_pair','cross_client_same_pair','cross_client_different_pair']+[f'cross_client_same_partner_{p}' for p in g.partners]:
            vals=bins[metric]
            rows['combination_similarity'].append(dict(round=t,group=g.key,comparison=metric,
                valid_pairs=len(vals),mean_cos=_mean(vals),negative_fraction=float(np.mean(np.asarray(vals)<0)) if vals else float('nan')))
        route_cos=[];gate_cos=[];update_cos=[]
        for i,c in enumerate(ids):
            for d in ids[i+1:]:
                rcos=cosine(recs[c]['exposure'],recs[d]['exposure'])
                ucos=cosine(recs[c]['delta'],recs[d]['delta'])
                gcos=cosine(recs[c]['gate'],recs[d]['gate'])
                route_cos.append(rcos);gate_cos.append(gcos);update_cos.append(ucos)
                rows['client_similarity'].append(dict(round=t,group=g.key,client_a=c,client_b=d,
                    route_profile_cos=rcos,raw_gate_profile_cos=gcos,update_cos=ucos))
        rows['combination_similarity'].append(dict(round=t,group=g.key,comparison='route_update_pearson',
            valid_pairs=sum(np.isfinite(a) and np.isfinite(b) for a,b in zip(route_cos,update_cos)),
            mean_cos=_corr(route_cos,update_cos),negative_fraction=float('nan')))
        rows['combination_similarity'].append(dict(round=t,group=g.key,comparison='raw_gate_update_pearson',
            valid_pairs=sum(np.isfinite(a) and np.isfinite(b) for a,b in zip(gate_cos,update_cos)),
            mean_cos=_corr(gate_cos,update_cos),negative_fraction=float('nan')))

    def probe(self,t,server,clients,m,dataset,log):
        """R3: train all population clients in a separate RNG stream.

        Each shadow upload begins at frozen theta_t. No route hooks, no real
        history update. Fixed full-population raw FedAvg delta outside scope.
        """
        n=len(self.p)
        base={k:v.detach().cpu().clone() for k,v in server.state.items()}
        checkpoint_dir=os.path.join(self.csv.root,'checkpoints')
        os.makedirs(checkpoint_dir,exist_ok=True)
        torch.save(dict(round=t,model=base,population_weights=self.p.tolist(),
                        seed=int(self.cfg.seed),scope=self.cfg.route_vr_scope),
                   os.path.join(checkpoint_dir,f'round_{t}_pre_aggregate.pt'))
        mean={k:torch.zeros_like(v) for k,v in base.items() if v.is_floating_point()}
        actual={g.key:np.empty((n,g.dim),np.float32) for g in self.groups}
        # Pre-round templates remain frozen; no shadow client may enter cache.
        frozen={k:c.templates() for k,c in self.cache.items()}
        rng=np.random.default_rng(int(self.cfg.seed)+900001+int(t))
        subsets=[rng.choice(n,m,replace=False) for _ in range(self.repeats)]
        self.csv.write('probe_subsets',[dict(round=t,trial=j,clients=' '.join(map(str,ids))) for j,ids in enumerate(subsets)])
        with isolated_rng(self.cfg.device) as cuda:
            for cid in range(n):
                seed_shadow((int(self.cfg.seed)+1000003*(t+1)+9176*cid) % (2**32),cuda)
                upload=clients.local_update(server.model,[cid],t,shadow=True)['models'][cid]
                # Store only target expert deltas and one mean of other params.
                for g in self.groups:
                    actual[g.key][cid]=flatten_update(g,upload,base)
                for name in mean:
                    mean[name].add_(upload[name].detach().cpu()-base[name],alpha=float(self.p[cid]))
                del upload
                if (cid+1)%max(1,n//5)==0 or cid+1==n:
                    log.info(f'[route-vr] round {t}: shadow uploads {cid+1}/{n}')
            loader=DataLoader(dataset['server_test'],batch_size=int(self.cfg.server_eval_bs),shuffle=False,
                              num_workers=0,generator=torch.Generator().manual_seed(54321+t))
            model=copy.deepcopy(server.model).eval()
            fixed={name:base[name]+mean[name] if name in mean else base[name] for name in base}
            model.load_state_dict(fixed)
            reference={g.key:self.p@actual[g.key] for g in self.groups}
            self.apply_scope(model,base,reference)
            perf=[];classes=[];summaries=[];metrics=[]
            self.score(t,'population_reference',-1,model,loader,perf,classes)
            self.performance_summary(t,'population_reference',perf,classes)
            for method in ('sample_fedavg',)+METHODS:
                log.info(f'[route-vr] round {t}: {method}, {self.repeats} fixed-model evaluations')
                candidates={}
                pool_sq=np.zeros(self.repeats);pool_norm=np.zeros(self.repeats);pool_dot=np.zeros(self.repeats)
                pool_ref=0.;pool_exact=0.;pool_emp=0.
                for g in self.groups:
                    x=actual[g.key]; ref=reference[g.key]
                    if method=='sample_fedavg':
                        est=sample_fedavg(x,self.p,subsets); exact=float('nan')
                    else:
                        proxy=np.zeros_like(x) if method=='ht_raw' else np.stack([
                            self.cache[g.key].predict(c,frozen[g.key])[method] for c in range(n)])
                        est,exact=ht_estimates(x,proxy,self.p,subsets)
                        del proxy
                    candidates[g.key]=est
                    center=est-est.mean(axis=0)
                    variance=float(np.einsum('ij,ij->',center,center,dtype=np.float64)/max(1,self.repeats-1))
                    mse=[]
                    for j,e in enumerate(est):
                        er=errors(e,ref);mse.append(er['squared_error'])
                        metrics.append(dict(round=t,method=method,trial=j,group=g.key,**er))
                        pool_sq[j]+=er['squared_error'];pool_norm[j]+=er['pred_norm']**2
                        pool_dot[j]+=float(np.dot(e,ref))
                    r2=norm(ref)**2
                    pool_ref+=r2;pool_emp+=variance;pool_exact+=exact
                    summaries.append(dict(round=t,method=method,group=g.key,repeats=self.repeats,
                        exact_trace_cov=exact,empirical_trace_cov=variance,mean_squared_error=float(np.mean(mse)),
                        mean_relative_error=_mean([np.sqrt(q)/np.sqrt(r2) if r2>EPS else float('nan') for q in mse]),
                        reference_norm=np.sqrt(r2)))
                    del center
                for j in range(self.repeats):
                    r,a=np.sqrt(pool_ref),np.sqrt(pool_norm[j]);err=np.sqrt(pool_sq[j])
                    metrics.append(dict(round=t,method=method,trial=j,group='all_target',pred_norm=a,actual_norm=r,
                        error_norm=err,squared_error=pool_sq[j],relative_error=err/r if r>EPS else float('nan'),
                        norm_relative_error=abs(a-r)/r if r>EPS else float('nan'),cosine=pool_dot[j]/(a*r) if a*r>EPS else float('nan')))
                    self.apply_scope(model,base,{key:v[j] for key,v in candidates.items()})
                    self.score(t,method,j,model,loader,perf,classes)
                summaries.append(dict(round=t,method=method,group='all_target',repeats=self.repeats,
                    exact_trace_cov=pool_exact,empirical_trace_cov=pool_emp,mean_squared_error=float(pool_sq.mean()),
                    mean_relative_error=float(np.sqrt(pool_sq).mean()/np.sqrt(pool_ref)) if pool_ref>EPS else float('nan'),
                    reference_norm=np.sqrt(pool_ref)))
                # Flush per method, so interrupted runs retain finished probes.
                self.csv.write('sampling_updates',metrics);metrics.clear()
                self.csv.write('sampling_summary',summaries);summaries.clear()
                self.csv.write('sampling_performance',perf);self.csv.write('sampling_classes',classes)
                self.performance_summary(t,method,perf,classes)
                perf.clear();classes.clear();del candidates
            del model

    @torch.no_grad()
    def apply_scope(self,model,base,updates):
        state=model.state_dict()
        for g in self.groups:
            pos=0
            for name,shape,size in zip(g.names,g.shapes,g.sizes):
                step=torch.from_numpy(updates[g.key][pos:pos+size].reshape(shape))
                val=base[name]+self.probe_lr*step
                state[name].copy_(val.to(device=state[name].device,dtype=state[name].dtype))
                pos+=size

    @torch.inference_mode()
    def score(self,t,method,trial,model,loader,perf,classes):
        device=next(model.parameters()).device
        correct=0;total=0;loss=0.;nclass=int(self.cfg.num_classes)
        cls_total=torch.zeros(nclass,dtype=torch.int64);cls_correct=torch.zeros_like(cls_total)
        for data,y in loader:
            data,y=data.to(device),y.to(device).view(-1)
            pred=model(data); hit=pred.argmax(dim=1)==y
            total+=y.numel();correct+=int(hit.sum());loss+=float(model.loss(pred,y))*y.numel()
            cls_total+=torch.bincount(y.cpu(),minlength=nclass)
            cls_correct+=torch.bincount(y[hit].cpu(),minlength=nclass)
        perf.append(dict(round=t,method=method,trial=trial,accuracy=correct/total,loss=loss/total,samples=total))
        for c in range(nclass):
            classes.append(dict(round=t,method=method,trial=trial,cls=c,samples=int(cls_total[c]),
                accuracy=float(cls_correct[c]/cls_total[c]) if cls_total[c]>0 else float('nan')))

    def performance_summary(self,t,method,perf,classes):
        p=[r for r in perf if r['method']==method]
        a=[r['accuracy'] for r in p];l=[r['loss'] for r in p]
        self.csv.write('sampling_performance_summary',[dict(round=t,method=method,repeats=len(a),
            accuracy_mean=np.mean(a),accuracy_std=np.std(a,ddof=1) if len(a)>1 else float('nan'),
            accuracy_min=min(a),accuracy_max=max(a),loss_mean=np.mean(l),loss_std=np.std(l,ddof=1) if len(l)>1 else float('nan'))])
        self.csv.write('sampling_class_summary',[dict(round=t,method=method,cls=c,
            accuracy_mean=_mean(a),accuracy_std=np.std(a,ddof=1) if len(a)>1 else float('nan'))
            for c in range(int(self.cfg.num_classes)) for a in [[r['accuracy'] for r in classes if r['method']==method and r['cls']==c]]])
