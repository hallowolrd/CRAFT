import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))

from expert_craft import ExpertCRAFT
from types import SimpleNamespace
import torch
from omegaconf import OmegaConf
from expert_conflict import base, ConflictCRAFT, MODES, project


def test_conflict():
    torch.set_num_threads(2)
    torch.manual_seed(77)
    g = torch.randn(5, 11, dtype=torch.double)
    g[1] = g[0]
    h = torch.nn.functional.normalize(torch.randn_like(g[0]), dim=0)
    p = g.new_tensor([1,2,3,4,5])/15
    U = torch.nn.functional.normalize(g)
    a = p @ g
    d, s = project(g, p, h, 'full', .01)
    pairs = [(i,j) for i in range(5) for j in range(i)]
    c = sum(p[i]*p[j]*max(0., -U[i]@U[j]) for i,j in pairs)/sum(p[i]*p[j] for i,j in pairs)
    torch.testing.assert_close(s['C'], c)
    alpha = c/(.01+c)
    v = (1-alpha)*a/a.norm()+alpha*h
    mu = 1+18*alpha
    direct = torch.linalg.solve(torch.eye(11,dtype=g.dtype)+mu*U.T@U, v+mu*U.T@p)
    torch.testing.assert_close(d, direct, atol=1e-11, rtol=1e-11)
    print('max error', float((d-direct).abs().max()))
    for sign in (1,-1):
        d,s = project(torch.stack([h,sign*h]),g.new_tensor([.5,.5]),h*0,'full',.01)
        assert torch.isfinite(d).all() and abs(float(s['C'])-int(sign<0))<1e-12
        if sign<0:
            assert d.norm()<1e-10
    cfg = OmegaConf.load(ROOT / 'cfgs/cifar10_switch_vit_official.yaml')
    cfg.update(dict(device='cpu',num_classes=10,m=200,bs=2,sample_weights=[.005]*200,
                    conflict_tau=.01, conflict_mode='full', expert_rho_mode='sample_count'))
    model = base.build_switch_vit(cfg)
    model.loss = torch.nn.CrossEntropyLoss()
    data = {'train':torch.utils.data.TensorDataset(torch.randn(10,3,32,32),torch.arange(10)),
            'split_dict':{i:list(range(i%4+1)) for i in range(200)}}
    clients = base.Clients(cfg,data)
    alg = ConflictCRAFT(cfg, model)
    for n in (0,1):
        x = torch.zeros_like(g)
        x[:n] = g[:n]
        alg.key = 'test'
        assert torch.equal(alg._solve_layer_group_update(x,p,h),x.sum(0))
    def server(m):
        return SimpleNamespace(model=m,state=m.state_dict(),cfg=cfg)
    for t in range(2):
        res = clients.local_update(model,list(range(199,179,-1)),t)
        ref = copy.deepcopy(model)
        ExpertCRAFT(cfg,ref).aggregate(server(ref),res)
        for mode in MODES:
            cfg.conflict_mode = mode
            m = model if mode=='full' else copy.deepcopy(model)
            obj = alg if mode=='full' else ConflictCRAFT(cfg,m)
            obj.aggregate(server(m),res)
            assert len(obj.rows)==24
            for k,x in ref.state_dict().items():
                if mode=='original' or k not in obj.expert_names:
                    assert torch.equal(x,m.state_dict()[k]), k
    print('PASS: two rounds, 20 clients, 24 groups, original and shared equality')


if __name__ == '__main__':
    test_conflict()
