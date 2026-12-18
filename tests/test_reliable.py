import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))

from expert_craft import ExpertCRAFT
import torch
from types import SimpleNamespace
from omegaconf import OmegaConf
from expert_reliable import base, ReliableCRAFT, capture_cls, soft_update, reliability

def test_reliable():
    torch.set_num_threads(2)
    torch.manual_seed(77)
    U = torch.nn.functional.normalize(torch.randn(5,11,dtype=torch.float64))
    U[1] = U[0]
    h = torch.randn(11,dtype=U.dtype)
    rho = torch.arange(5,dtype=U.dtype)/10
    r = reliability(U.new_tensor([1,10,0,5,400]),'task')
    d = soft_update(U,rho,h,r,.1)
    direct = torch.linalg.solve(.1*torch.eye(11,dtype=U.dtype)+U.T@(r[:,None]*U),.1*h+U.T@(r*rho))
    torch.testing.assert_close(d,direct,atol=1e-11,rtol=1e-11)
    assert torch.equal(soft_update(U,rho,h,r*0,.1),h)
    print('direct solve max error',float((d-direct).abs().max()))
    cfg=OmegaConf.load(ROOT / 'cfgs/cifar10_switch_vit_official.yaml')
    cfg.update(dict(device='cpu',num_classes=10,m=200,bs=2,sample_weights=[.005]*200,
                    rel_lambda=.1,rel_mode='task',expert_rho_mode='sample_count'))
    model=base.build_switch_vit(cfg)
    model.loss=torch.nn.CrossEntropyLoss()
    original=copy.deepcopy(model)
    alg=ReliableCRAFT(cfg,model)
    assert len(alg.expert_group_ids)==24
    def server(m):
        return SimpleNamespace(model=m,state=m.state_dict(),cfg=cfg)
    data={'train':torch.utils.data.TensorDataset(torch.randn(10,3,32,32),torch.arange(10)),
          'split_dict':{i:list(range(i%4+1)) for i in range(200)}}
    clients=base.Clients(cfg,data)
    cfg.algorithm_needs_activation_counts=True
    with capture_cls():
        for t in range(2):
            model.eval()
            with torch.no_grad():
                model(data['train'].tensors[0][:2])
            res=clients.local_update(model,list(range(199,179,-1)),t)
            for i,c in res['expert_token_counts'].items():
                n=len(data['split_dict'][i])
                assert sum(c.cls)==2*n and all(sum(c[b])==130*n for b in [1,3,5])
            if not t:
                ref=ExpertCRAFT(cfg,original)
                ref.aggregate(server(original),res)
                for mode in ['uniform','all']:
                    other=copy.deepcopy(original)
                    other.load_state_dict(model.state_dict())
                    cfg.rel_mode=mode
                    ReliableCRAFT(cfg,other).aggregate(server(other),res)
                cfg.rel_mode='task'
            alg.aggregate(server(model),res)
            assert len(alg.rows)==24
            if not t:
                for k,v in original.state_dict().items():
                    if k not in alg.expert_names:
                        assert torch.equal(v,model.state_dict()[k]), k
    print('PASS: 20 clients, 24 groups, two rounds, full model, shared FedAvg, CLS, all, uniform')


if __name__ == "__main__":
    test_reliable()
