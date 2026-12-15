"""Run with the actual CRAFT PyTorch environment (CPU sufficient)."""
import copy
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
class RouteVRIntegration(unittest.TestCase):
    def config(self,root,scope='fc2'):
        return SimpleNamespace(m=3,rho=[.2,.3,.5],alg='expert_craft',dir_res=root,
            data_protocol='cifar10_official',device='cpu',momentum=0.,weight_decay=0.,
            route_vr_scope=scope,route_vr_beta=.9,route_vr_probe_rounds='1',route_vr_repeats=2,
            route_vr_pair_interval=1,route_vr_probe_lr=1.,route_vr_diagnostics=True,
            seed=77,T=2,num_classes=2,dim=8,depth=2,num_heads=2,mlp_ratio=2,
            input_size=8,patch_size=4,num_experts=4,top_k=2,moe_layers=[0,1],server_eval_bs=4)

    def test_decomposition_and_identical_forward_backward_updates(self):
        import torch
        from fed.switch_vit import SwitchViT
        from fed.route_pair_collector import RoutePairCollector,expert_groups,flatten_update
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as root:
            for scope in ['fc2','all']:
                cfg=self.config(root,scope); net=SwitchViT(cfg); control=copy.deepcopy(net)
                base={k:v.clone() for k,v in net.state_dict().items()}
                a=torch.optim.SGD(net.parameters(),lr=.01); b=torch.optim.SGD(control.parameters(),lr=.01)
                collector=RoutePairCollector(net,scope,.01)
                for step in range(3):
                    x=torch.randn(3,3,8,8); y=torch.tensor([0,1,0])
                    a.zero_grad();b.zero_grad();p=net(x);q=control(x)
                    self.assertTrue(torch.equal(p,q))
                    torch.nn.functional.cross_entropy(p,y).backward();torch.nn.functional.cross_entropy(q,y).backward()
                    for x1,x2 in zip(net.parameters(),control.parameters()):
                        self.assertTrue(torch.equal(x1.grad,x2.grad) if x1.grad is not None else x2.grad is None)
                    a.step();b.step()
                rec=collector.finish()
                for k,p in net.state_dict().items(): self.assertTrue(torch.equal(p,control.state_dict()[k]),k)
                import numpy as np
                for g in expert_groups(net,scope):
                    delta=flatten_update(g,net.state_dict(),base)
                    np.testing.assert_allclose(rec[g.key]['parts'].sum(axis=0),delta,atol=2e-7,rtol=1e-3)
                    self.assertTrue((rec[g.key]['task_counts']<=rec[g.key]['counts']).all())
                # Last layer only CLS contributes to classification loss.
                self.assertLess(sum(r['task_counts'].sum() for k,r in rec.items() if k.startswith('blocks.1.')),
                                sum(r['counts'].sum() for k,r in rec.items() if k.startswith('blocks.1.')))

    def test_shadow_probe_cache_rng_and_state_isolation(self):
        import random
        import numpy as np
        import torch
        from fed.switch_vit import SwitchViT
        from fed.route_pair_collector import RoutePairCollector
        from fed.route_vr_diagnostics import RouteVRDiagnostics
        from torch.utils.data import TensorDataset
        import logging
        with tempfile.TemporaryDirectory() as root:
            cfg=self.config(root);torch.manual_seed(5)
            net=SwitchViT(cfg);net.loss=torch.nn.CrossEntropyLoss()
            server=SimpleNamespace(model=net,state=net.state_dict())
            data=TensorDataset(torch.randn(6,3,8,8),torch.tensor([0,1,0,1,0,1]))
            dataset={'server_test':data}
            class Clients:
                def local_update(self,global_model,ids,t,shadow=False):
                    models={};pair={}
                    for i in ids:
                        local=copy.deepcopy(global_model).train()
                        opt=torch.optim.SGD(local.parameters(),lr=.01)
                        collector=None if shadow else RoutePairCollector(local,cfg.route_vr_scope,.01)
                        x,y=data.tensors
                        random.random();np.random.rand();torch.rand(1)
                        opt.zero_grad();local.loss(local(x[i:i+3]),y[i:i+3]).backward();opt.step()
                        models[i]=local.state_dict()
                        if collector: pair[i]=collector.finish()
                    return dict(selected_clients=ids,models=models,route_pair_clients=pair)
            worker=Clients();d=RouteVRDiagnostics(cfg,net);log=logging.getLogger('route_vr_test')
            d.before_aggregate(0,server,worker,worker.local_update(net,[0,1],0),dataset,log)
            res=worker.local_update(net,[1,2],1)
            snapshot={k:v.clone() for k,v in server.state.items()}
            torch_state=torch.get_rng_state().clone();np_state=np.random.get_state();py_state=random.getstate()
            d.before_aggregate(1,server,worker,res,dataset,log)
            self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
            np.testing.assert_equal(np_state,np.random.get_state());self.assertEqual(py_state,random.getstate())
            for k,v in snapshot.items():self.assertTrue(torch.equal(v,server.state[k]))
            for cache in d.cache.values():self.assertEqual(cache.last[0]['round'],0)
            folder=Path(root)/'diagnostics'/'route_variance'
            rows=list(csv.DictReader((folder/'sampling_performance.csv').open()))
            self.assertEqual(len(rows),1+5*2)
            predictions=list(csv.DictReader((folder/'prediction.csv').open()))
            self.assertTrue(any(r['round']=='1' and r['client']=='2' and r['seen']=='0' for r in predictions))

if __name__=='__main__': unittest.main()
