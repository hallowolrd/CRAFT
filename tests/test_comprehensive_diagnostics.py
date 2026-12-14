"""Run in the normal CRAFT training environment: python -m unittest discover -s tests."""
import copy
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch training environment")
class TestComprehensive(unittest.TestCase):
    def case(self, root, enabled):
        import torch
        from fed.expert_craft import ExpertCRAFT
        from fed.switch_vit import SwitchViT
        cfg = SimpleNamespace(
            m=3, rho=[1, 2, 3], alg="expert_craft", model="switch_vit",
            expert_rho_mode="sample_count", expert_strength_power=0,
            server_lr=.1, shared_server_lr=1., dir_res=root, T=2,
            comprehensive_diagnostics=enabled, diagnostic_interval=1,
            diagnostic_memory=20, aux_loss_coef=0., num_classes=2,
            dim=8, depth=1, num_heads=2, mlp_ratio=2, input_size=8,
            patch_size=4, num_experts=2, top_k=2, moe_layers=[0])
        torch.manual_seed(88)
        net=SwitchViT(cfg)
        net.loss=torch.nn.CrossEntropyLoss()
        alg=ExpertCRAFT(cfg, net)
        return cfg, net, alg

    def test_route_and_gradient_instrumentation(self):
        import torch
        from fed.comprehensive_diagnostics import ClientMeasurements
        from fed.craft_diagnostics import set_current_labels, clear_current_labels
        with tempfile.TemporaryDirectory() as root:
            cfg, net, _=self.case(root,False)
            other=copy.deepcopy(net)
            for m in net.moe_layers():
                m.enable_route_class_counts(2)
            stats=ClientMeasurements(net,2)
            x=torch.randn(3,3,8,8)
            y=torch.tensor([0,1,0])
            try:
                set_current_labels(y)
                pred=net(x)
                loss=net.loss(pred,y)
                loss.backward()
                stats.observe(y,loss)
            finally:
                clear_current_labels()
            pred2=other(x)
            other.loss(pred2,y).backward()
            self.assertTrue(torch.equal(pred,pred2))
            for p,q in zip(net.parameters(),other.parameters()):
                self.assertTrue(torch.equal(p.grad,q.grad))
            output=stats.finish()
            self.assertEqual(int(output["routes"][0][0,0].sum()),6)
            self.assertEqual(int(output["routes"][0][1,0].sum()),24)
            self.assertGreater(output["gradients"]["head"][0],0)

    def test_same_trajectory_and_proxy_outputs(self):
        import numpy as np
        import torch
        with tempfile.TemporaryDirectory() as root:
            cfg, net, alg=self.case(root,True)
            cfg2, net2, alg2=self.case(root,False)
            server=SimpleNamespace(cfg=cfg,model=net,state=net.state_dict())
            reference=SimpleNamespace(cfg=cfg2,model=net2,state=net2.state_dict())
            rng=torch.Generator().manual_seed(999)
            for t in range(3):
                uploads={i:{n: p.clone() - torch.randn(p.shape,generator=rng)*.01
                             for n,p in server.state.items()} for i in range(3)}
                # Zero/single nonzero-client group edge cases on the first round.
                first_group=alg.groups[alg.expert_group_ids[0]]
                if t == 0:
                    for i in (0,1):
                        for n in first_group["names"]:
                            uploads[i][n]=server.state[n].clone()
                if t == 1:
                    for i in (0,1,2):
                        for n in first_group["names"]:
                            uploads[i][n]=server.state[n].clone()
                measurements={}
                for i in range(3):
                    arr=np.ones((2,2,2,2))*(i+1)
                    measurements[i]=dict(labels=np.array([i+1,3-i]),samples=4,batches=1,loss=1.,
                        gradients={alg.groups[k]["key"]:(1.,1.,1.,4.) for k in alg.expert_group_ids},
                        routes={0:arr})
                res=dict(round=t, selected_clients=[0,1,2], models=uploads,
                         comprehensive_clients=measurements)
                rng_before=torch.get_rng_state().clone()
                alg.aggregate(server,res)
                self.assertTrue(torch.equal(rng_before,torch.get_rng_state()))
                alg2.aggregate(reference,res)
                for name in server.state:
                    self.assertTrue(torch.equal(server.state[name],reference.state[name]),name)
                for name in alg.previous_expert_updates:
                    self.assertTrue(torch.equal(alg.previous_expert_updates[name],alg2.previous_expert_updates[name]))
            out=Path(root)/"diagnostics"/"comprehensive"
            with (out/"heldout_summary.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertTrue(any(r["candidate"]=="history_0" for r in rows))
            self.assertTrue(any(r["candidate"]=="without_expert_1_0" for r in rows))
            self.assertTrue((out/"routing.csv").exists())
            self.assertTrue((out/"groups.csv").exists())
