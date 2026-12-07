import numpy as np
import scipy
import torch

print("scipy", scipy.__version__, "torch", torch.__version__)
from fed.fedavg_wm import FedAvgWM
from fed.moe_nets import ViTMoE
from fed.server import Server
from fed.wm import align_client_state, expert_cost_matrix, moe_prefixes

m = ViTMoE()
sd = m.state_dict()
ps = moe_prefixes(sd)
print("prefixes:", ps)
print("gate:", tuple(sd[ps[0] + ".gate.weight"].shape))
print("exp0 up:", tuple(sd[ps[0] + ".experts.0.0.weight"].shape),
      "dn:", tuple(sd[ps[0] + ".experts.0.2.weight"].shape))
D = expert_cost_matrix(sd, sd, ps[0])
print("self cost diag:", D.diagonal())
print("n elements:", sum(v.numel() for v in sd.values()))
aligned, stats = align_client_state(sd, sd, ps, mode="match")
print("identity-input stats:", stats)
print("aligned gate equals ref:", bool(torch.equal(aligned[ps[0] + ".gate.weight"], sd[ps[0] + ".gate.weight"])))
