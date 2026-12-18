"""Synthetic rank cutoff probe at the actual FC1 width, CPU float32."""
import math
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))

from expert_conflict import project

torch.set_num_threads(2)
for deg in [5, 2]:
    U = torch.zeros(2, 263168, dtype=torch.float32)
    t = math.radians(deg)
    U[0,0] = 1
    U[1,0], U[1,1] = math.cos(t), math.sin(t)
    p = U.new_tensor([.8,.2])
    original = torch.linalg.pinv(U) @ p
    for mode in ['original','soft','full']:
        d,s = project(U,p,torch.zeros_like(U[0]),mode,.01,original)
        print(deg, mode, 'd[:2]', d[:2].tolist(), 'norm', float(s['norm']),
              'cos_avg',float(s['cos_avg']))
