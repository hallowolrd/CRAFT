"""Run paired conflict ablations from the repository root."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from run_reliable import compare

MODES = ('original','soft','fixed','adaptive_ref','full')


def check(paths, T):
    ref = None
    for path in paths:
        diag = json.loads((path/'summary.json').read_text(encoding='utf8'))['diagnostics']
        key = (diag['partition_sha256'], diag['init_model_digest'])
        if not all(key) or (ref is not None and ref != key):
            raise ValueError(f'{path}: partition or initialization mismatch')
        ref = key
        with (path/'conflict.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        keys = {(int(r['round']),r['group']) for r in rows}
        if (len(rows)!=24*(T+1) or len(keys)!=len(rows) or
            {t for t,g in keys} != set(range(T+1)) or len({g for t,g in keys})!=24):
            raise ValueError(f'{path}: incomplete group diagnostics')
        print(path.name, 'p10/p50/p90 across groups and rounds')
        for k in ['C','A','gate','cos_avg','norm','residual']:
            xs = sorted(float(r[k]) for r in rows if r[k]!='' and int(r['usable'])>=2)
            if xs:
                print(k, *(f'{xs[round((len(xs)-1)*q)]:.5g}' for q in [.1,.5,.9]))
        valid = [r for r in rows if r['C'] and r['cos_avg']]
        if valid:
            mid = statistics.median(float(r['C']) for r in valid)
            for label, group in [('low', [r for r in valid if float(r['C'])<=mid]),
                                 ('high',[r for r in valid if float(r['C'])>mid])]:
                if group:
                    print(label, len(group), 'mean cos_avg', statistics.mean(float(r['cos_avg']) for r in group))
                    paired = [float(r['full_cos_same'])-float(r['cos_avg'])
                              for r in group if r.get('full_cos_same')]
                    if paired:
                        print('same-upload mean delta cosine (full - original)',statistics.mean(paired))
    compare(paths,T)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=77)
    p.add_argument('--T', type=int, default=500)
    p.add_argument('--tau', type=float, default=.01)
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--out', type=Path)
    p.add_argument('--compare', nargs='+', type=Path)
    a = p.parse_args()
    if a.compare:
        return check(a.compare,a.T)
    if not math.isfinite(a.tau) or a.tau<=0 or a.T<0:
        p.error('Invalid tau or T')
    out = (a.out or Path('outputs',f'conflict_s{a.seed}_T{a.T}_tau{a.tau}')).resolve()
    paths = [out/m for m in a.modes]
    if len(set(paths))!=len(paths) or any(x.exists() for x in paths):
        p.error('Use unique modes and fresh output paths or --compare')
    for mode in a.modes:
        subprocess.run([sys.executable,'algorithms/expert_conflict.py',
            '--cfg','cfgs/cifar10_switch_vit_official.yaml','--m','200','--frac','20',
            '--seed',str(a.seed),'--T',str(a.T),'--expert_rho_mode','sample_count',
            '--conflict_mode',mode,'--conflict_tau',str(a.tau),'--output_dir',str(out),
            '--run_name',mode], check=True)
    check(paths,a.T)


if __name__ == '__main__':
    main()
