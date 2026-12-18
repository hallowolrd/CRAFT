"""Run paired comparisons from the CRAFT repository root."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


def compare(dirs, T):
    ref = None
    print('run  final(%)  last50(%)  best(%)  delta_last50(pp)')
    for path in dirs:
        with (path/'results.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        ids = [int(row['round_id']) for row in rows]
        if ids != list(range(T+1)):
            raise ValueError(f'{path}: expected consecutive round IDs 0..{T}')
        schedule = [json.loads(row['selected_clients']) for row in rows]
        if any(len(s)!=20 or len(set(s))!=20 for s in schedule):
            raise ValueError('Expected 20 unique clients per round')
        scores = [float(row['test_acc']) for row in rows]
        if not all(0 <= x <= 100 for x in scores):
            raise ValueError('Invalid test_acc')
        avg = statistics.mean(scores[-50:])
        if ref is None:
            ref = schedule,avg
        if ref[0] != schedule:
            raise ValueError(f'{path}: client schedule mismatch')
        stats = f'{avg:.3f}' if len(rows)>=50 else 'NA'
        delta = f'{avg-ref[1]:+.3f}' if len(rows)>=50 else 'NA'
        print(path.name, f'{scores[-1]:.3f}',stats,f'{max(scores):.3f}',delta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=77)
    p.add_argument('--T',type=int,default=500)
    p.add_argument('--lam',type=float,default=.1)
    p.add_argument('--with-all',action='store_true')
    p.add_argument('--compare',nargs='+',type=Path,help='run directories, baseline first')
    a = p.parse_args()
    if a.compare:
        return compare(a.compare,a.T)
    if not math.isfinite(a.lam) or a.lam<=0 or a.T<0:
        p.error('Invalid lambda or T')
    out = Path('outputs',f'reliable_s{a.seed}_T{a.T}_L{a.lam:g}').resolve()
    out.mkdir(parents=True,exist_ok=True)
    modes=['original','uniform','task']+(['all'] if a.with_all else [])
    common=['--cfg','cfgs/cifar10_switch_vit_official.yaml','--m','200','--frac','20',
            '--seed',str(a.seed),'--T',str(a.T),'--expert_rho_mode','sample_count',
            '--output_dir',str(out)]
    for mode in modes:
        path=out/mode
        if (path/'results.csv').is_file():
            print('Reusing',path)
            continue
        if path.exists():
            raise FileExistsError(f'Inspect incomplete run and move it before retrying: {path}')
        cmd = ['algorithms/expert_craft.py'] if mode=='original' else [
            'algorithms/expert_reliable.py','--rel_mode',mode,'--rel_lambda',str(a.lam)]
        subprocess.run([sys.executable,*cmd,*common,'--run_name',mode],check=True)
    compare([out/m for m in modes],a.T)


if __name__=='__main__':
    main()
