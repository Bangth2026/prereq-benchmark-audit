#!/usr/bin/env python3
"""Run one GKROM concept fold (2, 3 or 4) of the registered analysis G1/G2 (osf.io/zrhn6) on a Kaggle or Colab GPU.
Builds the run folder from a clean clone of github.com/wisejw/GKROM (commit 1880f59) plus train_v50.py and the
concept folds of this repository, checks every file against HASHES.json, resumes from an earlier session's state
file if one is attached, and stops before MAX_HOURS with its state saved. No test score exists before epoch 500.
usage: python kaggle_run.py --fold 2 [--gkrom GKROM] [--out /kaggle/working/v50_out] [--max_hours 11]"""
import argparse, glob, hashlib, json, os, platform, shutil, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--gkrom', default='GKROM')
ap.add_argument('--out', default='/kaggle/working/v50_out'); ap.add_argument('--max_hours', type=float, default=11.0)
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); repo = os.path.abspath(os.path.join(here, '..', '..', '..'))
W = os.path.abspath('gkrom_run'); os.makedirs(a.out, exist_ok=True)
if not os.path.exists(W):
    shutil.copytree(a.gkrom, W, ignore=shutil.ignore_patterns('.git'))
    shutil.copy(f'{here}/train_v50.py', W); shutil.copytree(f'{repo}/data/gkrom-cpl-cd-folds', f'{W}/v45_folds')
H = json.load(open(f'{here}/HASHES.json'))
chk = {p: h for p, h in H.items() if p.startswith('gkrom/') and not p.endswith(('README.md', 'README_v45.md', 'run_all.sh', 'train.py', 'GKROM.png'))}
bad = [p for p, h in chk.items() if not os.path.exists(f'{W}/{p[6:]}') or hashlib.sha256(open(f'{W}/{p[6:]}', 'rb').read()).hexdigest() != h]
assert not bad, f'files differ from HASHES.json: {bad[:10]}'
print(f'hash check passed: {len(chk)} files', flush=True)
k = a.fold
prev = glob.glob(f'/kaggle/input/**/state_fold{k}.pt', recursive=True)
if prev and not os.path.exists(f'{a.out}/state_fold{k}.pt'):
    d = os.path.dirname(prev[0])
    for f in glob.glob(f'{d}/*fold{k}*'): shutil.copy(f, a.out)
    print('resuming from', d, flush=True)
import torch, torch_geometric
sess = {'fold': k, 'start_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'host': platform.node(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', 'torch': torch.__version__,
        'pyg': torch_geometric.__version__, 'cuda': torch.version.cuda, 'hash_check': 'passed',
        'kaggle_kernel_run_type': os.environ.get('KAGGLE_KERNEL_RUN_TYPE')}
assert torch.cuda.is_available(), 'no GPU: switch the accelerator on'
cmd = [sys.executable, '-u', 'train_v50.py', '--tag', f'fold{k}', '--split_dir', f'v45_folds/k{k}', '--out_dir', a.out, '--max_hours', str(a.max_hours)]
with open(f'{a.out}/log_fold{k}.txt', 'a') as log:
    rc = subprocess.run(cmd, cwd=W, stdout=log, stderr=subprocess.STDOUT).returncode
prog = f'{a.out}/progress_fold{k}.jsonl'
sess.update(end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), returncode=rc,
            last_progress=open(prog).read().strip().splitlines()[-1] if os.path.exists(prog) else None)
json.dump(sess, open(f'{a.out}/session_fold{k}_{int(time.time())}.json', 'w'), indent=1)
print(json.dumps(sess, indent=1)); print(open(f'{a.out}/log_fold{k}.txt').read()[-2000:])
