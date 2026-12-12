# v46 DGCPL multi-seed runner for Kaggle (2 GPUs). Outputs in /kaggle/working.
import os, subprocess, json, zlib, base64, threading
import pandas as pd
W = '/kaggle/working'; T = '/kaggle/temp'; os.makedirs(T, exist_ok=True)
B = json.loads(zlib.decompress(base64.b64decode(BLOB)))
sh = lambda c: subprocess.run(c, shell=True, check=True)
if not os.path.exists(f'{T}/DGCPL'):
    sh(f'git clone -q https://github.com/wisejw/DGCPL.git {T}/DGCPL')
    open(f'{T}/p.diff', 'w').write(B['patch']); sh(f'cd {T}/DGCPL && git apply {T}/p.diff')
for ds, cs in B['codes'].items():
    dg = pd.concat([pd.read_csv(f'{T}/DGCPL/data/{ds}/{s}.csv') for s in ('train', 'val', 'test')]).reset_index(drop=True)
    for k, c in enumerate(cs):
        d = f'{T}/folds/k{k}/{ds}'; os.makedirs(d, exist_ok=True)
        for role, s in (('1', 'train'), ('2', 'val'), ('3', 'test')):
            dg[[x == role for x in c]].to_csv(f'{d}/{s}.csv', index=False)
    os.makedirs(f'{T}/DGCPL/best_model/{ds}', exist_ok=True)
print('folds built', flush=True)
SEEDS = [42, 1, 2, 3, 4]
jobs = [(ds, './data', s, f'{ds}_auth_s{s}') for ds in B['codes'] for s in SEEDS]
jobs += [(ds, f'{T}/folds/k{k}', s, f'{ds}_v45k{k}_s{s}') for ds in B['codes'] for k in range(5) for s in SEEDS]
R = f'{W}/dgcpl_multiseed.jsonl'
done = {json.loads(l)['tag'] for l in open(R) if l.strip()} if os.path.exists(R) else set()
todo = [j for j in jobs if j[3] not in done]; print(len(todo), 'jobs', flush=True)
lock = threading.Lock()
def worker(g):
    while True:
        with lock:
            if not todo: return
            ds, dd, s, tag = todo.pop(0)
        r = subprocess.run(f'cd {T}/DGCPL && CUDA_VISIBLE_DEVICES={g} python -u train.py --dataset {ds} --data_dir {dd} --seed {s} --tag {tag} --pred_out {W}/pred_{tag}.csv',
                           shell=True, capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        with lock:
            if line: open(R, 'a').write(line[-1][7:] + '\n'); print('done', tag, flush=True)
            else: print('FAIL', tag, r.stderr[-800:], flush=True)
th = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
[t.start() for t in th]; [t.join() for t in th]
print('ALL JOBS FINISHED', flush=True)
