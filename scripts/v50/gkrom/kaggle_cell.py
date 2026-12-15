# GKROM concept folds 2-4 (preregistered analysis G1/G2, osf.io/zrhn6), manuscript v50.
# One Kaggle notebook per fold: GPU T4 x1 or P100, Internet ON, dataset "gkrom-v50-kaggle" attached.
# The run stops itself after MAX_HOURS and saves its state; to continue, add this notebook's previous output
# as an input ("Add Input" -> Your Work -> this notebook) and run again. No test score is computed until epoch 500.
FOLD = 2            # 2, 3 or 4
MAX_HOURS = 11.0    # Kaggle sessions end at 12 h
import os, sys, glob, json, shutil, hashlib, subprocess, time, platform
SRC = [d for d in glob.glob('/kaggle/input/**/gkrom_v50_kaggle', recursive=True)][0]
W, OUT = '/kaggle/working/run', '/kaggle/working/v50_out'
if not os.path.exists(W): shutil.copytree(SRC, W)
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_geometric'], check=True)
# 1. integrity: every code and data file must match the hashes fixed in the bundle
H = json.load(open(f'{W}/HASHES.json'))
bad = [p for p, h in H.items() if hashlib.sha256(open(f'{W}/{p}', 'rb').read()).hexdigest() != h]
assert not bad, f'hash mismatch: {bad}'
print('hash check passed for', len(H), 'files')
# 2. resume: pick up the state file of an earlier session of this notebook, if attached
prev = [f for f in glob.glob(f'/kaggle/input/**/v50_out/state_fold{FOLD}.pt', recursive=True)]
if prev and not os.path.exists(f'{OUT}/state_fold{FOLD}.pt'):
    d = os.path.dirname(prev[0])
    for f in glob.glob(f'{d}/*fold{FOLD}*') + glob.glob(f'{d}/session_*.json'): shutil.copy(f, OUT)
    print('resuming from', d)
# 3. session record (platform timestamps for Supplementary Table S1)
sess = {'fold': FOLD, 'start_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'host': platform.node(),
        'gpu': subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(),
        'kaggle_kernel_run_type': os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), 'hash_check': 'passed'}
import torch, torch_geometric; sess.update(torch=torch.__version__, pyg=torch_geometric.__version__, cuda=torch.version.cuda)
# 4. train (released GKROM hyperparameters: 500 epochs, batch 4, lr 1e-6, alpha = beta = 0.5, seed 25)
os.chdir(f'{W}/gkrom')
cmd = [sys.executable, '-u', 'train_v50.py', '--tag', f'fold{FOLD}', '--split_dir', f'v45_folds/k{FOLD}', '--out_dir', OUT, '--max_hours', str(MAX_HOURS)]
with open(f'{OUT}/log_fold{FOLD}.txt', 'a') as log:
    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
sess.update(end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), returncode=rc,
            last_progress=open(f'{OUT}/progress_fold{FOLD}.jsonl').read().strip().splitlines()[-1])
json.dump(sess, open(f'{OUT}/session_fold{FOLD}_{int(time.time())}.json', 'w'), indent=1)
print(json.dumps(sess, indent=1))
print(open(f'{OUT}/log_fold{FOLD}.txt').read()[-1500:])
# 5. when all three folds are done: put pred_fold2.csv, pred_fold3.csv, pred_fold4.csv in one folder and run
#    PRED_DIRS=prior:<that folder> python gkrom_eval_v50.py   (from the bundle root; needs sentence-transformers)
