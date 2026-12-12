import subprocess, sys, os, glob, hashlib, json, zlib, base64
T='/content/v48'; os.makedirs(T,exist_ok=True); os.chdir(T)
if not os.path.exists('DGCPL'):
    subprocess.run(['git','clone','-q','https://github.com/wisejw/DGCPL.git','DGCPL'],check=True)
    subprocess.run(['git','-C','DGCPL','checkout','-q','8bfa55ac97b64f29017acf604bc18bb15d0abb68'],check=True)
    subprocess.run(['git','clone','-q','--depth','1','https://github.com/Yale-LILY/LectureBank.git','LectureBank'],check=True)
import numpy as np, pandas as pd
B='LectureBank/LB-Paper/LectureBank2/data/'
def load(p):
    S=set()
    for f in glob.glob(B+f'split/*{p}*'):
        for l in open(f):
            if l.strip(): a,b=map(int,l.strip().split(',')); S.add((a,b))
    return S
E,N=load('positive'),load('negative')
t=pd.read_csv(B+'322topics_final.tsv',sep='|',header=None,names=['id','n'],keep_default_na=False); n2id=dict(zip(t.n.str.strip().str.lower(),t.id))
nm=pd.read_csv('DGCPL/data/LectureBank/concepts_index.csv',header=None,keep_default_na=False)
z={n2id[v.strip().lower()]-1:k for k,v in zip(nm[0],nm[1])}
P={(z[a],z[b]) for a,b in E if a in z and b in z}; Q={(z[a],z[b]) for a,b in N if a in z and b in z}
both=P&Q; P-=both; Q-=both
Qs=sorted(Q); rng=np.random.default_rng(100); neg=[Qs[i] for i in rng.choice(len(Qs),len(P),replace=False)]
df=pd.DataFrame(sorted(P)+neg,columns=['start_concept','end_concept']); df['result']=[1]*len(P)+[0]*len(neg)
df.to_csv('LectureBank_fixed_pairs.csv',index=False)
assert hashlib.sha256(open('LectureBank_fixed_pairs.csv','rb').read()).hexdigest()=='0f0488ca656b9c2408cdf365309284ce256e0ecf34c504c85b91ada8aff78858'

import os, json, numpy as np, pandas as pd

ROOT = "/content/v48"; OUT = f"{ROOT}/folds"
DS = ("University_Course", "LectureBank", "MOOC")


def groups(pairs):
    C = np.array(sorted(set(pairs.start_concept) | set(pairs.end_concept)))
    return dict(zip(C, np.random.default_rng(100).permutation(len(C)) % 5))


def write(d, tr, va, te):
    os.makedirs(d, exist_ok=True)
    for n, x in (("train", tr), ("val", va), ("test", te)):
        x.to_csv(f"{d}/{n}.csv", index=False)


stats = []
for ds in DS:
    dg = pd.concat([pd.read_csv(f"{ROOT}/DGCPL/data/{ds}/{s}.csv") for s in ("train", "val", "test")])
    dg = dg.drop_duplicates().reset_index(drop=True)
    g = groups(dg)
    for k in range(5):
        a, b = dg.start_concept.map(g), dg.end_concept.map(g)
        te = dg[(a == k) | (b == k)].copy()
        te["setting"] = np.where((a[te.index] == k) & (b[te.index] == k), "both_unseen", "one_unseen")
        rest = dg[(a != k) & (b != k)].reset_index(drop=True)
        # B: pair-level validation, nothing dropped
        va = rest.sample(frac=1 / 9, random_state=k); tr = rest.drop(va.index)
        write(f"{OUT}/fixed/{ds}/fold{k}", tr, va, te)
        # C: concept-disjoint validation
        seen = np.array(sorted(c for c in g if g[c] != k and (c in set(rest.start_concept) | set(rest.end_concept))))
        vc = set(np.random.default_rng(200 + k).choice(seen, max(1, len(seen) // 8), replace=False))
        m = rest.start_concept.isin(vc) | rest.end_concept.isin(vc)
        write(f"{OUT}/cval/{ds}/fold{k}", rest[~m], rest[m], te)
        stats.append(dict(benchmark=ds, fold=k, fixed_trainval=len(rest),
                          test=len(te),
                          cval_train=int((~m).sum()), cval_val=int(m.sum()), cval_val_concepts=len(vc)))
# A: corrected LectureBank labels
allp = pd.read_csv(f"{ROOT}/LectureBank_fixed_pairs.csv")
g = groups(allp)
for k in range(5):
    a, b = allp.start_concept.map(g), allp.end_concept.map(g)
    te = allp[(a == k) | (b == k)].copy()
    te["setting"] = np.where((te.start_concept.map(g) == k) & (te.end_concept.map(g) == k), "both_unseen", "one_unseen")
    tr = allp[(a != k) & (b != k)].reset_index(drop=True)
    va = tr.sample(frac=0.1, random_state=k); trn = tr.drop(va.index)
    write(f"{OUT}/lbfix/LectureBank/fold{k}", trn, va, te)
S = pd.DataFrame(stats); S.to_csv(f"{OUT}/fold_stats_v48.csv", index=False); print(S.to_string())

h=hashlib.sha256()
for p in sorted(glob.glob(f'{OUT}/*/*/fold*/*.csv')):
    h.update(p.replace(OUT+'/','').encode()); h.update(open(p,'rb').read())
print('FOLDHASH',h.hexdigest()); assert h.hexdigest()=='1b74c3a5ba055f8a61b105f5e39a57c87201bca37c1356dc7c06b9a0f2881a25'
RUNNER='#!/usr/bin/env python3\n"""Run released DGCPL (github.com/wisejw/DGCPL) on given train/val/test files, CPU or GPU.\n\nSame model, loss, hyperparameters and selection rule as the released train.py (50 epochs, batch 16, lr 1e-4,\nweight decay 1e-3, dropout 0.5, T 0.5, KD weight 1e-5, best validation AUC). Changes, all non-functional:\ndevice-agnostic (.cuda() -> .to(device)), the training-set evaluation that only feeds the log is skipped,\nthe best state is kept in memory, and the test file is scored with it and written out.\nUsage: dgcpl_run.py DATASET SPLIT_DIR SEED OUT_CSV [--log-val]\n"""\nimport sys, os, json, time, copy\nimport numpy as np, pandas as pd, torch\nnp.mat = np.asmatrix\nfrom sklearn.utils import shuffle\nfrom sklearn.metrics import roc_auc_score\n\nD = os.environ.get("DGCPL_DIR", "/home/claude/bench/DGCPL")\nsys.path.insert(0, D)\nfrom model import CPL\nfrom load_data.load_HGNN_data import generate_G_from_H\nfrom load_data.load_DGCN_data import generate_adj_matrices\nimport utils.loss_function as LF\n\nds, split, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]\ntorch.set_num_threads(int(os.environ.get("NT", "1")))\ndev = torch.device("cuda" if torch.cuda.is_available() else "cpu")\nif dev.type == "cpu":  # the released loss calls .cuda() on a zero tensor\n    torch.Tensor.cuda = lambda self, *a, **k: self\n    torch.nn.Module.cuda = lambda self, *a, **k: self\nnp.mat = np.asmatrix\nimport random\nrandom.seed(seed); np.random.seed(seed); torch.manual_seed(seed)\nos.environ["PYTHONHASHSEED"] = str(seed)\n\nrd = lambda s: [tuple(x) for x in pd.read_csv(f"{split}/{s}.csv")[["start_concept", "end_concept", "result"]].to_numpy()]\ntrain_data, val_data, test_data = rd("train"), rd("val"), rd("test")\ndd = f"{D}/data/{ds}"\nn = len(pd.read_csv(f"{dd}/concepts_index.csv", header=None))\nG = generate_G_from_H(pd.read_csv(f"{dd}/Hypergraph_H.csv", header=None)).to(dev)\nadj_out, adj_in = generate_adj_matrices(f"{dd}/clickStreamLink_data_id.csv", n)\nemb = np.stack(pd.read_csv(f"{dd}/bert_embeddings.csv")["bert_embedding"].apply(lambda x: np.fromstring(x, sep=",")).values)\nX = torch.tensor(emb, dtype=torch.float32).to(dev)\nmodel = CPL(768, 256, 256, G, adj_out.to(dev), adj_in.to(dev), X, dropout_rate=0.5).to(dev)\nopt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3)\nlossf = LF.LossFunc(dev, T=0.5)\n\n\ndef score(data):\n    model.eval(); P = []\n    with torch.no_grad():\n        for i in range(0, len(data), 16):\n            c1, c2, _ = zip(*data[i:i + 16])\n            h, nn_, t = model(torch.tensor(c1), torch.tensor(c2))\n            P.extend(((torch.sigmoid(h) + torch.sigmoid(nn_) + torch.sigmoid(t)) / 3).flatten().tolist())\n    return np.array(P)\n\n\nyv = np.array([r[2] for r in val_data]); best, best_state, hist = 0.0, None, []\nt0 = time.time()\nfor ep in range(50):\n    Xt = np.array(shuffle(train_data, random_state=seed)); model.train()\n    for b in range(Xt.shape[0] // 16):\n        x = Xt[b * 16:(b + 1) * 16]\n        tgt = torch.tensor(x[:, -1]).to(dev)\n        opt.zero_grad()\n        h, nn_, t = model(x[:, 0], x[:, 1])\n        loss, kd, _, _ = lossf(h, nn_, t, tgt[:, None].float())\n        (loss + 1e-5 * kd).backward(retain_graph=True); opt.step()\n    va = roc_auc_score(yv, score(val_data)); hist.append(round(float(va), 4))\n    if va > best:\n        best, best_state, best_ep = va, copy.deepcopy(model.state_dict()), ep + 1\nmodel.load_state_dict(best_state)\np = score(test_data)\nT = pd.DataFrame(test_data, columns=["c1", "c2", "y"]); T["p"] = np.round(p, 5)\nT.to_csv(out, index=False)\nres = dict(dataset=ds, split=split, seed=seed, best_epoch=best_ep, val_auc=round(float(best), 4),\n           test_auc=round(float(roc_auc_score(T.y, T.p)), 4), secs=round(time.time() - t0, 1), val_hist=hist)\nprint("RESULT " + json.dumps(res), flush=True)\n'
# v48 revision: DGCPL sensitivity runs (corrected LectureBank labels; CPL-CD without dropped pairs; concept-disjoint validation)
import subprocess, sys, os, json, zlib, base64, threading, time, glob
import numpy as np, pandas as pd
T='/content/v48'; os.makedirs(T,exist_ok=True); os.chdir(T)
if not os.path.exists('DGCPL'):
    subprocess.run(['git','clone','-q','https://github.com/wisejw/DGCPL.git','DGCPL'],check=True)
    subprocess.run(['git','-C','DGCPL','checkout','-q','8bfa55ac97b64f29017acf604bc18bb15d0abb68'],check=True)
open('dgcpl_run.py','w').write(RUNNER)
jobs=[]
for k in range(5):
    for s in (42,1,2,3,4): jobs.append(('lbfix','LectureBank',k,s))
for st in ('fixed','cval'):
    for ds in ('University_Course','LectureBank','MOOC'):
        for k in range(5):
            for s in (42,1,2): jobs.append((st,ds,k,s))
os.makedirs('pred',exist_ok=True); R='results.jsonl'
done={tuple(json.loads(l)['job']) for l in open(R)} if os.path.exists(R) else set()
todo=[j for j in jobs if tuple(j) not in done]; print(len(todo),'jobs',flush=True); lock=threading.Lock(); t0=time.time()
def worker():
    while True:
        with lock:
            if not todo: return
            st,ds,k,s=todo.pop(0)
        out=f'pred/{st}_{ds}_k{k}_s{s}.csv'
        r=subprocess.run(f'DGCPL_DIR={T}/DGCPL python -u dgcpl_run.py {ds} folds/{st}/{ds}/fold{k} {s} {out}',shell=True,capture_output=True,text=True)
        L=[l for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        with lock:
            if L:
                d=json.loads(L[-1][7:]); d['job']=[st,ds,k,s]; open(R,'a').write(json.dumps(d)+'\n')
                print('done',st,ds,k,s,d['test_auc'],d['best_epoch'],round(time.time()-t0),flush=True)
            else: print('FAIL',st,ds,k,s,r.stderr[-600:],flush=True)
th=[threading.Thread(target=worker) for _ in range(3)]; [t.start() for t in th]; [t.join() for t in th]
# seed-average per (set, benchmark, fold) and print compressed
out={'runs':[json.loads(l) for l in open(R)],'pred':{}}
for st,ds,k in sorted({(j[0],j[1],j[2]) for j in jobs}):
    P=[pd.read_csv(p) for p in sorted(glob.glob(f'pred/{st}_{ds}_k{k}_s*.csv'))]
    m=np.mean([x.p.to_numpy() for x in P],axis=0)
    out['pred'][f'{st}|{ds}|{k}']=[len(P),P[0].c1.tolist(),P[0].c2.tolist(),P[0].y.tolist(),[int(round(v*1e4)) for v in m],[[int(round(v*1e4)) for v in x.p] for x in P]]
e=base64.b64encode(zlib.compress(json.dumps(out,separators=(',',':')).encode(),9)).decode()
open('/content/v48_out.b64','w').write(e); print('B64LEN',len(e))
print('ALL DONE')
