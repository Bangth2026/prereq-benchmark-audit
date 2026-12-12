#!/usr/bin/env python3
"""Run released DGCPL (github.com/wisejw/DGCPL) on given train/val/test files, CPU or GPU.

Same model, loss, hyperparameters and selection rule as the released train.py (50 epochs, batch 16, lr 1e-4,
weight decay 1e-3, dropout 0.5, T 0.5, KD weight 1e-5, best validation AUC). Changes, all non-functional:
device-agnostic (.cuda() -> .to(device)), the training-set evaluation that only feeds the log is skipped,
the best state is kept in memory, and the test file is scored with it and written out.
Usage: dgcpl_run.py DATASET SPLIT_DIR SEED OUT_CSV [--log-val]
"""
import sys, os, json, time, copy
import numpy as np, pandas as pd, torch
np.mat = np.asmatrix
from sklearn.utils import shuffle
from sklearn.metrics import roc_auc_score

D = os.environ.get("DGCPL_DIR", "DGCPL")
sys.path.insert(0, D)
from model import CPL
from load_data.load_HGNN_data import generate_G_from_H
from load_data.load_DGCN_data import generate_adj_matrices
import utils.loss_function as LF

ds, split, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(int(os.environ.get("NT", "1")))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cpu":  # the released loss calls .cuda() on a zero tensor
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
np.mat = np.asmatrix
import random
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)

rd = lambda s: [tuple(x) for x in pd.read_csv(f"{split}/{s}.csv")[["start_concept", "end_concept", "result"]].to_numpy()]
train_data, val_data, test_data = rd("train"), rd("val"), rd("test")
dd = f"{D}/data/{ds}"
n = len(pd.read_csv(f"{dd}/concepts_index.csv", header=None))
G = generate_G_from_H(pd.read_csv(f"{dd}/Hypergraph_H.csv", header=None)).to(dev)
adj_out, adj_in = generate_adj_matrices(f"{dd}/clickStreamLink_data_id.csv", n)
emb = np.stack(pd.read_csv(f"{dd}/bert_embeddings.csv")["bert_embedding"].apply(lambda x: np.fromstring(x, sep=",")).values)
X = torch.tensor(emb, dtype=torch.float32).to(dev)
model = CPL(768, 256, 256, G, adj_out.to(dev), adj_in.to(dev), X, dropout_rate=0.5).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3)
lossf = LF.LossFunc(dev, T=0.5)


def score(data):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(data), 16):
            c1, c2, _ = zip(*data[i:i + 16])
            h, nn_, t = model(torch.tensor(c1), torch.tensor(c2))
            P.extend(((torch.sigmoid(h) + torch.sigmoid(nn_) + torch.sigmoid(t)) / 3).flatten().tolist())
    return np.array(P)


yv = np.array([r[2] for r in val_data]); best, best_state, hist = 0.0, None, []
t0 = time.time()
for ep in range(50):
    Xt = np.array(shuffle(train_data, random_state=seed)); model.train()
    for b in range(Xt.shape[0] // 16):
        x = Xt[b * 16:(b + 1) * 16]
        tgt = torch.tensor(x[:, -1]).to(dev)
        opt.zero_grad()
        h, nn_, t = model(x[:, 0], x[:, 1])
        loss, kd, _, _ = lossf(h, nn_, t, tgt[:, None].float())
        (loss + 1e-5 * kd).backward(retain_graph=True); opt.step()
    va = roc_auc_score(yv, score(val_data)); hist.append(round(float(va), 4))
    if va > best:
        best, best_state, best_ep = va, copy.deepcopy(model.state_dict()), ep + 1
model.load_state_dict(best_state)
p = score(test_data)
T = pd.DataFrame(test_data, columns=["c1", "c2", "y"]); T["p"] = np.round(p, 5)
T.to_csv(out, index=False)
res = dict(dataset=ds, split=split, seed=seed, best_epoch=best_ep, val_auc=round(float(best), 4),
           test_auc=round(float(roc_auc_score(T.y, T.p)), 4), secs=round(time.time() - t0, 1), val_hist=hist)
print("RESULT " + json.dumps(res), flush=True)
