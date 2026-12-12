# v47: test predictions from a saved GKROM checkpoint (same code path as the v45 patch's end-of-training block)
import sys, json, torch, pandas as pd
from sklearn.metrics import roc_auc_score
from model import GAT, SiameseNet
from load_data import load_data

tag, ckpt, split_dir, out = sys.argv[1:5]
device = torch.device('cpu')
data, homogeneous_data = load_data(device)
gat = GAT(in_channels=300, out_channels1=128, out_channels2=512).to(device)
siamesenet = SiameseNet(input_dim=512).to(device)
ck = torch.load(ckpt, map_location=device, weights_only=False)
gat.load_state_dict(ck['gat_state_dict']); siamesenet.load_state_dict(ck['siamesenet_state_dict'])
gat.eval(); siamesenet.eval()
test_df = pd.read_csv(f"{split_dir}/depend_on_c_data_test.csv", header=0)
with torch.no_grad():
    o = gat(homogeneous_data.x.float(), homogeneous_data.edge_index)
    p = siamesenet(o[torch.tensor(test_df.iloc[:, 0].to_numpy())], o[torch.tensor(test_df.iloc[:, 1].to_numpy())]).cpu().numpy().ravel()
test_df.assign(p=p).to_csv(f"{out}/pred_{tag}.csv", index=False)
res = {"tag": tag, "test_auc": float(roc_auc_score(test_df.iloc[:, 2], p)), "n": len(test_df)}
print("RESULT " + json.dumps(res))
