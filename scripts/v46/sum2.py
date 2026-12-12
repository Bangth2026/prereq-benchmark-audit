import glob, os, json, zlib, base64
import pandas as pd, numpy as np
f = glob.glob('/kaggle/input/**/dgcpl_multiseed.jsonl', recursive=True)[0]; d = os.path.dirname(f)
R = {json.loads(l)['tag']: round(json.loads(l)['test']['AUC'], 4) for l in open(f) if l.strip()}
print('RES', json.dumps(R, separators=(',', ':')))
out = {}
for ds in ['LectureBank', 'MOOC', 'University_Course']:
    for sp in ['auth'] + [f'v45k{k}' for k in range(5)]:
        P = [pd.read_csv(p) for p in sorted(glob.glob(f'{d}/pred_{ds}_{sp}_s*.csv'))]
        m = np.mean([x.p.to_numpy() for x in P], axis=0)
        out[f'{ds}|{sp}'] = [len(P), int(P[0].y.sum()), int(P[0].c1.sum()), [int(round(v * 1000)) for v in m]]
b = base64.b64encode(zlib.compress(json.dumps(out, separators=(',', ':')).encode(), 9)).decode()
print('LEN', len(b))
for i in range(0, len(b), 2000): print('B%04d %s' % (i // 2000, b[i:i + 2000]))
print('END')
