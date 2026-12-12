# E1 (exploratory, OSF zrhn6 Update 1; run on Colab T4 because Kaggle T4 queue stalled): LLM zero-shot scorer on corrected LectureBank labels; same prompt/settings as registered
import subprocess, sys, os, glob, hashlib
os.makedirs('/content/tmp',exist_ok=True); subprocess.run([sys.executable,'-m','pip','install','-q','-U','bitsandbytes','accelerate'],check=True)
subprocess.run(['git','clone','-q','https://github.com/wisejw/DGCPL.git','/content/tmp/DGCPL'],check=True)
subprocess.run(['git','-C','/content/tmp/DGCPL','checkout','-q','8bfa55ac97b64f29017acf604bc18bb15d0abb68'],check=True)
subprocess.run(['git','clone','-q','https://github.com/Yale-LILY/LectureBank.git','/content/tmp/LB'],check=True)
import json, zlib, base64, time, numpy as np, pandas as pd, torch
os.makedirs('/content/out',exist_ok=True); os.chdir('/content/tmp')
B='LB/LB-Paper/LectureBank2/data/'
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
h=hashlib.sha256(open('LectureBank_fixed_pairs.csv','rb').read()).hexdigest(); print('SHA256',h)
assert h=='0f0488ca656b9c2408cdf365309284ce256e0ecf34c504c85b91ada8aff78858'
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
MID='Qwen/Qwen2.5-7B-Instruct'
tok=AutoTokenizer.from_pretrained(MID); tok.padding_side='left'
q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
model=AutoModelForCausalLM.from_pretrained(MID,quantization_config=q,device_map='cuda:0',torch_dtype=torch.float16).eval()
yes=tok.encode('Yes',add_special_tokens=False); no=tok.encode('No',add_special_tokens=False)
assert len(yes)==1 and len(no)==1,(yes,no); yes,no=yes[0],no[0]
def prompt(a,b):
    m=[{'role':'user','content':f'Concept A: {a}. Concept B: {b}. Is concept A a prerequisite for learning concept B? Answer Yes or No.'}]
    return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True)
names=dict(zip(nm[0],nm[1])); ab=list(zip(df.start_concept,df.end_concept))
P=[prompt(names[a],names[b]) for a,b in ab]; sc=np.zeros(len(P)); BS=32
for i in range(0,len(P),BS):
    enc=tok(P[i:i+BS],return_tensors='pt',padding=True).to('cuda:0')
    with torch.no_grad(): lg=model(**enc).logits[:,-1,:].float()
    sc[i:i+BS]=torch.softmax(torch.stack([lg[:,yes],lg[:,no]],1),1)[:,0].cpu().numpy()
print('LBfix',len(sc),'mean',round(float(sc.mean()),4))
s=json.dumps({'model':MID,'pairs_sha256':h,'scale':1e6,'scores':[[int(a),int(b),int(round(x*1e6))] for (a,b),x in zip(ab,sc)]})
open('/content/out/llm_lbfix_scores.json','w').write(s)
e=base64.b64encode(zlib.compress(s.encode(),9)).decode(); print('B64LEN',len(e))
for i in range(0,len(e),10000): print(f'B64PART{i//10000}:'+e[i:i+10000])
print('DONE')
