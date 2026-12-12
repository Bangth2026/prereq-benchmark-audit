# v47 LLM zero-shot scorer, as registered at osf.io/zrhn6 (10 Dec 2026)
import subprocess, sys
subprocess.run([sys.executable,'-m','pip','install','-q','-U','bitsandbytes','accelerate'],check=True)
subprocess.run(['git','clone','-q','https://github.com/wisejw/DGCPL.git','/kaggle/temp/DGCPL'],check=True)
subprocess.run(['git','-C','/kaggle/temp/DGCPL','checkout','-q','8bfa55ac97b64f29017acf604bc18bb15d0abb68'],check=True)
import json, zlib, base64, time, numpy as np, pandas as pd, torch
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
print('EXAMPLE PROMPT:',repr(prompt('X','Y')))
R='/kaggle/temp/DGCPL/data'; OUT={}; t0=time.time()
for d in ['MOOC','University_Course','LectureBank']:
    nm=pd.read_csv(f'{R}/{d}/concepts_index.csv',header=None,keep_default_na=False)
    names=dict(zip(nm[0],nm[1]))
    allp=pd.concat([pd.read_csv(f'{R}/{d}/{s}.csv') for s in ('train','val','test')]).drop_duplicates()
    ab=sorted(set(zip(allp.start_concept.astype(int),allp.end_concept.astype(int))))
    P=[prompt(names[a],names[b]) for a,b in ab]; sc=np.zeros(len(P)); BS=32
    for i in range(0,len(P),BS):
        enc=tok(P[i:i+BS],return_tensors='pt',padding=True).to('cuda:0')
        with torch.no_grad(): lg=model(**enc).logits[:,-1,:].float()
        sc[i:i+BS]=torch.softmax(torch.stack([lg[:,yes],lg[:,no]],1),1)[:,0].cpu().numpy()
    OUT[d]=[[a,b,int(round(s*1e6))] for (a,b),s in zip(ab,sc)]
    print(d,len(sc),'mean',round(float(sc.mean()),4),'elapsed',round(time.time()-t0),flush=True)
s=json.dumps({'model':MID,'dgcpl_commit':'8bfa55ac','scale':1e6,'scores':OUT})
open('/kaggle/working/llm_scores.json','w').write(s)
e=base64.b64encode(zlib.compress(s.encode(),9)).decode(); print('B64LEN',len(e))
for i in range(0,len(e),10000): print(f'B64PART{i//10000}:'+e[i:i+10000])
print('DONE')
