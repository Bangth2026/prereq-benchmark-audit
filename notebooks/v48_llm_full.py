# v48 revision (exploratory, not preregistered): robustness of the zero-shot reference scorer.
# Variants on every labelled ordered pair of the three DGCPL files, the corrected LectureBank labels (E1) and the
# reversed E1 positives used as matched negatives:
#   qwen_p1, qwen_p2 : Qwen2.5-7B-Instruct (4-bit NF4), two alternative wordings, chat template
#   qwen_p0_raw      : registered wording without the chat template
#   qwen_p0_para     : registered wording, concept names replaced by paraphrases that Qwen itself generated
#   olmo_p0, olmo_p1 : OLMo-2-1124-7B-Instruct (open pretraining data), 4-bit NF4, chat template
#   olmo_p0_para     : OLMo with the paraphrased names
# Score = softmax over the logits of the single tokens "Yes" and "No" at the first answer position.
import subprocess, sys, os, glob, hashlib, json, zlib, base64, time
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes', 'accelerate'], check=True)
T = '/content/v48l'; os.makedirs(T, exist_ok=True); os.chdir(T)
if not os.path.exists('DGCPL'):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/wisejw/DGCPL.git', 'DGCPL'], check=True)
    subprocess.run(['git', '-C', 'DGCPL', 'checkout', '-q', '8bfa55ac97b64f29017acf604bc18bb15d0abb68'], check=True)
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/Yale-LILY/LectureBank.git', 'LectureBank'], check=True)
import numpy as np, pandas as pd, torch
B = 'LectureBank/LB-Paper/LectureBank2/data/'
def load(p):
    S = set()
    for f in glob.glob(B + f'split/*{p}*'):
        for l in open(f):
            if l.strip(): a, b = map(int, l.strip().split(',')); S.add((a, b))
    return S
E, N = load('positive'), load('negative')
t = pd.read_csv(B + '322topics_final.tsv', sep='|', header=None, names=['id', 'n'], keep_default_na=False); n2id = dict(zip(t.n.str.strip().str.lower(), t.id))
nm = pd.read_csv('DGCPL/data/LectureBank/concepts_index.csv', header=None, keep_default_na=False)
z = {n2id[v.strip().lower()] - 1: k for k, v in zip(nm[0], nm[1])}
P = {(z[a], z[b]) for a, b in E if a in z and b in z}; Q = {(z[a], z[b]) for a, b in N if a in z and b in z}
both = P & Q; P -= both; Q -= both
Qs = sorted(Q); rng = np.random.default_rng(100); neg = [Qs[i] for i in rng.choice(len(Qs), len(P), replace=False)]
fx = pd.DataFrame(sorted(P) + neg, columns=['start_concept', 'end_concept']); fx['result'] = [1] * len(P) + [0] * len(neg)
fx.to_csv('LectureBank_fixed_pairs.csv', index=False)
assert hashlib.sha256(open('LectureBank_fixed_pairs.csv', 'rb').read()).hexdigest() == '0f0488ca656b9c2408cdf365309284ce256e0ecf34c504c85b91ada8aff78858'
pairs = {}
for ds in ('University_Course', 'LectureBank', 'MOOC'):
    d = pd.concat([pd.read_csv(f'DGCPL/data/{ds}/{s}.csv') for s in ('train', 'val', 'test')])
    pairs[ds] = sorted(set(zip(d.start_concept, d.end_concept)))
posfx = [(a, b) for a, b, y in fx.itertuples(index=False) if y == 1]
pairs['LectureBank_fixed'] = sorted(set(zip(fx.start_concept, fx.end_concept)) | {(b, a) for a, b in posfx})
names = {ds: dict(zip(*[pd.read_csv(f'DGCPL/data/{ds}/concepts_index.csv', header=None, keep_default_na=False)[c] for c in (0, 1)])) for ds in ('University_Course', 'LectureBank', 'MOOC')}
names['LectureBank_fixed'] = names['LectureBank']
print({k: len(v) for k, v in pairs.items()}, flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
W = {'p0': 'Concept A: {a}. Concept B: {b}. Is concept A a prerequisite for learning concept B? Answer Yes or No.',
     'p1': 'Should a student learn "{a}" before learning "{b}"? Answer Yes or No.',
     'p2': 'Does understanding "{b}" require prior knowledge of "{a}"? Answer Yes or No.'}
OUT = {'variants': {}, 'paraphrases': {}, 'meta': {}}
def run_model(mid, tag, variants, para_gen=False):
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = 'left'
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q4, device_map='cuda:0', torch_dtype=torch.float16).eval()
    yes = tok.encode('Yes', add_special_tokens=False); no = tok.encode('No', add_special_tokens=False)
    OUT['meta'][tag] = {'model': mid, 'yes_ids': yes, 'no_ids': no}; yes, no = yes[0], no[0]
    def chat(u, use_chat=True):
        if not use_chat: return u + '\nAnswer:'
        return tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True)
    def score(prompts, BS=32):
        sc = np.zeros(len(prompts))
        for i in range(0, len(prompts), BS):
            enc = tok(prompts[i:i + BS], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda:0')
            with torch.no_grad(): lg = model(**enc).logits[:, -1, :].float()
            sc[i:i + BS] = torch.softmax(torch.stack([lg[:, yes], lg[:, no]], 1), 1)[:, 0].cpu().numpy()
        return sc
    if para_gen:
        for ds in ('University_Course', 'LectureBank', 'MOOC'):
            ids = sorted(names[ds]); ps = [chat(f'Give one alternative name or short paraphrase for the concept "{names[ds][i]}", avoiding its main words where possible. Reply with the name only.') for i in ids]
            outs = []
            for i in range(0, len(ps), 32):
                enc = tok(ps[i:i + 32], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda:0')
                with torch.no_grad(): g = model.generate(**enc, max_new_tokens=16, do_sample=False)
                outs += [s.strip().strip('"').split('\n')[0][:80] for s in tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
            OUT['paraphrases'][ds] = dict(zip([int(i) for i in ids], outs))
        OUT['paraphrases']['LectureBank_fixed'] = OUT['paraphrases']['LectureBank']
        print('paraphrases done', flush=True)
    for v, (w, use_chat, para) in variants.items():
        t0 = time.time(); OUT['variants'][f'{tag}_{v}'] = {}
        for ds, pr in pairs.items():
            nmap = {int(k): s for k, s in OUT['paraphrases'][ds].items()} if para else names[ds]
            sc = score([chat(W[w].format(a=nmap[a], b=nmap[b]), use_chat) for a, b in pr])
            OUT['variants'][f'{tag}_{v}'][ds] = [[int(a), int(b), int(round(x * 1e4))] for (a, b), x in zip(pr, sc)]
        print('variant', tag, v, round(time.time() - t0), flush=True)
    del model; torch.cuda.empty_cache()
run_model('Qwen/Qwen2.5-7B-Instruct', 'qwen', {'p0': ('p0', True, False), 'p1': ('p1', True, False), 'p2': ('p2', True, False),
                                               'p0_raw': ('p0', False, False), 'p0_para': ('p0', True, True)}, para_gen=True)
run_model('allenai/OLMo-2-1124-7B-Instruct', 'olmo', {'p0': ('p0', True, False), 'p1': ('p1', True, False), 'p0_para': ('p0', True, True)})
s = json.dumps(OUT, separators=(',', ':')); open('/content/v48_llm.json', 'w').write(s)
e = base64.b64encode(zlib.compress(s.encode(), 9)).decode(); open('/content/v48_llm.b64', 'w').write(e); print('B64LEN', len(e)); print('ALL DONE')
