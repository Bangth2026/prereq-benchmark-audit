import sys, os, time, json, numpy as np
from llama_cpp import Llama
from transformers import AutoTokenizer
MID = {'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'),
       'olmo': ('allenai/OLMo-2-1124-7B-Instruct', 'olmo-2-1124-7B-instruct-Q4_K_M.gguf')}
class Scorer:
    def __init__(self, tag, threads=2):
        hf, f = MID[tag]; self.tok = AutoTokenizer.from_pretrained(hf)
        self.llm = Llama(model_path=os.path.join(os.environ.get('GGUF_DIR', '.'), f), n_ctx=512, n_threads=threads, n_batch=512, verbose=False)
        y = self.tok.encode('Yes', add_special_tokens=False); n = self.tok.encode('No', add_special_tokens=False)
        ly = self.llm.tokenize(b'Yes', add_bos=False, special=False); ln = self.llm.tokenize(b'No', add_bos=False, special=False)
        assert len(ly) == 1 and len(ln) == 1, (ly, ln); self.yes, self.no = ly[0], ln[0]; self.prev = []
    def text(self, u, chat=True):
        return self.tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True) if chat else u + '\nAnswer:'
    def score(self, text):
        t = self.llm.tokenize(text.encode(), add_bos=False, special=True)
        k = 0
        while k < min(len(t), len(self.prev)) - 1 and t[k] == self.prev[k]: k += 1
        self.llm.n_tokens = k; self.llm.eval(t[k:]); self.prev = t
        import llama_cpp
        lg = np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(self.llm.ctx, -1), shape=(self.llm.n_vocab(),)).copy(); z = np.array([lg[self.yes], lg[self.no]]); z = np.exp(z - z.max())
        return float(z[0] / z.sum())
if __name__ == '__main__':
    s = Scorer(sys.argv[1]); t0 = time.time()
    P = 'Concept A: {a}. Concept B: {b}. Is concept A a prerequisite for learning concept B? Answer Yes or No.'
    for a, b in [('linear algebra', 'machine learning'), ('machine learning', 'linear algebra'), ('loss function', 'backpropagation'), ('backpropagation', 'loss function')]:
        print(a, '->', b, round(s.score(s.text(P.format(a=a, b=b))), 4), round(time.time() - t0, 1), flush=True)
