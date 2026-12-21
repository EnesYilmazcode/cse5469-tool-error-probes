"""Final-report GPU runs on Modal: powered steering test, per-token trace, second model (Qwen3-8B).
modal run final/modal_final.py::main"""
import json, modal
app = modal.App('cse5469-final')
vol = modal.Volume.from_name('cse5469-probe', create_if_missing=True)
hf = modal.Volume.from_name('hf-cache-llama', create_if_missing=True)
img = modal.Image.debian_slim(python_version='3.11').pip_install('torch==2.6.0', 'transformers==4.51.3', 'accelerate==1.6.0', 'numpy<2', 'hf_transfer').env({'HF_HUB_ENABLE_HF_TRANSFER': '1'})
kw = dict(image=img, gpu='L40S', timeout=5400, volumes={'/out': vol, '/root/.cache/huggingface': hf}, max_containers=10, memory=24000)
LLAMA, QWEN = 'unsloth/Llama-3.1-8B-Instruct', 'Qwen/Qwen3-8B'

def load(name):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = 'left'
    if name == LLAMA: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    stops = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ('<|eot_id|>', '<|eom_id|>', '<|im_end|>', '<|endoftext|>')}
    return tok, model, [s for s in stops if s is not None and s != tok.unk_token_id]

def chat(tok, name, m):
    k = {'enable_thinking': False} if name == QWEN else {}
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **k)

@app.function(**kw)
def steer(cond, vec, size, rows, name=LLAMA, block=17):
    import torch, numpy as np
    tok, model, stops = load(name)
    if vec is not None:
        delta = torch.tensor(np.array(vec) * size, device='cuda', dtype=torch.bfloat16)
        def hook(mod, inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone(); h[:, -1, :] += delta
            return (h,) + out[1:] if isinstance(out, tuple) else h
        model.model.layers[block].register_forward_hook(hook)
    rows = sorted(rows, key=lambda r: len(str(r['messages']))); res = []
    for s in range(0, len(rows), 8):
        b = rows[s:s + 8]
        enc = tok([chat(tok, name, r['messages']) for r in b], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=stops, pad_token_id=tok.eos_token_id)
        for r, t in zip(b, tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            res.append({'id': r['id'], 'condition': cond, 'response': t})
    return res

@app.function(**kw)
def trace(name, rows, W, B, mod=LLAMA, LS=(12, 18, 24)):
    """Teacher-force the saved responses. Per token: log prob, entropy, five probe scores. Layer states at every response token for layers LS."""
    import torch, numpy as np, os
    tok, model, _ = load(mod); W = torch.tensor(np.array(W), device='cuda').float(); B = torch.tensor(np.array(B), device='cuda').float()
    out, H = [], []
    for r in rows:
        pre = tok(chat(tok, mod, r['messages']), add_special_tokens=False)['input_ids']
        e = tok(r['response'], add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([pre + e['input_ids']], device='cuda'); P = len(pre)
        if not e['input_ids']: continue
        with torch.inference_mode():
            hs = model.model(ids, output_hidden_states=True).hidden_states
            lp = torch.log_softmax(model.lm_head(hs[-1][0, P - 1:-1]).float(), -1)
        tgt = ids[0, P:, None]
        st = torch.stack([hs[l][0, P - 1:] for l in LS], 1)  # position 0 = last prompt token
        sc = st[:, 1].float() @ W.T + B
        out.append({'id': r['id'], 'offsets': e['offset_mapping'], 'lp': lp.gather(-1, tgt)[:, 0].tolist(),
                    'ent': (-(lp.exp() * lp).sum(-1)).tolist(), 'probe': sc.tolist(), 'start': sum(len(h) for h in H), 'n': st.shape[0]})
        H.append(st.half().cpu().numpy())
    os.makedirs('/out/trace', exist_ok=True)
    np.save(f'/out/trace/{name}.npy', np.concatenate(H)); json.dump(out, open(f'/out/trace/{name}.json', 'w')); vol.commit()
    return name, len(out)

@app.function(**kw)
def gen_qwen(name, rows):
    import torch, numpy as np, os
    tok, model, stops = load(QWEN)
    rows = sorted(rows, key=lambda r: len(str(r['messages']))); out, Pm, Rm = [], [], []
    for s in range(0, len(rows), 8):
        b = rows[s:s + 8]
        enc = tok([chat(tok, QWEN, r['messages']) for r in b], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        gen = g[:, enc['input_ids'].shape[1]:]
        for j, r in enumerate(b):
            ids = gen[j].tolist(); n = next((k for k, t in enumerate(ids) if t in stops), len(ids)); m = max(n, 1)
            pre = enc['input_ids'][j][enc['attention_mask'][j].bool()]; full = torch.cat([pre, gen[j, :m]])[None]; P = len(pre)
            with torch.inference_mode():
                hs = model.model(full, output_hidden_states=True).hidden_states
                lp = torch.log_softmax(model.lm_head(hs[-1][0, P - 1:-1]).float(), -1)
            ch = lp.gather(-1, full[0, P:, None])[:, 0]; en = -(lp.exp() * lp).sum(-1); t2 = lp.topk(2, -1).values; mg = t2[:, 0] - t2[:, 1]
            out.append({'id': r['id'], 'response': tok.decode(ids[:n], skip_special_tokens=True), 'feats': {'n_tokens': n,
                'lp_mean': ch.mean().item(), 'lp_min': ch.min().item(), 'lp_sum': ch.sum().item(), 'ent_mean': en.mean().item(), 'ent_max': en.max().item(),
                'margin_mean': mg.mean().item(), 'margin_min': mg.min().item(), 'frac_lowconf': (ch < -1).float().mean().item()}})
            Pm.append(torch.stack([h[0, P - 1] for h in hs]).float().cpu().numpy().astype('float16')); Rm.append(torch.stack([h[0, -1] for h in hs]).float().cpu().numpy().astype('float16'))
    os.makedirs('/out/qwen', exist_ok=True)
    np.save(f'/out/qwen/{name}_prompt.npy', np.stack(Pm)); np.save(f'/out/qwen/{name}_resp.npy', np.stack(Rm))
    open(f'/out/qwen/{name}.jsonl', 'w').write(''.join(json.dumps(x) + '\n' for x in out)); vol.commit()
    return name, len(out)

@app.function(image=img, volumes={'/root/.cache/huggingface': hf}, timeout=1800)
def fetch():
    from huggingface_hub import snapshot_download
    for m in (LLAMA, QWEN): snapshot_download(m, allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'], ignore_patterns=['original/*'])
    hf.commit()

@app.local_entrypoint()
def main(limit: int = 0):
    import numpy as np, pathlib
    here = pathlib.Path(__file__).resolve().parent; tag = 'smoke_' if limit else ''
    z = np.load(here / 'prep.npz'); size = 32 * float(z['std'])
    P = {r['id']: r for r in map(json.loads, open(here.parent / 'prompts.jsonl', encoding='utf-8'))}
    L = [json.loads(l) for l in open(here.parent / 'labels.jsonl', encoding='utf-8')]
    slim = lambda i: {'id': i, 'messages': P[i]['messages']}
    test = [slim(json.loads(l)['id']) for l in open(here.parent / 'steering/test.jsonl', encoding='utf-8')]
    fetch.remote()
    conds = [('none', None, 0.), ('probe_plus', z['probe'].tolist(), size), ('probe_minus', z['probe'].tolist(), -size), ('dom_plus', z['dom'].tolist(), size), ('dom_minus', z['dom'].tolist(), -size)]
    for s in range(5):
        r = np.random.RandomState(s).normal(size=4096); conds.append((f'random_{s}', (r / np.linalg.norm(r)).tolist(), size))
    tr = [{**slim(r['id']), 'response': r['response']} for r in L]; qs = [slim(i) for i in P]
    if limit: test, tr, qs, conds = test[:limit], tr[:limit], qs[:limit], conds[:2]
    k = 1 if limit else 5
    q = [gen_qwen.spawn(f'{tag}q{i}', qs[i::k]) for i in range(k)]
    t = [trace.spawn(f'{tag}t{i}', tr[i::2 if not limit else 1], z['W'].tolist(), z['B'].tolist()) for i in range(1 if limit else 2)]
    st = [steer.spawn(c, v, s, test) for c, v, s in conds]
    with open(here / f'{tag}steer_outputs.jsonl', 'w', encoding='utf-8') as f:
        for h in st:
            for r in h.get(): f.write(json.dumps(r) + '\n')
            f.flush(); print('steer done', flush=True)
    print([h.get() for h in q + t])

@app.local_entrypoint()
def controls(f: str = 'prep2.npz', o: str = 'steer2_outputs.jsonl'):
    import numpy as np, pathlib
    here = pathlib.Path(__file__).resolve().parent; size = 32 * float(np.load(here / 'prep.npz')['std']); V = np.load(here / f)
    P = {r['id']: r for r in map(json.loads, open(here.parent / 'prompts.jsonl', encoding='utf-8'))}
    test = [{'id': i, 'messages': P[i]['messages']} for i in (json.loads(l)['id'] for l in open(here.parent / 'steering/test.jsonl', encoding='utf-8'))]
    st = [steer.spawn(k, V[k].tolist(), size, test) for k in V.files]
    with open(here / o, 'w', encoding='utf-8') as fh:
        for h in st:
            for r in h.get(): fh.write(json.dumps(r) + '\n')
            fh.flush()


@app.local_entrypoint()
def qwen():
    import numpy as np, pathlib
    here = pathlib.Path(__file__).resolve().parent; Z = np.load(here / 'prep_qwen.npz'); rd = lambda f: [json.loads(l) for l in open(f, encoding='utf-8')]
    P = {r['id']: r for r in rd(here.parent / 'prompts.jsonl')}; test = [{'id': r['id'], 'messages': P[r['id']]['messages']} for r in rd(here.parent / 'steering/test.jsonl')]
    tr = [{'id': r['id'], 'messages': P[r['id']]['messages'], 'response': r['response']} for r in rd(here / 'qwen_graded.jsonl')]; z = [[0.] * 4096] * 5
    t = [trace.spawn(f'qw{i}', tr[i::2], z, [0.] * 5, QWEN, (12, 20, 28)) for i in range(2)]
    st = [steer.spawn(k, Z[k].tolist(), float(Z['size']), test, QWEN, 19) for k in Z.files if k != 'size']
    with open(here / 'steerq_outputs.jsonl', 'w', encoding='utf-8') as fh:
        for h in st:
            for r in h.get(): fh.write(json.dumps(r) + '\n')
            fh.flush()
    print([h.get() for h in t])
