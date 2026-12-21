"""Generate Llama-3.1-8B-Instruct answers on BFCL and cache hidden states + token-probability features.

Run: modal run gen_modal.py --prompts prompts.jsonl
Outputs (Modal volume cse5469-probe): gen/<chunk>.jsonl, gen/<chunk>_prompt.npy, gen/<chunk>_resp.npy
"""
import json
import modal

MODEL = 'unsloth/Llama-3.1-8B-Instruct'  # public mirror of meta-llama/Llama-3.1-8B-Instruct (same weights; HF token expired)
app = modal.App('cse5469-toolerr')
vol = modal.Volume.from_name('cse5469-probe', create_if_missing=True)
hf = modal.Volume.from_name('hf-cache-llama', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.5.1', 'transformers==4.46.3', 'accelerate==1.1.1', 'numpy<2'))


@app.function(image=image, gpu='H100', timeout=3600, volumes={'/out': vol, '/root/.cache/huggingface': hf},
              secrets=[modal.Secret.from_name('huggingface')])
def run_chunk(name: str, rows: list):
    import numpy as np, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map='cuda')
    model.eval()
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids('<|eot_id|>'), tok.convert_tokens_to_ids('<|eom_id|>')}
    texts = [tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    out_rows, P, R = [None] * len(rows), [None] * len(rows), [None] * len(rows)
    B = 16
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None,
                               output_scores=True, return_dict_in_generate=True,
                               eos_token_id=list(stop_ids), pad_token_id=tok.eos_token_id)
        L = enc['input_ids'].shape[1]
        seqs = g.sequences
        gen = seqs[:, L:]
        logp = torch.stack([torch.log_softmax(x.float(), -1) for x in g.scores], 1)  # b,T,V
        for j, i in enumerate(idx):
            ids = gen[j].tolist()
            n = len(ids)
            for k, t in enumerate(ids):
                if t in stop_ids:
                    n = k
                    break
            n_eff = max(n, 1)
            lp = logp[j, :n_eff]
            chosen = lp.gather(-1, gen[j, :n_eff].unsqueeze(-1)).squeeze(-1)
            p = lp.exp()
            ent = -(p * lp).sum(-1)
            top2 = lp.topk(2, -1).values
            margin = top2[:, 0] - top2[:, 1]
            feats = {
                'n_tokens': n,
                'lp_mean': chosen.mean().item(), 'lp_min': chosen.min().item(), 'lp_sum': chosen.sum().item(),
                'ent_mean': ent.mean().item(), 'ent_max': ent.max().item(),
                'margin_mean': margin.mean().item(), 'margin_min': margin.min().item(),
                'frac_lowconf': (chosen < -1.0).float().mean().item(),
            }
            text = tok.decode(ids[:n], skip_special_tokens=True)
            out_rows[i] = {'id': rows[i]['id'], 'response': text, 'feats': feats}
            # hidden states: one forward pass on prompt + response content tokens
            full = torch.cat([enc['input_ids'][j][enc['attention_mask'][j].bool()], gen[j, :n_eff]]).unsqueeze(0)
            plen = int(enc['attention_mask'][j].sum())
            with torch.no_grad():
                hs = model(full, output_hidden_states=True).hidden_states  # 33 x [1,T,4096]
            P[i] = torch.stack([h[0, plen - 1] for h in hs]).float().cpu().numpy().astype('float16')
            R[i] = torch.stack([h[0, -1] for h in hs]).float().cpu().numpy().astype('float16')
        print(name, s + len(idx), '/', len(rows), flush=True)
    import os
    os.makedirs('/out/gen', exist_ok=True)
    with open(f'/out/gen/{name}.jsonl', 'w') as f:
        for r in out_rows:
            f.write(json.dumps(r) + '\n')
    np.save(f'/out/gen/{name}_prompt.npy', np.stack(P))
    np.save(f'/out/gen/{name}_resp.npy', np.stack(R))
    vol.commit()
    return name, len(rows)


@app.local_entrypoint()
def main(prompts: str = 'prompts.jsonl', chunk: int = 150, limit: int = 0):
    rows = [json.loads(l) for l in open(prompts, encoding='utf-8')]
    if limit:
        rows = rows[:limit]
    slim = [{'id': r['id'], 'messages': r['messages']} for r in rows]
    jobs = [(f'c{k:03d}', slim[s:s + chunk]) for k, s in enumerate(range(0, len(slim), chunk))]
    for name, n in run_chunk.starmap(jobs):
        print('done', name, n)
