"""Same job as gen_modal.py, for a plain GPU box (AWS). Usage: python gen_box.py prompts.jsonl outdir [chunk]"""
import json, sys
MODEL = 'unsloth/Llama-3.1-8B-Instruct'  # public mirror of meta-llama/Llama-3.1-8B-Instruct (same weights; HF token expired)
OUTDIR = sys.argv[2]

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
    B = 6
    def do_batch(idx):
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None,
                               output_scores=True, return_dict_in_generate=True,
                               eos_token_id=list(stop_ids), pad_token_id=tok.eos_token_id)
        L = enc['input_ids'].shape[1]
        seqs = g.sequences
        gen = seqs[:, L:]
        # per-step stats only (stacking full-vocab log-probs ran out of memory on long prompts)
        CH, EN, MG = [], [], []
        for t, x in enumerate(g.scores):
            lpt = torch.log_softmax(x.float(), -1)
            CH.append(lpt.gather(-1, gen[:, t:t + 1]).squeeze(-1))
            EN.append(-(lpt.exp() * lpt).sum(-1))
            tp = lpt.topk(2, -1).values
            MG.append(tp[:, 0] - tp[:, 1])
            del lpt
        CH, EN, MG = torch.stack(CH, 1), torch.stack(EN, 1), torch.stack(MG, 1)
        del g
        for j, i in enumerate(idx):
            ids = gen[j].tolist()
            n = len(ids)
            for k, t in enumerate(ids):
                if t in stop_ids:
                    n = k
                    break
            n_eff = max(n, 1)
            chosen, ent, margin = CH[j, :n_eff], EN[j, :n_eff], MG[j, :n_eff]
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
                hs = model.model(full, output_hidden_states=True).hidden_states  # 33 x [1,T,4096]; skip lm_head (it OOMed on long prompts)
            P[i] = torch.stack([h[0, plen - 1] for h in hs]).float().cpu().numpy().astype('float16')
            R[i] = torch.stack([h[0, -1] for h in hs]).float().cpu().numpy().astype('float16')

    done = 0
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        try:
            do_batch(idx)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            for i in idx:
                try:
                    do_batch([i])
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print('SKIPPED_OOM', rows[i]['id'], flush=True)
                    out_rows[i] = {'id': rows[i]['id'], 'skipped_oom': True}
                    P[i] = np.zeros((33, 4096), dtype='float16'); R[i] = np.zeros((33, 4096), dtype='float16')
                torch.cuda.empty_cache()
        done += len(idx)
        print(name, done, '/', len(rows), flush=True)
    import os
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f'{OUTDIR}/{name}.jsonl', 'w') as f:
        for r in out_rows:
            f.write(json.dumps(r) + '\n')
    np.save(f'{OUTDIR}/{name}_prompt.npy', np.stack(P))
    np.save(f'{OUTDIR}/{name}_resp.npy', np.stack(R))
    return name, len(rows)



if __name__ == '__main__':
    rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
    chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    import os
    for k, s in enumerate(range(0, len(rows), chunk)):
        name = f'c{k:03d}'
        if os.path.exists(f'{OUTDIR}/{name}_resp.npy'):
            continue
        run_chunk(name, [{'id': r['id'], 'messages': r['messages']} for r in rows[s:s + chunk]])
