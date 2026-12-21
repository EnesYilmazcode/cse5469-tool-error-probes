"""Same per-argument analysis as analyze_modal.args, run on this PC for Qwen (the Modal workspace was disabled). Keys say _18 but hold Qwen layer 20."""
import json, pathlib
H = pathlib.Path(__file__).resolve().parent; s = (H / 'analyze_modal.py').read_text(encoding='utf-8')
a = s.index('def args('); b = s.index('def setup_qwen('); src = s[a:b].replace("'/out/trace/", "'trace/").replace('/root/prompts.jsonl', '../prompts.jsonl').replace('n_jobs=8', 'n_jobs=5').replace("f'/out/trace/", "f'trace/")
ns = {'json': json}; exec(src, ns)
if __name__ == '__main__':
    r = ns['args'](True, ('qw0', 'qw1'), [json.loads(l) for l in open('qwen_graded.jsonl', encoding='utf-8')], json.load(open('arg_labels_qwen.json')))
    json.dump(r, open('arg_oof_qwen.json', 'w')); print('done')
