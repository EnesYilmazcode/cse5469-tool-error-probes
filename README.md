<h1 align="center">Do Tool-Error Probes Know Something the Text Doesn't?</h1>

<p align="center">
<b>An LLM is halfway through writing a tool call. Can you tell it is about to get it wrong?</b><br>
<b>Read its hidden state, then check whether that beats everything you can see from outside.</b>
</p>

<p align="center"><img src="docs/hero.gif" width="760"></p>

About 1 in 5 tool calls from Llama-3.1-8B and Qwen3-8B on the Berkeley Function Calling Leaderboard (BFCL) are wrong. Plenty of cheap signals already flag bad calls: the length of the call, a text embedding, the model's own token confidence. This project asks whether a linear probe on the model's hidden state adds anything on top of those, or just repeats them. It was my final research project for CSE 5469 at Ohio State (Fall 2026).

The full write-up is [`FinalReport_Enes_Yilmaz.pdf`](FinalReport_Enes_Yilmaz.pdf) and the slides are [`FinalDeck_Enes_Yilmaz.pdf`](FinalDeck_Enes_Yilmaz.pdf).

## How it works

1. **Generate.** Llama-3.1-8B-Instruct and Qwen3-8B answer all 2,351 single-turn BFCL v4 prompts with greedy decoding.
2. **Grade.** BFCL's own AST checker marks each call right or wrong, and each error gets a type (wrong value, missing call, wrong function, and so on).
3. **Cache.** For every call I save the residual stream at all layers, plus token confidence features (log-prob, entropy, top-2 margin).
4. **Outside signals.** Surface features, a MiniLM text embedding and token confidence, combined by logistic regression. These only see what is written.
5. **Probe.** A logistic regression on one hidden layer (layer 18 for Llama, 20 for Qwen), picked on validation.
6. **Compare.** AUROC with splits grouped by function, 5 seeds and paired 95% bootstrap CIs, so the probe never sees a function at test time that it trained on.

## System design

Three signal sources feed one error score. The question is whether the bottom one carries anything the top two do not.

```mermaid
flowchart LR
    P[BFCL prompt] --> M[Llama-3.1-8B / Qwen3-8B]
    M --> C[tool call]
    C --> G[BFCL AST checker<br>right / wrong]
    C --> T[text features<br>surface + MiniLM]
    M --> K[token confidence<br>log-prob, entropy, margin]
    M --> H[hidden state<br>one layer]
    T --> O[outside ensemble]
    K --> O
    O --> E[error score]
    H --> R[linear probe] --> E
    G -.labels.-> E
```

<p align="center"><img src="docs/signals.png" width="760"></p>

## Results

| Question | Test | Llama-3.1-8B | Qwen3-8B | Answer |
|---|---|--:|--:|---|
| Q1 | Probe added to outside signals, change in AUROC | +0.035 [+0.025, +0.045] | +0.060 [+0.048, +0.074] | yes |
| Q2 | Matched pairs, same category, change over confidence | +0.029 [+0.006, +0.054] | +0.074 [+0.050, +0.100] | yes |
| | Matched pairs, same tool set | +0.002 [-0.027, +0.030] | -0.007 [-0.047, +0.032] | no |
| Q3 | Unseen tool sets / API families, change in AUROC | +0.022 / +0.016 | not run | partly |
| | Unseen value errors | -0.013 | not run | no |
| Q4 | Pushing along the probe direction, accuracy change (points) | +0.4 [-1.7, +2.6] | -3.4 [-6.0, -0.9] | no |
| Q5 | AUROC before the value is written, probe vs outside | 0.84 vs 0.72 | 0.86 vs 0.76 | early |
| | AUROC after the value is written, probe vs outside | 0.82 vs 0.84 | 0.90 vs 0.86 | |

Brackets are 95% bootstrap CIs. Q3 values are means over 5 splits.

The short version: the probe adds a real but small amount on top of outside signals, and the clearest place it wins is **timing**. Before the model writes an argument value, the hidden state already predicts that the value will be wrong (0.84 AUROC) much better than anything outside can (0.72). Once the value is on the page, token confidence mostly catches up.

**Experiment 1.** Each grid is 100 wrong calls. Grey is what outside signals catch at a 10% false-positive rate, blue is what the probe adds.

<p align="center"><img src="docs/exp1.png" width="760"></p>

**Experiment 2.** The gain holds on look-alike pairs from the same category, and goes to zero on pairs that use the exact same tools.

<p align="center"><img src="docs/exp2.png" width="760"></p>

**Experiment 5.** Score distributions per argument, before and after the value is written. Grey is correct, orange is wrong.

<p align="center"><img src="docs/exp5.png" width="760"></p>

**Experiment 4.** Steering. Pushing along the probe direction does nothing to accuracy. Pushing along the mean difference between wrong and right calls breaks calls, and 81% of those broken calls gained an extra call or argument.

<p align="center"><img src="docs/exp4.png" width="760"></p>

<details>
<summary>More figures: hidden states, held-out probe scores, transfer, label audit</summary>

<p align="center"><img src="docs/tsne.png" width="760"></p>
<p align="center"><img src="docs/probe-scores.png" width="760"></p>
<p align="center"><img src="docs/exp3.png" width="760"></p>
<p align="center"><img src="docs/label-audit.png" width="760"></p>

</details>

**Caveats.** Two 8B models and one benchmark. About 27% of the Llama calls BFCL marks wrong look defensible on a hand audit (16 of 60), which caps how high any AUROC can go. The same-tool-set test is small (119 and 135 pairs). Transfer was run on Llama only. Experiment 5 and the second model were added after the experiment plan. Steering tests one layer and one strength per direction.

## Run it

```bash
pip install torch transformers accelerate scikit-learn numpy matplotlib sentence-transformers bfcl-eval
python build_prompts.py        # 2,351 BFCL v4 prompts with BFCL's system prompt
python gen_box.py              # generate + cache hidden states and token confidence (GPU)
python grade.py                # BFCL AST checker, error types
python analyze_e1.py           # Q1: outside signals vs probe
python analyze_e2.py           # Q2: matched pairs + shuffled-label control
python analyze_e3.py           # Q3: unseen tools, APIs and error types
python steering/run_steering.py   # Q4: steering (GPU)
python final/headline.py       # final-report numbers
```

Generation ran on one AWS g5.xlarge (A10G, 24 GB), about 60 prompts a minute, so about 40 minutes for the Llama run. Everything after the cache runs on a laptop CPU.

The hidden-state caches (`.npy`, `.npz`, about 5 GB) and raw generations are not in the repo.

## Folders

| Path | What it is |
|---|---|
| `build_prompts.py`, `gen_box.py`, `gen_modal.py`, `grade.py` | Prompts, generation and caching, grading |
| `common.py` | Shared splits, features, probes and bootstrap helpers |
| `analyze_e*.py`, `analyze_judge.py`, `run_bedrock_judge.py` | Experiments 1 to 3 and the LLM judge baseline |
| `steering/` | Experiment 4 |
| `final/` | Final-report runs: per-argument timing, matched comparisons, Qwen3-8B, steering reruns, figures |
| `results/`, `final/*.json` | Summary numbers behind every figure |
| `docs/` | README images; `make_hero.py` draws the GIF |

## Credits

Builds on Yeats et al. 2026 (arXiv 2608.27750), Healy et al. 2026 (arXiv 2601.05214), Hewitt and Liang 2019 on control tasks, and the [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html). Thanks to Prof. Anish Arora for feedback through the semester. Code, figures and slides were made with Claude Code and Codex.
