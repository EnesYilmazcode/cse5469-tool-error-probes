# Do Tool-Error Probes Know Something the Text Doesn't?

Code for my CSE 5469 (Fall 2026) research project. The question: when Llama-3.1-8B-Instruct makes a bad tool call on BFCL, can a linear probe on its hidden states catch it better than signals you can read from outside the model (surface features, text embeddings, token confidence, an LLM judge)? Metric is AUROC with paired bootstrap CIs.

The full write-up is in `FinalReport_Enes_Yilmaz.pdf` and the slides are in `FinalDeck_Enes_Yilmaz.pdf`.

## Short answer

- On all calls, the response-token probe (AUROC 0.874) is about tied with token confidence (0.854) and the outside ensemble (0.873). Adding the probe to the ensemble lifts it to 0.908 (+0.035, CI 0.025 to 0.045).
- On matched pairs that use the same tool set, the probe adds nothing over token confidence.
- Where the probe does help: it flags a bad argument before that argument is written.
- A shuffled-label probe sits at chance (0.48), so the signal is real and not a leak.

## Layout

| Path | What it is |
|---|---|
| `build_prompts.py` | Builds 2,351 BFCL v4 single-turn prompts with BFCL's own system prompt |
| `gen_box.py`, `gen_modal.py` | Greedy generation; saves token-probability features and the residual stream at all 33 layers (last prompt token and last response token) |
| `grade.py` | Grades each call with BFCL's AST checker and maps error codes to error types |
| `common.py` | Shared splits, features, probes and bootstrap helpers |
| `analyze_e1.py` | E1: outside baselines vs the probe, and ensemble + probe |
| `analyze_e2.py` | E2: matched wrong/correct pairs plus a shuffled-label control |
| `analyze_e3.py` | E3: transfer to held-out API families and a held-out error type |
| `run_bedrock_judge.py`, `analyze_judge.py` | LLM judge baseline |
| `steering/` | E4: steering along the probe direction vs random directions |
| `final/` | Final-report experiments: argument-level probes, matched comparisons, Qwen replication, steering reruns, figures |
| `results/`, `final/*.json` | Summary numbers behind every figure |
| `figures*.py`, `final/figs/` | Figures |

Hidden-state caches (`.npy`, `.npz`) and raw generations are left out because of size.

## Setup

Model: `unsloth/Llama-3.1-8B-Instruct` (same weights as meta-llama), bf16, greedy, max 384 new tokens. Generation ran on an AWS g5.xlarge (A10G). Splits are 60/20/20 by prompt over 5 seeds.

```
pip install torch transformers accelerate scikit-learn numpy matplotlib sentence-transformers
pip install bfcl-eval
python build_prompts.py
python gen_box.py        # needs a GPU
python grade.py
python analyze_e1.py
```
