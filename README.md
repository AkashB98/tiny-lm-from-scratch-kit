# tiny-lm-from-scratch-kit

**A tiny language model trained from random init, from scratch in numpy — a fixed-context MLP (Bengio-2003 style) with hand-written backprop, scored against an exact entropy floor computed by enumerating the whole generative process.**

This is a personal, open-source learning project: a hands-on training build written to understand how language-model training actually works on the inside — embeddings, backprop, perplexity, overfitting, sampling temperature — rather than to call a framework and watch it happen. Everything runs on CPU (numpy only, no torch, no network, no API keys) in about a minute.

> **Synthetic data only.** Every sentence is generated from templates by a seeded generator defined in `corpus.py`. No real text, no user data, no personal data.

*Inspired by minimind's "train a small LM from scratch" spirit, at toy scale.*

## What this does NOT demonstrate

Plainly, up front:

- **This does not train or fine-tune an LLM.** The model is a 7,643-parameter MLP trained on templated synthetic sentences over a 43-token vocabulary. The numbers say nothing about real language-model performance and are not comparable to any real LLM.
- **There is no attention block and no transformer.** The architecture is deliberately the 2003 Bengio et al. design: concatenated token embeddings → one tanh hidden layer → softmax. That is the point — it isolates the training mechanics from the architecture.
- **It is not production or professional training experience.** It is a from-scratch study of the mechanics, with the gradient math verified against finite differences so the mechanics are provably the real ones.
- The corpus is templated by construction, which is exactly what makes the exact entropy floor below computable. Real text has no such floor you can enumerate.

What it *does* demonstrate: training a neural language model from random init with hand-derived gradients, an **exact** (not estimated) entropy floor for the data-generating process, smoothed unigram/bigram baselines under the same perplexity definition, a 2×2 capacity × data ablation with an honest overfitting gap, and temperature sampling.

## The corpus, and why the floor is exact

A sentence has 7 predicted tokens:

| slot | content | depends on |
|---|---|---|
| t0 | determiner: the / a / this | — (uniform) |
| t1 | subject: one of 8 animals | — (uniform) |
| t2 | verb: one of 3 for the subject's group | t1 |
| t3 | manner: quickly / slowly / gently | **t0 (distance 3)** |
| t4 | object: one of 3 for the subject's group | **t1 (distance 3)** |
| t5 | place: outside / inside / nearby | **t2 active-vs-rest (distance 3)** |
| t6 | `<eos>` | deterministic |

Every dependency spans at most 3 tokens, so with a context window of the previous 4 tokens, **every statistical dependency lies inside the window, by construction**. The process has only 3·8·3·3·3·3 = 1,944 possible sentences, so `corpus.py` enumerates all of them with their known probabilities and computes the exact conditional entropy H(next token | previous 4 tokens) = **1.0188 nats**, i.e. a floor perplexity of **exp(H) = 2.7699**. No model can beat the floor on average; a perfect model ties it.

The distance-3 slots are the trap for baselines: a bigram sees only the immediately previous token, which is independent of the token that actually determines t3 and t4 — so a bigram *cannot* reach the floor, and the gap is measurable.

## Headline results (seeded, reproducible)

| model | val perplexity |
|---|---|
| exact floor (best possible) | **2.7699** |
| unigram baseline (smoothed) | 30.2266 |
| bigram baseline (smoothed) | 3.5938 |
| **this MLP (hidden 64, 2,000 train sentences)** | **2.8832** (train 2.7324) |

The trained model beats the bigram baseline by a wide margin and lands within ~4% of the exact floor — the residual gap is finite-data / finite-capacity error, reported as-is. (Train perplexity dipping slightly below the floor is ordinary train-set fit, not a floor violation: the floor bounds expected loss on fresh draws from the process, which is what the validation number measures.)

### Ablation: hidden width × corpus size (val perplexity; train in parentheses)

| | 200 sentences | 2,000 sentences |
|---|---|---|
| hidden 16 | 3.2118 (2.4440) | 2.8553 (2.7105) |
| hidden 64 | 3.6759 (2.2950) | 2.9214 (2.6741) |

Read honestly: **the small-corpus runs overfit, and the wider model overfits harder** — at 200 sentences, hidden 64 reaches train perplexity 2.2950 but validation 3.6759 (gap 1.3809, ratio 1.60×), worse on validation than hidden 16 trained on the same small corpus. More capacity only helps once there is data to support it; at 2,000 sentences both widths land near the floor.

### Temperature sampling (60 samples per temperature, fixed seeds)

| temperature | unique sentences | on-template sentences |
|---|---|---|
| 0.7 | 54 | 60/60 |
| 1.0 | 53 | 59/60 |
| 1.3 | 59 | 58/60 |

The corpus is genuinely diverse (1,944 possible sentences), so unique-count is high at every temperature and does not move monotonically; the temperature effect shows up in validity instead — on-template samples decline 60/60 → 59/60 → 58/60 as temperature rises, i.e. hotter sampling trades a little template validity for novelty. The effect is small because the model is well fit; it is reported at its real size, not dramatised. Examples are in `eval_report.json`.

## Integrity checks

- **Gradient check:** hand-written backprop matches central finite differences (float64, tiny config) to <1e-4 relative error — in the test suite.
- **Ordering asserted, not eyeballed:** floor < model < bigram < unigram on validation perplexity, checked in tests and in `run_evals.py`.
- **Byte-stable evals:** fixed seeds everywhere; `eval_report.json` is md5-identical across repeated runs (verified over 3 runs).
- **Enumeration sanity:** the 1,944 enumerated sentence probabilities sum to 1, and every generated sentence is a member of the enumerated set — both tested.

## Quickstart

```bash
pip install numpy
python3 demo.py                        # headline table + samples, ~1 min
python3 run_evals.py                   # full experiment -> eval_report.json
python3 -m unittest discover -s tests  # 19 tests, incl. the gradient check
```

## Layout

- `corpus.py` — the generative process (single source of truth): vocabulary, slot distributions, enumeration, exact entropy floor, sampling, example building.
- `model.py` — the MLP language model, hand-written backprop, a small hand-written Adam, temperature sampling / generation.
- `baselines.py` — smoothed unigram and bigram baselines.
- `train.py` — the full experiment: floor, baselines, main model, 2×2 ablation, sampling; returns the report dict.
- `run_evals.py` — runs the experiment and writes byte-stable `eval_report.json` (sorted keys, rounded floats, no timestamps).
- `demo.py` — the whole story in one run.
- `tests/` — unittest suite: corpus/process properties, the finite-difference gradient check, baseline and floor ordering.

## Hardware scope

CPU-only, numpy only, Python 3. Full `run_evals.py` (main model + 4 ablation runs + sampling) takes ~1 minute on a small shared VM. No GPU, no downloads, no external data.

## References

- Bengio et al., *A Neural Probabilistic Language Model*, JMLR 2003 — the architecture implemented here.
- Sibling kits: `lora-finetune-eval-kit` (LoRA mechanics on a tiny classifier) and `preference-tuning-dpo-starter-kit` (DPO loss mechanics) — same from-scratch, numpy-only, honest-framing family.
