"""The full experiment: floor, baselines, main model, 2x2 ablation, sampling.

Everything is seeded; the returned report dict contains only rounded
floats / ints / strings so eval_report.json is byte-stable across runs.
"""
import numpy as np

import baselines
import corpus
import model as model_mod

MAIN_TRAIN_SENTENCES = 2000
VAL_SENTENCES = 1000
MAIN_HIDDEN = 64
MAIN_EPOCHS = 60
ABLATION_EPOCHS = 120
SMALL_CORPUS = 200
HIDDEN_WIDTHS = [16, 64]
CORPUS_SIZES = [SMALL_CORPUS, MAIN_TRAIN_SENTENCES]
TEMPERATURES = [0.7, 1.0, 1.3]
SAMPLES_PER_TEMP = 60


def _r(x):
    return round(float(x), 6)


def run_experiment():
    floor_ppl = corpus.floor_perplexity()
    floor_entropy = corpus.exact_conditional_entropy()

    train_sents = corpus.generate_corpus(MAIN_TRAIN_SENTENCES, seed=101)
    val_sents = corpus.generate_corpus(VAL_SENTENCES, seed=202)
    X_train, y_train = corpus.to_examples(train_sents)
    X_val, y_val = corpus.to_examples(val_sents)

    uni = baselines.UnigramBaseline().fit(y_train)
    unigram_ppl = uni.perplexity(y_val)
    bi = baselines.BigramBaseline().fit(X_train, y_train)
    bigram_ppl = bi.perplexity(X_val, y_val)

    main = model_mod.train_model(X_train, y_train, hidden_dim=MAIN_HIDDEN,
                                 epochs=MAIN_EPOCHS, seed=42)
    main_train_ppl = main.perplexity(X_train, y_train)
    main_val_ppl = main.perplexity(X_val, y_val)

    # 2x2 ablation: hidden width x corpus size
    ablation = {}
    small_train_sents = train_sents[:SMALL_CORPUS]
    Xs_train, ys_train = corpus.to_examples(small_train_sents)
    for hidden in HIDDEN_WIDTHS:
        for size in CORPUS_SIZES:
            if size == SMALL_CORPUS:
                Xtr, ytr = Xs_train, ys_train
            else:
                Xtr, ytr = X_train, y_train
            m = model_mod.train_model(Xtr, ytr, hidden_dim=hidden,
                                      epochs=ABLATION_EPOCHS, seed=42)
            key = f"h{hidden}_n{size}"
            ablation[key] = {
                "hidden_dim": hidden,
                "train_sentences": size,
                "train_perplexity": _r(m.perplexity(Xtr, ytr)),
                "val_perplexity": _r(m.perplexity(X_val, y_val)),
            }
    small = ablation[f"h{MAIN_HIDDEN}_n{SMALL_CORPUS}"]
    overfit_gap = small["val_perplexity"] - small["train_perplexity"]
    overfit_ratio = small["val_perplexity"] / small["train_perplexity"]

    # Temperature sampling from the main model (fixed seeds -> stable)
    valid_set = {tuple(s) for s in corpus.enumerate_sentences()[0]}
    sampling = {}
    for ti, temp in enumerate(TEMPERATURES):
        samples = [model_mod.generate_sentence(main, temperature=temp,
                                               seed=1000 + ti * 100 + i)
                   for i in range(SAMPLES_PER_TEMP)]
        n_valid = sum(1 for s in samples
                      if tuple(s.split() + [corpus.EOS]) in valid_set)
        sampling[f"t{temp}"] = {
            "temperature": temp,
            "unique_sentences": len(set(samples)),
            "valid_sentences": n_valid,
            "total": SAMPLES_PER_TEMP,
            "examples": samples[:3],
        }

    report = {
        "vocab_size": corpus.VOCAB_SIZE,
        "context": corpus.CONTEXT,
        "sentence_len": corpus.SENTENCE_LEN,
        "enumerated_sentences": int(len(corpus.enumerate_sentences()[0])),
        "floor_entropy_nats": _r(floor_entropy),
        "floor_perplexity": _r(floor_ppl),
        "unigram_val_perplexity": _r(unigram_ppl),
        "bigram_val_perplexity": _r(bigram_ppl),
        "main_model": {
            "hidden_dim": MAIN_HIDDEN,
            "embed_dim": 16,
            "epochs": MAIN_EPOCHS,
            "train_sentences": MAIN_TRAIN_SENTENCES,
            "param_count": main.param_count(),
            "train_perplexity": _r(main_train_ppl),
            "val_perplexity": _r(main_val_ppl),
        },
        "ablation": ablation,
        "small_corpus_overfit": {
            "train_perplexity": small["train_perplexity"],
            "val_perplexity": small["val_perplexity"],
            "gap": _r(overfit_gap),
            "ratio": _r(overfit_ratio),
        },
        "sampling": sampling,
        "checks": {
            "model_beats_unigram": bool(main_val_ppl < unigram_ppl),
            "model_beats_bigram": bool(main_val_ppl < bigram_ppl),
            "bigram_beats_unigram": bool(bigram_ppl < unigram_ppl),
            "model_within_25pct_of_floor": bool(main_val_ppl < floor_ppl * 1.25),
            "small_corpus_overfits": bool(overfit_ratio > 1.3),
        },
    }
    return report
