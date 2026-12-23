#!/usr/bin/env python3
"""Demo: train the tiny MLP language model and show the whole story —
the exact floor, the baselines, the model, and temperature sampling."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import corpus
import model as model_mod
from train import run_experiment, TEMPERATURES

if __name__ == "__main__":
    print("Tiny language model from scratch (numpy, no attention): a")
    print("fixed-context MLP trained from random init on synthetic")
    print("templated sentences, scored against an EXACT entropy floor.\n")
    r = run_experiment()
    print(f"vocab={r['vocab_size']}  context={r['context']}  "
          f"enumerated sentences={r['enumerated_sentences']}")
    print(f"exact floor perplexity : {r['floor_perplexity']}")
    print(f"unigram baseline (val) : {r['unigram_val_perplexity']}")
    print(f"bigram  baseline (val) : {r['bigram_val_perplexity']}")
    mm = r["main_model"]
    print(f"MLP model (val)        : {mm['val_perplexity']}  "
          f"(train {mm['train_perplexity']}, {mm['param_count']} params)")
    print("\nAblation (hidden x corpus size):")
    for key, row in sorted(r["ablation"].items()):
        print(f"  {key}: train ppl {row['train_perplexity']}  val ppl {row['val_perplexity']}")
    print(f"\nSmall-corpus overfit gap: train {r['small_corpus_overfit']['train_perplexity']}"
          f" vs val {r['small_corpus_overfit']['val_perplexity']}")
    print("\nTemperature sampling (unique of 60, then examples):")
    for temp in TEMPERATURES:
        s = r["sampling"][f"t{temp}"]
        print(f"  T={temp}: {s['unique_sentences']} unique, "
              f"{s['valid_sentences']}/{s['total']} on-template")
        for ex in s["examples"]:
            print(f"    {ex}")
    print("\nDemo OK.")
