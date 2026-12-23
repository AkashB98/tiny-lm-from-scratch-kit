"""Unigram and bigram baselines, add-alpha smoothed, numpy only.

Both are trained on the train split's (context, target) examples and
evaluated on the validation split with the same perplexity definition
as the neural model: exp(mean NLL over all predicted positions).
"""
import numpy as np

import corpus


class UnigramBaseline:
    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.probs = None

    def fit(self, targets):
        counts = np.bincount(targets, minlength=corpus.VOCAB_SIZE).astype(np.float64)
        self.probs = (counts + self.alpha) / (counts.sum() + self.alpha * corpus.VOCAB_SIZE)
        return self

    def perplexity(self, targets):
        nll = -np.log(self.probs[targets]).mean()
        return float(np.exp(nll))


class BigramBaseline:
    """P(next | immediately previous token), add-alpha smoothed."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.probs = None  # (prev_id, next_id)

    def fit(self, contexts, targets):
        prev = contexts[:, -1]
        counts = np.zeros((corpus.VOCAB_SIZE, corpus.VOCAB_SIZE))
        np.add.at(counts, (prev, targets), 1.0)
        self.probs = (counts + self.alpha) / (
            counts.sum(axis=1, keepdims=True) + self.alpha * corpus.VOCAB_SIZE
        )
        return self

    def perplexity(self, contexts, targets):
        prev = contexts[:, -1]
        nll = -np.log(self.probs[prev, targets]).mean()
        return float(np.exp(nll))
