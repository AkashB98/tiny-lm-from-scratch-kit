"""A tiny MLP language model (Bengio et al., 2003 style), from scratch.

Architecture — deliberately NO attention, NO transformer block:

    previous 4 tokens
      -> per-position token embeddings (dim d), concatenated  (4d,)
      -> one tanh hidden layer (width h)
      -> linear output -> softmax over the vocabulary

All parameters start from random init (seeded). Gradients are hand-written
backprop (no autograd, no framework); tests/test_tiny_lm.py verifies them
against central finite differences in float64.
"""
import numpy as np

import corpus


class TinyMLPLM:
    def __init__(self, vocab_size=corpus.VOCAB_SIZE, context=corpus.CONTEXT,
                 embed_dim=16, hidden_dim=64, seed=42, dtype=np.float64):
        self.vocab_size = vocab_size
        self.context = context
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)
        d_in = context * embed_dim
        self.E = rng.normal(0, 0.1, (vocab_size, embed_dim)).astype(dtype)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(d_in), (d_in, hidden_dim)).astype(dtype)
        self.b1 = np.zeros(hidden_dim, dtype=dtype)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, vocab_size)).astype(dtype)
        self.b2 = np.zeros(vocab_size, dtype=dtype)

    def params(self):
        return [self.E, self.W1, self.b1, self.W2, self.b2]

    def param_count(self):
        return int(sum(p.size for p in self.params()))

    def forward(self, contexts):
        """contexts: (n, context) int ids -> (probs, cache)."""
        n = contexts.shape[0]
        emb = self.E[contexts]                       # (n, context, d)
        x = emb.reshape(n, -1)                       # (n, context*d)
        z1 = x @ self.W1 + self.b1                   # (n, h)
        h = np.tanh(z1)
        logits = h @ self.W2 + self.b2               # (n, V)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        cache = (contexts, x, h, probs)
        return probs, cache

    def loss(self, contexts, targets):
        probs, _ = self.forward(contexts)
        n = len(targets)
        return float(-np.log(np.maximum(probs[np.arange(n), targets], 1e-12)).mean())

    def loss_and_grads(self, contexts, targets):
        """Mean cross-entropy loss and hand-derived gradients."""
        probs, (ctx, x, h, _) = self.forward(contexts)
        n = len(targets)
        loss = float(-np.log(np.maximum(probs[np.arange(n), targets], 1e-12)).mean())

        dlogits = probs.copy()
        dlogits[np.arange(n), targets] -= 1.0
        dlogits /= n

        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ self.W2.T
        dz1 = dh * (1.0 - h ** 2)                    # tanh'
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        dx = dz1 @ self.W1.T                         # (n, context*d)
        dE = np.zeros_like(self.E)
        demb = dx.reshape(n, self.context, self.embed_dim)
        np.add.at(dE, ctx, demb)
        return loss, [dE, dW1, db1, dW2, db2]

    def predict_probs(self, context_ids):
        """context_ids: sequence of `context` token ids -> prob vector."""
        ctx = np.array([context_ids], dtype=np.int64)
        probs, _ = self.forward(ctx)
        return probs[0]

    def perplexity(self, contexts, targets):
        return float(np.exp(self.loss(contexts, targets)))


class Adam:
    """Minimal Adam, hand-written, over a list of parameter arrays."""

    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g ** 2
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train_model(contexts, targets, hidden_dim=64, embed_dim=16, epochs=60,
                lr=0.01, seed=42, batch_size=1024):
    """Mini-batch Adam training (seeded shuffling). Deterministic."""
    model = TinyMLPLM(embed_dim=embed_dim, hidden_dim=hidden_dim, seed=seed)
    opt = Adam(model.params(), lr=lr)
    rng = np.random.default_rng(seed + 1000)
    n = len(targets)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            _, grads = model.loss_and_grads(contexts[idx], targets[idx])
            opt.step(grads)
    return model


def sample_next(probs, temperature, rng):
    if temperature == 1.0:
        p = probs / probs.sum()
    else:
        logits = np.log(np.maximum(probs, 1e-12)) / temperature
        logits = logits - logits.max()
        e = np.exp(logits)
        p = e / e.sum()
    return int(rng.choice(len(p), p=p))


def generate_sentence(model, temperature=1.0, seed=0, max_len=14):
    """Autoregressive generation from an all-<bos> context."""
    rng = np.random.default_rng(seed)
    context = [corpus.BOS_ID] * corpus.CONTEXT
    out = []
    for _ in range(max_len):
        probs = model.predict_probs(context)
        nxt = sample_next(probs.astype(np.float64), temperature, rng)
        out.append(nxt)
        if nxt == corpus.EOS_ID:
            break
        context = context[1:] + [nxt]
    return corpus.ids_to_sentence(out)
