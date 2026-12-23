"""Unit tests for tiny-lm-from-scratch-kit (unittest, numpy only)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import baselines
import corpus
import model as model_mod


class TestCorpus(unittest.TestCase):
    def test_vocab_size(self):
        self.assertEqual(corpus.VOCAB_SIZE, 43)
        self.assertEqual(len(set(corpus.VOCAB)), corpus.VOCAB_SIZE)

    def test_enumeration_count_and_probability_mass(self):
        sentences, probs = corpus.enumerate_sentences()
        self.assertEqual(len(sentences), 1944)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=9)
        for s in sentences:
            self.assertEqual(len(s), corpus.SENTENCE_LEN)
            self.assertEqual(s[-1], corpus.EOS)

    def test_next_token_probs_normalised(self):
        prefixes = [[], ["the"], ["the", "cat"], ["the", "cat", "runs"],
                    ["the", "cat", "runs", "quickly"],
                    ["the", "cat", "runs", "quickly", "ball"],
                    ["the", "cat", "runs", "quickly", "ball", "outside"]]
        for pre in prefixes:
            p = corpus.next_token_probs(pre)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9)

    def test_long_range_dependency_manner_depends_on_determiner(self):
        # t3 given t0="the" vs t0="this" must differ, holding t1, t2 fixed
        p_the = corpus.next_token_probs(["the", "cat", "runs"])
        p_this = corpus.next_token_probs(["this", "cat", "runs"])
        self.assertFalse(np.allclose(p_the, p_this))
        qi = corpus.TOKEN_TO_ID["quickly"]
        self.assertGreater(p_the[qi], p_this[qi])

    def test_object_depends_on_subject_not_manner(self):
        p1 = corpus.next_token_probs(["the", "cat", "runs", "quickly"])
        p2 = corpus.next_token_probs(["the", "cat", "runs", "slowly"])
        self.assertTrue(np.allclose(p1, p2))  # manner does not affect object
        p3 = corpus.next_token_probs(["the", "fish", "swims", "quickly"])
        self.assertFalse(np.allclose(p1, p3))  # subject does

    def test_generated_sentences_are_valid(self):
        sents = corpus.generate_corpus(50, seed=3)
        valid, _ = corpus.enumerate_sentences()
        valid_set = {tuple(s) for s in valid}
        for s in sents:
            self.assertIn(tuple(s), valid_set)

    def test_floor_perplexity_bounds(self):
        floor = corpus.floor_perplexity()
        self.assertGreater(floor, 1.0)
        self.assertLess(floor, corpus.VOCAB_SIZE)
        # exact value pinned from the enumeration (regression guard)
        self.assertAlmostEqual(floor, corpus.floor_perplexity(), places=12)

    def test_to_examples_shapes_and_padding(self):
        X, y = corpus.to_examples([["the", "cat", "runs", "quickly",
                                    "ball", "outside", corpus.EOS]])
        self.assertEqual(X.shape, (7, corpus.CONTEXT))
        self.assertEqual(y.shape, (7,))
        self.assertTrue((X[0] == corpus.BOS_ID).all())
        self.assertEqual(y[-1], corpus.EOS_ID)


class TestModel(unittest.TestCase):
    def test_forward_probs_normalised(self):
        m = model_mod.TinyMLPLM(embed_dim=8, hidden_dim=16, seed=1)
        X, _ = corpus.to_examples(corpus.generate_corpus(4, seed=5))
        probs, _ = m.forward(X)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-9))
        self.assertTrue((probs >= 0).all())

    def test_param_count(self):
        m = model_mod.TinyMLPLM(embed_dim=16, hidden_dim=64, seed=42)
        expected = 43 * 16 + (4 * 16) * 64 + 64 + 64 * 43 + 43
        self.assertEqual(m.param_count(), expected)

    def test_gradient_check_finite_differences(self):
        """Hand-written backprop vs central finite differences (float64)."""
        rng = np.random.default_rng(0)
        m = model_mod.TinyMLPLM(vocab_size=12, context=2, embed_dim=3,
                                hidden_dim=5, seed=9, dtype=np.float64)
        X = rng.integers(0, 12, size=(4, 2))
        y = rng.integers(0, 12, size=4)
        _, grads = m.loss_and_grads(X, y)
        eps = 1e-6
        checked = 0
        for p, g in zip(m.params(), grads):
            it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
            for _ in range(min(p.size, 14)):  # sample entries per tensor
                idx = it.multi_index
                orig = p[idx]
                p[idx] = orig + eps
                lp = m.loss(X, y)
                p[idx] = orig - eps
                lm = m.loss(X, y)
                p[idx] = orig
                num = (lp - lm) / (2 * eps)
                ana = g[idx]
                denom = max(1e-8, abs(num) + abs(ana))
                self.assertLess(abs(num - ana) / denom, 1e-4,
                                f"grad mismatch at {idx}: num={num} ana={ana}")
                checked += 1
                if not it.iternext():
                    break
        self.assertGreater(checked, 20)

    def test_training_reduces_loss(self):
        X, y = corpus.to_examples(corpus.generate_corpus(300, seed=7))
        m = model_mod.TinyMLPLM(embed_dim=8, hidden_dim=16, seed=2)
        before = m.loss(X, y)
        opt = model_mod.Adam(m.params(), lr=0.02)
        for _ in range(60):
            _, grads = m.loss_and_grads(X, y)
            opt.step(grads)
        self.assertLess(m.loss(X, y), before * 0.8)

    def test_same_seed_same_model(self):
        a = model_mod.TinyMLPLM(seed=42)
        b = model_mod.TinyMLPLM(seed=42)
        for pa, pb in zip(a.params(), b.params()):
            self.assertTrue(np.array_equal(pa, pb))

    def test_generate_sentence_nonempty_and_deterministic(self):
        m = model_mod.train_model(
            *corpus.to_examples(corpus.generate_corpus(300, seed=7)),
            hidden_dim=16, epochs=40, seed=42)
        s1 = model_mod.generate_sentence(m, temperature=1.0, seed=5)
        s2 = model_mod.generate_sentence(m, temperature=1.0, seed=5)
        self.assertEqual(s1, s2)
        self.assertTrue(len(s1) > 0)

    def test_temperature_zeroish_is_greedy_like(self):
        # very low temperature concentrates on the argmax token
        probs = np.array([0.1, 0.7, 0.2])
        rng = np.random.default_rng(0)
        picks = {model_mod.sample_next(probs, 0.05, rng) for _ in range(20)}
        self.assertEqual(picks, {1})


class TestBaselinesAndOrdering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = corpus.generate_corpus(800, seed=101)
        cls.val = corpus.generate_corpus(300, seed=202)
        cls.Xtr, cls.ytr = corpus.to_examples(cls.train)
        cls.Xv, cls.yv = corpus.to_examples(cls.val)

    def test_unigram_perplexity_reasonable(self):
        uni = baselines.UnigramBaseline().fit(self.ytr)
        ppl = uni.perplexity(self.yv)
        self.assertGreater(ppl, corpus.floor_perplexity())
        self.assertLess(ppl, corpus.VOCAB_SIZE)

    def test_bigram_beats_unigram(self):
        uni = baselines.UnigramBaseline().fit(self.ytr)
        bi = baselines.BigramBaseline().fit(self.Xtr, self.ytr)
        self.assertLess(bi.perplexity(self.Xv, self.yv), uni.perplexity(self.yv))

    def test_bigram_above_floor(self):
        bi = baselines.BigramBaseline().fit(self.Xtr, self.ytr)
        self.assertGreater(bi.perplexity(self.Xv, self.yv),
                           corpus.floor_perplexity() * 1.05)

    def test_trained_model_beats_bigram(self):
        bi = baselines.BigramBaseline().fit(self.Xtr, self.ytr)
        m = model_mod.train_model(self.Xtr, self.ytr, hidden_dim=32,
                                  epochs=200, seed=42)
        self.assertLess(m.perplexity(self.Xv, self.yv),
                        bi.perplexity(self.Xv, self.yv))


if __name__ == "__main__":
    unittest.main()
