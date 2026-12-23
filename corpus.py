"""Synthetic templated corpus — the single source of truth for the process.

A sentence has 7 predicted tokens (plus <bos> padding for context):

    t0 determiner   the / a / this                       (uniform)
    t1 subject      one of 8 animals                     (uniform)
    t2 verb         one of 3 verbs for the subject group (uniform)
    t3 manner       quickly / slowly / gently            (depends on t0)
    t4 object       one of 3 objects for the subject group (uniform)
    t5 place        outside / inside / nearby            (depends on t2)
    t6 <eos>                                             (deterministic)

Every dependency spans at most 3 tokens, so with a context window of the
previous 4 tokens EVERY statistical dependency lies inside the window, by
construction. That is what makes the exact entropy floor computable and
reachable: enumerate all 3*8*3*3*3*3 = 1944 sentences with their known
probabilities and average the per-position conditional entropies.

The long-range slots are the point of the kit:
  * t3 depends on t0 (distance 3) — a bigram sees only t2, which is
    independent of t0, so a bigram CANNOT capture it.
  * t4 depends on t1 (distance 3) — a bigram sees only t3, independent of t1.
  * t5 depends on whether t2 is an "active" or "rest" verb (distance 3).
"""
import numpy as np

BOS = "<bos>"
EOS = "<eos>"
CONTEXT = 4

DETERMINERS = ["the", "a", "this"]
SUBJECT_GROUPS = [
    ["cat", "dog"],
    ["fox", "bear"],
    ["bird", "bee"],
    ["fish", "frog"],
]
SUBJECTS = [s for g in SUBJECT_GROUPS for s in g]
# verbs[group] = [active, active, rest]
VERBS = [
    ["runs", "jumps", "sleeps"],
    ["hunts", "climbs", "rests"],
    ["flies", "glides", "sings"],
    ["swims", "leaps", "hides"],
]
MANNERS = ["quickly", "slowly", "gently"]
# manner distribution given determiner index
MANNER_PROBS = np.array([
    [0.60, 0.25, 0.15],   # the
    [0.15, 0.60, 0.25],   # a
    [0.25, 0.15, 0.60],   # this
])
OBJECTS = [
    ["ball", "stick", "bone"],
    ["berry", "leaf", "stone"],
    ["seed", "flower", "twig"],
    ["worm", "lily", "pebble"],
]
PLACES = ["outside", "inside", "nearby"]
PLACE_PROBS_ACTIVE = np.array([0.70, 0.15, 0.15])
PLACE_PROBS_REST = np.array([0.15, 0.70, 0.15])

VOCAB = (
    [BOS, EOS]
    + DETERMINERS
    + SUBJECTS
    + [v for g in VERBS for v in g]
    + MANNERS
    + [o for g in OBJECTS for o in g]
    + PLACES
)
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
BOS_ID = TOKEN_TO_ID[BOS]
EOS_ID = TOKEN_TO_ID[EOS]
SENTENCE_LEN = 7  # predicted tokens per sentence, including <eos>

_SUBJECT_GROUP = {s: gi for gi, g in enumerate(SUBJECT_GROUPS) for s in g}
_VERB_INFO = {}  # verb -> (group, is_rest)
for _gi, _g in enumerate(VERBS):
    for _vi, _v in enumerate(_g):
        _VERB_INFO[_v] = (_gi, _vi == 2)


def next_token_probs(prefix):
    """P(next token | prefix) under the true generative process.

    `prefix` is the list of tokens already generated (length 0..6).
    This function IS the generative process: sampling and the exact
    entropy both read it, so they can never drift apart.
    """
    pos = len(prefix)
    p = np.zeros(VOCAB_SIZE)
    if pos == 0:  # determiner, uniform
        for t in DETERMINERS:
            p[TOKEN_TO_ID[t]] = 1 / 3
    elif pos == 1:  # subject, uniform
        for t in SUBJECTS:
            p[TOKEN_TO_ID[t]] = 1 / 8
    elif pos == 2:  # verb, uniform over the subject group's verbs
        gi = _SUBJECT_GROUP[prefix[1]]
        for t in VERBS[gi]:
            p[TOKEN_TO_ID[t]] = 1 / 3
    elif pos == 3:  # manner, depends on t0 (distance 3)
        di = DETERMINERS.index(prefix[0])
        for mi, m in enumerate(MANNERS):
            p[TOKEN_TO_ID[m]] = MANNER_PROBS[di, mi]
    elif pos == 4:  # object, uniform over subject group's objects (t1, dist 3)
        gi = _SUBJECT_GROUP[prefix[1]]
        for t in OBJECTS[gi]:
            p[TOKEN_TO_ID[t]] = 1 / 3
    elif pos == 5:  # place, depends on active/rest class of t2 (distance 3)
        _, is_rest = _VERB_INFO[prefix[2]]
        probs = PLACE_PROBS_REST if is_rest else PLACE_PROBS_ACTIVE
        for pi, pl in enumerate(PLACES):
            p[TOKEN_TO_ID[pl]] = probs[pi]
    elif pos == 6:  # <eos>, deterministic
        p[EOS_ID] = 1.0
    else:
        raise ValueError(f"prefix too long: {pos}")
    return p


def enumerate_sentences():
    """All possible sentences with their exact probabilities.

    Returns (sentences, probs): sentences are token lists of length
    SENTENCE_LEN (last token is <eos>); probs sums to 1.
    """
    sentences, probs = [], []
    for det in DETERMINERS:
        for subj in SUBJECTS:
            gi = _SUBJECT_GROUP[subj]
            for verb in VERBS[gi]:
                for manner in MANNERS:
                    p_manner = next_token_probs([det, subj, verb])[TOKEN_TO_ID[manner]]
                    if p_manner == 0:
                        continue
                    for obj in OBJECTS[gi]:
                        for place in PLACES:
                            full = [det, subj, verb, manner, obj, place]
                            p_place = next_token_probs(full[:5])[TOKEN_TO_ID[place]]
                            if p_place == 0:
                                continue
                            p = (1 / 3) * (1 / 8) * (1 / 3) * p_manner * (1 / 3) * p_place
                            sentences.append(full + [EOS])
                            probs.append(p)
    return sentences, np.array(probs)


def exact_conditional_entropy():
    """Exact H(next token | previous 4 tokens), in nats, per predicted token.

    Because every dependency lies inside the 4-token window, conditioning
    on the previous 4 tokens is the same as conditioning on the full
    history, so this is the true per-token entropy of the process,
    averaged over the 7 predicted positions of a sentence.
    """
    sentences, probs = enumerate_sentences()
    total = 0.0
    for sent, p_sent in zip(sentences, probs):
        for pos in range(SENTENCE_LEN):
            p = next_token_probs(sent[:pos])
            nz = p[p > 0]
            total += p_sent * float(-(nz * np.log(nz)).sum())
    return total / SENTENCE_LEN


def floor_perplexity():
    return float(np.exp(exact_conditional_entropy()))


def sample_sentence(rng):
    tokens = []
    for _ in range(SENTENCE_LEN):
        p = next_token_probs(tokens)
        tokens.append(VOCAB[int(rng.choice(VOCAB_SIZE, p=p))])
    return tokens


def generate_corpus(n_sentences, seed):
    rng = np.random.default_rng(seed)
    return [sample_sentence(rng) for _ in range(n_sentences)]


def to_examples(sentences):
    """Sentences -> (contexts, targets): context = previous 4 token ids,
    left-padded with <bos>. One example per predicted position."""
    contexts, targets = [], []
    for sent in sentences:
        ids = [TOKEN_TO_ID[t] for t in sent]
        padded = [BOS_ID] * CONTEXT + ids
        for pos in range(SENTENCE_LEN):
            contexts.append(padded[pos:pos + CONTEXT])
            targets.append(ids[pos])
    return np.array(contexts, dtype=np.int64), np.array(targets, dtype=np.int64)


def ids_to_sentence(ids):
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i != BOS_ID:
            out.append(VOCAB[int(i)])
    return " ".join(out)
