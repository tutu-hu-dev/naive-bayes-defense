"""
Attack email generation (Section 3 of the paper).

pure-ham:   word length = random spam length,
            words drawn i.i.d. from the NB ham model.
truncated:  same, but restricted to words more likely under ham than spam.
"""

import numpy as np


def _normalize(log_probs):
    """Softmax a log-prob vector; set -inf entries to 0 probability."""
    finite = np.isfinite(log_probs)
    probs = np.zeros_like(log_probs)
    if finite.any():
        lp = log_probs[finite]
        lp -= lp.max()
        p  = np.exp(lp)
        probs[finite] = p / p.sum()
    return probs


def generate_attack(nb_model, n_attack, rng, truncated=False):
    """
    Generate n_attack attack emails as word-count vectors.

    nb_model  : fitted NaiveBayesSpam (provides ham and spam word probs + training spam lengths)
    truncated : if True, restrict to words more likely under ham than spam
    """
    V          = nb_model.vocab_size
    lam_ham    = nb_model.log_lam_ham
    lam_spam   = nb_model.log_lam_spam

    # Word sampling distribution
    if truncated:
        # Words more likely under ham than spam
        log_probs = np.where(lam_ham > lam_spam, lam_ham, -np.inf)
    else:
        log_probs = lam_ham.copy()

    word_probs = _normalize(log_probs)

    # Email lengths: sampled from spam training lengths stored externally
    # Caller provides spam_lengths; if not stored, use fixed mean
    spam_lengths = getattr(nb_model, 'spam_lengths', None)
    if spam_lengths is None or len(spam_lengths) == 0:
        spam_lengths = np.array([150])   # fallback

    X_attack = np.zeros((n_attack, V), dtype=np.float32)
    for i in range(n_attack):
        length = int(rng.choice(spam_lengths))
        words  = rng.choice(V, size=length, p=word_probs)
        X_attack[i] = np.bincount(words, minlength=V).astype(np.float32)

    return X_attack
