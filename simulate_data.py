"""
Synthetic email corpus matching TREC 2005 paper statistics:
  8000 ham  + 7977 spam  training
  2000 ham  + 1994 spam  test
  vocab_size = 5000  (paper uses 19080; smaller here for speed)

Word distributions are sampled from Dirichlet priors so that ham and
spam have meaningfully different but overlapping vocabularies.
"""

import numpy as np


def simulate_corpus(n_ham_tr=8000, n_spam_tr=7977,
                    n_ham_te=2000,  n_spam_te=1994,
                    vocab_size=5000, mean_length=120, seed=42):
    """
    Returns:
        X_ham_tr, X_spam_tr  : training word-count matrices
        X_ham_te, X_spam_te  : test     word-count matrices
        ham_probs, spam_probs: true word probability vectors
    """
    rng = np.random.RandomState(seed)

    # Ham: Dirichlet with concentration alpha — creates realistic sparse vocabulary
    ham_probs  = rng.dirichlet(0.05 * np.ones(vocab_size))
    spam_probs = rng.dirichlet(0.05 * np.ones(vocab_size))

    def gen(n, probs):
        X = np.zeros((n, vocab_size), dtype=np.float32)
        for i in range(n):
            length = max(1, rng.poisson(mean_length))
            words  = rng.choice(vocab_size, size=length, p=probs)
            X[i]   = np.bincount(words, minlength=vocab_size)
        return X

    print(f'Generating {n_ham_tr} ham + {n_spam_tr} spam training emails...')
    X_ham_tr  = gen(n_ham_tr,  ham_probs)
    X_spam_tr = gen(n_spam_tr, spam_probs)

    print(f'Generating {n_ham_te} ham + {n_spam_te} spam test emails...')
    X_ham_te  = gen(n_ham_te,  ham_probs)
    X_spam_te = gen(n_spam_te, spam_probs)

    return X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, ham_probs, spam_probs


if __name__ == '__main__':
    X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, _, _ = simulate_corpus()
    print(f'ham_tr  : {X_ham_tr.shape}')
    print(f'spam_tr : {X_spam_tr.shape}')
    print(f'ham_te  : {X_ham_te.shape}')
    print(f'spam_te : {X_spam_te.shape}')
