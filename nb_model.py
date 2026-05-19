"""Single-component Naive Bayes spam filter (multinomial word model)."""

import numpy as np


class NaiveBayesSpam:
    def __init__(self, vocab_size, eps=1e-6):
        self.vocab_size = vocab_size
        self.eps = eps
        self.log_lam_ham  = None   # (V,) log word probs under ham
        self.log_lam_spam = None   # (V,) log word probs under spam
        self.log_alpha_ham  = None
        self.log_alpha_spam = None
        self.n_ham  = 0
        self.n_spam = 0

    def _fit_component(self, X):
        counts = X.sum(axis=0) + self.eps          # (V,)
        return np.log(counts / counts.sum())

    def fit(self, X_ham, X_spam):
        self.n_ham  = len(X_ham)
        self.n_spam = len(X_spam)
        self.log_lam_ham  = self._fit_component(X_ham)
        self.log_lam_spam = self._fit_component(X_spam)
        n_total = self.n_ham + self.n_spam
        self.log_alpha_ham  = np.log(self.n_ham  / n_total)
        self.log_alpha_spam = np.log(self.n_spam / n_total)
        return self

    def log_p_ham(self, X):
        """log P(x|ham) for each document in X."""
        return X @ self.log_lam_ham         # (n,)

    def log_p_spam(self, X):
        """log P(x|spam) for each document in X."""
        return X @ self.log_lam_spam        # (n,)

    def predict(self, X):
        """MAP: 1=spam, 0=ham."""
        score_spam = self.log_alpha_spam + self.log_p_spam(X)
        score_ham  = self.log_alpha_ham  + self.log_p_ham(X)
        return (score_spam > score_ham).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))

    def total_log_likelihood(self, X_spam):
        """Sum_x log P(x|spam) — used for BIC on spam training data."""
        return float(self.log_p_spam(X_spam).sum())
