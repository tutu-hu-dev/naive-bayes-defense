"""
Two-component Naive Bayes mixture model for spam.
Implements Sections 2.3–2.5 of Miller et al., ICASSP 2018.

The mixture isolates attack emails in one component;
the other component remains a clean spam model.
"""

import numpy as np
from scipy.special import logsumexp


class NaiveBayesMixture:
    def __init__(self, vocab_size, eps=1e-6, max_iter=200, tol=1e-5):
        self.vocab_size = vocab_size
        self.eps        = eps
        self.max_iter   = max_iter
        self.tol        = tol

        self.log_lam    = None   # (2, V) log word probs for two spam components
        self.log_beta   = None   # (2,)   log mixing weights
        self.log_lam_ham = None  # (V,)   ham word probs (shared, fitted separately)
        self.log_alpha_ham  = None
        self.log_alpha_spam = None

    # ------------------------------------------------------------------
    # Ham model (same as standard NB, just stored here for classification)
    # ------------------------------------------------------------------
    def fit_ham(self, X_ham, n_spam_total):
        """Fit ham word model and class priors."""
        n_ham = len(X_ham)
        counts = X_ham.sum(axis=0) + self.eps
        self.log_lam_ham    = np.log(counts / counts.sum())
        n_total = n_ham + n_spam_total
        self.log_alpha_ham  = np.log(n_ham   / n_total)
        self.log_alpha_spam = np.log(n_spam_total / n_total)

    # ------------------------------------------------------------------
    # Initialization strategies (Section 2.5)
    # ------------------------------------------------------------------
    def initialize_retraining(self, X_spam_clean, X_tilde, nb_clean):
        """
        Retraining scenario: clean model already exists.
        Component 1 <- clean spam model (Eq. 4)
        Component 2 <- ham-weighted attack emails (Eq. 3)
        """
        # Component 1: word probs from clean spam data
        c1 = X_spam_clean.sum(axis=0) + self.eps
        log_lam1 = np.log(c1 / c1.sum())

        if len(X_tilde) > 0:
            # P[C=h|x] for each attack candidate email
            log_ph = nb_clean.log_alpha_ham  + X_tilde @ nb_clean.log_lam_ham
            log_ps = nb_clean.log_alpha_spam + X_tilde @ nb_clean.log_lam_spam
            p_ham  = np.exp(log_ph - np.logaddexp(log_ph, log_ps))   # (n_tilde,)

            c2 = X_tilde.T @ p_ham + self.eps
            log_lam2 = np.log(c2 / c2.sum())
        else:
            log_lam2 = log_lam1.copy()

        self.log_lam  = np.array([log_lam1, log_lam2])
        self.log_beta = np.log([0.5, 0.5])

    def initialize_training(self, X_sc, X_ham):
        """
        Training scenario: attack embedded in original spam.
        Component 1 <- combined contaminated data (Eq. 5)
        Component 2 <- ham word distribution (Eq. 6)
        """
        c1 = X_sc.sum(axis=0)  + self.eps
        c2 = X_ham.sum(axis=0) + self.eps
        self.log_lam  = np.array([np.log(c1 / c1.sum()),
                                   np.log(c2 / c2.sum())])
        self.log_beta = np.log([0.5, 0.5])

    # ------------------------------------------------------------------
    # EM
    # ------------------------------------------------------------------
    def _e_step(self, X_sc):
        """P[M=j | x, C=s] for all x in X_sc.  Returns (n, 2)."""
        log_joint = self.log_beta[None, :] + X_sc @ self.log_lam.T   # (n, 2)
        log_norm  = logsumexp(log_joint, axis=1, keepdims=True)
        return np.exp(log_joint - log_norm)

    def _m_step(self, X_sc, R):
        """Update beta and lambda given responsibilities R (n, 2)."""
        # Beta  (Eq. 1)
        beta = R.sum(axis=0) + 1e-10
        self.log_beta = np.log(beta / beta.sum())

        # Lambda  (Eq. 2)
        for j in range(2):
            w = R[:, j]
            counts = X_sc.T @ w + self.eps
            self.log_lam[j] = np.log(counts / counts.sum())

    def fit(self, X_sc):
        """Run EM to convergence."""
        prev_ll = -np.inf
        for _ in range(self.max_iter):
            R  = self._e_step(X_sc)
            self._m_step(X_sc, R)
            ll = self._total_log_likelihood(X_sc)
            if ll - prev_ll < self.tol:
                break
            prev_ll = ll
        return self

    def _total_log_likelihood(self, X_sc):
        log_joint = self.log_beta[None, :] + X_sc @ self.log_lam.T
        return float(logsumexp(log_joint, axis=1).sum())

    # ------------------------------------------------------------------
    # BIC  (Section 2.3)
    # ------------------------------------------------------------------
    def bic(self, X_sc, n_components):
        """
        BIC = -2*LL + k*log(n),  k = free parameters in spam model.
        Single component: V-1 params.
        Two components:   2*(V-1)+1 params.
        """
        n = len(X_sc)
        V = self.vocab_size
        if n_components == 1:
            k  = V - 1
            ll = float((X_sc @ self.log_lam[0]).sum())   # use component 0
        else:
            k  = 2 * (V - 1) + 1
            ll = self._total_log_likelihood(X_sc)
        return -2.0 * ll + k * np.log(n)

    # ------------------------------------------------------------------
    # Identify and remove attack component  (Section 2.4)
    # ------------------------------------------------------------------
    def spam_component(self, X_sc):
        """
        For each component j, compute the fraction of X_sc that a
        ham-vs-component MAP rule assigns to ham.
        The component with the higher ham-win rate is the attack component.
        Returns index (0 or 1) of the pure spam component.
        """
        ham_win = []
        for j in range(2):
            log_p_comp = self.log_alpha_spam + X_sc @ self.log_lam[j]
            log_p_ham  = self.log_alpha_ham  + X_sc @ self.log_lam_ham
            ham_win.append(float(np.mean(log_p_ham > log_p_comp)))
        attack_j = int(np.argmax(ham_win))
        return 1 - attack_j   # the other one is pure spam

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def predict(self, X, spam_j):
        """
        Classify using only the identified pure spam component spam_j.
        Returns 1=spam, 0=ham.
        """
        score_spam = self.log_alpha_spam + X @ self.log_lam[spam_j]
        score_ham  = self.log_alpha_ham  + X @ self.log_lam_ham
        return (score_spam > score_ham).astype(int)

    def score(self, X, y, spam_j):
        return float(np.mean(self.predict(X, spam_j) == y))
