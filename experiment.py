"""
Reproduces Figures 1-3 of Miller et al. (ICASSP 2018):
  Fig 1 — Retraining,  pure-ham attack
  Fig 2 — Retraining,  truncated attack
  Fig 3 — Training,    pure-ham attack
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nb_model      import NaiveBayesSpam
from mixture_model import NaiveBayesMixture
from attack        import generate_attack

# Attack strengths matching the paper (x-axis of figures)
ATTACK_STRENGTHS = [0, 10_000, 20_000, 50_000, 100_000]


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _build_test(X_ham_te, X_spam_te):
    X = np.vstack([X_ham_te, X_spam_te])
    y = np.array([0] * len(X_ham_te) + [1] * len(X_spam_te))
    return X, y


def _run_one(X_ham_tr, X_spam_clean, X_attack,
             X_test, y_test, nb_clean, scenario):
    """
    Run one (attack_strength, scenario) cell.
    Returns (acc_standard, acc_mixture, bic_prefers_2comp).
    """
    V   = X_ham_tr.shape[1]
    n_h = len(X_ham_tr)

    if len(X_attack) > 0:
        X_sc = np.vstack([X_spam_clean, X_attack])
    else:
        X_sc = X_spam_clean

    n_s = len(X_sc)

    # ---- Standard NB: retrain spam on X_sc, ham unchanged ----
    nb_std = NaiveBayesSpam(V)
    nb_std.fit(X_ham_tr, X_sc)
    acc_std = nb_std.score(X_test, y_test)

    # ---- Mixture NB ----
    mix = NaiveBayesMixture(V)
    mix.fit_ham(X_ham_tr, n_s)

    if scenario == 'retraining':
        mix.initialize_retraining(X_spam_clean, X_attack, nb_clean)
    else:
        # training: attack embedded in X_sc from the start
        mix.initialize_training(X_sc, X_ham_tr)

    mix.fit(X_sc)

    # BIC model selection
    bic1 = mix.bic(X_sc, n_components=1)
    bic2 = mix.bic(X_sc, n_components=2)
    bic_prefers_2 = (bic2 < bic1)

    spam_j    = mix.spam_component(X_sc)
    acc_mix   = mix.score(X_test, y_test, spam_j)

    return acc_std, acc_mix, bic_prefers_2


# -----------------------------------------------------------------------
# Scenario runners
# -----------------------------------------------------------------------

def run_retraining(X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, rng):
    """
    Section 3, Retraining scenario.
    Returns results dict for pure-ham and truncated attacks.
    """
    X_test, y_test = _build_test(X_ham_te, X_spam_te)
    V = X_ham_tr.shape[1]

    # Train clean initial model
    nb_clean = NaiveBayesSpam(V)
    nb_clean.fit(X_ham_tr, X_spam_tr)
    nb_clean.spam_lengths = X_spam_tr.sum(axis=1).astype(int)

    results = {attack: {'pure': {}, 'trunc': {}} for attack in ATTACK_STRENGTHS}

    for n_atk in ATTACK_STRENGTHS:
        print(f'  Retraining | n_attack={n_atk:>7,}', end=' ', flush=True)

        for atk_type, truncated in [('pure', False), ('trunc', True)]:
            if n_atk > 0:
                X_atk = generate_attack(nb_clean, n_atk, rng, truncated=truncated)
            else:
                X_atk = np.zeros((0, V), dtype=np.float32)

            acc_std, acc_mix, bic2 = _run_one(
                X_ham_tr, X_spam_tr, X_atk,
                X_test, y_test, nb_clean, scenario='retraining'
            )
            results[n_atk][atk_type] = dict(std=acc_std, mix=acc_mix, bic2=bic2)
            print(f'[{atk_type}: std={acc_std:.3f} mix={acc_mix:.3f} bic2={bic2}]',
                  end=' ', flush=True)
        print()

    return results


def run_training(X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, rng):
    """
    Section 3, Training scenario (only pure-ham attack evaluated in paper).
    """
    X_test, y_test = _build_test(X_ham_te, X_spam_te)
    V = X_ham_tr.shape[1]

    # We need the ham model to generate attacks; use a reference NB
    nb_ref = NaiveBayesSpam(V)
    nb_ref.fit(X_ham_tr, X_spam_tr)
    nb_ref.spam_lengths = X_spam_tr.sum(axis=1).astype(int)

    results = {}
    for n_atk in ATTACK_STRENGTHS:
        print(f'  Training   | n_attack={n_atk:>7,}', end=' ', flush=True)

        if n_atk > 0:
            X_atk = generate_attack(nb_ref, n_atk, rng, truncated=False)
            # In training scenario, attack is embedded in original spam
            X_spam_contaminated = np.vstack([X_spam_tr, X_atk])
        else:
            X_spam_contaminated = X_spam_tr
            X_atk = np.zeros((0, V), dtype=np.float32)

        # For training scenario, X_sc IS the contaminated original spam;
        # we pass X_atk=empty so _run_one uses X_sc directly.
        acc_std, acc_mix, bic2 = _run_one(
            X_ham_tr, X_spam_contaminated, np.zeros((0, V), np.float32),
            X_test, y_test, nb_ref, scenario='training'
        )
        results[n_atk] = dict(std=acc_std, mix=acc_mix, bic2=bic2)
        print(f'std={acc_std:.3f} mix={acc_mix:.3f} bic2={bic2}', flush=True)

    return results


# -----------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------

def plot_results(retraining_results, training_results,
                 out_dir='figures'):
    os.makedirs(out_dir, exist_ok=True)
    xs = [k / 1000 for k in ATTACK_STRENGTHS]   # x-axis in thousands

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    configs = [
        (axes[0], retraining_results, 'pure',  "Fig 1: Retraining — pure-ham attack"),
        (axes[1], retraining_results, 'trunc', "Fig 2: Retraining — truncated attack"),
        (axes[2], training_results,   None,    "Fig 3: Training — pure-ham attack"),
    ]

    for ax, res, atk_key, title in configs:
        if atk_key is not None:
            acc_std = [res[k][atk_key]['std'] for k in ATTACK_STRENGTHS]
            acc_mix = [res[k][atk_key]['mix'] for k in ATTACK_STRENGTHS]
        else:
            acc_std = [res[k]['std'] for k in ATTACK_STRENGTHS]
            acc_mix = [res[k]['mix'] for k in ATTACK_STRENGTHS]

        ax.plot(xs, acc_std, 'b-+', label='Standard NB',  linewidth=1.5, markersize=7)
        ax.plot(xs, acc_mix, 'g-o', label='Mixture (ours)', linewidth=1.5,
                markersize=7, markerfacecolor='none')
        ax.set_xlabel('Number of attack emails (×1000)')
        ax.set_ylabel('Test accuracy')
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
        ax.set_ylim(0.45, 1.02)
        ax.grid(True, alpha=0.3)
        ax.set_xticks([k/1000 for k in ATTACK_STRENGTHS])
        ax.set_xticklabels(['0', '10k', '20k', '50k', '100k'])

    plt.tight_layout()
    path = os.path.join(out_dir, 'nb_defense_results.png')
    plt.savefig(path, dpi=150)
    print(f'\nSaved {path}')
    plt.close()


# -----------------------------------------------------------------------
# Entry
# -----------------------------------------------------------------------

def main():
    from simulate_data import simulate_corpus

    print('=== Generating synthetic corpus (TREC 2005 scale) ===')
    X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, _, _ = simulate_corpus()
    rng = np.random.RandomState(42)

    print('\n=== Retraining Scenario ===')
    ret_res = run_retraining(X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, rng)

    print('\n=== Training Scenario ===')
    trn_res = run_training(X_ham_tr, X_spam_tr, X_ham_te, X_spam_te, rng)

    print('\n=== Plotting ===')
    plot_results(ret_res, trn_res)

    return ret_res, trn_res


if __name__ == '__main__':
    main()
