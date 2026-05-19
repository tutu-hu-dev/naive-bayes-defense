# Naive Bayes Mixture Defense Against Data Poisoning

Code implementation of experiments from my co-authored paper (IEEE ICASSP 2018).
I am a co-author of this work from Penn State University.

## What This Reproduces

The paper proposes a **two-component Naive Bayes mixture model** as a defense against
data poisoning attacks on spam filters. The key idea: instead of a single NB component
for spam, use a mixture — the attack emails naturally cluster into one component, which
is then discarded, leaving a clean spam model intact.

**Figures reproduced:**
| Figure | Scenario | Attack |
|---|---|---|
| Fig 1 | Retraining | Pure-ham |
| Fig 2 | Retraining | Truncated (ham-only words) |
| Fig 3 | Training (harder) | Pure-ham |

**Two attack types:**
- **Pure-ham**: email length drawn from spam distribution, words sampled i.i.d. from the ham model
- **Truncated**: same, but only words more likely under ham than spam (more potent)

## Key Components

### Standard NB (baseline)
- Single multinomial word model per class (ham / spam)
- MAP classification: argmax_c log α_c + Σ x_i log λ_{i|c}

### Mixture Defense
- Two-component mixture for spam: P[x|spam] = β₁ P[x|M=1] + β₂ P[x|M=2]
- EM learning (E-step: compute responsibilities; M-step: update word probs + mixing weights)
- BIC-based model selection: choose 2-component when attack is present
- After learning: discard the component with high ham-win rate (the attack component)

### Two Initialization Strategies
- **Retraining**: Component 1 ← clean spam model; Component 2 ← ham-weighted attack candidates
- **Training** (attack embedded in original data): Component 1 ← contaminated spam; Component 2 ← ham model

## Results (Expected)

- Standard NB accuracy drops sharply as attack strength grows
- Mixture defense maintains ~0.9 accuracy across all attack strengths
- BIC always selects 2-component model when any attack is present

## Usage

```bash
pip install -r requirements.txt

# Run all experiments with synthetic corpus (TREC 2005 scale)
python experiment.py
```

Output saved to `figures/nb_defense_results.png`.

**Note on data:** The paper uses TREC 2005 Spam Corpus (8000 ham + 7977 spam training,
2000 ham + 1994 spam test, 19080-word vocabulary). `simulate_data.py` generates a
synthetic corpus at the same scale for reproducibility without requiring the original dataset.

## File Structure

```
naive-bayes-defense/
├── nb_model.py       # Single-component NB spam filter
├── mixture_model.py  # Two-component NB mixture with EM (Sections 2.3–2.5)
├── attack.py         # Attack email generation (pure-ham + truncated)
├── simulate_data.py  # Synthetic TREC-scale email corpus
├── experiment.py     # Experiments + plots (Figs 1–3)
└── requirements.txt
```
