# payment-approval-model

A card-authorization approval model built on **fully synthetic data** — no real
cardholder data anywhere in this repo. It mirrors the shape of issuer-side
authorization modeling: given the features available at swipe/tap time, predict
whether an authorization will be approved, and study the approval-rate vs.
risk trade-off at different decision thresholds.

## What's here

- `src/payment_approval/data.py` — seeded synthetic data generator. Each record
  has amount, amount-vs-typical-spend ratio, 1-hour velocity, merchant risk
  score, foreign/night flags, and card-present/chip indicators. The label comes
  from a documented stochastic rule (see the module docstring), so the data
  generating process is transparent and reproducible from a seed.
- `src/payment_approval/model.py` — logistic regression baseline implemented
  with numpy (full-batch gradient descent on standardized features), a
  rank-based AUC implementation, and threshold metrics framed for
  authorization decisions (decline precision/recall, predicted approval rate).
- `scripts/train_baseline.py` — trains the baseline and writes
  `results/baseline_results.json`.
- `src/payment_approval/gbm.py` — gradient-boosted model implemented with
  numpy (additive ensemble of shallow trees fitted to log-loss residuals,
  Newton-step leaf values, split-gain feature importances) — the same
  algorithm family as XGBoost/LightGBM, kept dependency-free so every step
  is inspectable.
- `scripts/train_gbm.py` — trains the GBM on the *same* seed and split as
  the baseline and writes `results/gbm_results.json` with the head-to-head
  comparison.
- `src/payment_approval/cost.py` — cost-based threshold analysis: net
  value of a threshold = interchange earned on approved good
  transactions minus expected loss on approved bad ones, under two
  documented illustrative parameters (see the section below).
- `scripts/analyze_thresholds.py` — sweeps thresholds 0.05–0.95 for
  both models on the same split and writes
  `results/threshold_results.json`, including a sensitivity table over
  the assumed loss rate.
- `src/payment_approval/explain.py` — per-transaction feature
  explanations in log-odds space. Both models are additive, so the
  decomposition is *exact* (the property SHAP formalizes): logistic
  contributions are `coef_j * (x_j - mean_j) / std_j`; GBM stump outputs
  are attributed to each stump's split feature.
- `scripts/explain_declines.py` — explains sample declines with both
  models and writes `results/explanations.json`, including global
  mean-|contribution| rankings over the test set.
- `src/payment_approval/card.py` + `scripts/build_model_card.py` —
  generate `MODEL_CARD.md` and `results/experiment_log.json` from the
  four committed result files. Every number is read from the runs at
  build time, and the build first cross-checks the files against each
  other (same seed/split, GBM's recorded baseline AUC and lift, the
  threshold file's model entries, the explanations' top driver) — an
  inconsistent or tampered result file fails the build instead of
  producing a wrong card.
- `tests/` — unit tests for the generator (shape, reproducibility, label
  balance), both models (AUC sanity, coefficient sign, importance
  normalization, metric ranges), the cost math (hand-computed net
  value, monotonic approval rate, sweep maximum), the explanations
  (contributions sum exactly to each model's score, average transaction
  has zero logistic contributions, driver signs and ranking), and the
  model card (committed results pass consistency checks; a tampered AUC
  or mismatched seed is caught; card numbers match the result files).

## Baseline results (committed run, seed 42)

From `results/baseline_results.json`, produced by `scripts/train_baseline.py`
on 5,000 synthetic attempts (overall approval rate 0.7184; 3,750 train / 1,250
test):

- **Test AUC: 0.7028**
- At threshold 0.5: predicted approval rate 0.908, decline precision 0.6348,
  decline recall 0.2011, accuracy 0.7344
- Largest coefficients: `amount_ratio` −0.3661, `merchant_risk` −0.3262,
  `velocity_1h` −0.2951, `chip` +0.2345 — spending far above the card's typical
  amount, risky merchants, and rapid repeat attempts push toward decline;
  chip-present transactions push toward approval. These signs match the
  documented label rule, which is the point of a transparent synthetic setup:
  the model can be checked against a known ground truth.

## Gradient-boosted model (committed run, same split)

From `results/gbm_results.json`, produced by `scripts/train_gbm.py` on the
identical dataset seed and train/test split as the baseline:

- **Test AUC: 0.7041** vs. logistic baseline 0.7028 on the same split
  (+0.0013) — a small, honest lift. The label rule is additive, so there
  are no strong interactions for a tree ensemble to exploit; the GBM's
  edge comes from fitting the nonlinear (log-shaped) amount-ratio effect
  piecewise instead of linearly.
- Configuration: 500 boosted stumps (depth-1 trees), learning rate 0.05,
  Newton-step leaf values on log-loss. Depth-2 trees scored *worse* in
  testing (they chase interactions the generating rule does not contain),
  which is why the committed configuration uses stumps.
- At threshold 0.5: predicted approval rate 0.9136, decline precision
  0.5833, decline recall 0.1736, accuracy 0.724. At 0.7 it catches more
  true declines (recall 0.5427) at lower precision (0.4603) — the same
  approval-rate vs. risk trade-off the baseline shows.
- Top feature importances (split gain): `amount_ratio` 0.2741,
  `merchant_risk` 0.2479, `velocity_1h` 0.1532, `night` 0.1154, `chip`
  0.1122 — the same drivers the baseline's coefficients identify, ranked
  the same way, which cross-validates both models against the known
  generating rule.

## Cost-based threshold analysis (committed run, same split)

From `results/threshold_results.json`, produced by
`scripts/analyze_thresholds.py`. Assumptions (illustrative parameters,
documented in `cost.py`, not measured values): interchange revenue of
1.5% of amount on an approved good transaction, and an expected loss of
5% of amount on an approved bad one.

- **The default 0.5 threshold loses money for both models** under these
  economics: −$175.04 per 1,000 test attempts (logistic) and −$269.62
  (GBM). A threshold is a business decision, not a modeling default.
- **Value-maximizing thresholds:** logistic at **0.80** earns
  **+$80.12 per 1,000** (predicted approval rate 0.3448, decline recall
  0.8375); GBM at **0.75** earns **+$63.77 per 1,000** (approval rate
  0.5104). The logistic model wins on amount-weighted value despite
  its slightly lower AUC (0.7028 vs. 0.7041) — AUC ranks transactions,
  but dollars weight them by amount, and the two rankings need not
  agree.
- **Sensitivity:** as the assumed loss rate rises (0.02 → 0.05 → 0.10),
  the optimal threshold rises with it (logistic: 0.55 → 0.80 → 0.85)
  and the best achievable value falls ($232.14 → $80.12 → $22.86 per
  1,000). At a 0.25 loss rate the optimum is to decline everything —
  under those economics this model should not be deployed at all.

## Feature explanations (committed run, same split)

From `results/explanations.json`, produced by
`scripts/explain_declines.py`. Every explanation satisfies
`base value + sum(contributions) = score` exactly — contributions are in
log-odds, so −1.0 multiplies the approval odds by about 0.37.

- **The two models explain themselves the same way.** Global mean
  |contribution| over the 1,250 test rows ranks `merchant_risk` first
  for both (logistic 0.2789, GBM 0.3273), followed by `velocity_1h` /
  `amount_ratio` and `chip` — the same drivers as the baseline
  coefficients and the GBM split-gain importances, now measured per
  transaction instead of globally.
- **Example decline** (test row 25, truly declined): approval
  probability 0.3398 (logistic) / 0.2926 (GBM). Top decline drivers
  agree across both models: `merchant_risk` 0.85 (−0.5951 / −0.5757),
  `night` (−0.5434 / −0.4988), and no chip (−0.3032 / −0.3136).
- **Where they disagree is also informative:** test row 22 has an
  extreme `amount_ratio` of 10.17. The logistic model charges it
  −2.3762 log-odds (probability 0.2671) because its effect is linear in
  the standardized feature; the GBM charges only −0.8612 (probability
  0.5672) because stumps cap the effect at the highest split threshold —
  the piecewise vs. linear difference behind Day 10's design note.

## Model card + experiment log (generated, not hand-written)

`MODEL_CARD.md` (intended use, data, performance, cost-based decision
policy, explanations, limitations) and `results/experiment_log.json`
(one entry per experiment, Days 9–12) are generated by
`scripts/build_model_card.py` from the committed result files, after
cross-validating them against each other. If a result file is edited
so its numbers no longer agree with the others, the build fails and
writes nothing — the card can never quietly drift from the runs.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python scripts/train_baseline.py
PYTHONPATH=src python scripts/train_gbm.py
PYTHONPATH=src python scripts/analyze_thresholds.py
PYTHONPATH=src python scripts/explain_declines.py
PYTHONPATH=src python scripts/build_model_card.py
```

## Roadmap

- [x] Synthetic data generator + logistic baseline with committed metrics
- [x] Gradient-boosted model compared against the baseline (numpy GBM;
      XGBoost/LightGBM use the same boosting algorithm)
- [x] SHAP-style feature explanations for individual declines (exact
      additive decomposition — both models are additive in log-odds)
- [x] Cost-based threshold analysis (interchange revenue vs. fraud/chargeback cost)
- [x] Model card + experiment log (generated from the committed results,
      with cross-file consistency checks that fail the build on drift)

## Data note

All data is synthetic, generated by the committed code from a fixed seed.
No employer data, real transactions, or personal identifiers are used.
