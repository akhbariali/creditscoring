# Model card: educational WOE logistic credit-risk model

## Status and intended use

Implementation and synthetic-fixture tests are available. No trained Kaggle
artifact or measured Kaggle performance is included. This is for learning and
portfolio demonstration, not credit approval, pricing or adverse-action notices.
The sample request is illustrative and not an observed applicant.

## Data and target

Give Me Some Credit competition, subject to Kaggle terms. The target is 90+ day
serious delinquency or worse within the following two years. No reliable dates
establish observation timing or permit out-of-time evaluation. Train/validation/
test are random, stratified 60/20/20. Applicant/entity duplication and original
sampling bias require investigation on the actual data. Absence of group fields
does not establish fairness; income, age and dependents can encode sensitive or
restricted information. Do not infer compliance or suitability for other markets.

## Training and choice

See DATA_DICTIONARY.md and MODELING.md for numeric validation, missingness,
sentinels, winsorization, imputation and train-fitted WOE. Logistic regression is
the serving family for additive log-odds explanations; random forest is a benchmark.
No resampling or class weighting changes prevalence. Optional three-fold training
calibration is kept if validation Brier improves, not because PD is assumed valid.

## Evaluation and required run evidence

After acquiring the data, run the README training command. Archive model.json,
evaluation.json, evaluation.png, splits.json and the exact environment privately.
Record dataset rights/hash, model version, sample sizes, prevalence, ROC-AUC,
PR-AUC, KS, precision/recall, confusion matrix, Brier, log loss, ECE, threshold costs
and calibration plots from the generated reports. No numeric placeholders here are
performance claims. Calibration bins can be unstable for small test populations;
add uncertainty estimates and independent temporal validation for serious use.

## Policy and explanations

Example score: 600 at good:bad odds 50:1, PDO 20, higher means lower risk.
Example policy: <= .10 approve, >= .30 reject, otherwise review. Neither is
optimized for an actual lender. Contributions exactly decompose the underlying
logistic logit; they do not explain causality or, after calibration, additive PD.

## Limits and ongoing work requiring real evidence

Selection bias, unknown collection timing, historical sample drift, proxy effects,
missingness changes and sentinel assumptions can invalidate results. Before any
real use, establish observation-time availability, lawful data rights, unbiased
evaluation, subgroup fairness, monitoring, security, access controls, retention,
model governance and jurisdiction-specific legal review. This repository does
not implement those deployment controls or claim regulatory readiness.
