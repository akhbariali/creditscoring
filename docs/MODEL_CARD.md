# Model card: educational credit-risk models

## Status and intended use

Implementation, synthetic-fixture tests and a completed real-data run are
available. [RUN_RESULTS.md](RUN_RESULTS.md) contains aggregate measured results;
trained artifacts and row-level data remain local and ignored. This is for learning
and portfolio demonstration, not credit approval, pricing or adverse-action notices.
The sample request is illustrative and not an observed applicant.

## Data and target

Give Me Some Credit competition, subject to Kaggle terms. The target is 90+ day
serious delinquency or worse within the following two years. No reliable dates
establish observation timing or permit out-of-time evaluation. Train/validation/
test are approximately 60/20/20 with stratified feature-profile groups. The audit
found 647 repeated feature profiles beyond first occurrences and 38 groups with
conflicting labels. Exact normalized profiles now stay in one partition, including
within training calibration folds. Unknown entity overlap and original sampling
bias remain limitations. Absence of group fields
does not establish fairness; income, age and dependents can encode sensitive or
restricted information. Do not infer compliance or suitability for other markets.

## Training and choice

See DATA_DICTIONARY.md and MODELING.md for numeric validation, missingness,
sentinels, winsorization, imputation and train-fitted WOE. Histogram gradient
boosting is the default serving family. WOE logistic regression is selectable
for additive log-odds explanations, CatBoost is an optional challenger, and
random forest is a benchmark.
No resampling or class weighting changes prevalence. Optional three-fold training
calibration is kept if validation Brier improves, not because PD is assumed valid.

## Evaluation and required run evidence

Historical real-data runs were completed in the earlier environment. Raw data and
the original serving binary are absent from this checkout; its historical smoke
result has not been independently repeated here. Reproductions must use a separate
output directory and the original recorded dependency environment. Archive model.json,
evaluation.json, evaluation.png, splits.json and the exact environment privately.
Record dataset rights/hash, model version, sample sizes, prevalence, ROC-AUC,
PR-AUC, KS, precision/recall, confusion matrix, Brier, log loss, ECE, threshold costs
and calibration plots from the generated reports. Only the measured values in RUN_RESULTS.md are performance claims;
synthetic test outputs do not establish model quality. Calibration bins can be unstable for small test populations;
add uncertainty estimates and independent temporal validation for serious use.

## Policy and explanations

Example score: 600 at good:bad odds 50:1, PDO 20, higher means lower risk.
Example policy: <= .10 approve, >= .30 reject, otherwise review. Neither is
optimized for an actual lender. Boosting returns a null explanation. Logistic contributions exactly decompose the underlying
logistic logit; they do not explain causality or, after calibration, additive PD.

## Limits and ongoing work requiring real evidence

Selection bias, unknown collection timing, historical sample drift, proxy effects,
missingness changes and sentinel assumptions can invalidate results. Before any
real use, establish observation-time availability, lawful data rights, unbiased
evaluation, subgroup fairness, monitoring, security, access controls, retention,
model governance and jurisdiction-specific legal review. This repository does
not implement those deployment controls or claim regulatory readiness.

## Historical measured runs

Current model `eff28c346a6d9fd1` scored 0.861415 ROC-AUC, 0.398521 average
precision and 0.049057 Brier on the same held-out split as the earlier run.
At threshold 0.240287 (FN cost 3, FP cost 1), precision was 0.419682 and
recall was 0.474314. [Run results](RUN_RESULTS.md)

Earlier run, code v0.2.1, seed 42, model `656450f116b27f87`; 90,019 training,
29,984 validation and 29,997 held-out rows. That earlier calibrated logistic
model had held-out ROC-AUC 0.846285, average precision 0.357901, Brier 0.051121
and ECE 0.005078. At the validation-selected threshold 0.159489 (illustrative
FN cost 5, FP cost 1), precision is 0.356003 and recall 0.511721. In that earlier comparison the forest
performed slightly better on validation; logistic was then chosen for its additive
underlying-logit explanations. The revised histogram gradient booster above is
the current documented default. Calibration's validation Brier
improvement is tiny and does not establish practical significance. There are no
confidence intervals, validated temporal results or claims about unlabeled-file accuracy.
The historical test split has been inspected repeatedly and is not an untouched
independent confirmation cohort.
