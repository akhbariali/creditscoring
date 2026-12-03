# Model card: educational credit-risk models

<!-- paired-research-auc-20261203:start -->
## Latest AUC-first research — 2026-12-03

**Baseline stays**. Final weights: baseline=1.0; calibration: none.
Raw selected CV AUC gain: +0.000000; 0/5 paired fold wins.
The gate also requires nondecreasing KS and bad-class recall/precision at 95% specificity.

- AUC: 0.861701 (CV 0.866839 ± 0.003871); 95% CI [0.852778, 0.869993].
- KS: 0.570782 (CV 0.579091 ± 0.009130); 95% CI [0.555192, 0.591593].
- Gini: 0.723402 (CV 0.733678 ± 0.007742).
- AP (secondary): 0.398305 (CV 0.402788 ± 0.011211); 95% CI [0.372875, 0.420831].
- Recall at frozen spec95 cutoff: 48.68% (CV 48.66% ± 1.45%); 95% CI [46.30%, 51.00%].
- Precision at frozen spec95 cutoff: 40.53% (CV 41.08% ± 1.28%); 95% CI [38.40%, 42.60%].

**Reused test, not an independent confirmation.** The final refit uses all
120,003 development rows; historical serving training used 90,019.
Search and blend selection share development folds; bootstrap intervals condition
on the chosen model and thresholds. Final achieved specificity at the frozen
spec95 cutoff is 94.88% (CV 95.00% ± 0.15%).

The serving model/API/policy remain unchanged. The research artifact is separate
and uses the existing manifest contract. The original serving binary remains
unavailable; its historical smoke check is not claimed to have been repeated.
The full labeled CSV was recovered and verified against both recorded hashes.
[Paired results and operating tables](RUN_RESULTS.md#auc-first-paired-research--2026-12-03).
[Protocol](ML_RESEARCH_PROTOCOL.md). Suggested profit cutoffs are illustrative;
70% precision is not guaranteed. Independent mature temporal validation remains required.

<!-- paired-research-auc-20261203:end -->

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

Historical real-data runs were completed in the earlier environment. The original
serving binary is absent from this checkout; its historical smoke result has not
been independently repeated here. The labeled benchmark was subsequently recovered
and verified for the AUC-first research documented above. Reproductions must use a separate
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
improvement is tiny and does not establish practical significance. Those historical runs did not report confidence intervals. The later research
adds conditional grouped intervals; temporal validation and unlabeled-file accuracy
claims remain unavailable.
The historical test split has been inspected repeatedly and is not an untouched
independent confirmation cohort.
