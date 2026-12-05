# Benchmark results

## Recommendation

Keep the histogram gradient boosting (HGB) baseline. The best LightGBM/CatBoost
blend improved mean paired CV AUC by 0.000920, below the required 0.002.
All five folds improved, but that does not meet the minimum practical-gain rule.
The serving model, API policy and benchmark partitions were not replaced.

## Dataset and method

Give Me Some Credit: 150,000 labeled rows, 10,026 positives (6.684%), ten raw
predictors. `cs-test.csv` is unlabeled and was never used for evaluation.
The normalized CSV SHA-256 is
`bed68f76d5ef8ffca62bbe6931f1a73699cec58e40bfb64c3ba7e381c9d4bcd9`.

The original seed-42 feature-profile-group 60/20/20 split is preserved. Research
uses five-fold StratifiedGroupKFold on the combined training/validation partition
(120,003 rows). Identical normalized feature profiles stay together. This does
not establish borrower-level isolation where borrower identities are unknown.

There were 12 seeded Optuna configurations per GBDT family and 286 nonnegative
GBDT weight combinations. Learned transformations and early stopping use training
folds only. Selection maximizes mean AUC, with KS as tie-breaker. Promotion requires
AUC gain >=0.002, wins on >=4/5 paired folds, and nondecreasing mean KS and
recall/precision at 95% specificity. No resampling or class weights were used.

## Grouped cross-validation

Std is sample standard deviation over five folds. Recall/precision below are
compared at the same specificity, never at separate preferred cutoffs.

| Candidate | AUC mean ± std | KS mean ± std | Recall@spec95 | Precision@spec95 | AUC gain / wins |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | 0.866839 ± 0.003871 | 0.579091 ± 0.009130 | 48.51% | 41.01% | reference |
| lightgbm | 0.867401 ± 0.003732 | 0.579871 ± 0.007792 | 48.68% | 41.09% | +0.000562 / 4/5 |
| xgboost | 0.866783 ± 0.003673 | 0.578449 ± 0.008082 | 48.41% | 40.95% | -0.000056 / 3/5 |
| catboost | 0.866656 ± 0.003883 | 0.579093 ± 0.007972 | 48.47% | 40.99% | -0.000183 / 2/5 |
| best_blend | 0.867759 ± 0.003671 | 0.580077 ± 0.007817 | 48.87% | 41.19% | +0.000920 / 5/5 |

Search and blend selection share these development folds. These are conditional
selection estimates, not unbiased nested hyperparameter validation or external
confirmation. Secondary baseline AP was 0.402788 ± 0.011211.

## Single final reused-test evaluation

**Reused test, not an independent confirmation.** The historical test had already
been inspected in earlier research. Only the final chosen HGB research pipeline
was scored in this run, once, after freezing configuration and operating cutoffs.
The research refit uses all 120,003 development rows; historical serving training
used 90,019. Subtracting historical test scores does not isolate an algorithm gain.

| Metric | Five-fold CV mean ± std | Final reused test | Grouped 95% CI |
| --- | ---: | ---: | --- |
| AUC | 0.866839 ± 0.003871 | 0.861701 | [0.852778, 0.869993] |
| KS | 0.579091 ± 0.009130 | 0.570782 | [0.555192, 0.591593] |
| AP (secondary) | 0.402788 ± 0.011211 | 0.398305 | [0.372875, 0.420831] |
| Recall at frozen spec95 cutoff | 48.66% ± 1.45% | 48.68% | [46.30%, 51.00%] |
| Precision at frozen spec95 cutoff | 41.08% ± 1.28% | 40.53% | [38.40%, 42.60%] |

Intervals use 1,000 feature-profile-group bootstrap resamples with model and
thresholds fixed; they omit training/search uncertainty. The spec95 cutoff was
frozen from development OOF, so achieved test specificity is 94.88%
(CV 95.00% ± 0.15%).
Gini = 2*AUC-1; final Gini is 0.723402 (CV 0.733678 ± 0.007742).

The OOF-selected 70% precision cutoff achieved 68.28% precision
with only 4.94% recall on the reused test. Higher precision comes
with sharply lower default detection; 70% is not a guaranteed useful operating point.

## Calibration and interpretable model

None, sigmoid and isotonic calibration were compared using nested inner-OOF
calibrator fitting. The uncalibrated HGB baseline was retained. A ten-initial-bin
monotonic WOE/logistic option reached CV AUC 0.857423 ± 0.003507; independent
optbinning produced different bins and lower AUC (0.826587 ± 0.003136).
Both were trained within folds and excluded from final-test selection and blends.
Feature importance, IV and ablations are predictive diagnostics, not causal evidence.

## Reproduction and limits

See [the research protocol](ML_RESEARCH_PROTOCOL.md) for executable experiments,
fixed-specificity/recall tables, calibration, profit sensitivity, scorecard exports
and the one-time final test guard. Reports, predictions and trained artifacts are
local outputs; commands create them under ignored `reports/`, `data/processed/`
and `models/` directories. Tests use synthetic fixtures; CI runs Python 3.10/3.12
with PostgreSQL and research tests required (120 passing tests).

Give Me Some Credit has no verified decision timestamps or borrower identities.
Feature availability and temporal validity remain unverified. A fresh mature
chronological cohort is required for independent confirmation. See the
[model card](MODEL_CARD.md) and [temporal contracts](TEMPORAL_DATASETS.md).
