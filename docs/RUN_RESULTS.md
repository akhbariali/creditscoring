# Measured local runs — Give Me Some Credit

<!-- paired-research-auc-20261203:start -->
## AUC-first paired research — 2026-12-03

**Baseline stays**. Final weights: **baseline=1.0**. Calibration: **none**.
Serving API, `models/current`, policy defaults and original partitions are unchanged.
The separate local research artifact is `models/research-auc-20261203/`, ID `adcc941809359f6a`.

### Discrimination first; operating metrics at common specificity

| Candidate | CV AUC ± std | CV KS ± std | CV recall@95 ± std | CV precision@95 ± std | Paired AUC gain / wins | Accepted |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| baseline | 0.866839 ± 0.003871 | 0.579091 ± 0.009130 | 48.51% ± 1.86% | 41.01% ± 0.91% | reference | reference |
| lightgbm | 0.867401 ± 0.003732 | 0.579871 ± 0.007792 | 48.68% ± 1.95% | 41.09% ± 0.95% | +0.000562 / 4/5 | no |
| xgboost | 0.866783 ± 0.003673 | 0.578449 ± 0.008082 | 48.41% ± 2.11% | 40.95% ± 1.03% | -0.000056 / 3/5 | no |
| catboost | 0.866656 ± 0.003883 | 0.579093 ± 0.007972 | 48.47% ± 1.86% | 40.99% ± 0.91% | -0.000183 / 2/5 | no |
| best_blend | 0.867759 ± 0.003671 | 0.580077 ± 0.007817 | 48.87% ± 1.96% | 41.19% ± 0.95% | +0.000920 / 5/5 | no |
| selected_raw | 0.866839 ± 0.003871 | 0.579091 ± 0.009130 | 48.51% ± 1.86% | 41.01% ± 0.91% | +0.000000 / 0/5 | no |

The gate is unrounded paired mean AUC gain >=0.002, wins >=4/5, and nondecreasing
mean KS, recall@spec95 and precision@spec95. AP is diagnostic, not the selection
objective. Gini = 2*AUC-1; full per-fold Gini and secondary AP are in aggregate JSON.
Std is sample std (`ddof=1`). Search and blend selection share these development
folds: these are conditional selection estimates, not unbiased nested search or
independent external confirmation. The reproduced baseline differs slightly from
the supplied historical summary; no settings or folds were changed to force it.

| Candidate | Target specificity | CV recall ± std | CV precision ± std | CV achieved specificity ± std |
| --- | ---: | ---: | ---: | ---: |
| baseline | 90% | 62.93% ± 1.39% | 31.08% ± 0.47% | 90.01% ± 0.01% |
| baseline | 95% | 48.51% ± 1.86% | 41.01% ± 0.91% | 95.00% ± 0.00% |
| baseline | 97% | 38.25% ± 1.75% | 47.75% ± 1.14% | 97.00% ± 0.00% |
| baseline | 99% | 20.41% ± 0.87% | 59.46% ± 1.02% | 99.00% ± 0.00% |
| baseline | common profit cutoff | 84.34% ± 0.69% | 17.77% ± 0.11% | 72.05% ± 0.14% |
| lightgbm | 90% | 63.32% ± 1.38% | 31.21% ± 0.46% | 90.00% ± 0.00% |
| lightgbm | 95% | 48.68% ± 1.95% | 41.09% ± 0.95% | 95.00% ± 0.00% |
| lightgbm | 97% | 37.93% ± 1.96% | 47.53% ± 1.28% | 97.00% ± 0.00% |
| lightgbm | 99% | 20.43% ± 0.95% | 59.49% ± 1.10% | 99.00% ± 0.00% |
| lightgbm | common profit cutoff | 83.89% ± 0.55% | 17.99% ± 0.11% | 72.61% ± 0.20% |
| xgboost | 90% | 63.00% ± 1.21% | 31.10% ± 0.41% | 90.00% ± 0.00% |
| xgboost | 95% | 48.41% ± 2.11% | 40.95% ± 1.03% | 95.00% ± 0.00% |
| xgboost | 97% | 37.81% ± 1.70% | 47.46% ± 1.12% | 97.00% ± 0.00% |
| xgboost | 99% | 20.43% ± 1.00% | 59.49% ± 1.16% | 99.00% ± 0.00% |
| xgboost | common profit cutoff | 84.79% ± 0.81% | 17.56% ± 0.31% | 71.48% ± 0.76% |
| catboost | 90% | 63.06% ± 1.62% | 31.12% ± 0.55% | 90.00% ± 0.00% |
| catboost | 95% | 48.47% ± 1.86% | 40.99% ± 0.91% | 95.00% ± 0.00% |
| catboost | 97% | 37.94% ± 1.65% | 47.54% ± 1.08% | 97.00% ± 0.00% |
| catboost | 99% | 20.33% ± 1.33% | 59.35% ± 1.60% | 99.00% ± 0.00% |
| catboost | common profit cutoff | 84.17% ± 0.91% | 17.67% ± 0.17% | 71.91% ± 0.39% |
| best_blend | 90% | 63.37% ± 1.33% | 31.22% ± 0.45% | 90.00% ± 0.00% |
| best_blend | 95% | 48.87% ± 1.96% | 41.19% ± 0.95% | 95.00% ± 0.00% |
| best_blend | 97% | 38.36% ± 1.68% | 47.82% ± 1.09% | 97.00% ± 0.00% |
| best_blend | 99% | 20.31% ± 0.86% | 59.35% ± 1.02% | 99.00% ± 0.00% |
| best_blend | common profit cutoff | 84.17% ± 0.69% | 17.88% ± 0.10% | 72.32% ± 0.24% |
| selected_raw | 90% | 62.93% ± 1.39% | 31.08% ± 0.47% | 90.01% ± 0.01% |
| selected_raw | 95% | 48.51% ± 1.86% | 41.01% ± 0.91% | 95.00% ± 0.00% |
| selected_raw | 97% | 38.25% ± 1.75% | 47.75% ± 1.14% | 97.00% ± 0.00% |
| selected_raw | 99% | 20.41% ± 0.87% | 59.46% ± 1.02% | 99.00% ± 0.00% |
| selected_raw | common profit cutoff | 84.34% ± 0.69% | 17.77% ± 0.11% | 72.05% ± 0.14% |

At fixed specificity, fold assessment ROC curves determine comparable attainable
operating points without splitting PD ties. Their cutoffs are not deployment
cutoffs. For final scoring, cutoffs are frozen from pooled development OOF only;
the achieved test specificity is allowed to differ. Common profit-cutoff rows use
the same theoretical economic cutoff for all candidates. Do not compare precision
or recall at separately optimized favorite cutoffs.

### Single final test: reused test, not an independent confirmation

Only the final chosen pipeline was scored, in one prediction call on 29,997
rows after freezing selection. New refit used 120,003 development rows;
historical serving training used 90,019. A difference from historical held-out
numbers does not isolate an algorithmic gain.

- AUC: 0.861701 (CV 0.866839 ± 0.003871); 95% CI [0.852778, 0.869993].
- KS: 0.570782 (CV 0.579091 ± 0.009130); 95% CI [0.555192, 0.591593].
- Gini: 0.723402 (CV 0.733678 ± 0.007742).
- AP (secondary): 0.398305 (CV 0.402788 ± 0.011211); 95% CI [0.372875, 0.420831].
- Recall at frozen spec95 cutoff: 48.68% (CV 48.66% ± 1.45%); 95% CI [46.30%, 51.00%].
- Precision at frozen spec95 cutoff: 40.53% (CV 41.08% ± 1.28%); 95% CI [38.40%, 42.60%].

Intervals use 1,000 feature-profile-group bootstrap resamples with model and
thresholds fixed. They omit search/training uncertainty. Profiles are not verified
borrower identities. Legacy 3:1 and economic-cutoff intervals are also in JSON.

| OOF target specificity | Frozen cutoff | Final specificity (CV mean ± std at frozen cutoff) | Final recall (CV mean ± std) | Final precision (CV mean ± std) |
| ---: | ---: | ---: | ---: | ---: |
| 90% | 0.12441993397317556 | 89.86% (CV 90.00% ± 0.21%) | 63.14% (CV 63.03% ± 1.75%) | 30.85% (CV 31.10% ± 0.29%) |
| 95% | 0.22397534840757435 | 94.88% (CV 95.00% ± 0.15%) | 48.68% (CV 48.66% ± 1.45%) | 40.53% (CV 41.08% ± 1.28%) |
| 97% | 0.3116827806782364 | 96.79% (CV 97.00% ± 0.12%) | 39.00% (CV 38.20% ± 1.18%) | 46.55% (CV 47.71% ± 1.51%) |
| 99% | 0.48337283872120096 | 99.01% (CV 99.00% ± 0.04%) | 20.15% (CV 20.28% ± 0.84%) | 59.24% (CV 59.25% ± 1.14%) |
| profit | 0.047014 | 72.26% (CV 72.05% ± 0.14%) | 83.39% (CV 84.34% ± 0.69%) | 17.72% (CV 17.77% ± 0.11%) |
| legacy 3:1 | 0.241913 | 95.30% (CV 95.48% ± 0.13%) | 47.38% (CV 46.71% ± 1.49%) | 41.92% (CV 42.52% ± 1.42%) |

| Target OOF recall | Frozen cutoff | Final recall (CV mean ± std) | Final precision (CV mean ± std) | Final specificity (CV mean ± std) |
| ---: | ---: | ---: | ---: | ---: |
| 30% | 0.382892 | 30.97% (CV 30.01% ± 1.43%) | 51.79% (CV 52.42% ± 1.74%) | 97.94% (CV 98.05% ± 0.10%) |
| 40% | 0.295796 | 41.05% (CV 40.01% ± 1.26%) | 45.82% (CV 46.43% ± 1.70%) | 96.52% (CV 96.69% ± 0.14%) |
| 47% | 0.239191 | 47.63% (CV 47.00% ± 1.51%) | 41.92% (CV 42.24% ± 1.39%) | 95.27% (CV 95.40% ± 0.13%) |
| 55% | 0.173875 | 55.51% (CV 55.01% ± 1.49%) | 36.49% (CV 36.59% ± 0.70%) | 93.08% (CV 93.17% ± 0.13%) |
| 65% | 0.114847 | 64.69% (CV 65.00% ± 1.65%) | 29.54% (CV 29.67% ± 0.18%) | 88.95% (CV 88.96% ± 0.29%) |
| 75% | 0.075590 | 75.21% (CV 75.00% ± 1.30%) | 22.73% (CV 22.81% ± 0.15%) | 81.68% (CV 81.82% ± 0.34%) |

The OOF-selected 70% precision cutoff was 0.661449, supported by 570 flagged development cases. Final recall: 4.94% (CV 4.97% ± 0.37%). Final precision: 68.28% (CV 70.04% ± 2.67%). Final specificity: 99.84% (CV 99.85% ± 0.02%). High precision does not establish useful coverage or a guaranteed operating point.

### Profit policy and sensitivity

The illustrative net-interest/LGD break-even PD is `0.047014`.
Suggested APPROVE <= `0.037611`, REVIEW between,
REJECT >= `0.056417`. The review buffer is an explicit
assumption, not optimized lender policy. `suggested-policy-auc-20261203.json`
uses the existing policy-file format, but no serving setting was changed.
[Assumptions, profit formula and omissions](ML_RESEARCH_PROTOCOL.md#precision-specificity-and-economics).
All sensitivity values below describe selection OOF data, not independent validation.

| FN:FP ratio | OOF-selected cutoff | OOF recall | OOF precision | OOF specificity |
| ---: | ---: | ---: | ---: | ---: |
| 1:1 | 0.469741 | 21.82% | 58.76% | 98.90% |
| 2:1 | 0.313689 | 38.06% | 47.89% | 97.03% |
| 3:1 | 0.241913 | 46.71% | 42.52% | 95.48% |
| 5:1 | 0.158593 | 57.60% | 35.21% | 92.41% |
| 10:1 | 0.091559 | 70.39% | 25.77% | 85.47% |
| 20:1 | 0.044583 | 85.30% | 17.33% | 70.86% |
| 40:1 | 0.027148 | 91.20% | 13.78% | 59.13% |

### Calibration and interpretability

| Calibration | CV Brier ± std | CV log loss ± std | CV ECE ± std |
| --- | ---: | ---: | ---: |
| none | 0.048902 ± 0.000564 | 0.177052 ± 0.002046 | 0.003071 ± 0.001438 |
| sigmoid | 0.048903 ± 0.000574 | 0.177031 ± 0.002085 | 0.003178 ± 0.000808 |
| isotonic | 0.048928 ± 0.000585 | 0.177601 ± 0.002510 | 0.003330 ± 0.000895 |

Calibrators fit inner three-fold OOF scores inside each outer training fold.
Selected method: **none**, under the explicit discrimination/Brier rule.
This does not establish calibrated PD in a future lender population.

Monotonic WOE/logistic: CV AUC 0.857423 ± 0.003507,
KS 0.561783 ± 0.007705, AP 0.369858 ± 0.012704.
Independent optbinning/logistic: CV AUC 0.826587 ± 0.003136,
KS 0.514297 ± 0.011266, AP 0.267542 ± 0.007200.
Different prebins, optimizer merges and smoothing produce different IV/AUC;
this is a cross-check, not an equality assertion. Both fit training folds only;
neither was scored on the final test or included in GBDT blends. The points/bin
table, intercept, per-feature/fold IV and solver statuses are in `scorecard-auc-20261203.json`.

### Development decile lift/gain

| Development decile (highest PD first) | Rows | Defaults | Lift | Cumulative gain |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12001 | 4398 | 5.483 | 54.83% |
| 2 | 12001 | 1421 | 1.771 | 72.55% |
| 3 | 12001 | 831 | 1.036 | 82.91% |
| 4 | 12000 | 497 | 0.620 | 89.10% |
| 5 | 12000 | 300 | 0.374 | 92.84% |
| 6 | 12000 | 217 | 0.271 | 95.55% |
| 7 | 12000 | 148 | 0.185 | 97.39% |
| 8 | 12000 | 95 | 0.118 | 98.58% |
| 9 | 12000 | 69 | 0.086 | 99.44% |
| 10 | 12000 | 45 | 0.056 | 100.00% |

[Protocol and reproduction](ML_RESEARCH_PROTOCOL.md). There were 12 AUC-objective
trials per family and 286 GBDT weight settings. The ten seeded startup configurations
were identical to the earlier AP investigation and reused verified cached OOFs;
AUC-dependent TPE trials were fitted anew. Earlier `*-20261203.json` AP-only
results are exploratory evidence, superseded by `*-auc-20261203.json` for selection;
they never opened the sealed test. Raw records, predictions and binaries remain
local/ignored. Optional nested stacking and SHAP API changes were omitted.
No unknown timestamps or LendingClub outcome labels were fabricated.

<!-- paired-research-auc-20261203:end -->

## Current default — histogram gradient boosting with derived features

Model `eff28c346a6d9fd1` was trained with the README command, seed 42 and
the same profile groups. Calibration was tested and discarded by the validation
Brier rule. Test prevalence was 6.684%. The selection used validation, and the
same historical test partition has now been reused for successive comparisons.

| Held-out metric | Earlier boosting | Current boosting |
| --- | ---: | ---: |
| Threshold (FN=3, FP=1) | 0.251839 | 0.240287 |
| Precision | 0.417246 | 0.419682 |
| Recall | 0.448878 | 0.474314 |
| Average precision | 0.389587 | 0.398521 |
| ROC-AUC | 0.860656 | 0.861415 |
| Brier | 0.049453 | 0.049057 |

With each threshold chosen to capture at least 45% of validation events,
held-out precision improved from 41.52% to 43.58% at 44.94% and 45.34%
held-out recall, respectively. At the default cost threshold, the current
confusion matrix is `[[26677, 1315], [1054, 951]]` in TN/FP, FN/TP order.

### Public model benchmark

We retrained the following model families on the same local grouped split
using the same features and natural class balance. The external projects
informed the candidate families and delinquency aggregates. The numbers below
come from local validation, using uncalibrated probabilities. [LightGBM and XGBoost example](https://github.com/Seungukeeee/GiveMeSomeCredit) · [CatBoost and stacking example](https://github.com/gcarpenedo/Give-Me-Some-Credit) · [Delinquency score example](https://github.com/tomwbrg/credit-risk-modeling)

| Candidate | Best validation AP across tested settings |
| --- | ---: |
| Earlier scikit-learn boosting | 0.39128 |
| XGBoost | 0.40689 |
| LightGBM | 0.40911 |
| Revised scikit-learn boosting | 0.40970 |
| CatBoost | 0.41215 |

External candidates shared learning rate 0.05 and L2 regularization of 5.
The best XGBoost run used depth 4 and 200 rounds, LightGBM used 16 leaves
and 200 rounds, and CatBoost used depth 6 and 250 rounds. The other
settings tested used depth 6 and 250 rounds or depth 4 and 400 rounds
(64 or 16 leaves for LightGBM). A two-model CatBoost and scikit-learn mean
reached 0.41295 AP, with lower precision around 45% recall than the revised
scikit-learn model. The default uses the revised scikit-learn model, and
CatBoost is available with the optional extra.

The selectable CatBoost artifact `cb2a3430bfc4c067` reached 42.62% precision,
45.49% recall, 0.39967 AP and 0.86176 ROC-AUC on the held-out split. Its
validation-selected threshold was 0.251054 with FN=3 and FP=1.
Calibration was discarded by the validation Brier rule. Health, single and
batch API requests passed for both current artifacts.

## Earlier histogram gradient boosting

Model `1eff74c5ef5ad654` uses the same labeled data, feature-profile split,
and seed 42 as the earlier logistic run below. It retains sigmoid calibration
because validation Brier improved from 0.049390 to 0.049372.

Validation average precision was 0.391277 for boosting, 0.377104 for random
forest, and 0.352600 for logistic regression. The binary evaluation threshold
was selected on validation by minimizing cost with FN=3 and FP=1.

| Held-out metric | Earlier logistic, FN=5 | Boosting, FN=3 |
| --- | ---: | ---: |
| Threshold | 0.159489 | 0.251839 |
| Precision | 0.356003 | 0.417246 |
| Recall | 0.511721 | 0.448878 |
| Average precision | 0.357901 | 0.389587 |
| ROC-AUC | 0.846285 | 0.860656 |
| Brier | 0.051121 | 0.049453 |

Boosting's matrix was `[[26735, 1257], [1105, 900]]` in TN/FP, FN/TP order.
The precision and recall comparison reflects both the model and the cost
change. Average precision compares rankings across thresholds. Both models
were evaluated on the same held-out split, which has 6.684% prevalence.

The earlier boosted artifact is in `models/boosted-1eff74c5ef5ad654/`.
The logistic artifact is in `models/logistic-656450f116b27f87/`. The
row-level exports described below were generated by the logistic model.

## Earlier run — WOE logistic regression

This report summarizes an actual run on the user-provided competition archive,
not synthetic-fixture performance. Raw files, model binaries and row-level predictions remain local and ignored by Git.
Aggregate reports are published. No submission was
sent to Kaggle. Archive provenance was supplied by the user; no claim is made
that its checksum was independently verified against a published Kaggle checksum.

## Reproduction and data identity

- Code: v0.2.1; seed: 42; calibration requested.
- Model version: `656450f116b27f87`.
- Raw `cs-training.csv` SHA-256: `1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac`.
- Normalized dataset SHA-256: `bed68f76d5ef8ffca62bbe6931f1a73699cec58e40bfb64c3ba7e381c9d4bcd9`.
- Environment: Python 3.12; scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5, joblib 1.6.0.
- Labeled rows: 150,000; observed events: 10,026; default rate: 6.684%.
- Train / validation / test rows: 90,019 / 29,984 / 29,997.

```bash
credit-scoring train --path data/raw/cs-training.csv --output models/logistic --seed 42 --calibrate --model-family logistic --false-negative-cost 5
```

Preprocessing, WOE, model fitting and calibration use training data only.
Validation selects calibration retention and the binary cost threshold. Held-out
results below evaluate the final fixed protocol; they are not cross-validation
averages, a public leaderboard score or an out-of-time validation.

## Data quality and corrections before final evaluation

Monthly income is missing for 29,731 rows (19.821%); dependents for 3,924 (2.616%).
There is one zero-age record. Each of the three delinquency counters has 269
records with a suspected 96/98 sentinel. The documented normalization and
training-only median/cap policy handle these values without dropping rows.

Excluding the CSV identifier, there are 609 repeated labeled rows, 647 repeated
feature profiles beyond their first occurrence, and 38 profile groups with
conflicting outcomes. An initial row-based split allowed 176 validation and 151
test rows to repeat training profiles. The final protocol splits normalized
feature-profile hashes as groups, stratified by each group's any-event label.
**No exact normalized feature profile crosses the three final partitions.**
Group-based sampling makes row fractions approximate. Calibration also uses
three stratified group folds. Grouping does not establish applicant identity;
different profiles could still belong to the same person because entity IDs and
dates are unavailable.

The initial WOE implementation also removed minimum-valued quantile cuts, which
collapsed zero-heavy delinquency features to a single bin. The corrected version
retains minimum cuts and removes only maximum cuts that would create empty tails.
Both corrections have failing-before/passing-after synthetic regression tests.
Intermediate runs were not used to tune hyperparameters or the final test
threshold. The original implementation's local artifacts are not used for serving.

## Validation model comparison

These three candidates use the same 29,984 validation rows.
PR-AUC means average precision. Lower Brier and log loss are better.

| Candidate | ROC-AUC | PR-AUC | KS | Brier | Log loss |
| --- | --- | --- | --- | --- | --- |
| logistic | 0.853175 | 0.352600 | 0.558023 | 0.051232 | 0.185462 |
| random_forest | 0.856660 | 0.377104 | 0.563702 | 0.049844 | 0.189595 |
| calibrated_logistic | 0.853175 | 0.352600 | 0.558023 | 0.051226 | 0.185457 |

The forest has slightly stronger validation discrimination and Brier. Serving
remains WOE logistic by the predeclared explanation-oriented design, not an
assertion that it outperforms the forest. Grouped sigmoid calibration was retained
because validation Brier improved from 0.051232325 to
0.051226002. The difference is tiny,
and validation ECE slightly worsened; this is not evidence of a practically
significant calibration improvement.

## Held-out serving-model results

Test: 29,997 labeled rows; observed default rate 6.6840%.
Mean estimated PD: 6.7714%.

| Metric | Value |
| --- | --- |
| roc_auc | 0.846285 |
| pr_auc | 0.357901 |
| precision | 0.356003 |
| recall | 0.511721 |
| ks | 0.543913 |
| brier | 0.051121 |
| log_loss | 0.186535 |
| ece | 0.005078 |
| threshold | 0.159489 |

Confusion matrix at the validation-selected threshold:

| Observed label | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| 0 | 26,136 TN | 1,856 FP |
| 1 | 979 FN | 1,026 TP |

Threshold 0.159489 minimizes validation mean illustrative cost with
false negative cost 5 and false positive cost 1. Recall is about 51.2% and
precision about 35.6%: many adverse events remain missed and many flags are false.
An always-constant PD predictor has average precision equal to test prevalence
(about 0.06684), useful context for PR-AUC, but this does not establish business
utility. Confidence intervals, external validation and temporal validation are
not included. Do not select or retune thresholds against these test results.

These binary event predictions differ from the separately configured three-outcome
policy. Default policy outcomes across held-out rows: {'APPROVE': 24929, 'MANUAL_REVIEW': 3617, 'REJECT': 1451}.

## Training WOE/IV

| Feature | IV |
| --- | --- |
| RevolvingUtilizationOfUnsecuredLines | 1.078087 |
| NumberOfTimes90DaysLate | 0.785457 |
| NumberOfTime30-59DaysPastDueNotWorse | 0.625034 |
| NumberOfTime60-89DaysPastDueNotWorse | 0.515798 |
| age | 0.261741 |
| MonthlyIncome | 0.072728 |
| DebtRatio | 0.060417 |
| NumberRealEstateLoansOrLines | 0.054371 |
| NumberOfOpenCreditLinesAndLoans | 0.043147 |
| NumberOfDependents | 0.030703 |

IV values and correlations are not causal explanations. High IV warrants
point-in-time/leakage scrutiny. Simple quantile bins are not guaranteed monotonic
or optimal; the zero-heavy counters currently mainly distinguish zero from
positive observed counts. Full bin counts, boundaries and WOE are saved locally
in `reports/woe_bins.csv`.

## SQL, unlabeled predictions and API verification

- CSV/JSON/XML ingestion ran; SQLite contains 150,000 labeled curated applicants.
- Overall, age-band and missing-income segment queries ran. Income missing/reporting
  segment default rates were 5.6137% and 6.9486%; these associations are not causal.
- 29,997 held-out predictions were persisted with matching curated keys;
  risk-decile aggregates are in `reports/run_summary.json`.
- All 101,503 official unlabeled `cs-test.csv` rows were scored.
  Their mean PD is 6.7071%; labels are absent, so no accuracy,
  AUC or calibration is claimed for this file.
- `reports/kaggle-submission.csv` has the sample's `Id,Probability` columns;
  it was generated locally and **not submitted**.
- `reports/cs-test-scores.csv` contains PD, points and illustrative policy output.
- Real-artifact API checks: health 200, single 200, batch 200, invalid age 422;
  identical batch and single requests returned identical predictions.
- The full offline suite passes 32 tests without requiring these files.

## Local files

`models/logistic-656450f116b27f87/model.joblib`, `model.json`, `evaluation.json`, `evaluation.png`,
`preprocessing.joblib`, `preprocessing.json`, `splits.json`, `requirements.txt`;
`reports/data_audit.json`, `sql_analysis.json`, `run_summary.json`,
`prediction_summary.json`, `heldout-predictions.json`, `api_smoke.json`,
`woe_bins.csv`, `kaggle-submission.csv`, `cs-test-scores.csv`.

The row-level files and binaries stay ignored. Aggregate reports and evaluation plots are published in [reports](../reports/).
The model is educational and is not validated for real lending decisions.

## نتیجهٔ فارسی

دادهٔ واقعی شامل ۱۵۰ هزار ردیف اجرا شد؛ نرخ رخداد هدف ۶٫۶۸۴ درصد است. مدل فعلی
روی ۲۹٬۹۹۷ ردیف آزمون، ROC-AUC برابر 0.8463 و PR-AUC برابر
0.3579 دارد. Recall حدود ۵۱٫۲ درصد و Precision حدود ۳۵٫۶ درصد است؛
بنابراین امتیاز رتبه‌بندی خوب به معنی تشخیص همهٔ نکول‌ها یا آمادگی بانکی نیست.

مشکل دسته‌بندیِ شمارنده‌های عمدتاً صفر و عبور پروفایل‌های تکراری بین بخش‌ها اصلاح
شد. پروفایل‌های یکسان اکنون در یک بخش می‌مانند و همین قاعده در کالیبراسیون هم
رعایت می‌شود. جنگل تصادفی روی validation کمی بهتر بود؛ مدل سرویس همچنان لجستیک
است تا توضیح سهم ویژگی‌ها را روی log-odds بدهد. اثر کالیبراسیون بسیار کوچک بود.

برای ۱۰۱٬۵۰۳ ردیف بدون برچسب هم خروجی واقعی مدل ساخته شد؛ این پیش‌بینی‌ها معیار
ارزیابی ندارند چون جواب واقعی‌شان موجود نیست. هیچ فایلی به Kaggle ارسال نشده
است. مدل، داده و گزارش‌های دارای خروجی ردیفی محلی‌اند و وارد Git نمی‌شوند.
