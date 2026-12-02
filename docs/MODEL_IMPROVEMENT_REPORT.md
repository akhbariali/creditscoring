# Credit scoring model improvement investigation

The target is serious delinquency within two years in Give Me Some Credit. In
29,997 held-out rows, 2,005 were positive (**6.684%**). A constant score has an
average precision (AP) of **0.06684**, ROC-AUC of 0.5 and KS of 0. A constant
probability equal to training prevalence has a test Brier score of **0.06237**
(rounding). AP here means scikit-learn average precision.

## 1. Audit and reproducibility

Run these commands from the repository root in an environment that can load
the three saved artifacts. Keep the saved audit artifacts in
`models/boosted-1eff74c5ef5ad654/`, `models/current/` and `models/catboost/`,
or point `--models` to an archive with those subdirectories.

```bash
python -m pip install -e ".[dev,ml,api,catboost]" \
  scikit-learn==1.9.1 pandas==3.1.2 numpy==2.5.5 joblib==1.6.0 catboost==1.2.10 \
  imbalanced-learn==0.14.2 lightgbm==4.7.0 xgboost-cpu==3.4.1
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python scripts/audit_credit_models.py
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python scripts/experiment_credit_models.py
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

The measured environment used scikit-learn 1.9.1, CatBoost 1.2.10, pandas 3.1.2,
NumPy 2.5.5 and joblib 1.6.0 on Python 3.12. The artifact manifest enforces exact
versions. The scripts use seed 42, write aggregate JSON and plots to
`reports/model-improvement/`, and accept `--data` and `--output` overrides.
Aggregate results and plots from the measured runs are also published in the repository.
The input CSV SHA-256 is
`1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac`.
The normalized SHA-256 is
`bed68f76d5ef8ffca62bbe6931f1a73699cec58e40bfb64c3ba7e381c9d4bcd9`.

| Original partition | Rows | Positives | Prevalence |
| --- | ---: | ---: | ---: |
| Training | 90,019 | 6,019 | 6.686% |
| Validation | 29,984 | 2,002 | 6.677% |
| Historical test | 29,997 | 2,005 | 6.684% |

The outer split uses two seeded stratified splits of hashed, normalized
feature profiles. A group's stratification label indicates whether any row in it
has the event. The audit matched every row index to each artifact's saved
`splits.json` and checked that no exact profile hash crossed partitions.
The model inputs are the ten allowed features. Source IDs and target are excluded
from estimator inputs. The target is used for stratification, supervised
learning and evaluation. Age zero and delinquency values 96/98 become missing
through fixed rules. The five derived inputs use only the feature values of that
row. WOE boundaries and target-conditioned mappings, caps and medians are fitted
on training rows where their respective pipelines use them. The serving models
use natural prevalence without resampling or class weights. The WOE/IV
benchmark is fitted on training, and none of the three served artifacts uses WOE.

Artifact inspection and the data-flow checks found no implemented path for
targets, test-fitted transformations or exact duplicate profiles to enter model
fitting. This dataset lacks observation dates, feature timestamps and reliable
borrower IDs, so availability at decision time and overlap of distinct profiles
from the same borrower cannot be verified. High IV should be checked against
feature provenance before any real-world use. The historical test was already
reported in earlier work. This investigation keeps it out of feature, tuning,
calibration and threshold selection. A genuinely fresh final test requires a
new labeled dataset with an observation date and borrower grouping.

| Saved model | Preprocessing | Classifier and retained calibration |
| --- | --- | --- |
| Previous `1eff74c5ef5ad654` | Train-fitted upper 99th-percentile caps and median imputation | HistGradientBoosting, 150 iterations, 15 leaves, learning rate 0.1, L2 0, early stopping off; sigmoid retained |
| Revised `eff28c346a6d9fd1` | Native missing, uncapped inputs and five derived features | HistGradientBoosting, 120 iterations, 15 leaves, learning rate 0.05, L2 5, early stopping off; sigmoid discarded |
| CatBoost `cb2a3430bfc4c067` | Same derived inputs and native missing | 250 iterations, depth 6, learning rate 0.05, L2 5, 3 threads; sigmoid discarded |

All classifiers use seed 42. The saved calibration protocol uses three
stratified group folds within training, with preprocessing refitted in each
fold and the sigmoid fitted on out-of-fold predictions. It retains calibration
only if validation Brier improves. The audit checks the saved confusion matrix
and reproduces the saved metrics and threshold to within numerical tolerance.
Full estimator parameters and preprocessing manifests are in `audit.json`.

Public repositories informed model choices only. Our prior LightGBM, XGBoost
and CatBoost benchmark figures in [RUN_RESULTS.md](RUN_RESULTS.md) are local
measurements on the named split. This report does not compare any external
leaderboard score to local AP, precision or test figures. [Kaggle dataset](https://www.kaggle.com/competitions/GiveMeSomeCredit)

## 2. Held-out baseline metrics

Every row below uses its own validation-selected minimum cost threshold
with FN cost 3 and FP cost 1. Matrices use `[[TN, FP], [FN, TP]]`.

| Model | Threshold | Confusion matrix | Precision | Recall | F1 | AP | ROC-AUC | KS | Gini | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 0.251839 | [[26735, 1257], [1105, 900]] | 0.4172 | 0.4489 | 0.4325 | 0.3896 | 0.8607 | 0.5729 | 0.7213 | 0.04945 |
| Revised | 0.240287 | [[26677, 1315], [1054, 951]] | 0.4197 | 0.4743 | 0.4453 | 0.3985 | 0.8614 | 0.5738 | 0.7228 | 0.04906 |
| CatBoost | 0.251054 | [[26764, 1228], [1093, 912]] | 0.4262 | 0.4549 | 0.4400 | 0.3997 | 0.8618 | 0.5743 | 0.7235 | 0.04900 |

KS is the maximum difference between true- and false-positive rates across
score cutoffs. Gini is twice ROC-AUC minus one. The calibration plot uses ten
equal-width bins, each plotted at its mean predicted probability and observed
event fraction. Bin counts are in `audit.json`. [Validation curves](../reports/model-improvement/baseline-validation.png) · [Held-out curves](../reports/model-improvement/baseline-test.png)

## 3. Threshold analysis

The revised model's **42.0%** precision is rounded from 951 / 2,266 at
threshold **0.240287**. Its **43.6%** is rounded from 909 / 2,086 at threshold
**0.259319**, the highest validation cutoff retaining at least 45% recall.
At that cutoff, held-out recall is 45.34%. The previously reported 58.2%
precision comes from equal error costs at cutoff 0.477862.

| Revised model selection rule | Cutoff | Held-out precision | Recall | F1 | Held-out matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Minimum cost, 3:1 | 0.240287 | 41.97% | 47.43% | 0.4453 | [[26677, 1315], [1054, 951]] |
| Highest cutoff with validation recall ≥45% | 0.259319 | 43.58% | 45.34% | 0.4444 | [[26815, 1177], [1096, 909]] |
| Minimum cost, 1:1 | 0.477862 | 58.23% | 21.00% | 0.3087 | [[27690, 302], [1584, 421]] |
| Fixed reference cutoff | 0.500000 | 60.25% | 18.90% | 0.2878 | [[27742, 250], [1626, 379]] |

Validation maximum F1 chose the same cutoff as the 3:1 cost rule for the
revised model. `audit.json` contains corresponding matrices and metrics at
all five operating points for all three models. The validation and test plots
show precision–recall, precision vs threshold, recall vs threshold and F1 vs
threshold over the observed score range.

Moving from 3:1 to equal cost avoids 1,013 false flags and misses 530 additional
events on this cohort. A false positive can consume analyst time or exclude an
applicant who would have paid. A false negative can allow an exposure that later
becomes delinquent. Net cost depends on review capacity, exposure, recoveries
and consequences for applicants. These binary evaluation cutoffs are separate
from the existing three-action API policy.

## 4. Features and preprocessing

For the experimental phases, three shuffled stratified group folds were
constructed only within the original training partition. Fold assignment
used binary row labels and the normalized profile hash as the group. Every
training row received exactly one out-of-fold prediction. Each fit used only
the two fitting folds, including its imputer, scaler, WOE, feature selector
and sampler when applicable. Validation and test keep their original class
distribution. The reported CV values are arithmetic means across the three
scoring folds.

The tree preprocessing comparison fixed HistGradientBoosting at 120 iterations,
15 leaves, learning rate 0.05, L2 regularization 5 and early stopping off.
The raw inputs already had deterministic sentinel normalization. Median
imputation was compared with native missing support, both with uncapped inputs.
The capped comparison added the train-fitted 99th-percentile limit. The derived
variant added summed and maximum delinquency counts, debt ratio times positive
income, household-adjusted income and open credit lines minus real-estate lines.
Dropping the two delinquency counts together isolates their joint contribution.

The logistic alternatives use the same fitted caps and medians. Scaled logistic
uses standardized numeric values and L2 regularization with C=1, with and without
a top-five univariate ANOVA selector fitted inside each fold. The alternative
uses five nominal quantile bins and 0.5 smoothing for supervised WOE encoding.
Tree models use numeric inputs throughout.

| Feature configuration | Mean training CV AP | Validation AP |
| --- | ---: | ---: |
| Tree, raw native missing | 0.39846 | 0.40655 |
| Tree, raw median imputation | 0.39806 | 0.40514 |
| Tree, capped and median imputed | 0.39399 | 0.39554 |
| Tree, derived inputs and native missing | **0.40125** | **0.40970** |
| Tree, derived inputs excluding both delinquency aggregates | 0.39829 | 0.40625 |
| Logistic, scaled numeric | 0.38143 | 0.38178 |
| Logistic, WOE | 0.36195 | 0.35260 |
| Logistic, top five scaled numeric | 0.37737 | 0.37816 |

Median imputation made little difference in this tree comparison, while
the observed reduction in AP was larger after capping. The derived tree
inputs, particularly the delinquency aggregates, helped in both data splits.
The top-five selector retained utilization, age and the three delinquency
counts on the full training partition. Keeping all ten inputs performed better
for the tested logistic model. The tested WOE specification trades some
discrimination for an additive, binned model.

| Input | Training Spearman correlation with target | Training IV | Validation permutation AP loss |
| --- | ---: | ---: | ---: |
| 90+ day late count | 0.335 | 0.785 | 0.1238 |
| Revolving utilization | 0.242 | 1.078 | 0.0711 |
| 30–59 day late count | 0.252 | 0.625 | 0.0428 |
| 60–89 day late count | 0.264 | 0.516 | 0.0328 |
| Debt ratio | 0.021 | 0.060 | 0.0148 |

The largest absolute pairwise Spearman correlations among the ten original
features were open credit lines with real-estate lines (0.472), debt ratio
with real-estate lines (0.401) and monthly income with real-estate lines
(0.390). Correlations use pairwise available values in training. For
permutation importance, each raw validation input was shuffled three times
and the selected CatBoost pipeline recomputed its derived inputs. The
resulting AP losses reflect model reliance, including shared effects through
derived features. Correlated inputs can mask each other's importance, and
none of these measures establishes causality or point-in-time validity.
The full matrices, IV and importance estimates are in `experiments.json`.

## 5. Class imbalance

Each strategy used the same derived inputs, training imputer, scaler and
boosting settings. Class weighting used scikit-learn's balanced weights.
Undersampling, oversampling and SMOTE targeted a minority-to-majority
ratio of 0.25 (20% positives, subject to integer rounding) within the fit
pipeline. SMOTE used five neighbors and may interpolate non-integer counts.
Preprocessing precedes sampling and is independently fitted within each
fold. The validation and scoring folds retain the original distribution.
Brier values below use the raw, uncorrected probabilities.

| Strategy | Mean training CV AP | Mean training CV Brier |
| --- | ---: | ---: |
| Original prevalence | 0.39910 | **0.04907** |
| Balanced class weights | 0.39810 | 0.14101 |
| Random undersampling | 0.39804 | 0.06380 |
| Random oversampling | 0.39913 | 0.06299 |
| SMOTE | 0.38428 | 0.05749 |

Random oversampling's AP advantage was about 0.00003 with worse probability
error. The other altered distributions reduced mean AP. These measurements
favor keeping natural prevalence for this pipeline at the tested settings.

## 6. Hyperparameter tuning

Each family used an explicit grid of three configurations and the same three
grouped scoring folds of 30,008, 30,006 and 30,005 rows. Within-family choices
maximize mean CV AP. Logistic uses the scaled numeric pipeline. The tree
families use the derived native-missing inputs. XGBoost, LightGBM and CatBoost
use learning rate 0.05 and L2 regularization 5.

| Family | Settings tested in order | Mean CV AP in order | Validation AP for CV winner |
| --- | --- | --- | ---: |
| Logistic | C = **0.01**, 0.1, 1 | **0.38185**, 0.38145, 0.38143 | 0.38211 |
| Random forest | Minimum leaf size 5, 15, **30**; 100 trees, max features 0.7 | 0.37424, 0.38601, **0.39164** | 0.40409 |
| XGBoost | Depth/rounds 3/300, **4/200**, 4/300 | 0.39887, **0.39920**, 0.39742 | 0.40689 |
| LightGBM | Leaves/rounds 8/350, **16/150**, 16/250 | 0.39972, **0.40024**, 0.39748 | 0.40917 |
| CatBoost | Depth/rounds 4/250, 6/175, **6/250** | 0.39952, 0.40150, **0.40161** | **0.41215** |

The highest validation AP across the fitted candidates was CatBoost.
The chosen depth and round count are the same as the existing CatBoost
alternative. The search was deliberately narrow. The full fold scores are
in `experiments.json`.

## 7. Calibration

Platt scaling and isotonic regression were fitted to training
out-of-fold predictions from the selected configuration. Platt fits a
sigmoid on raw log odds. Isotonic fits a monotone step function and can
create tied scores. The fitted maps were assessed on the independent
validation partition. Lower validation Brier was the selection criterion.

| CatBoost calibration | Validation Brier | 10-bin ECE | Validation AP |
| --- | ---: | ---: | ---: |
| None | **0.048549** | 0.001848 | 0.412153 |
| Platt | 0.048551 | **0.001480** | 0.412153 |
| Isotonic | 0.048590 | 0.001797 | 0.399268 |

The Platt Brier difference was about 0.000002. The uncalibrated candidate
was retained by the prespecified rule. The selection, calibration and
cutoffs were written to `selection.json` before scoring the historical
test with the candidate. [Calibration curves](../reports/model-improvement/candidate-calibration-validation.png) · [Selected model curves](../reports/model-improvement/candidate-test.png)

## 8. Operating points and recommendations

The selected CatBoost configuration reproduced the saved CatBoost metrics.
Its test AP advantage over the revised default was about 0.00115. At the
3:1 cost cutoff it generated 87 fewer false flags and missed 39 more events
than the revised default, for 30 more units of illustrative cost on this
cohort. This does not establish a meaningful improvement over the existing
models. The current artifacts and API contracts were retained.

| Operational question | Model and validation rule | Cutoff | Historical test precision | Recall | Matrix |
| --- | --- | ---: | ---: | ---: | --- |
| Starting point with missed events weighted three times false flags | Revised, minimum 3:1 cost | 0.240287 | 41.97% | 47.43% | [[26677, 1315], [1054, 951]] |
| Review capacity targets roughly 45% recall | Revised, validation recall floor | 0.259319 | 43.58% | 45.34% | [[26815, 1177], [1096, 909]] |
| Balance precision and recall using F1 for the CatBoost challenger | CatBoost, maximum validation F1 | 0.243539 | 42.18% | 46.28% | [[26720, 1272], [1077, 928]] |
| Restrict flags with equal error costs | Revised, minimum 1:1 cost | 0.477862 | 58.23% | 21.00% | [[27690, 302], [1584, 421]] |

Keep the natural class distribution and the current derived features.
Use the validation cost or capacity rule matching the intended operation.
Before changing the deployed model or three-way policy, collect fresh
time-stamped labels, verify when delinquency history was observable and
measure uncertainty and subgroup performance. The observed gains are small,
and this work does not quantify confidence intervals, temporal stability or
fairness. Comparison on the same historical test cannot establish
performance on a new applicant population.

## 9. Final technical review

### Target exclusion and feature timing

The normalized labeled frame contains the target for splitting and evaluation.
Every production fit and research fit selects the ordered ten-column
`FEATURES` allowlist into `X`, with `SeriousDlqin2yrs` held separately as
`y`. The two tree pipelines append only row-level feature formulas. The
raw passthrough experiment receives the same allowlisted matrix. The
training-only correlation table intentionally includes the label as a
diagnostic column. IV ranks feature distributions against `y` and is
reported for diagnostics. No model uses an IV cutoff for feature selection.
The logistic top-five ANOVA selector fits on the ten scaled features with
`y` passed separately in each fold. A direct call to the previously generic
WOE transformer could have included the labeled column. Its fit now rejects
the exact dataset target name before learning bins or IV. A regression test
checks this guard, the fitted IV and transformed feature names, and the
derived tree inputs. Existing model artifacts and serving configurations
were used as-is.

I checked the original `Data Dictionary.xls` shipped with the competition
archive (SHA-256
`d388d6b11ed63fee95432048187c8c064b8ca38e40d7e8aab9edd36af240b092`).
It gives a two-year lookback for the 30–59 and 60–89 day counts but specifies
no lookback or observation cutoff for the 90+ day count. The repository
dictionary now reflects that distinction. Even the documented lookbacks
cannot be aligned to the application or outcome window without the
underlying snapshot dates. The target describes a serious delinquency and
the most influential predictor counts the same kind of event. If the count
includes future events or backfilled bureau records, it can leak the
outcome. Its strong importance and IV justify tracing its provenance.
The available fields cannot establish that such overlap occurred.
[Competition data](https://www.kaggle.com/competitions/GiveMeSomeCredit/data)

| Fields | Point-in-time check before use |
| --- | --- |
| Three delinquency counts and both aggregates | Confirm the credit bureau snapshot was available by decision time, excludes late reporting or backfill after that time, and ends before the target window. Verify the 90+ count's lookback and definition. |
| Revolving utilization, open credit lines, real-estate lines and derived nonmortgage lines | Verify all balances, limits and account statuses are from the decision-time snapshot. Exclude lines opened or updated as a result of the decision. |
| Debt ratio, monthly income, dependents and their derived ratios | Verify what was submitted or verified by the cutoff, and whether missingness, corrections or collections data were added later. |
| Age | Calculate from the decision date and verify permitted use in the operating jurisdiction. |

`total_late` sums all three severity counts and requires all three values.
`max_late` takes the largest observed count, so it remains defined for a
partially observed row. All three raw counts remain in the model. In this
CSV, the normalized counts are jointly present for 149,731 rows and jointly
missing for 269 rows. No rows exhibit the partial case after sentinel
normalization. The aggregates summarize frequency patterns and can make
some combinations easier for trees to split. They do not supply a separate
source of data or count verified distinct events. If a parent field is
post-decision, both aggregates can inherit it. In the controlled ablation
that kept the other three derived features, adding these two aggregates
raised mean training CV AP from **0.39829 to 0.40125** and validation AP from
**0.40625 to 0.40970**. The all-raw native tree had validation AP **0.40655**.
The measured ablation establishes their joint contribution under one
configuration. It does not isolate either aggregate or prove an improvement
for new cohorts. The next provenance check should precede a fresh comparison
that excludes the 90+ count and recomputes both aggregates without it.

### Grouping and evidence boundaries

The normalized feature-only hash yields 149,353 groups across 150,000 rows.
There are 354 multirow groups, 647 rows beyond one row per group, and 38
groups with conflicting labels. Outer splitting stratifies by whether a
profile group contains any positive label. The inner
`StratifiedGroupKFold` approximates row-level class balance while keeping
whole profile groups together. It uses the same feature-only group definition
but stratifies on the original row labels. Grouping by exact profiles is a
reasonable safeguard with the available fields. Equal profiles may belong
to different borrowers, and the same borrower with a changed profile can
appear in multiple partitions. CSV row identifiers do not establish borrower
identity. A deployment-grade split needs borrower identifiers and chronological
cutoffs with the full outcome window observable.

The seed-42 original validation partition is out of the model fits but
was used to select the candidate, calibration method and thresholds. It is
internal selection evidence. The seed-42 historical test was outside those
choices in this investigation and had already been reported in earlier
iterations. Repeated-seed results below use only the original training
partition and measure sensitivity to internal resplitting. There is no
independent external or out-of-time validation in this report.

### Calibration and threshold review

The reviewed fit order is group-aware training folds, out-of-fold calibration
fit, comparison on the original validation partition, then frozen cutoff
evaluation on the historical test. The finalist's candidate configuration
was selected through CV and validation AP before calibration. The same
internal validation partition serves multiple choices, so their apparent
gains can be optimistic. A map fitted to out-of-fold scores is applied to an
estimator refitted on more rows, which can shift score distributions.
The Platt Brier difference is too small to treat as a practical advantage.
Ten-bin ECE depends on binning and can hide subgroup or high-risk-tail
miscalibration. With fresh data, assess calibration by time and subgroup,
include uncertainty and check bins with few events.

Threshold search counts predictions with PD greater than or equal to the
cutoff and keeps observations with tied scores together. It uses all distinct
validation scores for empirical cost minimization and the highest observed
cutoff achieving the validation recall floor. Equal-cost ties use the first
ascending cutoff, which favors more flags. With the current cutoff domain,
a score of exactly 1 will remain a flag even at cutoff 1. The 45% recall
rule is a validation target and can miss the mark on another sample.
The test matrices measure the fixed operating points. Neither assumed error
costs nor recall alone define an acceptable lending policy or review capacity.
Confirm action-specific costs and queue limits before using a cutoff for a
decision.

### Repeated-seed stability

I refit the three saved configurations using seeds 11, 23, 42, 71 and 97.
Each seed split only the original 90,019 training rows into grouped
fit, cutoff-selection and scoring partitions of approximately 60/20/20.
Scoring partitions contained 17,977–18,013 rows with 6.679–6.697% positives.
The seed changed the row partition and previous model's calibration folds.
Estimator parameters and their random seeds stayed fixed as recorded in
the saved artifacts. For the previous model, the retained sigmoid was
refitted using three grouped folds of that seed's fitting partition. The
other two models kept their saved uncalibrated configurations. No model or
calibration method was reselected. Both operating thresholds were selected
anew on the seed's cutoff partition and then applied to its scoring partition.

```bash
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python scripts/review_model_stability.py
```

| Split seed | Previous AP | Revised AP | CatBoost AP |
| --- | ---: | ---: | ---: |
| 11 | 0.37480 | 0.38276 | 0.38068 |
| 23 | 0.39845 | 0.40651 | 0.40499 |
| 42 | 0.37339 | 0.39139 | 0.39656 |
| 71 | 0.37845 | 0.38542 | 0.38700 |
| 97 | 0.39839 | 0.40944 | 0.40413 |

| Metric, mean ± sample SD across seeds | Previous | Revised | CatBoost |
| --- | ---: | ---: | ---: |
| AP | 0.38470 ± 0.01267 | 0.39510 ± 0.01220 | 0.39467 ± 0.01065 |
| ROC-AUC | 0.86332 ± 0.00357 | 0.86604 ± 0.00322 | 0.86727 ± 0.00364 |
| KS | 0.57241 ± 0.00827 | 0.57330 ± 0.00848 | 0.57799 ± 0.00896 |
| Brier | 0.04989 ± 0.00042 | 0.04933 ± 0.00047 | 0.04933 ± 0.00050 |
| Precision at 3:1 cost | 39.33 ± 0.68 pp | 41.19 ± 1.43 pp | 40.04 ± 1.31 pp |
| Recall at 3:1 cost | 47.30 ± 3.21 pp | 46.19 ± 3.06 pp | 48.41 ± 4.22 pp |
| F1 at 3:1 cost | 0.42892 ± 0.01157 | 0.43468 ± 0.00992 | 0.43709 ± 0.01291 |
| Precision at validation 45% recall target | 40.06 ± 0.74 pp | 42.00 ± 0.96 pp | 41.79 ± 1.04 pp |
| Recall at validation 45% recall target | 45.54 ± 1.34 pp | 45.17 ± 0.89 pp | 45.44 ± 1.63 pp |

In the percentage rows, means are percentages and SDs are percentage
points. The revised model's 3:1 cutoff ranged from 0.19321 to 0.27548.
Its achieved recall at the validation 45% target ranged from 43.89% to
46.22%. The revised model improved AP over the previous model on all five
seeds. CatBoost ranked above the revised model on two seeds and had a
paired mean AP difference of −0.00043. The overlapping training and scoring
subsets make these descriptive stability estimates. They are neither
independent replicates nor confidence intervals. All seed-level metrics,
confusion matrices, calibration bins and cutoffs are in
[stability.json](../reports/model-improvement/stability.json).

**Recommendation.** Keep the current serving configuration. The
revised and CatBoost rankings are sensitive to the split, and operational
recall varies materially with the cutoff. The highest-priority follow-up
is verifying the decision-time lineage of the delinquency features, then
validating a locked model and policy on a fresh borrower-grouped temporal
cohort. Include subgroup evaluation, outcome maturity, uncertainty,
prevalence drift and the effects of score-based selection on which borrower
outcomes are observed.

## 10. Delinquency feature provenance and ablation

### Source evidence

The source is the competition's `Data Dictionary.xls` identified by SHA-256
in §9, together with the distributed CSV's schema. The CSV provides counts
and labels without decision, account-event, extraction or arrival dates.
The spreadsheet describes durations for two counts. It supplies no rule for
bureau reporting lags, corrections, or retrospective backfill for any count.
[Competition data](https://www.kaggle.com/competitions/GiveMeSomeCredit/data)

| Feature | Lookback documented by source | Observation cutoff | Reporting or backfill | Potential target overlap |
| --- | --- | --- | --- | --- |
| `NumberOfTime30-59DaysPastDueNotWorse` | Last two years, 30–59 days past due and no worse | Unknown | Unknown | A lower-severity stage may precede the same episode represented by the target. Timing and episode identity are unavailable. |
| `NumberOfTime60-89DaysPastDueNotWorse` | Last two years, 60–89 days past due and no worse | Unknown | Unknown | A recorded stage may be part of an episode that deteriorates into the target event. Timing and episode identity are unavailable. |
| `NumberOfTimes90DaysLate` | 90+ days past due. No lookback duration specified. | Unknown | Unknown | Shares the target's severity boundary. The source does not establish whether the same event or outcome window contributes to this count. |
| `total_late`, `max_late` | Inherit the definitions of their parent counts | Inherit unknown cutoff | Inherit unknown reporting and backfill | Can carry any overlap in a parent count. Neither aggregate is an independent source. |

An earlier episode available at the credit decision can be a legitimate
predictor, even at the same severity as the outcome. A count containing a
later event, or one only reported or backfilled after the decision, can
leak information. The CSV and dictionary do not establish which scenario
occurred. This investigation measures sensitivity to feature removal.
Its performance differences cannot identify temporal leakage.

### Ablation design

The script clones the saved uncalibrated revised model's estimator settings
and seed 42. A uses its fitted-pipeline design unchanged, and the refit
reproduces the saved validation probabilities. The study keeps the original
train and validation partitions and identical three-fold stratified
profile groups for each configuration. Group hashes use the original ten
normalized inputs, so removing features does not change fold assignments.
No experiment scores the historical test or writes a model artifact.

| Configuration | Estimator inputs |
| --- | --- |
| A | All 15 current inputs. |
| B | Omit the raw 90+ day count. Recompute the delinquency sum and maximum from the two remaining counts. The sum still requires both values and the maximum uses the available counts. |
| C | Omit all three counts and both delinquency aggregates. Retain the seven financial and demographic inputs and their three financial derived inputs. |
| D | Retain only financial and demographic inputs, including the same three financial derived inputs. This gives exactly C's ten columns and predictions. |

Financial balances, utilization and account counts can correlate with late
payments. C and D exclude features with direct delinquency lineage. Testing
a broader exclusion of financial proxies would require a separately defined
scope. The same cutoff rules as in the main report were used. Validation
precision and recall at validation-selected cutoffs describe operating-point
selection on that partition. The repeated-seed analysis evaluates those
rules on separate scoring rows within each seed.

```bash
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python scripts/investigate_delinquency.py
```

[Full machine-readable results](../reports/model-improvement/delinquency.json)

### Validation results

ROC-AUC, KS and Brier are computed from the validation probabilities.
Precision (P) and recall (R) use the indicated global cutoff.

| Config. | Mean CV AP | Validation AP | ROC-AUC | KS | Brier | 3:1 cutoff | 3:1 P / R | 45% recall cutoff | P / R at recall target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| A | 0.40125 | 0.40970 | 0.86716 | 0.58187 | 0.04858 | 0.24029 | 42.82% / 47.95% | 0.25932 | 44.56% / 45.00% |
| B | 0.35755 | 0.36534 | 0.85170 | 0.55870 | 0.05077 | 0.30006 | 44.88% / 34.17% | 0.21628 | 37.26% / 45.00% |
| C | 0.25691 | 0.26993 | 0.80867 | 0.48854 | 0.05505 | 0.25723 | 36.20% / 21.43% | 0.17292 | 25.74% / 45.00% |
| D | 0.25691 | 0.26993 | 0.80867 | 0.48854 | 0.05505 | 0.25723 | 36.20% / 21.43% | 0.17292 | 25.74% / 45.00% |

Removing the 90+ count and its aggregate contributions lowered validation
AP by 4.44 percentage points. Removing all direct delinquency inputs lowered
AP by 13.98 points. B increased precision at the 3:1 operating point while
its recall fell by 13.79 points. At matched 45% validation recall, B precision
fell from 44.56% to 37.26%, and C/D precision fell to 25.74%.

### Robustness across the five existing seeds

Seeds 11, 23, 42, 71 and 97 split only the original training partition into
approximately 60% fitting, 20% cutoff selection and 20% scoring rows,
as in §9. All three configurations share each seed's partitions. The
table gives means ± sample SD and paired ablation-minus-full differences
computed within the same seed. P and R rows use proportions. The seed
scoring samples overlap, so the SDs describe resplit variability.

| Metric | A | B | B − A | C | C − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP | 0.39510 ± 0.01220 | 0.35742 ± 0.01003 | -0.03768 ± 0.00775 | 0.25635 ± 0.01041 | -0.13875 ± 0.01031 |
| ROC-AUC | 0.86604 ± 0.00322 | 0.85187 ± 0.00308 | -0.01417 ± 0.00057 | 0.80764 ± 0.00462 | -0.05840 ± 0.00398 |
| KS | 0.57330 ± 0.00848 | 0.54927 ± 0.00704 | -0.02403 ± 0.00375 | 0.48134 ± 0.00907 | -0.09196 ± 0.00411 |
| Brier | 0.04933 ± 0.00047 | 0.05117 ± 0.00036 | +0.00184 ± 0.00025 | 0.05560 ± 0.00026 | +0.00627 ± 0.00049 |
| 3:1 precision | 0.41185 ± 0.01434 | 0.38458 ± 0.02477 | -0.02727 ± 0.01375 | 0.32296 ± 0.02082 | -0.08889 ± 0.02021 |
| 3:1 recall | 0.46189 ± 0.03055 | 0.41403 ± 0.03616 | -0.04786 ± 0.02876 | 0.24821 ± 0.01351 | -0.21368 ± 0.04275 |
| 3:1 cutoff | 0.23764 ± 0.02937 | 0.23605 ± 0.02600 | -0.00158 ± 0.02332 | 0.23979 ± 0.00617 | +0.00216 ± 0.03369 |
| 45% target precision | 0.42002 ± 0.00964 | 0.36289 ± 0.01224 | -0.05713 ± 0.01111 | 0.25555 ± 0.00542 | -0.16447 ± 0.00927 |
| 45% target recall | 0.45173 ± 0.00893 | 0.45854 ± 0.01559 | +0.00681 ± 0.01709 | 0.45174 ± 0.01114 | +0.00001 ± 0.01549 |
| 45% target cutoff | 0.24338 ± 0.01148 | 0.20690 ± 0.00347 | -0.03648 ± 0.01084 | 0.16867 ± 0.00235 | -0.07471 ± 0.01146 |

| Seed | A AP | B AP | B − A | C AP | C − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.38276 | 0.34718 | -0.03558 | 0.25160 | -0.13115 |
| 23 | 0.40651 | 0.36379 | -0.04272 | 0.25952 | -0.14698 |
| 42 | 0.39139 | 0.36602 | -0.02537 | 0.26694 | -0.12445 |
| 71 | 0.38542 | 0.34579 | -0.03963 | 0.24071 | -0.14471 |
| 97 | 0.40944 | 0.36434 | -0.04509 | 0.26298 | -0.14646 |

Both ablations lowered AP on every seed. The paired results quantify
reliance on these inputs under resplitting within this dataset.

### Age and income bands on validation

Each row uses the same members across models. Within a model all bands
use its global 3:1 validation cutoff. Entries give AP, recall, mean predicted
probability of default (PD) and Brier. Comparing mean PD with observed
prevalence assesses calibration in the large for the band. A dash indicates
an undefined metric. D duplicates C.

| Band | Rows | Positives | Prevalence | A · AP / R / PD / Brier | B · AP / R / PD / Brier | C · AP / R / PD / Brier |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Age <40 | 6,421 | 640 | 9.97% | 0.412 / 53.6% / 10.42% / 0.0718 | 0.372 / 38.6% / 10.41% / 0.0748 | 0.298 / 28.0% / 10.59% / 0.0800 |
| Age 40–59 | 13,726 | 1,047 | 7.63% | 0.434 / 48.2% / 7.49% / 0.0544 | 0.383 / 34.7% / 7.47% / 0.0572 | 0.283 / 21.7% / 7.46% / 0.0623 |
| Age 60+ | 9,837 | 315 | 3.20% | 0.330 / 35.6% / 3.05% / 0.0252 | 0.299 / 23.5% / 3.08% / 0.0261 | 0.172 / 7.3% / 3.07% / 0.0287 |
| Age missing | 0 | 0 | — | — / — / — / — | — / — / — / — | — / — / — / — |
| Income 0 | 329 | 16 | 4.86% | 0.381 / 25.0% / 3.74% / 0.0380 | 0.260 / 12.5% / 3.38% / 0.0421 | 0.166 / 6.2% / 3.32% / 0.0449 |
| Income (0,3000] | 4,769 | 428 | 8.97% | 0.384 / 49.8% / 9.11% / 0.0666 | 0.348 / 36.0% / 9.20% / 0.0693 | 0.274 / 25.5% / 9.33% / 0.0738 |
| Income (3000,7500] | 11,850 | 879 | 7.42% | 0.445 / 50.7% / 7.48% / 0.0524 | 0.392 / 36.1% / 7.42% / 0.0551 | 0.291 / 22.1% / 7.42% / 0.0602 |
| Income >7500 | 7,135 | 363 | 5.09% | 0.342 / 31.4% / 4.61% / 0.0401 | 0.296 / 20.1% / 4.69% / 0.0417 | 0.205 / 10.2% / 4.66% / 0.0446 |
| Income missing | 5,901 | 316 | 5.36% | 0.436 / 57.9% / 5.66% / 0.0373 | 0.405 / 43.7% / 5.65% / 0.0385 | 0.293 / 27.8% / 5.72% / 0.0428 |

Age and income bands differ in event prevalence, which affects both AP
and Brier. The zero-income band has only 16 positive rows, so its recall
can change sharply with a handful of cases. The analysis is descriptive,
with separate rather than intersectional bands, and does not establish
fairness or legal compliance.

**Next evidence needed.** Obtain source snapshots, event dates and
reporting timestamps. Rebuild the predictors as known at each decision
and keep them separate from a fully matured outcome window. Compare the
locked full and ablated configurations on a fresh borrower-grouped temporal
cohort before drawing conclusions about leakage or changing the policy.

## 11. Financial proxy robustness and temporal validation design

### Financial proxy ablation

The configurations use the same normalized source data, seed-42 original
training and validation partitions, and three stratified profile-group folds
as §10. The full model's estimator settings and training seed are fixed
across configurations. Its refit reproduces the saved validation probabilities.
Only training and validation rows are scored.

| Configuration | Inputs | Contrast |
| --- | ---: | --- |
| A · All current features | 15 | Reference |
| B · Financial and demographic only | 10 | Removes the three delinquency counts and both count aggregates |
| C · Without utilization and debt ratio | 7 | Keeps B's demographic inputs and account counts, removing revolving utilization, debt ratio and derived estimated monthly debt |
| D · Without the identified delinquency proxies | 4 | Also removes open credit lines, real-estate loans and their derived nonmortgage-line count, leaving age, monthly income, dependents and income per household member |

Utilization and debt ratio may reflect financial distress, and account
counts or statuses may reflect lender actions after a delinquency. D treats
these as candidate proxies based on their definitions and source ambiguity.
This is a defined sensitivity analysis. The four retained features can
also correlate with delinquency or reflect later updates. Each contrast
removes a group and its derived descendants; it cannot measure the
individual or causal contribution of each field.

```bash
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 python scripts/investigate_financial_features.py
```

[Machine-readable results and exact estimator inputs](../reports/model-improvement/financial.json)

| Set | Mean CV AP | Validation AP | ROC-AUC | KS | Brier | 3:1 cutoff | 3:1 precision / recall | 45% recall cutoff | Precision at recall target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| A | 0.40125 | 0.40970 | 0.86716 | 0.58187 | 0.04858 | 0.24029 | 42.82% / 47.95% | 0.25932 | 44.56% |
| B | 0.25691 | 0.26993 | 0.80867 | 0.48854 | 0.05505 | 0.25723 | 36.20% / 21.43% | 0.17292 | 25.74% |
| C | 0.14437 | 0.14622 | 0.69073 | 0.26926 | 0.06012 | 0.25516 | 31.31% / 4.65% | 0.09198 | 13.32% |
| D | 0.11722 | 0.11469 | 0.65940 | 0.23359 | 0.06108 | 0.25268 | 50.00% / 0.50% | 0.09070 | 11.05% |

On validation, removing direct delinquency features reduced AP by
13.98 percentage points. Removing utilization, debt ratio and derived
monthly debt reduced it by a further 12.37 points. Removing account counts
and their derivative reduced it by another 3.15 points. The association
with performance does not verify when any field became available.

Both cutoff rules use validation predictions. The reported operating
metrics are descriptive on that same partition. The validation
constant-score AP baseline is its event prevalence, 6.677%.

### Production point-in-time contract

Use two tables. An application can have repeated borrowers and multiple
feature rows. `application_id` is the join key in the materialized snapshot.
Source observations used in the as-of join need stable subject keys and
immutable versions. Store timezone-aware timestamps in UTC, with the
source time and precision recorded when they affect ordering.

| Table | Field | Contract |
| --- | --- | --- |
| Applications | `application_id` | Unique application key |
| Applications | `borrower_id` | Stable, pseudonymized entity key across all applications, with documented identity resolution |
| Applications | `application_timestamp` | Decision-time feature cutoff. For an application-time model, the time the application was received. |
| Applications | `target_observation_window_start` | Inclusive start, at or after application time, defined by the product outcome rule |
| Applications | `target_observation_window_end` | Exclusive end, using the versioned performance horizon |
| Applications | `target_maturity_timestamp` | Earliest time the entire window is verifiably complete, including reporting and reconciliation lag |
| Applications | `target` | Final binary label with its definition version. Keep censored or unresolved applications out of labeled evaluation. |
| Feature snapshot | `application_id`, `feature_name` | One value per approved feature and application, using a versioned registry |
| Feature snapshot | `feature_observation_timestamp` | Time the recorded value describes. For a window aggregate it must cover the latest included observation or window end. |
| Feature snapshot | `feature_availability_timestamp` | Earliest time this specific version was visible to the scoring system. Required to detect late reporting and backfill. |
| Feature snapshot | `feature_source` | Source system and traceable record or snapshot version, with lineage for derived values |
| Feature snapshot | `feature_value` | Typed value and documented units per feature. An explicit null represents missingness known at the cutoff. |

Apply a backward as-of join to each application over its eligible entity
and source records. Select the most recent eligible observation version
using deterministic source ordering. Require
`feature_observation_timestamp <= feature_availability_timestamp < application_timestamp`.
Records observed historically but first published, corrected or backfilled
after the cutoff are ineligible. Preserve original versions so later
corrections cannot silently alter historical features. Recompute derived
values using only eligible inputs and record their lineage. Derived
availability must account for the latest input and any materialization lag.
If a feature was missing, reconstruct that state from the contemporaneous
source or request log and preserve the null under the product's scoring
contract. Reject unresolved timestamp ordering. Same-time records require
reliable ordering evidence before changing the strict cutoff rule.

Keep outcome generation separate from the feature join. Audit the feature
registry for outcome and post-decision fields, fit transformations and
imputers on training data, and freeze the preprocessing, sources and
registry versions. Persist the application IDs, data freeze timestamps and
exclusion counts needed to reproduce a snapshot. The reference code
validates a materialized numeric snapshot and its approved feature names.
It assumes upstream joins, coverage and timestamps have been verified.
[scripts/temporal_validation.py](../scripts/temporal_validation.py)

### Chronological train, validation and test

1. Set three disjoint, ordered, half-open application-time windows and a
   final dataset freeze. Choose dates in advance using the target horizon,
   reporting lag and expected event counts. For a two-year target, keeping
   all applications through a partition's last day can require about two
   years plus the source's completeness lag before the next window. Set an
   explicit gap or purge late applications whose labels would cross the
   next model or policy decision boundary. A gap without maturity checks
   cannot guarantee complete labels.
2. Require `application <= target start < target end <= maturity`.
   Train targets must be mature by validation start. Validation targets
   must be mature by test start, when model selection, calibration and
   policy selection are locked. Test targets must be mature by the final
   freeze. Do not retain early positives from immature windows while
   excluding immature negatives.
3. Assign a borrower to its earliest eligible partition. Keep its
   eligible applications in that partition and exclude all of its later
   applications from subsequent partitions. Keep applications outside the
   chosen windows excluded. Audit counts and event rates by partition and
   exclusion reason, and flag changes in the repeat-applicant population.
4. Materialize and validate each retained application's point-in-time
   snapshot. Fit model and preprocessing in training only, using
   borrower-disjoint chronological development folds if tuning. Use
   validation for selection, calibration or thresholds with a documented
   protocol. Lock model and policy before one test evaluation. Report date
   coverage, feature availability, cohort prevalence, calibration,
   discrimination and operational error counts.

The reference splitter implements the window, maturity and borrower
checks and records exclusion reasons. Tests use synthetic timestamps to
exercise late reporting and backfill, cutoff boundaries, approval of
feature names, duplicate applications and borrower isolation. No
application dates, borrower IDs, or source-availability dates were
created for Give Me Some Credit.

### Remaining limitations

The financial ablations measure ranking changes in the same internal
dataset and keep the original profile-hash group assignments. Borrower
identity, decision chronology, data availability and outcome completeness
remain unverified. A model using only financial and demographic features
can still contain post-decision information. A production evaluation needs
verified source clocks, versioned snapshots, mature labels, and sufficient
events after borrower and maturity exclusions. Selection into the observed
outcome population and drift across vintages can also change the measured
performance.
