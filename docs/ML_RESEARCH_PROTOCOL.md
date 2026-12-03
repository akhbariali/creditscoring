# Paired GBDT research protocol (2026-12-03)

This research leaves the serving API, original model, policy defaults and original
60/20/20 profile-group split unchanged. New artifacts are private research outputs.
The historical test has been inspected previously: **reused test, not an independent confirmation**.

## Data identity and recovery

The labeled CSV was absent when this work resumed. A full public
[mirror](https://github.com/wang-weishuai/GiveMeSomeCredit/blob/main/cs-training.csv)
was recovered locally and matched **both** recorded SHA-256 values, including row
order. The file has 150,000 rows and 10,026 positives. Raw SHA-256:
`1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac`.
Normalized SHA-256:
`bed68f76d5ef8ffca62bbe6931f1a73699cec58e40bfb64c3ba7e381c9d4bcd9`.
Use the original Kaggle download under its terms. A mirror is not an independent
source of labels. The OpenML alternative had different row order and was not used;
Empulse's loader filters rows and was not used for this benchmark. `cs-test.csv`
is never used for evaluation. Raw records and row-level predictions stay ignored.

## AUC-first selection before test access

1. Run existing `prepare_data(seed=42)` without altering its partitions. Combine
   the original training and validation rows in ascending original row order.
2. Use five shuffled `StratifiedGroupKFold` folds with seed 42. Groups are pandas
   hashes of the normalized ten-feature profile, excluding the label. Assert
   disjoint groups in each fold. These are profile groups, not verified people.
3. Refit the exact existing HGB configuration once per fold. Search LightGBM,
   XGBoost and CatBoost separately with seeded sequential Optuna TPE, **12 trials
   per family**, maximum 600 iterations, 40-round early stopping. The early-stop
   set is the first inner five-fold grouped split of outer-training rows. Refit
   all outer-training rows at the chosen iteration count. All fitted preprocessing
   is inside training folds. No resampling or class weights.
4. Maximize arithmetic mean fold ROC-AUC; break exact ties by mean KS. Save every trial's aggregate fold results
   publicly and its OOF vector privately. Fixed HGB features are reused; the
   previously exhausted feature/HGB/RF/WOE blend grids are not repeated.
5. Search nonnegative GBDT mixture weights in increments of 0.1, summing to one,
   over the baseline and each family's best trial. Singles are included. Accept
   only **unrounded mean paired AUC gain >=0.002, wins on >=4 of5 folds, and
   nondecreasing mean KS, recall at 95% specificity and precision at 95% specificity**.
   If none qualifies, retain the baseline. Optional stacking is omitted.
6. Compare uncalibrated, sigmoid-on-logit and isotonic PDs. Within each outer
   training fold generate inner three-fold OOF predictions to fit the calibrator;
   apply it only to that outer assessment fold. Do not fit a calibrator on global
   OOF scores and call the resulting in-sample fit validation. If no challenger
   qualifies, keep the baseline uncalibrated. For qualifying challengers, choose
   lowest mean Brier among AUC/KS/fixed-specificity-gated methods without mean AUC loss.
7. Select thresholds from development OOF only. Freeze model/weights, calibration,
   economics, legacy 3:1 cost cutoff and requested specificity and recall cutoffs in the final
   manifest before loading sealed test records. Final refit uses all development
   rows, with median selected outer-fold iteration counts. This differs from
   historical 90,019-row training; compare algorithms via paired CV, not by
   subtracting historical test metrics from this new refit's metrics.
8. Score the final chosen model on the reused test **once**. Reuse that frozen
   vector for metrics, plots and 1,000 grouped bootstrap resamples. A private
   access sentinel refuses reruns. Bootstrap intervals condition on this model
   and fixed thresholds; they do not measure training/tuning uncertainty.


The first ten Optuna startup trials are seeded random draws, independent of the
objective. Their exact configurations, development frames and fold arrays are
verified against private caches from the preceding AP investigation, then reused.
The last two TPE draws per family depend on AUC and are fitted anew. This is a
12-trial AUC study, not a claim that AP-selected trials are an AUC study. The
preceding AP-only selection was stopped before opening the test and is superseded.
All trial metrics are recomputed from saved OOF probabilities under this protocol.
For consistent cached configurations, early stopping retains LightGBM's
AP/logloss metrics, XGBoost aucpr and CatBoost PRAUC; **outer selection optimizes
AUC**. This bounded search is not an exhaustive AUC-optimal early-stopping search.
The scorecard's fixed configuration/folds are objective-independent and reused.

At fixed specificity, fold assessment ROC curves supply comparable descriptive
operating metrics; ties may make the requested rate unattainable exactly.
Deployment cutoffs come only from pooled development OOF and are frozen before
test access. Therefore final achieved specificity need not equal its OOF target.
A missing cutoff denotes the reject-none operating point, never a nonfinite JSON
value. Fixed-specificity metrics, including safeguards, use natural prevalence.

Hyperparameters and mixture weights are selected using these same development
folds. Reported CV estimates are conditional selection estimates, **not** unbiased
nested hyperparameter-validation or independent external confirmation. Calibration
has nested fitting, but the model search itself is not a nested search. CV std
uses sample standard deviation (`ddof=1`); bootstrap intervals are percentile 95%.

## Precision, specificity and economics

Bad-class precision is `TP/(TP+FP)`. Specificity is `TN/(TN+FP)` and recall is
`TP/(TP+FN)`. A rare positive class can yield modest precision alongside high
specificity. The historical matrix `[[26677,1315],[1054,951]]` means 1,315 of
27,992 good borrowers were flagged (4.70%), not half the good borrowers. Its
precision is 41.97% because defaults are only 6.684% of the population. Higher
cutoffs trade recall for precision; a 70% precision target does not imply useful
coverage or a guaranteed result. The OOF-selected 70% cutoff is also frozen
before test; its support and achieved recall must be shown.

Compare every final candidate at fixed specificity 90/95/97/99%, with fold std
for recall, precision and achieved specificity; report AUC, Gini and KS first.
Use a common economic cutoff for cost-based candidate comparisons. Also report
precision/specificity at OOF-target recall 30/40/47/55/65/75%, decile lift,
cumulative gain, KS, Gini and cost-ratio sensitivity. Equal PDs stay together at
thresholds. Deciles use stable label-blind input-order tie breaking and may split
equal PDs. OOF threshold metrics describe selection data; they are not independent
validation estimates.

[Empulse's documented assumptions](https://empulse.readthedocs.io/en/stable/guide/datasets/give_me_some_credit.html)
are annual interest 4.79%, annual funding 2.94%, term 24 months, LGD 75%, maximum
line 25,000 and loan/monthly-income ratio 3. We use these economic assumptions,
**not its filtered dataset or label-dependent replacement-loan cost matrix**.
For a declared illustrative exposure E=10,000, simple net return is
`r=(0.0479-0.0294)*24/12=0.037`, and illustrative approval profit is
`E*((1-PD)*r-PD*LGD)`. Break-even PD is `r/(r+LGD)` (about 4.70%).
Exposure scales profit but cancels from this constant-exposure cutoff. No actual
loan amount is inferred. Capital, amortization, servicing, prepayment, recovery
timing and selection effects are omitted. This is a sensitivity scenario, not
actual lender economics. A declared +/-20% margin around break-even suggests
APPROVE/REVIEW/REJECT cutoffs; the margin is configurable in research assumptions,
not an optimized operational policy. The API's existing defaults remain intact.

## Interpretable option

Train ten initial quantile bins inside each training fold, with a separate missing
bin. Pool adjacent violating event rates for increasing utilization/delinquency
risk and decreasing age risk (an explicit exploratory assumption). Discrete or
zero-heavy variables can have fewer than ten effective bins. WOE uses additive
0.5 smoothing and logistic regression uses fixed settings. Fit independent
optbinning quantile/monotonic models inside the same folds; compare IV and AUC
without asserting equality for different bins/smoothing. Fit the final explanatory
scorecard on development only and export the PDO-scaled points/bin table. It is
not blended or scored on the final test.

Optional logistic stacking and SHAP API reason codes are deferred. The current
explanation schema describes additive logistic log odds; probability/SHAP reason
codes cannot be inserted into it with the same meaning. The API is preserved.

## Reproduction

```bash
python -m pip install -e '.[dev,api,analytics,optimization]'
python scripts/search_credit_gbdt.py --trials 12
python scripts/research_credit_scorecard.py
python scripts/finalize_credit_research.py select
python scripts/finalize_credit_research.py calibrate
# Inspect frozen-final-auc-20261203.json before the only final test evaluation.
python scripts/finalize_credit_research.py test --artifact models/research-auc-20261203
python scripts/summarize_credit_research.py
python -m pytest -q -rs
```

On this macOS installation the wheel-provided OpenMP runtime is selected with
`DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs"`;
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` controls native CPU contention. Native
boosters use three threads. Exact package versions are in the protocol report.
Use the original environment for numerical reproduction; different library
versions can change folds or training results. Existing immutable selection/test
outputs are deliberately not overwritten. Use fresh private/output/artifact
paths to launch a genuinely new experiment; do not casually repeat test scoring.

The observed baseline differs slightly from the supplied historical CV summary.
No folds or settings were adjusted to force that historical number. Paired
comparisons use this run's measured baseline on the exact same folds.

## Public references

[LightGBM/XGBoost example](https://github.com/Seungukeeee/GiveMeSomeCredit) and
[CatBoost/stacking example](https://github.com/gcarpenedo/Give-Me-Some-Credit)
were revisited as family references. Their splits, preprocessing and reporting
are not established as identical here. An external 0.90 AUC or 70% precision claim
is not a target or directly comparable evidence without matching cohorts,
labels, grouping, thresholds, leakage controls and metric definitions. No claim
of a universal performance ceiling is made.
