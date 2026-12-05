# Model card: credit-risk benchmark

## Intended use

An educational and portfolio credit-risk pipeline, not a validated lending decision
system. Outputs estimate serious delinquency risk and demonstrate a configurable
scorecard/policy. They do not establish fairness, compliance or production validity.

## Data and target

Give Me Some Credit contains 150,000 labeled observations and ten predictors;
6.684% have `SeriousDlqin2yrs=1` (90+ day serious delinquency or worse within the
following two years). Class 0 is non-event. The unlabeled competition test file
is not an evaluation dataset. See the [data dictionary](DATA_DICTIONARY.md).

Decision timestamps, reliable borrower identity and feature-availability clocks
are unavailable. Profile grouping prevents identical normalized profiles crossing
partitions, but does not prove borrower isolation or point-in-time validity.
Age, income and dependents can encode sensitive or restricted information.

## Model and evaluation

Histogram gradient boosting remains the recommended baseline. Existing tree
preprocessing preserves missing/untrimmed numeric features and adds the documented
delinquency/financial aggregates. No resampling or class weights alter prevalence.
All learned transforms fit training data only. Calibration is evaluated rather
than assumed useful. WOE/logistic is an interpretable alternative.

[AUC-first grouped results and uncertainty](RUN_RESULTS.md) compare LightGBM,
XGBoost, CatBoost and GBDT blends at common specificity. The best blend did not
meet the >=0.002 paired AUC-gain rule, so the baseline stays. Research/weight
selection shares development folds; these estimates are not independent validation.

The final separate HGB refit scored 0.861701 AUC (95% grouped CI
0.852778–0.869993) and 0.570782 KS on the 29,997-row reused test. **Reused test,
not an independent confirmation.** It was trained on 120,003 development rows,
so comparison with historical 90,019-row fits does not isolate algorithm gains.
Bootstrap intervals condition on the chosen model and thresholds. Full CV means,
standard deviations, operating cutoffs and limitations are in the results page.

## Artifacts, policy and explanation

Raw data, saved models, detailed reports and row-level predictions are local and
excluded from Git. A fresh checkout contains no trained serving binary. Reproduce
training into a separate directory; only load trusted joblib files with matching
manifest/environment metadata. See [modeling conventions](MODELING.md).

Default illustrative score scaling is 600 at good:bad odds 50:1, PDO 20; higher
points mean lower predicted risk. The example policy approves PD <=0.10, rejects
PD >=0.30 and otherwise requests manual review. Thresholds are separate from
training and configurable. Profit-based research uses explicit economic assumptions,
not actual lender costs or observed loan exposures. No suggested cutoff is deployed
automatically. Logistic contributions decompose the underlying log odds, not
causality or calibrated PD. Boosted API explanations remain null.

## Limits

Historical sample selection, unverified feature timing, drift, missingness and
sentinel assumptions can invalidate results. LendingClub snapshot statuses are
not fixed-horizon binary labels. Independent validation requires a mature labeled
cohort, genuine availability timestamps and verified borrower identity where
isolation is required. Synthetic temporal examples and monitoring checks verify
engineering behavior, not real-world predictive validity.
