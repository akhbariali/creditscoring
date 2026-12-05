# Give Me Some Credit data contract

Source: https://www.kaggle.com/c/GiveMeSomeCredit (download subject to Kaggle terms).
One row represents a borrower at an assumed observation point. The competition
provides no reliable application dates, protected-group coverage, or loan pricing.
Predictors are assumed available then; this cannot establish point-in-time validity
for a deployment. The future performance window is two years. No chronological
split or vintage performance claim is possible with these files.

| Field | Type | Meaning and handling |
| --- | --- | --- |
| SeriousDlqin2yrs | binary | Experienced 90 days past due delinquency or worse in the following two years; 1 is the adverse event. Required for training, excluded from inputs. |
| RevolvingUtilizationOfUnsecuredLines | nonnegative real | Balances divided by credit limits for revolving credit excluding real estate/installment loans. Values above 1 are possible. |
| age | integer, 1–120 | Borrower age in years. Zero is treated as an implausible missing-age sentinel; use must be reviewed for legal restrictions. |
| NumberOfTime30-59DaysPastDueNotWorse | nonnegative integer | Number of 30–59 day late events in the previous two years. |
| DebtRatio | nonnegative real | Monthly debt payments, alimony and living costs divided by monthly gross income. Extreme ratios may reflect income definition issues. |
| MonthlyIncome | nonnegative real | Monthly income; missing values allowed, not silently interpreted as zero. |
| NumberOfOpenCreditLinesAndLoans | nonnegative integer | Open installment loans and revolving lines. |
| NumberOfTimes90DaysLate | nonnegative integer | Number of 90+ day late events. The source spreadsheet does not specify a lookback or cutoff for this field. |
| NumberRealEstateLoansOrLines | nonnegative integer | Mortgage and real estate loans, including home equity lines. |
| NumberOfTime60-89DaysPastDueNotWorse | nonnegative integer | Number of 60–89 day late events in the previous two years. |
| NumberOfDependents | nonnegative integer | Dependents excluding borrower. Missing values allowed. |
| unnamed CSV index / id / Id | identifier | Ignored by modeling; never a predictor. |

All ten input columns must exist. Missing numeric cells are allowed and reported;
infinities, negatives, fractional counts, nonnumeric strings and unknown columns
are rejected. Delinquency counts of 96/98 are treated as suspected sentinel values
and replaced by missing values (an explicit assumption, not a confirmed meaning).
Reports show missingness after this normalization and raw numeric quantiles before
winsorization. Measured missingness and the real-data audit are in [RUN_RESULTS.md](RUN_RESULTS.md).

Train/validation/test use approximately 60/20/20 and seed 42 by default.
Identical normalized feature profiles (excluding identifier and target) are grouped
by pandas row hash and kept in one partition, even if labels conflict. Group-level
any-event labels are stratified; row counts/prevalence are therefore approximate.
This protects against exact-profile duplication, not unknown entity/time overlap.
Calibration also keeps profile groups together inside its three training folds.
Split before fitting: training-only 99th-percentile upper caps, then training-only
median imputation. Entirely missing training features use zero. Caps are a simple
educational outlier policy, not a claim that extreme borrowers are erroneous.
Validation/test outliers never alter caps or medians. Age and dependents remain
inputs for education; this does not authorize their use in regulated lending.

Artifacts use preprocessing contract version 1 with ordered feature names,
caps, medians and the quantile setting in adjacent JSON. Joblib files contain
executable Python objects: load only your own trusted artifacts.
