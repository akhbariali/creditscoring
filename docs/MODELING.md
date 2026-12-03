# Modeling conventions

WOE is ln(distribution of goods / distribution of bads): target 0 is good,
1 is bad. IV sums (distribution_good − distribution_bad) × WOE. Each bin
receives additive smoothing 0.5 in both classes, including a dedicated missing
bin. Numeric cut points are unique training quantiles, with open-ended tails;
constant features use one bin. Minimum-valued cuts are retained for zero-heavy
features; maximum-valued cuts are removed to avoid empty tails. Categories use observed training categories,
with WOE zero for unseen categories. Missing values use the fitted missing bin.
Numeric/categorical support is in WOETransformer; the initial dataset is numeric.

No monotonicity constraint is imposed. Review bin reports and stability before
interpreting IV; high IV can indicate leakage. No automatic IV selection or
resampling is applied. These transformations must never fit on held-out labels.

# Models, PD evaluation and thresholds

Histogram gradient boosting is the default serving model. WOE logistic regression
is selectable and provides a baseline alongside the random forest. All models fit
only training rows. No class weighting/resampling is used so that natural event prevalence is
preserved. Validation compares ROC-AUC, average precision (reported as PR-AUC),
precision, recall, confusion matrix [[TN, FP], [FN, TP]], KS=max(TPR−FPR), Brier,
log loss and 10 equal-width-bin expected calibration error (ECE).

Boosting retains missing values and untrimmed numeric features. It adds total
and maximum observed delinquency counts, estimated monthly debt from debt ratio
and positive income, income divided by dependents plus one, and open credit lines
minus real estate lines. Total delinquency requires all three counts. A feature
missing throughout fitting is fixed at zero so it contributes no splits.
The logistic and random forest paths use the fitted caps and medians.
The optional CatBoost family uses the same derived inputs as the default model.

With --calibrate, three stratified group folds of training data produce out-of-fold
predictions for a sigmoid
calibrator, keeping identical normalized feature profiles together and refitting
all preprocessing and any WOE inside each fold. ensemble=False
refits the selected pipeline on all training data. Retain the calibrated
candidate only if validation Brier improves. The training procedure does not use test labels for
calibration, bins, medians, candidate decisions or threshold selection. The
historical test split has nevertheless been inspected in prior research and
cannot serve as an untouched independent confirmation cohort. Validation
reuse can still overfit; use nested validation for serious model selection.

Threshold analysis minimizes validation mean cost over distinct predicted PDs:
false negatives × false_negative_cost + false positives × false_positive_cost.
The defaults 3 and 1 are illustrative units, configurable at the CLI. This binary
analysis is separate from the three-outcome policy. Final test metrics use the
validation-selected threshold. evaluation.png contains held-out ROC, PR and
calibration plots; evaluation.json contains the measured metrics and quality data.
Measured aggregate Kaggle-data results are in [RUN_RESULTS.md](RUN_RESULTS.md);
row-level data and model artifacts remain ignored.

# Points, policies and explanations

Odds mean good:bad = (1−PD)/PD. Score = base_score + PDO/ln(2) ×
[ln(odds) − ln(base_odds)]. Defaults: 600 points at odds 50:1, PDO 20.
Doubling good:bad odds adds 20 points; higher scores indicate lower risk.
For finite display at PD 0/1 only scoring clips to [1e-12, 1−1e-12]; the
reported PD and policy comparisons use the original probability.

Default illustrative policy: PD <= .10 APPROVE/LOW; PD >= .30 REJECT/HIGH;
otherwise MANUAL_REVIEW/MEDIUM. Policy and score scale are independent of
training and may be configured through JSON. Their values accompany predictions.
These are educational examples, not justified lending cutoffs. Tuning requires
explicit economic costs, review capacity, governance and legal/fairness analysis.

Logistic explanations are intercept plus coefficient × WOE contributions on the underlying
logistic log-odds scale, not causal effects. They sum exactly to that logit.
With calibration they describe the underlying logistic predictor before the sigmoid
calibration step; they are not additive contributions to calibrated PD or points.
Boosted-model predictions return a null explanation.

# Artifact contract

model.joblib contains the fitted pipeline and metadata. Adjacent model.json
contains contract version 1, exact dependency versions, Python major/minor,
feature order, preprocessing version, dataset hash, seed, calibration setting,
model version and artifact SHA-256. Loading checks these before deserialization.
The checksum detects corruption, not malicious modification: joblib can execute
code. Only load artifacts you produced and trust. Recreate exact environments
from metadata; fresh training runs use the declared minimum dependencies.

preprocessing.joblib and preprocessing.json expose caps/medians;
splits.json stores row indices. Keep these private along with predictions and
source data. The version derives from normalized dataset hash, package/dependency versions and run settings;
retraining after code changes requires retaining new artifacts and evaluating them.
