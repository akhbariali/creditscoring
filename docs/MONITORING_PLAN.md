# Population monitoring increment

Build on reviewed foundation PR #1 (merged after owner approval). Preserve existing
training, serving, API, scorecard, policy and database contracts.

1. Reuse NumPy/Pandas and existing DecisionPolicy/ScoreScale; add no dependencies.
2. Fit reference-only numeric quantile bins with explicit support-overflow and
   missing bins. Pin low-cardinality categories and aggregate all new categories
   into a separate unseen bin. Preserve constant/all-missing reference behavior.
3. Persist a versioned aggregate reference; apply it unchanged to later populations.
   Report PSI contributions and missingness, with explicit proportion-floor
   smoothing. Add no unvalidated alert or retraining thresholds.
4. Summarize supplied PDs into the existing policy bands/score scale. Require
   explicit schema/model-version agreement and validate row versions if present.
   Do not infer labels, maturity or predictions, and do not claim model performance.
5. Add new-file-only CLI outputs, input/profile checksums, artificial examples,
   meaningful numerical/edge-case tests, English documentation, full local checks
   and remote Python 3.10/3.12 CI on a separate review branch.

This increment is descriptive analytics. Real temporal evaluation and deployment
remain gated on the missing source evidence and original serving artifact.
