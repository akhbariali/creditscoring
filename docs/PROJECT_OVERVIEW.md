# Project status — v0.2.1

The foundation has been extended through the seven phases in CODEX_INSTRUCTIONS.md.
The full workflow has run on the user-provided Give Me Some Credit archive.
The test suite includes synthetic-fixture tests and optional PostgreSQL integration tests.
Historical runs produced local trained artifacts; a fresh checkout does not include them.
Aggregate metrics and limitations are in [RUN_RESULTS.md](RUN_RESULTS.md).
Production readiness is not claimed.

| Phase | Implemented | Evidence |
| --- | --- | --- |
| 1. Dataset/preprocessing | Full dictionary, target horizon, schema/types, missingness/quantiles, sentinel policy, train-only caps/medians, seeded stratified profile-group splits, artifacts | DATA_DICTIONARY.md; test_preprocessing.py |
| 2. SQL analytics | Raw + curated applicants, versioned features/predictions, foreign keys, default rates, age bands, missing-income segments, latest-prediction deciles | storage/analytics.sql; sql/analysis.sql; test_analytics.py |
| 3. WOE/IV | Numeric quantile/categorical bins, missing/unseen values, smoothing, fixed mappings and IV | MODELING.md; test_woe.py |
| 4. Models/PD | Histogram gradient boosting, WOE logistic and random forest, discrimination/calibration metrics/plots, validation costs, optional train-group-CV sigmoid calibration, versioned checked artifacts | test_modeling.py |
| 5. Score/policy | Good:bad odds/PDO scaling, explicit score direction, configurable three-outcome policy, additive underlying-logit explanations | scorecard.py; test_scorecard.py |
| 6. API | Health, single and bounded batch, strict requests/responses, unavailable-artifact behavior | api.py; test_api.py |
| 7. Quality/docs | Setup, runnable CLI workflow, data dictionary/model card/limitations, end-to-end CLI checks, CI | README.md; tests/; .github/workflows/tests.yml |

Default rate means an observed adverse-event proportion; PD means a model estimate
of that event. A prediction is not automatically a justified lending decision.
Give Me Some Credit lacks dates for vintage analysis. PostgreSQL supports
vintages when dates exist. The LendingClub adapter records genuine funding
months and source statuses, with binary outcomes left unset. Dataset-aware
ingestion, reusable PostgreSQL views and local setup are described in the
[README](../README.md#postgresql-analytics-and-data-validation).
Real-data training, unlabeled-file scoring, SQL reports and actual-artifact API
verification were reported in the earlier environment. Fairness/stability validation, public deployment,
license selection and GitHub push authentication remain outstanding.


The current roadmap calls the ingestion/PostgreSQL foundation **Phase 1** and
point-in-time construction **Phase 2**. These names differ from the original
seven implementation phases above. See [Phase 1 hardening](../PHASE_1_HARDENING_REPORT.md)
for current verification and remaining limitations. No temporal ML validity is
established by storing feature-level provenance alone.


Phase 2 now includes an explicit temporal source contract, version-aware backward
reconstruction and a private cohort-export CLI. [Temporal dataset guide](TEMPORAL_DATASETS.md)
and [implementation evidence](PHASE_2_IMPLEMENTATION_REPORT.md) distinguish this
engineering foundation from the still-unverified real-source label/timing contracts.
No additional model families or serving changes were introduced.

Descriptive population monitoring now adds frozen-reference numeric/categorical
PSI, missingness/unseen-category counts, supplied-PD risk segmentation and versioned
aggregate CLI reports. [Monitoring guide](MONITORING.md) documents the smoothing,
reference-only binning, identity checks and interpretation limits. No alert,
automatic retraining, observed-default or calibration claim is introduced.
