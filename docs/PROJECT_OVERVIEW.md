# Project status — v0.2.0

The foundation has been extended through the seven phases in CODEX_INSTRUCTIONS.md.
Code is verified with synthetic test fixtures; actual Kaggle training/evaluation
requires downloading the dataset under its terms. No measured model quality or
production readiness is claimed.

| Phase | Implemented | Evidence |
| --- | --- | --- |
| 1. Dataset/preprocessing | Full dictionary, target horizon, schema/types, missingness/quantiles, sentinel policy, train-only caps/medians, seeded stratified splits, artifacts | DATA_DICTIONARY.md; test_preprocessing.py |
| 2. SQL analytics | Raw + curated applicants, versioned features/predictions, foreign keys, default rates, age bands, missing-income segments, latest-prediction deciles | storage/analytics.sql; sql/analysis.sql; test_analytics.py |
| 3. WOE/IV | Numeric quantile/categorical bins, missing/unseen values, smoothing, fixed mappings and IV | MODELING.md; test_woe.py |
| 4. Models/PD | WOE logistic + forest, discrimination/calibration metrics/plots, validation costs, optional train-CV sigmoid calibration, versioned checked artifacts | test_modeling.py |
| 5. Score/policy | Good:bad odds/PDO scaling, explicit score direction, configurable three-outcome policy, additive underlying-logit explanations | scorecard.py; test_scorecard.py |
| 6. API | Health, single and bounded batch, strict requests/responses, unavailable-artifact behavior | api.py; test_api.py |
| 7. Quality/docs | Setup, runnable CLI workflow, data dictionary/model card/limitations, end-to-end CLI checks, CI | README.md; tests/; .github/workflows/tests.yml |

Default rate means an observed adverse-event proportion; PD means a model estimate
of that event. A prediction is not automatically a justified lending decision.
No dates support vintage/cohort analysis; SQL reports labeled segments instead.
Real-data results, fairness/stability validation, any public deployment and license
selection remain outside the completed local implementation.
