# Instructions for Codex — Credit Scoring System

You are continuing an existing Python repository. Do not replace it with a new architecture or rewrite working foundation code without a concrete reason.

## Mission

Build a complete, modular, testable educational Credit Scoring & Default Risk Prediction system on top of the current foundation.

Primary dataset: Give Me Some Credit (`SeriousDlqin2yrs`), with a documented two-year performance horizon.

## Working rules

1. Read `README.md`, this file, the entire `src/` tree, and tests before coding.
2. Preserve the existing package name `credit_scoring` and `src/` layout.
3. Keep raw ingestion separate from dataset-specific preprocessing and modeling.
4. Implement incrementally. For each phase:
   - explain the design briefly;
   - implement the smallest coherent change;
   - add/update tests;
   - run the full test suite;
   - update documentation and roadmap status.
5. Do not fabricate dataset rows, model metrics, or test results.
6. Do not require the real Kaggle dataset for unit tests. Use small synthetic fixtures for tests.
7. Do not commit downloaded datasets, credentials, local databases, or trained model binaries.
8. Prefer clear, typed, small modules over a monolithic notebook or single Python file.
9. Keep notebooks for exploration and teaching; put reusable production-style logic in `src/`.
10. Do not introduce orchestration frameworks, cloud infrastructure, or unnecessary services.

## Required implementation phases

### Phase 1 — Dataset understanding and reproducible preprocessing

- Add a dataset data dictionary for all fields in Give Me Some Credit.
- Document target definition, observation point, two-year performance window, and assumptions.
- Add a deterministic preprocessing pipeline:
  - schema/type validation;
  - missingness report;
  - missing-value handling with fitted transformers;
  - outlier analysis and documented treatment;
  - train/validation/test split with stratification where appropriate;
  - prevention of target leakage.
- Fit all learned transformations on training data only.
- Save preprocessing artifacts with a reproducible version/metadata contract.
- Add tests for missing values, invalid values, split reproducibility, and leakage prevention.

### Phase 2 — SQL analytical layer

- Extend SQLite schema with appropriate curated applicant, feature, and prediction tables.
- Add SQL scripts and Python repository functions.
- Include queries for overall default rate, default rate by feature bands, cohort/segment analysis, and window-function examples.
- Keep SQL dialect assumptions documented. SQLite is the local default; avoid pretending all dialects are identical.

### Phase 3 — WOE and IV

- Implement binning and WOE/IV in a dedicated `features/` package.
- Handle zero counts with a documented smoothing policy.
- Fit bins and WOE mappings on training data only; apply unchanged mappings to validation/test/inference.
- Provide per-feature IV report and tests for edge cases.
- Document WOE sign convention explicitly and keep it consistent.

### Phase 4 — Machine Learning and PD

- Build a Logistic Regression baseline and at least one tree-based comparison model.
- Compare models using ROC-AUC, PR-AUC, precision, recall, confusion matrix, KS, and calibration metrics/plots.
- Address class imbalance carefully; never resample before splitting.
- Include threshold analysis and explain business trade-offs.
- Calibrate PD when justified and evaluate calibration on held-out data.
- Persist model artifacts with metadata, feature names, and preprocessing version.
- Never claim a model is production-ready based only on a notebook score.

### Phase 5 — Scorecard and decision policy

- Implement a transparent scorecard mapping from model output to points.
- Document score scaling assumptions (base score, base odds, PDO) and score direction.
- Keep policy thresholds separate from model training.
- Provide `APPROVE`, `REJECT`, and `MANUAL_REVIEW` as configurable policy outcomes, not hard-coded universal truths.
- Add explainability output using defensible feature contributions; do not claim causal explanations.

### Phase 6 — FastAPI

- Add request/response Pydantic schemas.
- Implement health, single prediction, and batch prediction endpoints.
- Validate inputs and return PD, score (if available), risk band, model version, and policy recommendation.
- Load model artifacts safely and fail clearly if artifacts are missing.
- Add API tests; do not make real predictions from placeholder or untrained models.

### Phase 7 — Quality and documentation

- Add tests across all layers.
- Add a clear setup guide, dataset acquisition instructions, data dictionary, model card, API examples, and limitations.
- Ensure all commands in README are actually runnable.
- Add CI configuration only after local tests pass.

## Acceptance criteria

The project is complete only when:

- a new developer can install it from README;
- ingestion works for CSV, JSON, and XML;
- preprocessing is reproducible and leakage-safe;
- SQL analysis can calculate default rates and segment-level metrics;
- WOE/IV transformations are train-fitted and tested;
- at least two model families are compared with appropriate metrics;
- PD outputs are evaluated for discrimination and calibration;
- scorecard scaling and decision policy are documented and tested;
- FastAPI endpoints have request validation and automated tests;
- all tests pass without requiring private or downloaded datasets.

## Important domain cautions

This is an educational portfolio project, not a real lending decision engine. Do not imply regulatory compliance, fairness, or production readiness. Discuss data limitations, bias, privacy, explainability, and jurisdiction-specific legal review. Do not use future or post-decision data as predictors.
