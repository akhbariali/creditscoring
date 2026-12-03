# Codex handoff

Repository: [akhbariali/creditscoring](https://github.com/akhbariali/creditscoring), branch `main`.
The Phase 1 implementation landed in commit `152a57e`. This is a portfolio
project using Give Me Some Credit and a separate LendingClub ingestion adapter.

## What is implemented

- The original Python path covers preprocessing, profile-group splitting,
  WOE/IV, baseline and boosted models, optional calibration, scorecards,
  and FastAPI health, single and batch prediction. SQLite remains available.
- The serving artifact is the revised histogram gradient booster
  `eff28c346a6d9fd1`. CatBoost is an optional challenger. FastAPI contracts
  were preserved throughout the research and Phase 1 work.
- Research scripts reproduce audits, grouped CV, imbalance and calibration
  comparisons, threshold analysis, repeated-seed stability, delinquency and
  financial proxy ablations, and age/income subgroup results.
- Phase 1 adds CSV/JSON/XML readers, column mapping, dataset-aware validation,
  aggregate quality reports, a transactional PostgreSQL loader, migration
  checksums, Docker Compose, and seven default, vintage and quality views.
  The LendingClub adapter uses an explicit feature allowlist. It stores genuine
  funding months and source statuses and leaves unknown application dates and
  maturity or binary outcome fields null.

## Verified results

- All 150,000 labeled Give Me Some Credit rows passed ingestion validation,
  with 10,026 positives and 29,731 missing income values.
- The bounded LendingClub sample and source dictionary were inspected.
  All 25 sampled rows validated. Their snapshot statuses cannot determine
  fixed-horizon outcomes.
- The full suite passed 51 tests with real PostgreSQL integration enabled.
  CLI migration, load and analytics passed on synthetic fixtures. The existing
  serving artifact passed FastAPI smoke checks.
- Historical test revised model AP was 0.3985 and ROC-AUC 0.8614. At
  the 3:1 cost cutoff precision was 41.97% and recall 47.43%.
  Across five internal splits mean AP was 0.3951 for the revised model and
  0.3947 for CatBoost. The old test has been inspected previously.
- Validation AP was 0.4097 with all features, 0.3653 without the 90+ day count,
  0.2699 without direct delinquency features, 0.1462 after additionally removing
  utilization/debt-ratio measures, and 0.1147 after also removing account counts.
  These experiments established predictive reliance. Feature timing remains
  unverified.

## How to resume

1. Read the [English README](../README.md), [research report](MODEL_IMPROVEMENT_REPORT.md)
   and [LendingClub investigation](LENDINGCLUB.md). Aggregate evidence and plot
   files live in [reports](../reports/).
2. Download the original Kaggle CSV locally. Use the README to install the
   extras, start PostgreSQL, run migrations, and validate or ingest the data.
   Set `CREDIT_SCORING_POSTGRES_TEST_DSN` for the PostgreSQL tests.
3. Reproduce the serving artifact using the seed-42 training command in the
   README. To preserve any existing local artifact, train into a separate
   output directory first. Saved joblib binaries, raw and processed datasets,
   row-level predictions, and local credentials are excluded from Git.
4. Before proposing deployment changes, obtain decision-time feature versions
   and reporting timestamps, confirmed borrower identities, and mature
   outcomes for a fresh chronological cohort. The research report and
   `scripts/temporal_validation.py` document the intended split and
   point-in-time contract. Kaggle dates and borrower identities are unknown.


## Phase 1 hardening follow-up

The checkout at `abcac56` had no raw Kaggle data or serving artifact. Historical
verification above is prior-run evidence, not automatically a result in a new
environment. See [the hardening report](../PHASE_1_HARDENING_REPORT.md) before
resuming: it records new migrations, CI, feature provenance, ingestion memory
changes and actual checks. Preserve models/current if supplied later; hardening
does not retrain the default artifact or alter its serving contract.


## Phase 2 follow-up

`credit_scoring.temporal` now owns the reusable temporal checks; the original
`scripts/temporal_validation.py` remains a compatibility import. The new
`build-temporal-dataset` command consumes explicit finalized application labels
and versioned borrower feature histories and exports isolated chronological
cohorts. Start with [the input contracts](TEMPORAL_DATASETS.md) and
[Phase 2 results](PHASE_2_IMPLEMENTATION_REPORT.md). Sample dates/identities/labels
under `data/samples/temporal` are entirely synthetic. They do not fill missing
Kaggle or LendingClub provenance. No source-specific label generator or real
point-in-time validation is complete yet.


## LendingClub full-source audit — 2026-12-03

The complete LoanStats3a/3b/3c/3d archives at mirror commit
`66a86bb5ddbe6d698fbe4b0180b1475b591a632c` were verified against their Git blobs
and audited: 756,878 canonical valid rows, zero errors and zero inferred binary
targets. Raw ZIPs/dictionary remain ignored under data/raw. Review
[LENDINGCLUB_SOURCE_AUDIT.md](LENDINGCLUB_SOURCE_AUDIT.md) and its aggregate JSON
before proposing targets. The 2,749-row policy section in 3a must not be hidden
by filtering policy_code=1. These snapshots still lack the clocks/history needed
for the Phase 2 temporal builder. Tests now pass 92 with one optional research skip.


## Full regression and source follow-up — 2026-12-03

All research extras are now installed and the previously optional investigation
check runs. See [current completion status](COMPLETION_STATUS.md) and
[full verification environment](FULL_VERIFICATION_ENVIRONMENT.txt) rather than
treating earlier skipped-test counts as current. CI requires the research suite
as well as PostgreSQL. [Publisher source options](TEMPORAL_SOURCE_OPTIONS.md)
record the remaining evidence/account prerequisites. The original model binary
was not present in the checkout or the inspected project ZIP.

## Population monitoring increment

The owner-approved foundation PR #1 was merged. `credit_scoring.monitoring` and
`monitor-fit`/`monitor` now provide reference-only numeric/categorical profiles,
PSI contributions, missingness and supplied-PD risk summaries using existing policy
and score scaling. Profiles pin semantic schema/model versions and use new-file-only
outputs with input/profile hashes. [MONITORING.md](MONITORING.md) contains exact
contracts, examples and limitations; [the implementation report](MONITORING_IMPLEMENTATION_REPORT.md)
records verification. The original source-data/serving-artifact gates remain.
