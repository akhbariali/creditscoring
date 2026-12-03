# Phase 2 implementation report

Date: 2026-12-02. Scope: point-in-time engineering foundation, following Phase 1
hardening. Existing uncommitted hardening changes were preserved. No commits,
tags, default retraining, split regeneration or serving-policy changes occurred.

## Implementation

- Moved the reference application/window/snapshot checks into
  `credit_scoring.temporal`. The original research script re-exports them for
  compatibility. Existing temporal-design tests still pass.
- Added explicit finalized-label, feature-specification, source-observation and
  dataset contracts. Required identity, source versions, timezone-aware clocks,
  binary labels, target-definition versions, fixed month horizons and reporting
  lags are validated. Undated or censored source data is not converted into labels.
- Implemented strict backward reconstruction from immutable versions. Source
  corrections are ordered by actual availability, not lexical version IDs. Latest
  eligible versions suppress their predecessors even if a correction changes its
  observation date. Feature definitions and transformation versions are pinned.
- Rejected unresolved ordering and missing evidence instead of making arbitrary
  selections. Explicit known nulls remain distinct from absent feature records.
  Unknown availability disqualifies a borrower-feature history; a known-arrival
  correction with unknown observation time blocks it only after that arrival.
- Added chronological cohort construction with train/validation label maturity and
  availability deadlines, a final test freeze, optional chronological gaps,
  borrower isolation and explicit exclusion reporting. Same-partition repeats are
  allowed; later-partition reuse is excluded. Borrower ownership precedes feature
  coverage checks, conservatively preventing missingness from shifting borrowers.
- Added `build-temporal-dataset` and private versioned JSONL exports. New-directory
  publication never overwrites an existing export; incomplete writes retain a
  marker. Manifests include the contract/freeze, code and input/output checksums,
  lineage, cohort coverage, event counts/rates and exclusions.
- Added a small entirely synthetic runnable example and an English
  [contract and usage guide](TEMPORAL_DATASETS.md).

No new runtime dependencies or database migrations were needed. The Phase 1
PostgreSQL snapshot tables remain unchanged; they are not reinterpreted as a
multi-version borrower event history. This builder consumes explicit source
history files and emits derived cohorts without modifying either persistence path.

## Verification

The starting working tree passed 63 tests with eight skips when the PostgreSQL DSN
was unset. A disposable PostgreSQL 16 instance was then created for full validation.
The final full suite passed **86 tests**, with **one unchanged optional research
test skipped**, including all **seven live PostgreSQL integration tests** and the
CI-required-integration skip guard. No PostgreSQL test was skipped in that run.
The optional test needs imbalanced-learn/XGBoost/LightGBM/CatBoost extras. The
existing Starlette TestClient/httpx deprecation warning remains non-failing.

Focused temporal coverage includes:

- late-arriving/backfilled records and exact decision-time boundaries;
- corrections becoming visible only at later decisions;
- corrected observation dates never resurrecting obsolete source versions;
- opaque version IDs, duplicate versions and ambiguous same-time source records;
- missing/naive clocks, offsets, invalid ordering and nonfinite/boolean values;
- known missing values versus missing source evidence;
- feature-definition and transformation-version changes;
- label version/horizon/reporting-lag rules, maturity and final-label availability;
- chronological boundaries, deterministic input-order behavior and borrower isolation;
- month-end horizon clipping, lineage/checksums, new-directory-only output,
  interrupted-write markers and rejection of null/censored label inputs.

The README's synthetic CLI command ran successfully: one retained application per
partition, one repeated-borrower exclusion and one unknown-availability exclusion.
The selected training value remained the old version even though a later source
correction was present. These are fixture mechanics, not model performance claims.

The sdist and wheel built successfully and were inspected for the new modules,
source contracts and synthetic JSONL samples. Private data, fitted models,
databases and environments remain excluded. The installed wheel's temporal CLI
also passed the synthetic demonstration from outside the repository in a minimal
environment without the ML libraries. The disposable PostgreSQL test container
was removed after verification; existing user databases were not changed.

`pip check` found no broken requirements. The serving API, model-training,
preprocessing and scorecard source files remain unchanged. Unit tests may fit
small temporary models; the default artifact is not created or replaced.

## Deliberate limits and remaining Phase 2 work

This completes a runnable **engineering foundation**, not real-data temporal ML
validation. No actual historical cohort with verified clocks and mature outcomes
was available. Give Me Some Credit still has no verified decision/availability
clocks or borrower IDs; LendingClub snapshot statuses still do not determine
fixed-horizon labels. No timestamps, identities or outcomes were fabricated for
either source. All example dates, identities and outcomes are explicitly synthetic.

The builder requires already-finalized upstream labels. Source-specific censoring,
prepayment handling, reporting completeness and fixed-horizon event derivation
still need the full actual source and a defensible, versioned outcome contract.
Full-source LendingClub inspection and decision-time feature-availability audits
remain outstanding; the existing adapter's binary targets remain NULL.

The reconstruction index holds history/cohort data in memory and scans an eligible
borrower-feature history per application. It has no database history writer or
incremental/distributed execution. Categorical encoders, freshness limits,
source-specific observation windows, identity resolution and completeness/clock
verification are not supplied automatically. Introduce a database-backed join
only after source volume and history contracts justify it.

Next: obtain and audit immutable source versions and complete performance history;
freeze source/identity/feature/outcome contracts; build and independently review a
real chronological cohort before any new model comparison or temporal-validity claim.


## Source investigation follow-up — 2026-12-03

Full-source inspection is now complete for the four accepted-loan archives in the
pinned Chicago Booth mirror revision: 756,878 rows passed canonical validation,
with all unknown timestamps and binary targets still unset. The earlier statement
that full-source inspection was outstanding describes the initial implementation
checkpoint. [The source audit](LENDINGCLUB_SOURCE_AUDIT.md) records the current
measured coverage, a policy-section distinction and the unresolved decision-clock,
feature-history, censoring and maturity requirements. It does not establish a
real temporal training cohort.
