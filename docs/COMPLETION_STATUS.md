# Current verification and remaining evidence

Updated: 2026-12-03. The original source reports are dated checkpoints; this page
records verification after the optional research and descriptive monitoring increments.

## Completed engineering work

- Phase 1 timestamp constraints, PostgreSQL integration CI, granular feature
  provenance, ingestion memory improvements, migration/rollback tests, packaging
  exclusions and persistence/analytics documentation.
- Phase 2 version-aware point-in-time reconstruction, explicit temporal contracts,
  mature chronological borrower-isolated cohort exports, lineage/checksums and
  synthetic regression coverage.
- Full LendingClub mirror audit: all 756,878 accepted-loan rows passed validation;
  policy-section differences and unresolved source clocks/outcomes are documented.
- Optional research dependencies installed and their previously skipped test run.
  The full local suite now passes **111 tests with zero skips**, including 17 population-monitoring tests and seven
  live PostgreSQL tests and the resampling/grouped-fold investigation test.
  Exact installed versions are in [FULL_VERIFICATION_ENVIRONMENT.txt](FULL_VERIFICATION_ENVIRONMENT.txt).
- macOS research-native imports verified using the scikit-learn wheel's compatible
  bundled OpenMP runtime, scoped to the test process. No global OpenMP installation
  or default-model retraining was performed.
- CI installs the research extra and requires both PostgreSQL and research tests.
  The [review branch workflow runs](https://github.com/akhbariali/creditscoring/actions?query=branch%3Acodex%2Frisk-monitoring)
  are the authoritative remote result; local tests alone are not a remote-CI claim.
- Population monitoring adds frozen-reference PSI, missingness/unseen buckets and
  supplied-PD risk-band/score summaries without labels or new model training.
- Model-card wording distinguishes the current documented boosted default, earlier
  logistic experiments, historical test reuse and the absent original binary.

The existing Starlette TestClient/httpx deprecation warning remains non-failing.
The original serving/training/preprocessing/policy code, thresholds, API contracts,
benchmark splits and applied migrations 001/002 remain unchanged.

## External evidence still required

**Original serving artifact.** The checkout does not contain
`models/current/model.joblib` or its original manifest/environment. A targeted search also inspected the project ZIP under Documents/GitHub; it
contains no project model binary. Synthetic
API tests pass but cannot verify binary `eff28c346a6d9fd1` itself. No replacement
was trained or claimed to reproduce the original binary.

**Real temporal cohort.** The audited LendingClub snapshots do not establish
application/feature-availability clocks or fixed-horizon outcome maturity.
[Publisher source investigation](TEMPORAL_SOURCE_OPTIONS.md) documents Fannie Mae
and Freddie Mac alternatives, their account/download prerequisites, and the
remaining identity/timing/label-contract gaps. A loan identifier, publication date
or snapshot status must not be relabeled as missing borrower identity, decision
time or a finalized binary outcome. No registration or source-terms acceptance
was fabricated on the user's behalf.

A verified real cohort, independent temporal evaluation and source-specific
censoring/label generation remain unimplemented until that evidence is obtained.
Additional models, deployment changes and production-validity claims remain gated
by the original handoff; housekeeping completion does not remove that requirement.
