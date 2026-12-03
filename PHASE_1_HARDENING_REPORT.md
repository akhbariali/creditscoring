# Phase 1 hardening report

Date: 2026-12-02. Baseline: `abcac56` on `main`; working tree initially clean.
No commits or tags were created. Phase 2 was not started.

## Repository reconciliation

Phase 1 was implemented, but the hardening findings remained present at takeover.
The standalone PHASE_1_TECHNICAL_REVIEW.md was absent; the owner's handoff supplied
its findings. Migrations live in `src/credit_scoring/storage`, not a root migrations
directory. The repository has an older seven-phase implementation plan; the new
roadmap's Phase 1/Phase 2 terminology is now distinguished in the status docs.

Raw Kaggle data and `models/current/model.joblib` are absent in this checkout.
Historical 150,000-row validation, reported model performance and actual-artifact
smoke results remain prior-environment evidence. They were not reproduced here.
The default macOS Python was 3.9 without pytest, below the project's minimum;
a local Python 3.12 environment was created for verification.

## Implemented changes

| Review finding | Resolution |
| --- | --- |
| P1: nullable timestamp CHECKs | New migration 003 explicitly requires both feature times or neither, and all three target times or none, with ordering. Existing invalid rows stop migration atomically; no data is silently repaired. |
| P1: PostgreSQL integration CI | PostgreSQL 16 service with readiness health check, analytics dependencies and DSN on both Python versions. A required-integration flag fails skipped PostgreSQL tests. |
| P1: feature-level provenance | Migration 004 adds `feature_values`, keyed by dataset/application row/feature, with scalar JSON value, per-feature source and times, source record version and transformation metadata. Canonical adapter records accept validated `FeatureProvenance`. |
| P2: ingestion memory | Disk-backed temporary duplicate indexes, streaming JSON arrays/wrappers, JSON Lines support, bounded SQLite batches and streaming validation inside one transaction. |
| P2: persistence ownership | README defines PostgreSQL analytics ownership and the separate SQLite demo/prediction workflow. No automatic replication or shared identity is claimed. |
| P2: delinquency wording | Migration 005 renames the SQL output to `rows_with_reported_delinquency`; it asserts no common lookback. |
| P2: database maintainability | Explicit INSERT column lists in PostgreSQL and SQLite repositories; fresh/repeated/upgrade/checksum/rollback checks added. |
| P3: dependencies and hygiene | Required streaming parser `ijson`; optional research extra; unused SQLAlchemy extra removed. Archive exclusions, environment ignores and tracked-file secret checks. |

Migrations 001 and 002 remain byte-for-byte unchanged. Their SHA-256 values:

- 001: `8504df3e291c13411c4a756300cbb47a51c197f6d594b0134ad8bd5b66146109`
- 002: `97e69ab3b97ebf16d546ef36d2da6e069496e898fcd75f25e610c227f13c8c79`

Legacy normalized values retain known snapshot timestamps and source namespace;
unknown source versions remain NULL. Migration metadata identifies the conversion,
not an invented original transformation version. Built-in adapters supply no
feature timestamps. Their default source is an adapter namespace, not verified
source-system provenance. Explicit missing values remain JSON null.

`feature_snapshots` remains the JSON compatibility projection used by existing
views. `feature_values` contains granular evidence; both are written in one
publication transaction under immutable dataset keys. They are not independent
writable authorities. Corrections require a new dataset version. No feature
editing API or temporal reconstruction was introduced. A source-record version
field does not itself preserve a history of corrections within one import.

## Verification

The full suite on Python 3.12.16 passed **70 tests**, with **1 optional research
test skipped**, in 22.24 seconds. All **7 PostgreSQL integration tests ran and
passed** against PostgreSQL 16. The CI skip-guard regression test also passed:
it launches a nested database test without a DSN and verifies that required mode
fails instead of skipping. `pip check` reported no broken requirements.

The original tracked checkout passed **50 tests**, with the same **1 optional
research skip**, in the same environment (21.77 seconds). The skip is
`test_model_investigation.py`, whose optional imbalanced-learn/XGBoost/LightGBM/
CatBoost investigation dependencies were not installed. Install `[research]` to
run that existing check; no research or model behavior changed in hardening.
A Starlette TestClient deprecation warning about httpx appeared in both runs;
it did not fail API tests. The historical serving artifact was not available.

[Exact installed package versions](docs/PHASE_1_HARDENING_ENVIRONMENT.txt) are
recorded for reproducing this test environment. Verification command:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
CREDIT_SCORING_REQUIRE_POSTGRES_TESTS=1 \
CREDIT_SCORING_POSTGRES_TEST_DSN='<disposable test DSN>' \
.venv/bin/python -m pytest -q -rs
```

Phase 1 hardening is verified for the installed core/ML/API/analytics extras.
Remote GitHub Actions execution, optional research dependencies and historical
artifact/data reproduction are separate limits; no result for them is claimed.

The initial test command could not start because system Python lacked pytest.
The original tracked checkout was extracted separately to verify baseline behavior
without mixing it with hardening changes. Its ingestion/storage/PostgreSQL subset
passed **18 tests** against a live isolated PostgreSQL schema. The hardened subset
passed **37 tests** (30 reader/validation/SQLite checks plus 7 PostgreSQL tests).

The regression coverage includes every NULL/present timestamp permutation,
invalid ordering, different per-feature systems/times/versions, unknown timestamps,
legacy-value backfill, fresh/repeated migrations, changed-checksum rejection,
transactional DDL rollback, duplicate rules across batch boundaries, and a late
malformed JSON record after 1,200 valid rows. Rejected PostgreSQL publication
retains only its audit history, not partial application/feature/outcome rows.
SQLite late validation failure preserves preexisting records and rolls back all
new batches.

Packaging: sdist and wheel built successfully. Both contain all five PostgreSQL
migrations and exclude private data, fitted models, databases and environments.
The wheel has no egg-info directory. Setuptools emits a generated SOURCES.txt in
the sdist; stale local egg-info metadata is pruned. Git ignores generated egg-info,
and tracked-file handoff archives exclude it. Installed-wheel CLI checks passed
for raw ingestion, repeated migrations, PostgreSQL load and analytics in a
synthetic isolated schema. The shipped samples total about 12 KiB.

Tracked-file scans found no matching private-key blocks, AWS access-key patterns
or classic GitHub personal-access-token patterns. This is a bounded pattern check,
not proof that no secret of any format exists. Synthetic local/CI passwords are
explicit test fixtures, not account credentials.

Modeling, preprocessing, FastAPI and scorecard/policy source files have no changes.
No default model was trained, no thresholds changed and no saved splits modified.
Tests that fit temporary synthetic models do not replace the serving artifact.

## Memory and throughput measurements

[Complete measurements](docs/PHASE_1_INGESTION_BENCHMARKS.json), generated with
`scripts/benchmark_ingestion.py`, use synthetic fixtures at 10,000 and 100,000 rows.
Each measurement runs in a fresh process; fixture generation is outside timing.
Tracemalloc is enabled. RSS includes interpreter and imported native libraries.
Before/after runs overlapped on this machine: timings are illustrative rather
than controlled throughput comparisons or production capacity promises.

At 100,000 rows:

| Workflow | Peak Python MiB before → after | Rows/s before → after |
| --- | ---: | ---: |
| CSV validation | 18.62 → 0.08 | 11,973 → 9,743 |
| JSON validation | 85.04 → 0.75 | 10,071 → 7,134 |
| XML validation | 18.73 → 0.18 | 9,889 → 8,041 |
| SQLite CSV | 62.93 → 1.97 | 15,733 → 16,879 |
| SQLite JSON | 105.47 → 4.00 | 13,181 → 11,537 |
| SQLite XML | 62.96 → 2.08 | 11,884 → 12,407 |

Hardened JSON Lines validation used 0.07 MiB peak Python allocation at both sizes;
SQLite JSON Lines used 3.34/3.36 MiB. JSON validation used 0.75 MiB at both sizes;
SQLite JSON used 3.97/4.00 MiB. PostgreSQL JSON publication, including ten
normalized feature rows per application, used 3.11/3.17 MiB and processed
1,940/1,884 applications per second at 10,000/100,000 rows. PostgreSQL timing
includes cleanup of the worker's isolated schema but excludes migration setup.

The principal improvement is memory scaling, with additional disk I/O and parser
work. Temporary duplicate indexes use disk proportional to distinct records and
a 2 MiB SQLite page cache. JSON uses memory proportional to a single record or
wrapper metadata value; JSON Lines uses a single line. This does not impose a
maximum record size. Keep source records and wrapper metadata reasonably sized.
Ingestion fails if temporary storage cannot be used; it does not skip validation.

## Remaining limitations and next actions

- Give Me Some Credit still has no verified borrower identity, decision clocks,
  feature availability or target maturity timestamps. No dates were fabricated.
- LendingClub statuses remain descriptive; no fixed-horizon binary labels were
  inferred. Full-source inspection, censoring and maturity rules remain necessary.
- Historical test results are reused internal evidence, not untouched independent
  validation. Documentation now states this explicitly.
- CI configuration has local equivalents verified; the GitHub-hosted workflow
  cannot be reported as passed until a push/PR actually runs it.
- Verify the original serving artifact in its exact recorded dependency environment
  when it is supplied. No real-data reproduction or performance claim is added.
- Phase 2 should establish source contracts and version histories before implementing
  backward as-of joins, mature chronological cohorts and borrower isolation.

Retain current model behavior. The disposable test container was removed after
verification; existing user databases were not migrated or deleted. Review the
changes before approving any commit.
