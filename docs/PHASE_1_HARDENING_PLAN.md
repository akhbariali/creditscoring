# Phase 1 hardening plan

Repository inspected at `abcac56` on 2026-12-02. The working tree was clean.
The separate technical review is absent; the owner's handoff supplies its findings.

1. Establish the baseline with Python 3.12 and the existing full test suite.
2. Add a new migration enforcing complete/null timestamp tuples and ordering.
   Do not modify the checksummed migrations 001 or 002.
3. Run PostgreSQL 16 in CI, install analytics dependencies, require readiness,
   and fail when PostgreSQL tests skip.
4. Add normalized feature observations with per-feature source, timestamps,
   source version and transformation metadata. Retain the JSON snapshot as
   an ingestion compatibility representation; migrate existing values without
   inventing timestamps or source versions.
5. Move duplicate indexes to temporary disk-backed SQLite; stream supported
   JSON formats and bound legacy SQLite ingestion batches in one transaction.
   Add reproducible synthetic memory/throughput measurements.
6. Clarify persistence ownership, rename the misleading delinquency metric in
   a new migration, use explicit INSERT columns, and test migration checksums,
   rollback, repeat application and upgrade of existing data.
7. Check packaging contents, optional dependencies, tracked secrets and samples.
   Update English documentation and write PHASE_1_HARDENING_REPORT.md with
   actual validation results and remaining limitations.

Preserve model code, serving contracts, policy thresholds, split assignments,
original migration files and user data. No default training, commits or tags.
Phase 2 temporal reconstruction remains out of scope.


Execution evidence is recorded in [the final hardening report](../PHASE_1_HARDENING_REPORT.md).
The first baseline attempt could not start on system Python. While dependencies
were downloading, implementation proceeded; the complete original tracked
checkout was subsequently verified separately in the same Python 3.12 environment.
Core, ML, API and analytics checks passed; the unchanged optional research test
remained skipped without its additional dependencies.
