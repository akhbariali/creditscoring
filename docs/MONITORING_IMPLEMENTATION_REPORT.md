# Descriptive monitoring implementation

Baseline: owner-reviewed PR #1 was merged at `f7d1b52` before this increment.
Work proceeds on `codex/risk-monitoring` and preserves serving/training/policy
source, benchmark splits, model artifacts and database schemas.

## Delivered

- Frozen-reference numeric linear-quantile bins, explicit support-overflow bins,
  missingness, constant-feature detection and an all-missing reference contract.
- Frozen low-cardinality categories with separate unseen/missing buckets.
- PSI with auditable raw/smoothed proportions and per-bin contributions. A pinned
  proportion floor is renormalized separately for each population. No universal
  threshold or automatic alert/retraining action is introduced.
- Explicit schema/model version checks, including nullable row-level metadata,
  and validation of saved profile counts, boundaries and supported artifact version.
- Descriptive supplied-PD segmentation using existing DecisionPolicy and ScoreScale,
  preserving policy boundaries and separating unscored/missing PDs. No prediction
  is generated and no outcome labels or maturity dates are fabricated.
- `monitor-fit` and `monitor` commands using strict CSV ingestion, new-file-only
  aggregate outputs and source/profile checksums. Existing references are not refit
  on current populations or overwritten.
- Small, entirely artificial CSV examples and [English usage/contracts](MONITORING.md).
  Current unseen category labels and row-level values are not copied into reports.
  Reference categorical labels and quantiles may still be sensitive.

The implementation uses the existing NumPy/Pandas/scorecard code and introduces
no dependencies, API changes, migrations or modifications to the default model.

## Verification

The existing baseline suite passed 94 tests with zero skips before implementation.
Seventeen added monitoring tests cover an independently calculated PSI, identical
proportions at different sample sizes, frozen boundaries, support overflow,
constant/all-missing features, new categories, literal missing-like category names,
missing/invalid PDs, policy thresholds, version mismatches (including nullable
metadata), corrupt profiles, cardinality/schema rejection, CLI checksums and
non-overwrite behavior.

The full local suite passed **111 tests with zero skips**, including the research
check and all seven live PostgreSQL integration tests. The existing Starlette/httpx
TestClient deprecation warning remains non-failing. The artificial CLI example
completed successfully and produced internally reconciling aggregate counts.
The sdist and wheel built and were inspected for private-data exclusions; both
monitoring commands also passed from an installed wheel outside the repository.
Remote Python 3.10/3.12 workflow results belong to the review branch's GitHub
Actions checks; the local result alone is not a remote-CI claim.

## Remaining limits

This measures univariate distribution change and supplied-score composition.
It does not measure discrimination, calibration, losses, observed default rates,
fairness, joint-distribution stability or production readiness. PSI is not a
significance test; values depend on bins, smoothing, sample sizes and source
semantics. No default PSI alert thresholds are justified by the artificial example.

This path materializes one population in memory for exact quantiles and summaries;
it is separate from bounded-memory ingestion. Semantic/model versions are caller
assertions, not authentication. Population comparisons still require an approved
reference and a meaningful unit of observation.

The original serving artifact remains unavailable. Genuine performance monitoring,
independent temporal validation and deployment remain gated on verified mature
outcomes and source clocks; the source investigation reports remain applicable.
