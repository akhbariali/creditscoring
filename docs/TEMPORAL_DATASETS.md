# Point-in-time dataset construction

Phase 2 now has a runnable reconstruction engine. It consumes explicit,
versioned source histories; it does not invent a history from a snapshot table.
The existing Kaggle preprocessing, training splits, serving model, API and policy
remain separate and unchanged.

## Run the synthetic example

The supplied files contain only artificial applications, borrowers, timestamps,
labels and values. They demonstrate mechanics, not model performance or real
credit validity. The reporting lag and horizon are illustrative settings.

```bash
credit-scoring build-temporal-dataset \
  --applications data/samples/temporal/applications.jsonl \
  --observations data/samples/temporal/observations.jsonl \
  --contract data/samples/temporal/contract.json \
  --output data/processed/temporal-demo-v1
```

The output must be a **new directory**. Use a new version for every export; an
existing directory is never overwritten. Invalid source records reject the build
before output publication. A write failure may leave partial files: consumers must
require `manifest.json` **and the absence of `.incomplete`**. Partial exports are
never silently resumed. Files are flushed through normal file close, without a
power-loss durability guarantee or automatic resume protocol.

The example retains one application in each partition, excludes a later-partition
repeat borrower and an application with an unknown feature availability time,
and ignores a correction received after the original decision. Its later source
history does not change the earlier decision snapshot.

## Input contracts

The two record files accept JSON Lines (`.jsonl`/`.ndjson`), JSON arrays, single
objects, or an object containing a `data` array, using the existing streaming
reader. This first reconstruction engine holds the cohort and indexed history in
memory; streaming parsing does not imply a bounded-memory join.

Each application requires:

| Field | Meaning |
| --- | --- |
| `application_id` | Unique application identity |
| `borrower_id` | Stable, externally resolved borrower identity |
| `application_timestamp` | Decision-time feature cutoff |
| `target_observation_window_start` | Inclusive start, at or after the decision |
| `target_observation_window_end` | Exclusive end of the fixed performance horizon |
| `target_maturity_timestamp` | Earliest verified completion, including source reporting/reconciliation lag |
| `target` | Finalized upstream binary label, integer 0 or 1 |
| `target_definition_version` | Version of the approved outcome definition |
| `outcome_source_version` | Traceable version of the upstream label evidence |
| `target_available_at` | When that finalized, fully matured label version became available |

Require `application <= start < end <= maturity <= target_available_at`. Early
positive reports do not become finalized cohort labels before the full window
matures. Unknown or censored labels are not treated as negatives: this input
accepts only explicitly finalized labels and rejects null targets or missing
maturity/availability evidence. Resolving censoring and deriving those labels is
an upstream source-specific task, not functionality implemented by this builder.

Each feature observation requires:

| Field | Meaning |
| --- | --- |
| `borrower_id`, `feature_name`, `feature_source` | Subject and approved feature/source identity |
| `source_record_id` | Identity of one logical observation across its corrections |
| `source_record_version` | Immutable opaque version; version strings are never used as chronological order |
| `feature_definition_version` | Version specifying units, lookback, meaning and source requirements |
| `transformation_version` | Version of the actual transformation producing the value |
| `feature_observation_timestamp` | Time described by the value; for aggregates, latest included observation/window end |
| `feature_availability_timestamp` | Earliest actual scoring-system availability of this version, including materialization lag |
| `feature_value` | Finite numeric value or an explicit known null |

All supplied clocks must be ISO-8601 strings with an offset or `Z`; comparisons
and exports use UTC. Naive times are rejected. Feature clocks may be null solely
to record unresolved evidence; these records cannot be used as feature values.
Categorical values require a separately defined, versioned numeric transformation;
this engine does not fit encoders or other learned transforms.

Do not change a historical source version in place. Supply a correction as a new
version with its genuine availability timestamp. Preserve original versions.
Identity is borrower + feature + source + source-record ID + source-record version.
Duplicate identities are rejected, even when their payloads match. Multiple
versions of one source record at the same availability time are rejected because
no reliable order exists. A more precise source sequence must be established
upstream rather than guessed from input order or a version string.

## Dataset contract and selection rules

See the [synthetic contract](../data/samples/temporal/contract.json) for exact JSON.
It requires an approved feature registry (name, source, definition version and
transformation version), target-definition version, `performance_window_months`,
`reporting_lag_days`, three chronological `windows` in train/validation/test order,
and the final `as_of` freeze.

Horizon validation adds calendar months to the supplied window start, clipping a
day beyond the destination month's end (for example February 29 + 12 months is
February 28). This validates supplied source dates; it does not assign dates to
undated records. Reporting lag is a minimum maturity delay in elapsed days. It
must be justified from actual source completeness, not copied from the demo.

For every borrower and feature at a decision:

1. Keep only the approved source and versions available **strictly before** the
   decision. Equal timestamps are ineligible without finer source ordering.
2. Select the most recently available version of each logical source record.
   This prevents a corrected observation date from resurrecting an obsolete
   version with a later date. A later correction never changes an earlier cutoff.
3. Among those current versions, require the pinned definition and transformation.
   Select the latest observation timestamp, then latest availability. Equal-priority
   competing source records exclude that application as ambiguous; no arbitrary
   source-ID or file-order tiebreaker is used.
4. Require every approved feature to have a selected row. An explicit null is
   retained as known missingness; absence of evidence is not filled with null or
   zero. No imputation, model fitting or score policy is applied.

Unknown availability is deliberately conservative: any such version in an approved
borrower-feature history makes that history ineligible at every cutoff, because
its position relative to corrections is unknown. A correction with known
availability but unknown observation time blocks reconstruction once it is
available, while leaving earlier decisions unchanged. These cases are audited as
`unknown_availability:<feature>` or `unknown_observation:<feature>`.

The registry blocks known outcome field names, but it cannot establish that an
arbitrary approved field is free of leakage. Source contracts must verify feature
meaning, units, timing precision, complete revision history and lawful identity
resolution. No freshness/maximum-age policy is imposed; a last-known value can be
old. Product-specific staleness and observation-window rules remain required.

## Temporal partitions and exclusions

Windows are ordered, disjoint, nonempty, half-open intervals `[start, end)` ending
by the freeze. They may include explicit gaps. Training labels must be mature and
available by validation start; validation labels by test start; test labels by the
freeze. Every application must match the pinned target definition, month horizon
and reporting lag. Both positive and negative immature labels are excluded.

A borrower belongs to its earliest label-eligible partition; repeated applications
in that partition are allowed. Its later-partition applications are excluded.
Ownership is assigned before feature coverage checks: a borrower whose earlier
application lacks a usable snapshot is still excluded from later partitions.
This conservative policy can reduce cohort size but prevents feature missingness
from silently moving a borrower to a later evaluation partition. Applications
outside the windows or without eligible label evidence do not claim ownership.

Outputs are:

- `train.jsonl`, `validation.jsonl`, `test.jsonl`: application/label evidence,
  reconstructed values, and complete selected per-feature source lineage.
- `exclusions.json`: application IDs and exclusion reasons.
- `manifest.json`: schema/package versions, implementation source checksums,
  input/output checksums, frozen contract, partition date coverage, row/borrower/
  event counts, event rates, exclusions and unknown-clock counts.

Empty partitions are reported explicitly and do not establish training readiness.
Counts/rates in the synthetic example describe artificial fixtures only. Exports
contain borrower identities and row-level values: keep them private under ignored
`data/processed/`, not in public reports. Checksums support reproducibility and
corruption detection; they are not authentication or proof of source truth.

## Relationship to PostgreSQL and real datasets

Phase 1's `feature_values` stores one imported value per application/feature, with
nullable provenance. It is not a multi-version borrower event history. This engine
therefore consumes explicit version-history files and writes immutable derived
exports; it does not mutate or attempt to infer history from PostgreSQL snapshots.
An incremental database history store and SQL implementation can follow when
actual source volumes and contracts justify them. The current index holds input
history in RAM and scans an eligible borrower-feature prefix per application.

Give Me Some Credit still cannot supply the required clocks and borrower identity.
LendingClub's funding month and snapshot status still do not establish decision
clocks, fixed-horizon defaults, target maturity, source revision history or feature
availability. Its binary targets remain unset. Before building a real temporal
cohort, inspect the full actual source, establish complete performance history,
label/censoring rules, source clocks, subject identity and a verified data freeze.
The demonstration is not independent temporal model validation.
