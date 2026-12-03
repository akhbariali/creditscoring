# Population stability and risk monitoring

The monitoring layer compares a current population against a frozen approved
reference. It produces descriptive distribution and supplied-PD summaries without
loading or training a model, changing policy or requiring outcome labels.

It does not establish discrimination, calibration, actual default rates, fairness,
losses or production readiness. PSI can change while model performance stays stable,
and poor predictions can occur without a detectable univariate distribution shift.
Genuine performance monitoring still needs independently verified mature outcomes.

## Run the artificial example

Install `[ml]` for NumPy/Pandas. The shipped monitoring CSVs contain artificial
values and supplied probabilities; no serving model generated those PDs.

```bash
credit-scoring monitor-fit \
  --path data/samples/monitoring/reference.csv \
  --numeric income utilization \
  --categorical home_ownership \
  --prediction-column pd \
  --model-version synthetic-demo-model \
  --schema-version synthetic-monitoring-v1 \
  --bins 3 \
  --output data/processed/monitoring-reference-v1.json

credit-scoring monitor \
  --path data/samples/monitoring/current.csv \
  --profile data/processed/monitoring-reference-v1.json \
  --model-version synthetic-demo-model \
  --schema-version synthetic-monitoring-v1 \
  --output data/processed/monitoring-comparison-v1.json
```

Both output files must be new; existing artifacts are never overwritten. Preserve
and reuse the approved reference instead of fitting a new reference on every
current population. That would move the baseline and conceal distribution changes.
Keep a reference immutable within a monitoring period; a deliberate replacement
uses a new version and approval process appropriate to the eventual application.

The report contains aggregate counts, shares, per-bin PSI contributions, missing
rates and descriptive risk-band summaries. Retain the paired profile to interpret
numeric boundaries and categorical bin identifiers. The profile stores reference
counts and known categorical labels, not individual rows, but those labels and
quantiles may still be sensitive. Store both artifacts privately. Newly encountered
category labels are counted in an unseen bucket and are not copied into reports.

## Frozen feature contract

`--schema-version` identifies the feature definitions and preprocessing used in
both CSVs. It is an explicit provenance assertion, not an automatic schema or
source audit. Use outputs from the same preprocessing/feature contract. Missing
selected columns, duplicate headers, inconsistent CSV row widths, malformed numeric
values, infinity and booleans are rejected. Blank cells and direct missing values
remain missing; no medians, caps or sentinels are learned or inferred here.

Select numeric and categorical fields explicitly. Categorical values are strings;
leading zeros and literal names such as `__MISSING__` remain meaningful categories.
A reference categorical field may contain at most 100 levels. Review identifiers,
free text and high-cardinality fields instead of accidentally profiling them.
Known target/outcome and version-identity fields cannot be selected as features.
Other unselected CSV fields are not used; the presence of a target column does
not enable outcome/performance calculations.

If `--prediction-column` is supplied, it is added as a numeric monitored feature
and a nonempty `--model-version` is required. Supplied PDs must be in `[0,1]` or
missing. The comparison must declare the same model and feature-schema versions
as the reference. If `model_version` or `schema_version` columns are present,
every row must match the declared contract. This guards accidental mixing; it
cannot authenticate the model binary or prove the origin of supplied predictions.
Version changes require a deliberately chosen comparison protocol, not relabeling
new-model predictions as the old model.

## Numeric and categorical bins

Numeric bins use reference-only linear quantiles (`--bins`, default 10), with
duplicate cuts removed, min/max cuts excluded, and reference min/max retained.
There are additional below-minimum, above-maximum and missing buckets. Values
equal to an internal cut enter the next bin; reference maximum remains inside
the final regular bin. Values outside observed support remain visible rather
than being clipped into the original end bins.

A constant reference has a dedicated exact-value region plus below/above/missing
regions, so a change from one constant to another is detectable. When a reference
field is entirely missing, its only meaningful learned comparison is present versus
missing. The profile records no invented numeric thresholds for that case.

Categorical bins preserve the exact reference categories, plus separate unseen
and missing bins. Current categories never expand or refit the reference. Literal
category strings resembling a missing marker are not silently converted to null.

## PSI and zero-count handling

For frozen bin proportions `r` (reference) and `c` (current), the PSI is:

```text
sum((c - r) * ln(c / r))
```

This is the binned distribution comparison described by
[SAS Model Manager](https://documentation.sas.com/api/collections/mdlmgrcdc/v_051/docsets/mdlmgrug/content/mdlmgrug.pdf?locale=en#page=186).

Zero proportions need an explicit convention. This implementation floors each
population's proportions at `epsilon` (default `1e-6`), then separately renormalizes
each to sum to one before computing the formula. The profile pins epsilon; the
current population cannot change it. Raw/smoothed proportions and contributions
are both reported, so the convention is auditable. This is a declared smoothing
choice, not a significance adjustment or universal standard.

Smoothing proportions rather than adding a fixed number of pseudo-observations
keeps identical observed distributions at zero PSI even when their sample sizes
differ. Empty-in-both bins make zero contributions. Values and thresholds depend
on binning, smoothing, sample sizes, feature definitions and the population being
compared. Low-volume segments can be especially unstable.

There is deliberately no built-in `0.1/0.25` alert classification, automatic model
retraining or lending decision. Alert policies require a justified baseline,
volume/uncertainty analysis, investigation workflow and application-specific
thresholds. Univariate PSI also does not check joint feature relationships.

## Risk segmentation

For supplied nonmissing PDs, the module reuses the existing `DecisionPolicy` and
`ScoreScale` without modifying them. Pass `--policy` when fitting the profile to
use the same configuration as the scorer; otherwise the existing educational
policy/scale defaults are recorded. The current report always applies that frozen
configuration, keeping descriptive segment comparisons consistent.

The report lists LOW/MEDIUM/HIGH row counts, shares of scored rows, mean PD,
sum of supplied PDs and mean scaled score. Missing PD rows are counted separately.
An empty segment has no mean or score; when every PD is missing, scored shares
are null rather than a misleading zero. `sum_pd` is a sum of supplied estimates,
not an observed default count or evidence of calibration. No source-specific
labels, expected monetary losses or realized decision outcomes are inferred.

## Reproducibility and boundaries

The CLI records the source reference SHA-256 inside the profile, then records the
profile SHA-256 and current-source SHA-256 inside the comparison. Source files are
hashed before/after analysis to detect ordinary changes during a run. Artifact
version, frozen boundaries, bin counts, semantic versions, epsilon, policy and
scale are retained. Corrupt/inconsistent bin counts or boundaries are rejected.
Checksums detect changes; they are not authentication or proof of source truth.

CSV parsing reuses the strict ingestion reader. This analytics path materializes
one population in memory for exact quantiles and summaries; it is not the bounded-
memory PostgreSQL ingestion path. For large production volumes, measure needs
before adding approximate quantiles or a database/distributed implementation.

The existing model binary, train/validation/test splits, FastAPI contracts and
SQLite/PostgreSQL schemas remain unchanged. The absence of real temporal evidence
and the original model artifact still gates independent validation and deployment.
