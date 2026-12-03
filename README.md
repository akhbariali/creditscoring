# Credit Scoring System

[راهنمای فارسی: وضعیت پروژه، نحوهٔ کار و مراحل اجرا](README.fa.md)

An educational Python pipeline for Give Me Some Credit: raw ingestion, reproducible
preprocessing, SQL analysis, WOE/IV, model comparison, probability calibration,
score scaling, configurable policy recommendations, and a prediction API.

The workflow ran locally on all 150,000 labeled Give Me Some Credit rows.
The default boosted model achieved held-out ROC-AUC **0.8614** and average
precision **0.3985** on 29,997 rows with disjoint feature-profile groups.
See [measured results and limitations](docs/RUN_RESULTS.md).
The [AUC-first research protocol](docs/ML_RESEARCH_PROTOCOL.md) documents paired
GBDT searches, fixed-specificity comparisons and separate research artifacts.
Aggregate reports and plots are published. Raw data, fitted model binaries and row-level predictions stay local.
This project is not validated for real lending decisions.

## Setup

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml,api]"
pytest
```

The base package uses DefusedXML for ingestion and also supports SQLite.
Modeling requires `[ml]` and API serving requires `[api]`, which includes
modeling. The PostgreSQL workflow uses the separate `[analytics]` extra.
Run the commands below from the repository root.

## Acquire the dataset

Download **Give Me Some Credit** from https://www.kaggle.com/c/GiveMeSomeCredit
using your own Kaggle account and accept its terms. Extract `cs-training.csv`
to `data/raw/`. Keep the original file unchanged; it is ignored by Git.
Raw datasets and fitted artifacts are local assets and are not included in a fresh
checkout. Preserve an existing `models/current/` directory; train reproductions
into a separate output directory.

Target: `SeriousDlqin2yrs`, serious delinquency over the following two years.
The [data dictionary](docs/DATA_DICTIONARY.md) defines all ten predictors, the
observation-point assumptions, missing values, sentinel handling and outlier policy.

## Run the pipeline

```bash
credit-scoring init-db
credit-scoring ingest --source csv --path data/raw/cs-training.csv
credit-scoring ingest --source json --path data/samples/applicants.json
credit-scoring ingest --source xml --path data/samples/applicants.xml

credit-scoring preprocess --path data/raw/cs-training.csv --output data/processed --seed 42
credit-scoring curate --path data/raw/cs-training.csv --dataset kaggle
credit-scoring analyze --view overall_default_rate
credit-scoring analyze --view default_rate_by_band
credit-scoring analyze --view segment_default_rate

credit-scoring train --path data/raw/cs-training.csv --output models/current --seed 42 --calibrate
```

`preprocess` exports train/validation/test CSVs, quality data and fitted caps/medians.
`train` independently splits the **original labeled CSV** and fits all transforms
on training rows. Do not feed preprocessed splits back into training. Defaults are
approximately 60/20/20, seed 42, train-only 99th-percentile caps and median imputation.
Identical normalized feature profiles stay together; splitting stratifies profile
groups by any-event label, so row fractions are approximate.
The command fails on invalid schemas or insufficient classes instead of fabricating
labels or silently dropping malformed rows.

Training compares histogram gradient boosting, WOE logistic regression and random
forest on validation data. The default is histogram gradient boosting. Choose
`--model-family logistic` for additive log-odds explanations. `--calibrate`
tries training-only cross-validated sigmoid calibration with stratified group folds and retains it only if
validation Brier improves. The training procedure uses the test partition only for final evaluation, but
the historical project test split has already been inspected in earlier research.
It is not an untouched independent confirmation cohort.
`--false-negative-cost` (default 3) and `--false-positive-cost` (default 1) control
the illustrative binary threshold analysis; they do not set lending policy.

To try CatBoost, install `python -m pip install -e ".[catboost]"` and run the
training command with `--model-family catboost --output models/catboost`.
[Benchmark and source projects](docs/RUN_RESULTS.md#public-model-benchmark)

Artifacts under `models/current/`:

| File | Contents |
| --- | --- |
| model.joblib / model.json | Trained pipeline, metadata, versions, checksum |
| preprocessing.joblib / preprocessing.json | Feature transformations and preprocessing contract |
| evaluation.json | Quality report, WOE/IV bins, model metrics and threshold analysis |
| evaluation.png | Held-out ROC, precision-recall and calibration plots |
| splits.json | Reproducible train/validation/test row indices |

Only load trusted joblib files; deserialization can execute code. Inference checks
feature order, contract, exact scientific dependency versions, Python major/minor
and checksum. Preserve the environment when training:

```bash
python -m pip freeze --exclude-editable > models/current/requirements.txt
```

Metrics include ROC-AUC, average precision (PR-AUC), precision, recall, confusion
matrix, KS, Brier, log loss, ECE and calibration bins. See
[modeling conventions](docs/MODELING.md) and the [model card](docs/MODEL_CARD.md).

## Predict locally or through the API

Create an unlabeled file with the same ten input columns. The optional CSV index
is ignored by modeling; the target and unexpected fields are rejected.

```bash
python -c 'import pandas as pd; from credit_scoring.preprocessing import TARGET; pd.read_csv("data/raw/cs-training.csv").drop(columns=TARGET).to_csv("data/processed/applicants.csv", index=False)'
credit-scoring predict --path data/processed/applicants.csv --model models/current/model.joblib
```

Predictions are written to `reports/predictions.json`. To persist them in SQLite,
add `--db data/credit_scoring.db --dataset kaggle` after curation. The unlabeled
file must retain exactly the same row order as the curated file: applicant keys
are dataset namespace + zero-based row index, not external IDs. For subsets or
reordered files, use repository functions with explicit matching applicant keys.

```bash
uvicorn credit_scoring.api:app --host 127.0.0.1 --port 8000
curl --fail http://127.0.0.1:8000/health
curl --fail -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' --data-binary @data/samples/prediction.json
```

API docs: http://127.0.0.1:8000/docs. `POST /predict/batch` accepts
`{"applicants": [<same applicant objects>]}` with 1–1000 applicants.
Every input field is required; numeric missing values use JSON `null`. Counts
and age must be JSON integers, with age 1–120. CSV preprocessing also recognizes
age zero as missing. Unknown fields, invalid ranges, infinity and NaN are rejected.

Responses contain PD, score, risk band, model version, recommendation, policy,
scale and `explanation`. That field is null for boosting and contains underlying
logistic contributions for the logistic model. Higher score means lower risk.
Default illustrative outcomes are APPROVE at PD <= .10, REJECT at PD >= .30,
and MANUAL_REVIEW between them. They are separate from model training.

Set `CREDIT_SCORING_MODEL` to a trusted model path and `CREDIT_SCORING_POLICY`
to a JSON configuration path to override defaults. The CLI accepts `--policy`.
Example configuration:

```json
{
  "policy": {"approve_max_pd": 0.05, "reject_min_pd": 0.25},
  "score_scale": {"base_score": 600, "base_odds": 50, "pdo": 20}
}
```

Missing/incompatible artifacts cause `/health` and valid prediction requests to
return HTTP 503 with an error. There are no placeholder predictions. Restart the
API after changing model or policy files. This local educational API has no
public deployment, authentication or production operations configuration.

## PostgreSQL analytics and data validation

```mermaid
flowchart LR
    Files["CSV / JSON / XML"] --> Readers["Source readers"]
    Readers --> Adapters["Dataset adapters and column mapping"]
    Adapters --> Validation["Validation and quality report"]
    Validation --> PostgreSQL["PostgreSQL dataset, applications, features and outcomes"]
    Validation --> History["Ingestion history"]
    PostgreSQL --> Views["Default rates, cohorts and data quality SQL"]
    Kaggle["Original Give Me Some Credit CSV"] --> Training["Preprocessing, models and evaluation"]
    Training --> Artifacts["Versioned model artifact"]
    Artifacts --> API["FastAPI prediction"]
```

Install the analytics extra and start the local PostgreSQL 16 service.
Use a local password supplied at runtime. The published port is bound to
loopback and the volume persists across Compose restarts.

```bash
python -m pip install -e ".[analytics]"
read -rsp 'Local PostgreSQL password: ' POSTGRES_PASSWORD
echo
export POSTGRES_PASSWORD
export PGPASSWORD="$POSTGRES_PASSWORD"
export CREDIT_SCORING_POSTGRES_DSN="host=127.0.0.1 port=${POSTGRES_PORT:-55432} dbname=${POSTGRES_DB:-credit_scoring} user=${POSTGRES_USER:-credit_scoring}"
docker compose up -d --wait
credit-scoring pg-migrate
```

Load the local Kaggle CSV after validating it. This path validates records
against the dataset adapter and Pydantic canonical schema. An invalid
dataset exits with status 2. PostgreSQL publication is atomic, with a
rejected-run history row for validation failures.

```bash
credit-scoring data-validate --source csv --path data/raw/cs-training.csv \
  --report reports/gmsc-quality.json
credit-scoring pg-ingest --dataset gmsc-train-v1 --source csv \
  --path data/raw/cs-training.csv --report reports/gmsc-load.json
credit-scoring pg-analyze --dataset gmsc-train-v1 --view default_rate
```

The same commands accept `--source json` or `--source xml`. JSON supports
one object, a list, or an object with a `data` array. Files ending in
`.jsonl` or `.ndjson` support one object per nonblank line (use `--source json`). Use a collection of
record elements in XML, or a single `applicant`, `record`, or `loan`.
CSV uses a header row. The three formats must contain the selected
dataset schema's required fields. The legacy sample files below contain
only a subset of those fields. For renamed inputs, pass `--mapping` with
a JSON object from source field to canonical field, such as
`{"monthly_income":"MonthlyIncome","debt_ratio":"DebtRatio"}`.
Ambiguous destinations and unused mappings are rejected. CSV, XML, JSON arrays,
wrapped `data` arrays and JSON Lines stream records; PostgreSQL and SQLite write
batches of 1,000 applications. JSON requires memory for one record or metadata
value, and JSON Lines for one line. Keep wrapper metadata small. Duplicate checks
use temporary disk-backed SQLite indexes with a 2 MiB page cache. Temporary disk
space grows with distinct records; ingestion fails rather than bypassing duplicate
checks if the temporary disk is unavailable. Publication remains transactional
when a late parse or validation failure occurs.

For Give Me Some Credit, all ten feature columns are required. Empty
numeric values and the exact `NA` marker are missing. Age zero and the
suspected delinquency sentinels 96/98 become null and are counted. The
review flags are monthly income above 100,000, debt ratio above 10, and
revolving utilization above 2. Flagged values are retained. The target is
optional for analytics ingestion, but any supplied nonmissing target must
be 0 or 1. Duplicate source IDs and repeated normalized rows without IDs
are errors. Equal payloads with distinct source IDs are counted and
retained. Reports include row counts, missing fields, warning counts,
label counts and up to 50 error examples. A malformed record boundary
ends the scan, and the publication is rejected.

The measured validation run accepted 150,000 Give Me Some Credit rows
with 10,026 positive labels and zero errors. It counted 29,731 missing
income values, 3,924 missing dependents values, 269 suspected sentinel
values in each delinquency column, and 609 repeated payloads retained
under distinct source IDs. The 25-row LendingClub inspection sample also
validated cleanly and contributed 25 observed statuses with no binary labels.

Dataset keys are immutable import versions. A new extract uses a new
key. The migrations track applied versions and checksums, and rerunning
`pg-migrate` is safe. `pg-analyze --view` accepts `default_rate`,
`default_rate_by_age`, `default_rate_by_income`, `default_rate_by_utilization`,
`delinquency_analysis`, `vintage_default_rate`, and `data_quality_summary`.
Rates use labeled rows as the denominator, yield null without labels,
and are serialized as exact decimal strings. PostgreSQL queries are
defined as [reusable views](src/credit_scoring/storage/postgres_002.sql).
Give Me Some Credit stores null borrower IDs, application timestamps,
and vintage dates. The source row ID is provenance only. [LendingClub adapter and evidence](docs/LENDINGCLUB.md)

For integration tests, use a disposable PostgreSQL database with permission
to create schemas and install the analytics extra alongside the test tools.

```bash
python -m pip install -e ".[dev,ml,api,analytics]"
export CREDIT_SCORING_POSTGRES_TEST_DSN="$CREDIT_SCORING_POSTGRES_DSN"
python -m pytest -q
```

The database tests create isolated schemas and use synthetic fixtures.
They skip locally when the test DSN is unset. CI supplies PostgreSQL 16, installs
`[analytics,research]`, checks readiness and sets `CREDIT_SCORING_REQUIRE_POSTGRES_TESTS=1`
to make any skipped PostgreSQL test fail.

Feature-level provenance is stored in `feature_values`, keyed by dataset,
source row and feature name. Each value has its own source, observation and
availability timestamps, source record version and transformation metadata.
An explicit JSON null preserves missingness. Built-in adapters supply no feature
timestamps or source record versions because the source files do not establish
these facts. The source defaults to the adapter namespace, not a verified bureau
or operational system. Custom adapters may supply `FeatureProvenance` objects
in `ApplicationRecord.feature_provenance`; supplied times must be timezone aware,
paired and ordered. The separate Phase 2 builder consumes explicit version histories; this
Phase 1 snapshot storage contract does not itself implement as-of joins.

Migrations 003–005 enforce timestamp tuples, backfill normalized feature values
from legacy snapshots without invented evidence, and rename the SQL metric to
`rows_with_reported_delinquency`. This counts positive reported values; it does
not assert a common lookback window. If existing rows have partial or incorrectly
ordered timestamps, migration fails atomically. Inspect and correct them from
source evidence before retrying; migrations do not erase or guess those values.

`feature_snapshots` remains the imported JSON compatibility projection used by
existing analytics views. `feature_values` is the granular provenance record.
Both are published in one transaction for immutable dataset keys. They are not
independently editable stores: do not update either manually for business use.
A correction is a new dataset version. No synchronization or writable public
feature-editing API is provided.

## SQLite and raw ingestion

PostgreSQL owns versioned dataset analytics, ingestion audit and feature provenance.
SQLite is a separate local/demo workflow for raw payloads, curated benchmark
features and saved predictions. There is no automatic replication or cross-database
identity guarantee. Do not combine their counts as if they were one dataset or
use the demo database as a second authority for PostgreSQL records. FastAPI loads
the model artifact; it does not select features from either database.

SQLite default: `data/credit_scoring.db`. Database commands accept `--db`;
`DATABASE_URL=sqlite:///path/to/file.db` sets the default. SQL scripts and analytical
views use SQLite 3.25+ (including CTEs and window functions).

[sql/analysis.sql](sql/analysis.sql) queries overall/age-band/segment observed
default rates and latest per-applicant model predictions by risk decile. There
are no application dates, so no temporal cohort claims are made. Curated tables
store labels separately from predictions; raw-record links are optional and are
not guessed from unrelated source identifiers. `curate` fits its own default-seed
preprocessing for feature storage; serving uses its versioned model artifact.

Ingestion preserves named source fields and values, normalizes empty strings to
null, and deduplicates normalized payloads by SHA-256. A conventional unnamed
leading CSV index is named `id`; other empty/duplicate headers and mismatched row
lengths are rejected. Raw files remain unchanged. The shipped JSON/XML samples
illustrate ingestion only; they are not full modeling inputs. `fingerprint` is a
storage-derived field, not a member of the in-memory `DataRecord` dataclass.

## Layout and development

```text
src/credit_scoring/
  ingestion/       CSV/JSON/XML readers and LendingClub adapter
  schemas/         canonical record and shared Give Me Some Credit fields
  validation/      structural and dataset-aware validation
  preprocessing/   dataset schema, quality reports and train-fitted transforms
  storage/         legacy SQLite and migrated PostgreSQL analytics
  features/        WOE binning and IV reports
  modeling/        training, calibration, evaluation and trusted artifacts
  scorecard.py     points and configurable policy
  api.py           health, single and batch prediction
  cli.py           local workflow
```

[CODEX_INSTRUCTIONS.md](CODEX_INSTRUCTIONS.md) is the implementation brief;
[project status](docs/PROJECT_OVERVIEW.md) tracks its phases. Tests use synthetic
fixtures, temporary databases and temporary trained artifacts. CI runs them on
Python 3.10 and 3.12 with PostgreSQL integration required. Optional investigation
tests additionally require `python -m pip install -e ".[research]"`; this extra
contains the challenger and resampling libraries used by research scripts.
The unused SQLAlchemy `db` extra was removed; SQLite needs no dependency and
PostgreSQL uses `[analytics]`. Without installation, base commands also work through
`PYTHONPATH=src python3 -m credit_scoring.cli --help`.

Keep raw/processed applicant data, databases, row-level reports and model binaries out of Git. A license has not been selected; select one before redistribution. Data rights,
point-in-time validation, privacy, fairness, stability, calibration monitoring and
jurisdiction-specific legal review remain necessary for any real application.

Public GitHub references and scope differences: [related projects](docs/RELATED_PROJECTS.md).

## Phase 1 hardening

See [the hardening report](PHASE_1_HARDENING_REPORT.md) for verified scope,
measurements and remaining limits. The hardening roadmap is separate from the
original seven implementation phases in CODEX_INSTRUCTIONS.md. Phase 2 now means
point-in-time dataset construction, not adding more algorithms.

Run synthetic memory and throughput measurements without downloading data:

```bash
PYTHONPATH=src python scripts/benchmark_ingestion.py --sizes 10000 100000
```

To measure PostgreSQL publication with normalized features, set the disposable
test DSN above and run `PYTHONPATH=src python scripts/benchmark_ingestion.py
--postgres --sources json --sizes 10000 100000` on one line. This creates and
removes its own isolated benchmark schemas.

Measurements run in isolated processes and report elapsed time, rows/second,
peak Python allocations and process peak RSS. They describe the measured machine,
not a production capacity guarantee. To build distribution archives, use
`python -m build`; MANIFEST.in excludes local data, artifacts and environments.
Create repository handoff archives from tracked files with `git archive`, never
by recursively zipping a working directory containing private assets.

## Phase 2: point-in-time dataset construction

A separate dataset builder now reconstructs features from immutable, versioned
borrower histories using information available before each application. It exports
mature chronological cohorts with borrower isolation, lineage, exclusion reasons
and reproducibility checksums. The existing model and Kaggle splitting workflow
are unchanged.

Try the entirely synthetic demonstration:

```bash
credit-scoring build-temporal-dataset \
  --applications data/samples/temporal/applications.jsonl \
  --observations data/samples/temporal/observations.jsonl \
  --contract data/samples/temporal/contract.json \
  --output data/processed/temporal-demo-v1
```

Use a new private output directory on every run. Source timestamps, identities
and finalized labels must be supplied from verified evidence; none are inferred
from Kaggle rows or LendingClub statuses. This is a working engineering foundation,
not a validated real-data temporal cohort. [Contracts, selection rules and limits](docs/TEMPORAL_DATASETS.md)
· [Phase 2 implementation report](docs/PHASE_2_IMPLEMENTATION_REPORT.md).


The subsequent [full LendingClub mirror audit](docs/LENDINGCLUB_SOURCE_AUDIT.md)
validated all 756,878 accepted-loan rows across its four archives. It documents
policy-section differences and confirms that the source still needs supplementary
decision clocks and dated performance history before temporal training is justified.
No snapshot statuses were converted into binary default targets.


## Full regression verification

Install all tested optional research packages to exercise the investigation test:

```bash
python -m pip install -e ".[dev,ml,api,analytics,research]"
python -m pip check
```

On macOS, XGBoost/LightGBM additionally require an OpenMP runtime. The local
verification used the compatible `libomp.dylib` already bundled in this
scikit-learn wheel, scoped to the test process:

```bash
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
CREDIT_SCORING_REQUIRE_RESEARCH_TESTS=1 CREDIT_SCORING_REQUIRE_POSTGRES_TESTS=1 \
python -m pytest -q -rs
```

Use your installed Python version's corresponding wheel path, or a separately
installed compatible OpenMP runtime. Set the disposable PostgreSQL test DSN as
shown above. Linux GitHub Actions installs the research extra and requires both
research and PostgreSQL tests, so optional checks cannot silently become skips.

[Temporal source options and external prerequisites](docs/TEMPORAL_SOURCE_OPTIONS.md)
record the follow-up investigation. The original serving binary remains absent;
synthetic test artifacts do not replace its verification.


[Current verification and remaining evidence](docs/COMPLETION_STATUS.md) records
the latest all-extras checks; earlier phase reports preserve their original dated
verification results.

## Population monitoring

Freeze an approved reference with `credit-scoring monitor-fit`, then compare a
later population using `credit-scoring monitor`. The separate analytics layer
reports reference-bin PSI, missingness, unseen categories and descriptive risk
bands for supplied PDs. It reuses the existing policy/score scale and changes no
serving or training behavior. It does not infer defaults or treat drift as proven
model-performance degradation.

[Monitoring guide and runnable artificial example](docs/MONITORING.md) ·
[Implementation evidence](docs/MONITORING_IMPLEMENTATION_REPORT.md).
