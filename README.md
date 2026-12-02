# Credit Scoring System

An educational Python pipeline for Give Me Some Credit: raw ingestion, reproducible
preprocessing, SQL analysis, WOE/IV, model comparison, probability calibration,
score scaling, configurable policy recommendations, and a prediction API.

**v0.2.0:** all seven implementation phases have code and automated checks.
No Kaggle data or trained model is shipped. Actual dataset performance has not
been measured here. Synthetic test fixtures verify behavior, not predictive value.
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

The base package has no third-party runtime dependencies; ingestion and SQLite
initialization work with `pip install -e .`. Modeling/curation require `[ml]`,
API serving requires `[api]` (which includes modeling), and tests require all
three extras. Commands below assume the full installation and repository root.

## Acquire the dataset

Download **Give Me Some Credit** from https://www.kaggle.com/c/GiveMeSomeCredit
using your own Kaggle account and accept its terms. Extract `cs-training.csv`
to `data/raw/`. Keep the original file unchanged; it is ignored by Git.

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
stratified 60/20/20, seed 42, train-only 99th-percentile caps and median imputation.
The command fails on invalid schemas or insufficient classes instead of fabricating
labels or silently dropping malformed rows.

Training compares WOE logistic regression and random forest on validation data.
It serves the logistic model for additive log-odds explanations. `--calibrate`
tries training-only cross-validated sigmoid calibration and retains it only if
validation Brier improves. The held-out test is reserved for final evaluation.
`--false-negative-cost` (default 5) and `--false-positive-cost` (default 1) control
the illustrative binary threshold analysis; they do not set lending policy.

Artifacts under `models/current/`:

| File | Contents |
| --- | --- |
| model.joblib / model.json | Trained pipeline, metadata, versions, checksum |
| preprocessing.joblib / preprocessing.json | Fitted caps, medians and contract |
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
scale and underlying logistic contributions. Higher score means lower risk.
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

## SQL and ingestion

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
  ingestion/       CSV/JSON/XML readers
  validation/      raw structural validation
  preprocessing/   dataset schema, quality reports and train-fitted transforms
  storage/         raw/curated SQLite, features, predictions and SQL views
  features/        WOE binning and IV reports
  modeling/        training, calibration, evaluation and trusted artifacts
  scorecard.py     points and configurable policy
  api.py           health, single and batch prediction
  cli.py           local workflow
```

[CODEX_INSTRUCTIONS.md](CODEX_INSTRUCTIONS.md) is the implementation brief;
[project status](docs/PROJECT_OVERVIEW.md) tracks its phases. Tests use synthetic
fixtures, temporary databases and temporary trained artifacts. CI runs them on
Python 3.10 and 3.12. Without installation, base commands also work through
`PYTHONPATH=src python3 -m credit_scoring.cli --help`.

Keep raw/processed applicant data, databases, reports and model binaries out of
Git. A license has not been selected; select one before redistribution. Data rights,
point-in-time validation, privacy, fairness, stability, calibration monitoring and
jurisdiction-specific legal review remain necessary for any real application.
