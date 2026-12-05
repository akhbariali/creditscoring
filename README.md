# Credit Scoring System

An end-to-end Python credit-risk platform for data ingestion, SQL analytics,
probability-of-default modeling, scorecards, model evaluation and FastAPI serving.

## Dataset statistics

| Statistic | Give Me Some Credit |
| --- | ---: |
| Labeled observations | 150,000 |
| Input features | 10 |
| Positive class: serious delinquency within two years | 10,026 (6.684%) |
| Negative class | 139,974 (93.316%) |
| Missing monthly income | 29,731 (19.82%) |
| Original train / validation / test rows | 90,019 / 29,984 / 29,997 |

Target: `SeriousDlqin2yrs` (`1` = serious delinquency, `0` = non-event).
The original split uses seed 42 and keeps identical normalized feature profiles
together. Natural class prevalence is preserved; no class rebalancing is applied.

## Model comparison

Five-fold grouped cross-validation on the combined training/validation partition
(120,003 rows). Values are mean ± sample standard deviation; `pp` means percentage
points. **Precision and recall refer to the positive class, at 95% specificity
for every model.** Average precision (AP) is a separate ranking metric.

| Model | ROC-AUC | KS | Precision at 95% specificity | Recall at 95% specificity |
| --- | ---: | ---: | ---: | ---: |
| HGB **(default)** | 0.8668 ± 0.0039 | 0.5791 ± 0.0091 | 41.01% ± 0.91 pp | 48.51% ± 1.86 pp |
| LightGBM | 0.8674 ± 0.0037 | 0.5799 ± 0.0078 | 41.09% ± 0.95 pp | 48.68% ± 1.95 pp |
| XGBoost | 0.8668 ± 0.0037 | 0.5784 ± 0.0081 | 40.95% ± 1.03 pp | 48.41% ± 2.11 pp |
| CatBoost | 0.8667 ± 0.0039 | 0.5791 ± 0.0080 | 40.99% ± 0.91 pp | 48.47% ± 1.86 pp |
| LightGBM + CatBoost | 0.8678 ± 0.0037 | 0.5801 ± 0.0078 | 41.19% ± 0.95 pp | 48.87% ± 1.96 pp |

**HGB remains the default.** The best blend improved paired mean AUC by 0.00092,
below the required 0.002 gain, despite winning all five folds. Selection also
requires nondecreasing KS and recall/precision at 95% specificity. Search and
blend selection share these folds, so these are selection estimates rather than
independent external validation.

### Final HGB research evaluation

| Metric | Five-fold CV mean ± std | Reused test | Grouped 95% CI |
| --- | ---: | ---: | --- |
| ROC-AUC | 0.86684 ± 0.00387 | **0.86170** | 0.85278–0.86999 |
| KS | 0.57909 ± 0.00913 | **0.57078** | 0.55519–0.59159 |
| Average precision | 0.40279 ± 0.01121 | **0.39830** | 0.37288–0.42083 |
| Positive-class precision | 41.08% ± 1.28 pp | **40.53%** | 38.40%–42.60% |
| Positive-class recall | 48.66% ± 1.45 pp | **48.68%** | 46.30%–51.00% |
| Specificity | 95.00% ± 0.15 pp | **94.88%** | — |

The operating cutoff was fixed on development OOF predictions to target 95%
specificity; test specificity is allowed to differ. The final research refit uses
all 120,003 development rows. Intervals use 1,000 feature-profile-group bootstrap
resamples with the model and cutoff fixed; they omit training/search uncertainty.
**Reused test, not an independent confirmation:** this test had been inspected
previously. Unknown borrower identities and decision timestamps also prevent
verified borrower-level isolation and genuine temporal validation.

Higher precision costs recall: the OOF-selected 70% precision cutoff achieved
68.28% precision with only 4.94% recall on the reused test. See the
[full results](docs/RUN_RESULTS.md), [evaluation protocol](docs/ML_RESEARCH_PROTOCOL.md)
and [model card](docs/MODEL_CARD.md).

## Capabilities

- CSV, JSON, JSON Lines and XML ingestion, column mapping, validation and atomic rejection.
- SQLite demo workflows and transactional PostgreSQL analytics with migration checksums and feature provenance.
- HGB, LightGBM, XGBoost and CatBoost research; WOE/IV and logistic scorecards.
- Grouped evaluation, calibration comparisons, configurable thresholds and credit-score scaling.
- FastAPI health, individual and batch predictions with strict input validation.
- Point-in-time dataset reconstruction and frozen-reference population monitoring.

```mermaid
flowchart LR
    Files[CSV / JSON / XML] --> Validation[Ingestion and validation]
    Validation --> SQL[PostgreSQL / SQLite analytics]
    Kaggle[Labeled benchmark CSV] --> Features[Train-fitted preprocessing]
    Features --> Models[Model evaluation]
    Models --> Artifact[Versioned model artifact]
    Artifact --> API[FastAPI predictions]
```

## Quick start

Requires Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml,api]"
```

Download [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) under its
terms and place `cs-training.csv` in `data/raw/`. The unlabeled `cs-test.csv` is
not used for evaluation. Raw data and trained binaries are not included in Git.

Train into a new directory, preserving any existing model:

```bash
credit-scoring train --path data/raw/cs-training.csv --output models/demo --seed 42
CREDIT_SCORING_MODEL=models/demo/model.joblib uvicorn credit_scoring.api:app --host 127.0.0.1 --port 8000
```

The standard training command uses the original train/validation/test partitions;
the separate research protocol describes the development-wide refit reported above.
Only load trusted model files with matching manifest and dependency versions.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' --data-binary @data/samples/prediction.json
```

Interactive API documentation: `http://127.0.0.1:8000/docs`.
`POST /predict/batch` accepts `{"applicants": [...]}` with 1–1,000 applicants.
Responses include `pd`, `score`, `risk_band`, `recommendation`, `model_version`
and `explanation`. Boosted-model explanations are null. Missing or incompatible
artifacts return HTTP 503 rather than placeholder predictions.

The example policy approves PD <=0.10, rejects PD >=0.30 and otherwise requests
manual review. Policy thresholds are separate from model training and can be
configured through `CREDIT_SCORING_POLICY` or the prediction CLI's `--policy`.
These are educational settings, not validated lending rules.

## PostgreSQL analytics

Docker Compose provides PostgreSQL 16, bound to localhost. The following setup
uses Bash and prompts for a local password:

```bash
python -m pip install -e ".[analytics]"
read -rsp 'Local PostgreSQL password: ' POSTGRES_PASSWORD
echo
export POSTGRES_PASSWORD
export PGPASSWORD="$POSTGRES_PASSWORD"
export CREDIT_SCORING_POSTGRES_DSN="host=127.0.0.1 port=${POSTGRES_PORT:-55432} dbname=${POSTGRES_DB:-credit_scoring} user=${POSTGRES_USER:-credit_scoring}"
docker compose up -d --wait
credit-scoring pg-migrate
credit-scoring pg-ingest --dataset gmsc-train-v1 --source csv --path data/raw/cs-training.csv
credit-scoring pg-analyze --dataset gmsc-train-v1 --view default_rate
```

Seven reusable SQL views cover default rates, age/income/utilization segments,
reported delinquency, vintages when genuine dates exist, and data quality.
PostgreSQL owns versioned analytics/provenance; SQLite is an independent local
example, without automatic replication. [SQL views](src/credit_scoring/storage/postgres_002.sql)
· [SQLite queries](sql/analysis.sql).

## Tests and reproducible experiments

```bash
python -m pip install -e ".[dev,ml,api,analytics,research]"
python -m pytest -q
```

CI passes **120 tests** on Python 3.10 and 3.12 with PostgreSQL and research tests
required. Locally, set `CREDIT_SCORING_POSTGRES_TEST_DSN` to a disposable database
to include PostgreSQL integration tests. Unit tests use synthetic fixtures.

Install `.[optimization]` for the Optuna/scorecard experiments. Detailed reports,
plots, predictions and model artifacts are generated locally under ignored
`reports/`, `data/processed/` and `models/` directories.

## Documentation

- [Data dictionary](docs/DATA_DICTIONARY.md) and [modeling conventions](docs/MODELING.md).
- [Research protocol](docs/ML_RESEARCH_PROTOCOL.md) and [benchmark results](docs/RUN_RESULTS.md).
- [Temporal data contracts](docs/TEMPORAL_DATASETS.md) and [LendingClub adapter](docs/LENDINGCLUB.md).
- [Population monitoring](docs/MONITORING.md) and [contributing](CONTRIBUTING.md).

The temporal builder and monitoring tools demonstrate engineering behavior;
synthetic examples do not establish real-world model validity. LendingClub snapshot
statuses are not converted into fixed-horizon binary labels. This project is for
learning and portfolio demonstration, not production lending decisions.
