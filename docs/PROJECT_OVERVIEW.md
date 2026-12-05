# Project overview

The package demonstrates an end-to-end credit-risk workflow with separate
engineering, model-evaluation and policy layers.

| Component | Implemented capabilities |
| --- | --- |
| Ingestion | CSV/JSON/XML, column mapping, row-level errors, duplicate detection and atomic rejection |
| Persistence | SQLite demo workflows; transactional PostgreSQL analytics, migrations/checksums and feature provenance |
| Modeling | Dataset validation, grouped splits, HGB/GBDT comparisons, WOE/IV, calibration and trusted artifact manifests |
| Policy/API | PD-to-points scaling, configurable decisions, FastAPI health/single/batch contracts |
| Temporal datasets | Version-aware backward reconstruction, maturity rules, chronological exports and borrower isolation on synthetic contracts |
| Monitoring | Frozen-reference PSI, missingness/unseen categories and supplied-PD risk segmentation |
| Quality | Synthetic fixtures and PostgreSQL integration, Python 3.10/3.12 CI, packaging/data exclusions |

The temporal builder and descriptive monitoring are working engineering
capabilities. They do not establish real point-in-time model validity, observed
performance monitoring or production readiness. See [benchmark results](RUN_RESULTS.md),
[the model card](MODEL_CARD.md), [temporal contracts](TEMPORAL_DATASETS.md) and
[monitoring](MONITORING.md). Detailed experiment outputs are generated locally.
