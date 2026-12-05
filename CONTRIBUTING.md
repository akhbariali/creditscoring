# Contributing

Keep changes focused and preserve the `credit_scoring` package layout. Review the
relevant source, tests and usage documentation before changing behavior.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,ml,api,analytics,research]'
python -m pytest -q
```

PostgreSQL integration requires a disposable database and
`CREDIT_SCORING_POSTGRES_TEST_DSN`; see the README. CI requires those tests and
the optional research checks on Python 3.10 and 3.12. For optimization experiments,
install `.[optimization]`. Keep unit tests independent of downloaded datasets
and use small synthetic fixtures. Run checks appropriate to each change.

## Data and model changes

- Never commit credentials, applicant records, databases, model binaries,
  row-level predictions or generated experiment outputs.
- Fit learned transforms on training folds only. Preserve profile groups and
  keep selection/threshold tuning out of final test evaluation.
- Preserve natural prevalence unless a documented experiment justifies a change.
- Report AUC, KS and operating-point recall/precision with specificity and uncertainty;
  do not rely on accuracy or compare models at unrelated preferred cutoffs.
- Retain the reused-test caveat, source timing/identity gaps and other material
  evaluation limitations. Never fabricate metrics, identities, dates or labels.
- Store experimental artifacts in a new local directory. Preserve serving-model,
  API, policy and applied-migration contracts unless explicitly changing them.
- Add new database migrations rather than modifying applied ones. Keep SQLite
  and PostgreSQL responsibilities explicit.

Document changed behavior, reproducible commands, validation and practical limits.
Prefer existing modules and standard dependencies over unnecessary infrastructure.
