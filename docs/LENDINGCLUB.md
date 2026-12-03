# LendingClub accepted-loan ingestion

The adapter targets header-first extracts of the accepted-loan
`LoanStats3a` field layout. I inspected the publisher-exported
`LCDataDictionary.xlsx` in the Chicago Booth mirror and the first 25 complete
data rows from its `LoanStats3a.csv.zip`. Inspection read at most 64 KiB of
compressed data and decoded a bounded prefix. The archive had a prospectus
preamble and then 56 columns. All 25 sampled records had populated,
distinct loan and member IDs, a December 2011 funding month, and statuses
of Fully Paid (16), Charged Off (7), or Current (2). This is a prefix
inspection of one export. Other releases can redact IDs or add columns.
[Archive and workbook](https://github.com/ChicagoBoothML/DATA___LendingClub)

Workbook SHA-256:
`a179a409dca16f0bf94ae0fd73c2514a9c9d75b92d9c81ee8a31e935e8d05579`.
The CSV data and dictionary were inspected outside the repository and are
excluded from this project. Check the original release's data-use terms
before acquiring or redistributing it.

## Field decisions

| Fields | Interpretation and adapter treatment |
| --- | --- |
| `annual_inc`, `home_ownership` | Registration-time information per dictionary. Retained as origination candidates. Actual freshness and decision-time availability need source evidence. |
| `purpose` | Loan request category. Retained as an origination candidate. |
| `dti`, `revol_util`, `open_acc`, `revol_bal`, `delinq_2yrs` | Debt or credit-file values that could be available before a lending decision. Retained in the explicit allowlist. The export lacks the snapshot and availability clocks needed to establish that they were. The dictionary describes `delinq_2yrs` as 30+ day incidents in the past two years. |
| `loan_amnt`, `funded_amnt`, `term`, `int_rate`, `installment`, grade fields | Excluded. Some describe offers and underwriting decisions. The dictionary says `loan_amnt` can reflect a credit department reduction rather than the original request. |
| Payments, recoveries, outstanding principal, recent credit pulls and updated FICO | Excluded as servicing or later observations. Examples include `last_pymnt_d`, `total_pymnt`, `recoveries`, `out_prncp`, `last_credit_pull_d`, and `last_fico_range_low`. |
| `issue_d` | Genuine month funded. Stored as a month bucket represented by its first day in PostgreSQL. There is no inferred application date, timestamp, or precise event date. |
| `id`, `member_id` | Loan listing identifier and source borrower identifier respectively, retained only when supplied. Neither is a predictor. A source member ID needs coverage and identity checks before borrower-disjoint evaluation. |
| `loan_status` | Snapshot loan state, stored as an outcome status. The adapter leaves the binary target and maturity timestamps null. |

The eight allowlisted feature columns plus `issue_d` and `loan_status`
must exist, even if an individual feature is null. IDs are optional. CSV
must start at its header. For older wrapped exports, extract a header-first
copy of just the loan records by removing the leading prospectus line and
any provider summary footer after inspecting them. Keep the original file
intact. Unknown malformed lines fail validation. JSON and XML use the same
field names after optional column mapping. The adapter drops unapproved
columns from its canonical output, including free text and precise
geography. Numeric `dti` and `revol_util` are read as percentage points
(with or without a percent sign) and stored as fractions. Annual income is
stored in source units. The example monthly income view divides it by 12.

```bash
credit-scoring data-validate --adapter lendingclub --source csv \
  --path data/raw/lendingclub-header-first.csv --report reports/lendingclub-quality.json
credit-scoring pg-ingest --adapter lendingclub --dataset lendingclub-v1 \
  --source csv --path data/raw/lendingclub-header-first.csv
credit-scoring pg-analyze --dataset lendingclub-v1 --view vintage_default_rate
```

## Target and maturity proposal

For a fixed-horizon funded-loan study, define the event explicitly, such as
first documented charge-off within 24 months of funding. A verified
charge-off or a dated, defined default event is a positive candidate.
Fully Paid is a terminal status and may be a competing outcome if
prepayment happens before the horizon. Only use it as a negative once
event history and coverage satisfy the chosen rule. Current, Late, In
Grace Period, and ambiguous or unresolved status are not automatic
negatives. Treat incomplete observation as censored and report it.

Require a known extract cutoff, dated performance history and reconciliation
lag. Set maturity to horizon end plus the verified completeness lag, or a
later date when coverage actually becomes complete. With only funding
months, a genuinely month-based study must define month boundaries
explicitly. An exact-day study needs a more precise origin. Most recent
payment month is not a charge-off date. Snapshot final status alone
cannot establish that the event happened within a fixed horizon.
The adapter therefore publishes origin cohorts and label counts without
binary default rates for these extracts. The funded-only population also
does not represent all applicants or rejected loans. [Point-in-time and temporal design](MODEL_IMPROVEMENT_REPORT.md#11-financial-proxy-robustness-and-temporal-validation-design)


## Full-source follow-up — 2026-12-03

The four complete accepted-loan archives in the inspected mirror were subsequently
validated: **756,878 rows, zero canonical errors, no binary labels created**.
The oldest archive includes a separate 2,749-row non-credit-policy section that
is not removed by `policy_code=1`. All source member IDs are populated and unique
in this release; identity stability across releases remains unverified.
See [the full audit and temporal readiness decision](LENDINGCLUB_SOURCE_AUDIT.md)
and [reproducible aggregates](LENDINGCLUB_SOURCE_AUDIT.json). The original 25-row
findings above remain the historical prefix inspection, not the current audit scope.
