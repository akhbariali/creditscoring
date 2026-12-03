# LendingClub full-snapshot source audit

Audit date: 2026-12-03. Decision: **retain snapshot ingestion; do not construct
fixed-horizon temporal training labels from these files.**

The complete four accepted-loan archives in the
[Chicago Booth mirror](https://github.com/ChicagoBoothML/DATA___LendingClub/tree/66a86bb5ddbe6d698fbe4b0180b1475b591a632c)
were read at revision `66a86bb5ddbe6d698fbe4b0180b1475b591a632c`.
This covers every record in these specific four files, not all LendingClub
releases, all lending activity, or a separately verified performance-history feed.
Rejected-loan archives were not audited or combined with accepted loans.

[Machine-readable aggregates and checksums](LENDINGCLUB_SOURCE_AUDIT.json)
record the file hashes, verified Git blob IDs, complete column lists, funding
month/status distributions, missingness and canonical validation results.
Original ZIPs and the publisher dictionary remain local under ignored `data/raw/`;
no borrower-level source data or fitted model artifact is added to Git.

## Measured coverage

| Archive | Funding months observed | Loan rows | Canonically valid | Binary labels created |
| --- | --- | ---: | ---: | ---: |
| LoanStats3a | 2007-06–2011-12 | 42,535 | 42,535 | 0 |
| LoanStats3b | 2012-01–2013-12 | 188,123 | 188,123 | 0 |
| LoanStats3c | 2014-01–2014-12 | 235,629 | 235,629 | 0 |
| LoanStats3d | 2015-01–2015-09 | 290,591 | 290,591 | 0 |
| Total | 2007-06–2015-09 | **756,878** | **756,878** | **0** |

All four have the same 56-column layout. There were zero canonical validation
errors. All 756,878 rows have populated source loan IDs, source member IDs, funding
months and reported statuses. Loan IDs and member IDs are each distinct across
these files; no repeats were observed. This does not independently establish a
stable identity resolution system across loans, releases or external sources.

The canonical adapter continues to emit zero application timestamps, zero
feature timestamp pairs and zero binary targets. Source missing values remain
missing. Across the four archives, revolving utilization is missing on 457 rows;
in the oldest archive annual income is missing on four rows and delinquency/open
account counts are each missing on 29 rows. These are aggregate missingness
counts, not automatically invalid records.

## Policy section and source semantics

LoanStats3a has **39,786 standard-section rows** and **2,749 rows** after the
explicit `Loans that do not meet the credit policy` separator. The latter statuses
comprise 1,973 reported fully paid, 761 charged off and 15 current loans under the
provider's prefixed status strings. Both sections were retained and counted
separately. Do not silently include them in a proposed in-policy modeling cohort.

Every row in all four files reports `policy_code=1`, including the 2,749 rows in
that second section. The inspected dictionary distinguishes its policy-code field
as public-product availability, rather than a reliable substitute for the section
marker. Filtering `policy_code=1` therefore does not remove that section.
Provider totals mentioning policy code 2 are wrapper metadata, not loan rows or
a substitute for each row's observed policy value.

The same publisher-exported
[data dictionary](https://github.com/ChicagoBoothML/DATA___LendingClub/blob/66a86bb5ddbe6d698fbe4b0180b1475b591a632c/LCDataDictionary.xlsx)
was reviewed read-only (`LoanStats` sheet). Its SHA-256 matches the earlier prefix
investigation: `a179a409dca16f0bf94ae0fd73c2514a9c9d75b92d9c81ee8a31e935e8d05579`.
It describes funding month separately from snapshot loan state and identifies
recent payment and credit-pull fields as their own events. None establishes a
charge-off date, complete monthly performance history, application receipt time,
or the first scoring-system availability of a feature version.

Do not infer a data freeze from a Git commit date, file modification date, maximum
payment month or current calendar date. Those clocks do not establish completeness
or reporting lag for each loan's outcome window.

## Temporal readiness decision

| Required evidence | Observed evidence | Decision |
| --- | --- | --- |
| Application decision cutoff | Funding month only; no verified application timestamp | Unresolved |
| Borrower identity across repeated applications | Populated member IDs, all distinct here | Coverage measured; stability across applications/releases unverified |
| Per-feature observation and availability | Snapshot values and some unrelated credit/payment month fields | Unresolved |
| Immutable historical corrections | One snapshot per loan in these archives | Unresolved |
| Fixed-horizon event date and rule | Snapshot statuses, recent payment month, payment/recovery totals | Cannot derive a valid event-within-window label |
| Complete performance history and censoring | Many rows still current, delinquent, issued or unresolved at the snapshot | Unresolved |
| Mature negatives and reporting lag | No verified freeze/completeness evidence | Unresolved |
| Source rights for redistribution/use | Public mirror does not itself settle source terms | Raw source remains private; establish terms for further use |

The existing Phase 2 builder correctly requires evidence these snapshots do not
supply. Unknown dates remain NULL. No target is inferred from Fully Paid, Charged
Off, Default or any other snapshot status. These archives can support versioned
snapshot ingestion and descriptive funding-month/status analysis. They do not
establish application-time feature reconstruction or independent temporal model
validation under the project's contract.

## Reproduction

Acquire the four accepted archives and dictionary from the pinned source above
subject to their source terms. Keep originals unchanged under ignored `data/raw/`.
All five downloaded objects were independently verified against the pinned Git
object IDs before reporting this audit. SHA-256 values are in the JSON report.

```bash
PYTHONPATH=src python scripts/audit_lendingclub_source.py \
  --archives data/raw/lendingclub-LoanStats3a.csv.zip \
             data/raw/lendingclub-LoanStats3b.csv.zip \
             data/raw/lendingclub-LoanStats3c.csv.zip \
             data/raw/lendingclub-LoanStats3d.csv.zip \
  --output reports/lendingclub-full-source-audit.json
```

The output must be a new file. The script reads exactly one CSV member per archive,
checks its size limit, accepts only the inspected wrapper formats and rejects
unexpected short records or records after the footer. It never silently drops an
unknown malformed row. The 2,749-row policy section is preserved. Blank records,
prospectus preambles and recognized funding-total footer records are counted as
metadata, with source sections retained separately from `policy_code`.

A temporary header-first projection contains only the adapter's required fields
and source IDs; it is validated using the existing adapter and disk-backed
duplicate detector. Temporary hashed ID indexes measure cross-archive identity
coverage. Temporary projections/indexes are removed automatically. The public
report contains aggregate categories and hashes, not borrower values or free text.
Unknown status text is bucketed rather than copied into public error examples.

The committed JSON also records the pinned repository revision, independently
verified Git objects, dictionary evidence and implementation checksums. These
provenance annotations are distinct from the script's measured aggregates; a
future download must be verified before making the same source-version claim.

## Tests and next work

Six new synthetic regression tests cover provider wrappers, the policy section,
cross-archive ID overlap, canonical failures, aggregate privacy, unexpected short
records, multiple members and data after a footer. The complete suite passed
**92 tests, with one optional research skip**, including all seven live PostgreSQL
integration tests. The existing Starlette/httpx deprecation warning remains
non-failing. No default training, serving/API change, binary-label inference,
commit or tag was performed.

The full-source inspection step is now complete for this mirror revision.
A real temporal cohort remains gated on a different or supplementary source that
provides immutable feature histories, decision clocks, a verified freeze and
complete dated performance. Establish source/identity/feature/outcome contracts
before implementing any source-specific label generator or comparing new models.
