# Temporal source decision — 2026-12-03

Decision: keep Give Me Some Credit as the reproducible benchmark and keep the
LendingClub adapter as snapshot ingestion. Do not select a new training source or
claim a real application-time cohort from the documentation alone.

## Sources investigated

| Source | Evidence available | Access/result in this session | Remaining contract gap |
| --- | --- | --- | --- |
| LendingClub mirror | Four complete accepted-loan snapshots audited: 756,878 rows | Full source audit complete; originals local and ignored | No verified decision/feature-availability clocks, version history, fixed-horizon event history or outcome maturity |
| Fannie Mae Single-Family Loan Performance | Publisher describes origination/acquisition attributes and monthly performance through loan termination or its reporting cutoff | Publisher documentation/layout reviewed; full data requires registered access. Its linked sample redirected to an HTTP 403 challenge; sample rows were not inspected | Loan-level mortgage histories are not borrower/application identity or decision-time feature versions; corrections and source availability require separate verification |
| Freddie Mac Single-Family Loan-Level Dataset | Publisher describes origination and monthly performance, including termination and actual-loss fields | Publisher documentation reviewed; its full and sample downloads require registration/sign-in to Clarity. Full rows were not downloaded or audited | Loan-level mortgage performance still needs identity, timing, complete coverage, censoring and a separate target contract before any use |

Fannie Mae's publisher page describes both static origination/acquisition
attributes and dynamic monthly performance. Its layout identifies a loan key and
a monthly reporting period tied to a servicer cutoff. Neither field should be
renamed borrower identity or scoring-system availability. The publisher also says
historical acquisition attributes can be corrected; current corrected values do
not establish what an applicant's scorer originally knew.
[Publisher overview and access](https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data),
[layout](https://capitalmarkets.fanniemae.com/media/6931/display).

Freddie Mac's publisher provides paired origination/performance files and smaller
samples. Full and sample access requires Clarity sign-in. These are candidates
for a separately scoped mortgage-performance study after source inspection;
they are not an automatic replacement for an unsecured application score.
[Publisher dataset/access](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
[user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf).

## Conditions for proceeding

1. Obtain data through the publisher's authorized access and terms, retaining an
   immutable release/version and exact file checksums. No account, identity or
   terms acceptance was fabricated or performed on the user's behalf.
2. Verify actual rows and the exact layout/release before implementing an adapter.
   Documentation review alone is not a validated dataset.
3. Set the study population and decision explicitly. A monthly monitoring model
   for already-funded mortgage loans differs from application-time unsecured
   default prediction. Keep its artifacts and metrics separate.
4. Verify stable subject identity. A loan identifier is not automatically a
   borrower identifier; anonymized origination records must not be relabeled as
   borrower-disjoint applications.
5. Establish feature freshness, source revision/availability evidence, a verified
   freeze and complete dated performance. Define event horizon, prepayment and
   other competing outcomes, censoring, reconciliation lag and maturity before
   assigning labels.
6. Run reconstruction and chronological evaluation only after the input contracts
   are actually satisfied. No synthetic dates may fill source evidence gaps.

The account/download and missing evidence requirements are external prerequisites.
Additional algorithms, a guessed reporting lag or a newly trained copy of the
benchmark cannot resolve them. Deployment changes and production-validity claims
remain gated under the original handoff.
