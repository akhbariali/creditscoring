# Phase 2 execution plan

Continue from the verified Phase 1 hardening working tree. Preserve all existing
changes, model artifacts, benchmark split logic, serving contracts and policies.
No commits or tags without approval.

1. Promote the existing temporal design into the package with compatibility imports
   for research scripts. Preserve its strict feature cutoff and maturity gaps.
2. Define explicit feature identity/version/source contracts and finalized label
   evidence. Require source timestamps, borrower identity, a versioned target,
   fixed month horizon and reporting lag; never construct those facts from Kaggle
   row positions or LendingClub statuses.
3. Implement backward reconstruction over immutable source versions. Exclude unknown
   clocks, use only versions available before a decision, suppress superseded
   versions, pin feature definitions/transforms, and reject ambiguous ordering.
4. Construct chronological, label-mature, borrower-isolated cohorts with versioned
   contracts, input/output checksums, lineage, exclusion reasons and cohort counts.
   Add a CLI exporting only to a new private directory.
5. Test late arrivals, corrections/backfills, repeated borrowers, boundaries,
   timezone/missing clocks, feature version changes, maturity and export safety.
   Run the full suite with live PostgreSQL integration and document actual results.

The first reconstruction engine holds the input cohort/history in memory and
scans an indexed borrower's eligible history for each application. Measure real
source volumes before choosing a database implementation. It does not generate
labels, train a model, verify external evidence, or establish production validity.
Real LendingClub target construction remains gated on a complete source audit.
