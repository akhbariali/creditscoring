-- The source does not establish a prior observation window for every count.
ALTER VIEW delinquency_analysis RENAME COLUMN rows_with_prior_delinquency TO rows_with_reported_delinquency;
