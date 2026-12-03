-- CHECK accepts UNKNOWN: explicitly require complete timestamp tuples.
ALTER TABLE feature_snapshots ADD CONSTRAINT feature_snapshot_timestamp_tuple CHECK (
    (feature_observed_at IS NULL AND feature_available_at IS NULL) OR
    (feature_observed_at IS NOT NULL AND feature_available_at IS NOT NULL
     AND feature_observed_at <= feature_available_at)
);
ALTER TABLE credit_outcomes ADD CONSTRAINT outcome_timestamp_tuple CHECK (
    (target_window_start IS NULL AND target_window_end IS NULL AND target_maturity_at IS NULL) OR
    (target_window_start IS NOT NULL AND target_window_end IS NOT NULL AND target_maturity_at IS NOT NULL
     AND target_window_start < target_window_end AND target_window_end <= target_maturity_at)
);
