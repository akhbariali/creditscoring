CREATE TABLE datasets (
    dataset_key text PRIMARY KEY CHECK (length(btrim(dataset_key)) > 0),
    adapter text NOT NULL,
    schema_version integer NOT NULL CHECK (schema_version > 0),
    source_format text NOT NULL CHECK (source_format IN ('csv', 'json', 'xml')),
    source_sha256 text NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    column_mapping jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ingestion_history (
    run_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_key text NOT NULL,
    adapter text NOT NULL,
    source_format text NOT NULL,
    source_sha256 text NOT NULL,
    column_mapping jsonb NOT NULL,
    status text NOT NULL CHECK (status IN ('loaded', 'rejected')),
    quality jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE applications (
    dataset_key text NOT NULL REFERENCES datasets(dataset_key),
    source_row bigint NOT NULL CHECK (source_row > 0),
    source_record_id text,
    borrower_id text,
    application_timestamp timestamptz,
    origination_month date CHECK (EXTRACT(day FROM origination_month) = 1),
    PRIMARY KEY (dataset_key, source_row),
    UNIQUE (dataset_key, source_record_id)
);

CREATE TABLE feature_snapshots (
    dataset_key text NOT NULL,
    source_row bigint NOT NULL,
    feature_source text NOT NULL,
    feature_observed_at timestamptz,
    feature_available_at timestamptz,
    features jsonb NOT NULL CHECK (jsonb_typeof(features) = 'object'),
    PRIMARY KEY (dataset_key, source_row),
    FOREIGN KEY (dataset_key, source_row) REFERENCES applications(dataset_key, source_row),
    CHECK (feature_observed_at <= feature_available_at)
);

CREATE TABLE credit_outcomes (
    dataset_key text NOT NULL,
    source_row bigint NOT NULL,
    target smallint CHECK (target IN (0, 1)),
    outcome_status text,
    target_window_start timestamptz,
    target_window_end timestamptz,
    target_maturity_at timestamptz,
    PRIMARY KEY (dataset_key, source_row),
    FOREIGN KEY (dataset_key, source_row) REFERENCES applications(dataset_key, source_row),
    CHECK (target IS NOT NULL OR outcome_status IS NOT NULL),
    CHECK (target_window_start < target_window_end AND target_window_end <= target_maturity_at)
);
