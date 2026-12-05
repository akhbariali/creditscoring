-- One imported value per feature/application; temporal reconstruction is Phase 2.
CREATE TABLE feature_values (
    dataset_key text NOT NULL,
    source_row bigint NOT NULL,
    feature_name text NOT NULL CHECK (length(btrim(feature_name)) > 0),
    feature_value jsonb NOT NULL CHECK (jsonb_typeof(feature_value) IN ('number', 'string', 'null')),
    feature_source text NOT NULL CHECK (length(btrim(feature_source)) > 0),
    feature_observed_at timestamptz,
    feature_available_at timestamptz,
    source_record_version text,
    transformation_metadata jsonb NOT NULL CHECK (jsonb_typeof(transformation_metadata) = 'object'),
    PRIMARY KEY (dataset_key, source_row, feature_name),
    FOREIGN KEY (dataset_key, source_row) REFERENCES applications(dataset_key, source_row),
    CHECK ((feature_observed_at IS NULL AND feature_available_at IS NULL) OR
           (feature_observed_at IS NOT NULL AND feature_available_at IS NOT NULL
            AND feature_observed_at <= feature_available_at))
);

-- Preserve only known legacy evidence; no invented times or source versions.
INSERT INTO feature_values
    (dataset_key, source_row, feature_name, feature_value, feature_source,
     feature_observed_at, feature_available_at, source_record_version, transformation_metadata)
SELECT dataset_key, source_row, item.key, item.value, feature_source,
       feature_observed_at, feature_available_at, NULL,
       '{"legacy_snapshot_migration":"postgres_004"}'::jsonb
FROM feature_snapshots CROSS JOIN LATERAL jsonb_each(features) AS item;
