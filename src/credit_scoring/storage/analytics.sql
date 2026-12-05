-- SQLite >= 3.25 (window functions). Ingestion month is NOT a performance vintage.
CREATE TABLE IF NOT EXISTS curated_applicants (
    applicant_key TEXT PRIMARY KEY,
    raw_record_id INTEGER REFERENCES applicant_records(record_id),
    dataset TEXT NOT NULL,
    target INTEGER CHECK(target IN (0, 1)),
    age REAL CHECK(age > 0 AND age <= 120),
    monthly_income REAL CHECK(monthly_income >= 0),
    segment TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS applicant_features (
    applicant_key TEXT NOT NULL REFERENCES curated_applicants(applicant_key),
    preprocessing_version TEXT NOT NULL,
    features_json TEXT NOT NULL,
    PRIMARY KEY (applicant_key, preprocessing_version)
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY,
    applicant_key TEXT NOT NULL REFERENCES curated_applicants(applicant_key),
    model_version TEXT NOT NULL,
    pd REAL NOT NULL CHECK(pd >= 0 AND pd <= 1),
    score REAL NOT NULL,
    recommendation TEXT NOT NULL CHECK(recommendation IN ('APPROVE','REJECT','MANUAL_REVIEW')),
    predicted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE VIEW IF NOT EXISTS overall_default_rate AS
SELECT dataset, COUNT(target) AS labeled_count, SUM(target) AS defaults,
       AVG(target) AS default_rate FROM curated_applicants GROUP BY dataset;
CREATE VIEW IF NOT EXISTS default_rate_by_band AS
SELECT dataset, CASE WHEN age IS NULL THEN 'missing' WHEN age < 35 THEN 'under_35'
                    WHEN age < 60 THEN '35_to_59' ELSE '60_plus' END AS age_band,
       COUNT(target) AS labeled_count, AVG(target) AS default_rate
FROM curated_applicants GROUP BY dataset, age_band;
CREATE VIEW IF NOT EXISTS segment_default_rate AS
WITH segments AS (
    SELECT dataset, segment, COUNT(target) AS labeled_count, SUM(target) AS defaults
    FROM curated_applicants GROUP BY dataset, segment
)
SELECT *, 1.0 * defaults / NULLIF(labeled_count, 0) AS default_rate FROM segments;
CREATE VIEW IF NOT EXISTS prediction_risk_rank AS
SELECT p.applicant_key, a.dataset, p.model_version, p.pd, a.target,
       NTILE(10) OVER (PARTITION BY a.dataset, p.model_version ORDER BY p.pd DESC, p.applicant_key) AS risk_decile
FROM predictions p JOIN curated_applicants a USING (applicant_key)
WHERE p.prediction_id = (
    SELECT MAX(latest.prediction_id) FROM predictions latest
    WHERE latest.applicant_key = p.applicant_key AND latest.model_version = p.model_version
);
