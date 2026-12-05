CREATE VIEW analytics_applications AS
SELECT a.dataset_key, a.source_row, o.target, o.outcome_status,
       CASE WHEN d.adapter = 'gmsc' THEN 'gmsc_two_year_delinquency'
            ELSE d.adapter END AS target_definition,
       COALESCE(a.origination_month,
                date_trunc('month', a.application_timestamp AT TIME ZONE 'UTC')::date) AS vintage,
       (f.features->>'age')::numeric AS age,
       COALESCE((f.features->>'MonthlyIncome')::numeric,
                (f.features->>'annual_inc')::numeric / 12) AS monthly_income,
       COALESCE((f.features->>'RevolvingUtilizationOfUnsecuredLines')::numeric,
                (f.features->>'revol_util')::numeric) AS utilization,
       f.features
FROM applications a
JOIN datasets d USING (dataset_key)
JOIN feature_snapshots f USING (dataset_key, source_row)
LEFT JOIN credit_outcomes o USING (dataset_key, source_row);

CREATE VIEW default_rate AS
SELECT dataset_key, target_definition, count(*) AS applications,
       count(target) AS labeled, count(*) FILTER (WHERE target = 1) AS defaults,
       avg(target) AS default_rate
FROM analytics_applications GROUP BY dataset_key, target_definition;

CREATE VIEW default_rate_by_age AS
SELECT dataset_key, CASE WHEN age IS NULL THEN 'missing' WHEN age < 40 THEN '<40'
       WHEN age < 60 THEN '40–59' ELSE '60+' END AS band,
       count(*) AS applications, count(target) AS labeled, avg(target) AS default_rate
FROM analytics_applications GROUP BY dataset_key, band;

CREATE VIEW default_rate_by_income AS
SELECT dataset_key, CASE WHEN monthly_income IS NULL THEN 'missing'
       WHEN monthly_income = 0 THEN '0' WHEN monthly_income <= 3000 THEN '(0,3000]'
       WHEN monthly_income <= 7500 THEN '(3000,7500]' ELSE '>7500' END AS band,
       count(*) AS applications, count(target) AS labeled, avg(target) AS default_rate
FROM analytics_applications GROUP BY dataset_key, band;

CREATE VIEW default_rate_by_utilization AS
SELECT dataset_key, CASE WHEN utilization IS NULL THEN 'missing'
       WHEN utilization < 0.3 THEN '<0.3' WHEN utilization < 0.8 THEN '[0.3,0.8)'
       WHEN utilization <= 1 THEN '[0.8,1]' ELSE '>1' END AS band,
       count(*) AS applications, count(target) AS labeled, avg(target) AS default_rate
FROM analytics_applications GROUP BY dataset_key, band;

CREATE VIEW delinquency_analysis AS
SELECT dataset_key, feature AS measure, count(*) AS known_rows,
       count(*) FILTER (WHERE value::numeric > 0) AS rows_with_prior_delinquency,
       avg(value::numeric) AS mean_count
FROM analytics_applications
CROSS JOIN LATERAL jsonb_each_text(features) AS observations(feature, value)
WHERE value IS NOT NULL AND feature IN (
    'NumberOfTime30-59DaysPastDueNotWorse', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate', 'delinq_2yrs'
)
GROUP BY dataset_key, feature;

CREATE VIEW vintage_default_rate AS
SELECT dataset_key, target_definition, vintage, count(*) AS applications,
       count(target) AS labeled, avg(target) AS default_rate
FROM analytics_applications WHERE vintage IS NOT NULL
GROUP BY dataset_key, target_definition, vintage;

CREATE VIEW data_quality_summary AS
SELECT run_id, dataset_key, adapter, status, quality, recorded_at FROM ingestion_history;
