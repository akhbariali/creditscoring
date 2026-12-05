-- Run after: credit-scoring curate --path data/raw/cs-training.csv --dataset kaggle
-- sqlite3 data/credit_scoring.db < sql/analysis.sql
SELECT * FROM overall_default_rate;
SELECT * FROM default_rate_by_band ORDER BY dataset, age_band;
SELECT * FROM segment_default_rate ORDER BY dataset, default_rate DESC;
SELECT dataset, model_version, risk_decile, COUNT(*) AS applicants,
       AVG(target) AS observed_default_rate, AVG(pd) AS mean_predicted_pd
FROM prediction_risk_rank GROUP BY dataset, model_version, risk_decile;
