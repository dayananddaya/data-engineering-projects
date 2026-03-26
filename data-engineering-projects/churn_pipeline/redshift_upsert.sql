-- Delete ALL old rows for customers in today's batch in one shot
TRUNCATE TABLE analytics.churn_features_staging;
COPY analytics.churn_features_staging
FROM 's3://your-bucket/churn_pipeline/output/'
IAM_ROLE 'arn:aws:iam::123456789012:role/RedshiftS3Role'
FORMAT AS PARQUET;


DELETE FROM analytics.churn_features
WHERE customer_id IN (SELECT customer_id FROM analytics.churn_features_staging);

-- Bulk insert the fresh rows
INSERT INTO analytics.churn_features SELECT * FROM analytics.churn_features_staging;
VACUUM analytics.churn_features;
ANALYZE analytics.churn_features;
