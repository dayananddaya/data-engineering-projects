from pyspark.sql import SparkSession
from pyspark.sql.types import * 
from pyspark.sql import functions as F
from datetime import datetime

spark=SparkSession.builder \
    .appName('ChurnPipeline') \
    .getOrCreate()

spark.sparkContext.setLogLevel('WARN')

customers_schema=StructType([
    StructField('customer_id',StringType(), False),
    StructField('name',StringType(), True),
    StructField('signup_date', StringType(), True),
    StructField('plan',StringType(),True),
    StructField('monthly_fee',DoubleType(),True),
    StructField('is_active',BooleanType(),True),
])

customers_data=[
    ("C001", "Rahul Sharma",  "2022-01-15", "Premium",  999.0,  True),
    ("C002", "Priya Reddy",   "2022-03-20", "Basic",    299.0,  True),
    ("C003", "Amit Joshi",    "2021-11-05", "Standard", 599.0,  True),
    ("C004", "Sneha Patil",   "2023-02-28", "Premium",  999.0,  True),
    ("C005", "Karthik Nair",  "2021-06-10", "Basic",    299.0,  False),
    ("C006", "Deepa Menon",   "2022-08-01", "Standard", 599.0,  True),
    ("C007", "Vijay Kumar",   "2023-05-15", "Basic",    299.0,  False),
    ("C008", "Ananya Singh",  "2022-12-01", "Premium",  999.0,  True),
    ("C009", "Suresh Rao",    "2021-03-20", "Standard", 599.0,  True),
    ("C010", "Meena Iyer",    None,          "Basic",   299.0,  True),  # null date — intentional
]

customers_df=spark.createDataFrame(customers_data,customers_schema)

print(f'\n Customers loaded: {customers_df.count()} rows')
customers_df.show(truncate=False)



# --- Events Day 1 (from API) ---
events_schema_day1 = StructType([
    StructField("customer_id",      StringType(),  False),
    StructField("event_type",       StringType(),  True),
    StructField("event_date",       StringType(),  True),
    StructField("session_duration", IntegerType(), True),
    StructField("cancel_reason",    StringType(),  True),
])

events_day1 = [
    ("C001", "login",    "2024-05-29", 240, None),
    ("C002", "login",    "2024-05-29", 180, None),
    ("C003", "cancel",   "2024-05-29", 30,  "PLAN_CHANGE"),
    ("C005", "login",    "2024-05-29", 10,  None),
    ("C007", "cancel",   "2024-05-29", 5,   "PRICE_TOO_HIGH"),
]

# --- Events Day 2 — API added a new column 'page_views' ---
events_schema_day2 = StructType([
    StructField("customer_id",      StringType(),  False),
    StructField("event_type",       StringType(),  True),
    StructField("event_date",       StringType(),  True),
    StructField("session_duration", IntegerType(), True),
    StructField("cancel_reason",    StringType(),  True),
    StructField("page_views",       IntegerType(), True),  # new field
])

events_day2 = [
    ("C001", "purchase", "2024-05-30", 300, None,         5),
    ("C004", "login",    "2024-05-30", 450, None,         12),
    ("C006", "cancel",   "2024-05-30", 20,  "COMPETITOR", 2),
    ("C008", "login",    "2024-05-30", 600, None,         8),
    ("C009", "purchase", "2024-05-30", 200, None,         3),
]

df1 = spark.createDataFrame(events_day1, schema=events_schema_day1)
df2 = spark.createDataFrame(events_day2, schema=events_schema_day2)

print(f"\n Day 1 events: {df1.count()} rows | columns: {df1.columns}")
print(f"\n Day 2 events: {df2.count()} rows | columns: {df2.columns}")


# df1.union(df2).show() fails in the production because when api adds a new column union() crashes in production and pipeline breaks overnight
# fix 
def align_sechemas(df1,df2):
    for c in set(df2.columns) - set(df1.columns):
        df1=df1.withColumn(c,F.lit(None).cast(df2.schema[c].dataType))
    for c in set(df1.columns)-set(df2.columns):
        df2=df2.withColumn(c,F.lit(None).cast(df1.schema[c].dataType))
    return df1.select(sorted(df1.columns)), df2.select(sorted(df2.columns))

df1_aligned, df2_aligned = align_sechemas(df1, df2)
events_df=df1_aligned.union(df2_aligned)
events_df.show()


print('\n ---- Data Quality report ---')
total=customers_df.count()
for col_name in customers_df.columns:
    nulls=customers_df.filter(F.col(col_name).isNull()).count()
    if nulls > 0:
        print(f'Warning {col_name}: {nulls}/{total} nulls')

print('Check complete \n')


REFERENCE_DATE=datetime(2024,5,30)

customers_clean=customers_df \
        .withColumn('signup_date',
                    F.when(F.col('signup_date').isNull(),F.lit('2020-01-01'))
                    .otherwise(F.col('signup_date'))) \
        .withColumn('signup_date',F.to_date('signup_date','yyyy-MM-dd')) \
        .withColumn('plan',F.upper(F.trim(F.col('plan')))) \
        .withColumn('account_age_days',
                    F.datediff(F.lit(REFERENCE_DATE.date()), F.col('signup_date'))) \
        .withColumn('churn_label',F.when(F.col('is_active')==False,1).otherwise(0))

customers_clean.show(truncate=False)


#  ----- Stage 4 : Feature Engineering --------

event_features=events_df \
            .withColumn('event_date', F.to_date('event_date','yyyy-MM-dd')) \
            .groupBy('customer_id') \
            .agg(
                F.count('event_type').alias('total_events'),
                F.sum(F.when(F.col('event_type')== 'login',    1).otherwise(0)).alias('login_count'),
                F.sum(F.when(F.col('event_type')== 'cancel',   1).otherwise(0)).alias('cancel_attempts'),
                F.sum(F.when(F.col('event_type')== 'purchase', 1).otherwise(0)).alias('purchase_count'),
                F.avg('session_duration').alias('avg_session_Sec'),
                F.max('event_date').alias('last_activity_date')
            ) \
            .withColumn('days_since_activity',
                        F.datediff(F.lit(REFERENCE_DATE.date()),F.col('last_activity_date')))


event_features.show(truncate=False)


churn_features=customers_clean.join(
    event_features,on='customer_id',how='left'
).fillna({
    'total_events'        : 0,
    'login_count'         : 0,
    'cancel_attempts'     : 0,
    'purchase_count'      : 0,
    'avg_session_sec'     : 0.0,
    'days_since_activity' : 999
})

churn_features.select(
    'customer_id', 'name', 'plan', 'churn_label', 'total_events',
    'cancel_attempts', 'days_since_activity'
).show(truncate=False)


# Stge 6: Churn Risk Scoring -----------------------
churn_scored=churn_features \
        .withColumn('risk_score',
                    F.when(F.col('cancel_attempts')>=1,40).otherwise(0) +
                    F.when(F.col('days_since_activity')>30,30).otherwise(0)+
                    F.when(F.col('login_count')==0,20).otherwise(0)+
                    F.when(F.col('account_age_days') < 90, 10).otherwise(0)
        ) \
        .withColumn('risk_tier',
                    F.when(F.col('risk_score') >= 60, 'HIGH')
                    .when(F.col('risk_score') >= 30, 'MEDIUM')
                    .otherwise('LOW')
        )

churn_scored.select(
    'customer_id',
    'name',
    'plan',
    'churn_label',
    'risk_score',
    'risk_tier'
).show(truncate=False)



# --------- Stage 7 : Write partitioned Parquet ----------
output_path='mnt/c/ImageClassification/dataengineer/churn_pipeline/output'

churn_scored.write \
    .mode('overwrite') \
    .partitionBy('plan','risk_tier') \
    .parquet(output_path)

print(f'\n Data writter to : {output_path}')




