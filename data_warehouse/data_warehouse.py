#Project 1 — Data Warehouse Optimization.


# -------- Stage 1 - Spark session + this raw orders date
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.types import IntegerType




spark=SparkSession.builder \
    .appName('DWOptimization') \
    .config('spark.sql.adaptive.enabled','true') \
    .config('spark.sql.adaptive.coalescePartitions.enabled','true') \
    .config('spark.sql.shuffle.partitions','200') \
    .getOrCreate()
spark.sparkContext.setLogLevel('WARN')


# orders fact table
orders_schema=StructType([
    StructField('order_id',StringType(),False),
    StructField('customer_id',StringType(),False),
    StructField('product_id',StringType(),False),
    StructField('region',StringType(),True),
    StructField('order_date',StringType(),True),
    StructField('amount',DoubleType(),True),
    StructField('status',StringType(),True),
])

orders_data=[
    ("O001", "C001", "P001", "SOUTH", "2024-01-15", 1200.0, "COMPLETED"),
    ("O002", "C002", "P002", "NORTH", "2024-01-20", 850.0,  "COMPLETED"),
    ("O003", "C001", "P003", "SOUTH", "2024-02-10", 3200.0, "COMPLETED"),
    ("O004", "C003", "P001", "EAST",  "2024-02-18", 500.0,  "PENDING"),
    ("O005", "C004", "P004", "WEST",  "2024-03-05", 1750.0, "COMPLETED"),
    ("O006", "C002", "P002", "NORTH", "2024-03-22", 620.0,  "CANCELLED"),
    ("O007", "C005", "P005", "SOUTH", "2024-04-01", 2100.0, "COMPLETED"),
    ("O008", "C001", "P001", "SOUTH", "2024-04-14", 950.0,  "COMPLETED"),
    ("O009", "C003", "P003", "EAST",  "2024-05-09", 400.0,  "COMPLETED"),
    ("O010", "C006", "P006", "WEST",  "2024-05-30", 3300.0, "COMPLETED"),
]

orders_df=spark.createDataFrame(orders_data,schema=orders_schema)

print(f'The Length of the Orders Data is {orders_df.count()} rows')
print(orders_df.schema)


customer_dim_schema=StructType([
    StructField('customer_id',StringType(),False),
    StructField('customer_name',StringType(),True),
    StructField('region',StringType(),True),
    StructField('tier',StringType(),True)
])

customer_dim=[
    ('C001','Altaf','North','Gold'),
    ('C002','Rahul Sharma','South','Standard'),
    ('C003','Priya Reddy','North','Standard'),
    ('C004','Amit Joshi','North','Standard'),
    ('C005','Sneha Patil','South','Gold'),
    ('C006','Karthik Nair','East','Gold'),
    ('C007','Deepa Menon','East','Standard'),
    ('C008','Suresh Rao','West','Standard'),
    ('C009','Dayanand Shettar','North','Premium'),
    ('C010','Meena Iyer','North','Gold')
]

customer_dim_df=spark.createDataFrame(customer_dim,customer_dim_schema)
customer_dim_df.show(truncate=False)

orders_new=orders_df \
        .withColumn('order_date',F.to_date('order_date','yyyy-MM-dd')) \
        .withColumn('year',F.year(F.col('order_date'))) \
        .withColumn('month',F.month(F.col('order_date'))) \
        .withColumn('amount',F.round(F.col('amount'),2)) \
        .filter(F.col('order_date').isNotNull())

orders_new.show(truncate=False)




orders_new.filter((F.col('year')==2024) & (F.col('region')=='SOUTH')).explain()


orders_new.groupBy('region').count().show()


output_path='/mnt/c/ImageClassification/dataengineer/data_warehouse/output/orders_partitioned'
orders_new.write \
    .mode('overwrite') \
    .partitionBy('year','month') \
    .parquet(output_path)

orders_partitioned=spark.read.parquet(output_path)

jan_df=orders_partitioned.filter((F.col('year')==2024) & (F.col('month')==1))
jan_df.explain()
print(f'The total rows in January are : {jan_df.count()}')


spark.sql('CREATE DATABASE IF NOT EXISTS warehousedb')

orders_new.write.mode('overwrite') \
        .bucketBy(8,'customer_id') \
        .sortBy('customer_id') \
        .saveAsTable('warehousedb.orders_bucketed')

orders_table=spark.table('warehousedb.orders_bucketed')
left_join_df=orders_table.join(customer_dim_df,'customer_id','left')


broadcast_df=orders_table.join(F.broadcast(customer_dim_df),'customer_id','left')


spark.conf.set('spark.sql.adaptive.skewJoin.enabled','true')

NUM_SALT=5
orders_new=orders_new.withColumn('salt', (F.rand()*NUM_SALT).cast(IntegerType()))
orders_new=orders_new.withColumn('salted_key',
                                 F.concat(F.col('customer_id').cast('string'),F.lit('_'),F.col('salt'))
                                )

customer_dim_df=customer_dim_df.withColumn('salt_array',F.array([
    F.lit(i) for i in range(NUM_SALT)
]))

customer_dim_df=customer_dim_df.withColumn('salt',F.explode(F.col('salt_array')))
customer_dim_df=customer_dim_df.withColumn('salted_key',
                                           F.concat(F.col('customer_id').cast('string'),F.lit('_'),F.col('salt'))
                                           )

result=orders_new.join(customer_dim_df,'salted_key','inner')
result=result.drop('salt','salted_key','salt_array') \
             .drop(customer_dim_df.region) \
             .drop(customer_dim_df.customer_id)

result.show()

spark.stop()

