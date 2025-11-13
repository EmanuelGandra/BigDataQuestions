"""
Exercício 5.3: Análise de Vendas com PySpark
Arquivo: ex5_3_spark_sales.py
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, sum as spark_sum, count, avg, round as spark_round,
    month, year, dayofweek, hour, desc, row_number, dense_rank
)
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, StringType,
    IntegerType, DoubleType, TimestampType
)


def sales_analysis_spark(sales_file: str):
    """
    Análise completa de vendas usando PySpark
    """
    spark = SparkSession.builder \
        .appName("Sales Analysis") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    try:
        # Define schema
        schema = StructType([
            StructField("transaction_id", StringType(), True),
            StructField("product_id", StringType(), True),
            StructField("product_name", StringType(), True),
            StructField("category", StringType(), True),
            StructField("quantity", IntegerType(), True),
            StructField("price", DoubleType(), True),
            StructField("seller_id", StringType(), True),
            StructField("region", StringType(), True),
            StructField("timestamp", TimestampType(), True)
        ])

        # Lê dados (assumindo CSV)
        sales_df = spark.read \
            .option("header", "true") \
            .schema(schema) \
            .csv(sales_file)

        # Adiciona coluna de valor total
        sales_df = sales_df.withColumn(
            "total_value",
            col("quantity") * col("price")
        )

        # Cria view
        sales_df.createOrReplaceTempView("sales")

        # ===== ANÁLISE 1: RECEITA POR PRODUTO =====
        print("\n💰 TOP 10 PRODUTOS POR RECEITA:")
        print("-" * 80)
        product_revenue = spark.sql("""
            SELECT 
                product_id,
                product_name,
                SUM(quantity) AS total_quantity,
                ROUND(SUM(total_value), 2) AS total_revenue
            FROM sales
            GROUP BY product_id, product_name
            ORDER BY total_revenue DESC
            LIMIT 10
        """)
        product_revenue.show(truncate=False)

        # ===== ANÁLISE 2: RECEITA POR CATEGORIA =====
        print("\n📊 RECEITA POR CATEGORIA:")
        print("-" * 80)
        category_revenue = spark.sql("""
            SELECT 
                category,
                SUM(quantity) AS total_quantity,
                ROUND(SUM(total_value), 2) AS total_revenue
            FROM sales
            GROUP BY category
            ORDER BY total_revenue DESC
        """)
        category_revenue.show(truncate=False)

        # ===== ANÁLISE 3: PERFORMANCE DE VENDEDORES =====
        print("\n🏆 TOP 10 VENDEDORES:")
        print("-" * 80)
        seller_performance = spark.sql("""
            SELECT 
                seller_id,
                COUNT(*) as total_sales,
                SUM(quantity) as total_items_sold,
                ROUND(SUM(total_value), 2) as total_revenue,
                ROUND(AVG(total_value), 2) as avg_sale_value
            FROM sales
            GROUP BY seller_id
            ORDER BY total_revenue DESC
            LIMIT 10
        """)
        seller_performance.show(truncate=False)

        # ===== ANÁLISE 4: VENDAS POR REGIÃO =====
        print("\n🗺️ VENDAS POR REGIÃO:")
        print("-" * 80)
        region_revenue = spark.sql("""
            SELECT 
                region,
                SUM(quantity) AS total_quantity,
                ROUND(SUM(total_value), 2) AS total_revenue
            FROM sales
            GROUP BY region
            ORDER BY total_revenue DESC
        """)
        region_revenue.show(truncate=False)

        # ===== ANÁLISE 5: ANÁLISE TEMPORAL POR MÊS =====
        print("\n📅 VENDAS POR MÊS:")
        print("-" * 80)
        monthly_sales = sales_df.select(
            year(col("timestamp")).alias("year"),
            month(col("timestamp")).alias("month"),
            col("total_value")
        ).groupBy("year", "month") \
         .agg(
             spark_round(spark_sum("total_value"), 2).alias("total_revenue"),
             count("*").alias("num_sales")
        ) \
            .orderBy("year", "month")

        monthly_sales.show(truncate=False)

        # ===== ANÁLISE 6: PRODUTOS MAIS VENDIDOS POR CATEGORIA =====
        print("\n🥇 TOP 3 PRODUTOS POR CATEGORIA:")
        print("-" * 80)
        product_cat_agg = sales_df.groupBy(
            "category", "product_id", "product_name"
        ).agg(
            spark_sum("quantity").alias("total_quantity"),
            spark_sum("total_value").alias("total_revenue")
        )

        window_spec = Window.partitionBy(
            "category").orderBy(desc("total_revenue"))
        ranked_products = product_cat_agg.withColumn(
            "rank", dense_rank().over(window_spec)
        ).filter(col("rank") <= 3).orderBy("category", "rank")

        ranked_products.show(truncate=False)

        # ===== ANÁLISE 7: COHORT ANALYSIS (Vendas por Hora do Dia) =====
        print("\n👥 COHORT ANALYSIS (Vendas por Hora do Dia):")
        print("-" * 80)
        cohort = sales_df.withColumn(
            "hour_of_day", hour(col("timestamp"))
        ).groupBy("hour_of_day") \
         .agg(
             spark_round(spark_sum("total_value"), 2).alias("total_revenue"),
             count("*").alias("num_sales"),
             spark_round(avg("total_value"), 2).alias("avg_sale_value")
        ).orderBy("hour_of_day")

        cohort.show(truncate=False)

    finally:
        spark.stop()


if __name__ == "__main__":
    # Criar um CSV de teste pequeno
    sample_rows = [
        "T001,P001,Notebook Dell,Eletrônicos,1,3500.00,S001,Sudeste,2025-01-15 10:30:00",
        "T002,P002,Mouse Logitech,Eletrônicos,2,150.00,S002,Sul,2025-01-15 11:45:00",
        "T003,P001,Notebook Dell,Eletrônicos,1,3500.00,S001,Nordeste,2025-01-15 14:20:00",
        "T004,P003,Livro Python,Livros,3,80.00,S003,Sudeste,2025-01-15 15:30:00",
        "T005,P004,Cadeira Gamer,Móveis,1,1200.00,S002,Sul,2025-01-16 09:15:00",
        "T006,P002,Mouse Logitech,Eletrônicos,5,150.00,S001,Centro-Oeste,2025-01-16 10:30:00",
        "T007,P005,Mesa Office,Móveis,1,800.00,S004,Nordeste,2025-01-16 13:45:00",
        "T008,P001,Notebook Dell,Eletrônicos,2,3500.00,S001,Sudeste,2025-01-16 16:20:00",
        "T009,P003,Livro Python,Livros,1,80.00,S003,Norte,2025-01-17 11:30:00",
        "T010,P006,Teclado Mecânico,Eletrônicos,3,450.00,S002,Sul,2025-01-17 14:15:00",
    ]

    with open("sales_example.csv", "w", encoding="utf-8") as f:
        f.write(
            "transaction_id,product_id,product_name,category,quantity,price,seller_id,region,timestamp\n")
        for row in sample_rows:
            f.write(row + "\n")

    print("=" * 80)
    print("EXERCÍCIO 5.3: ANÁLISE DE VENDAS COM PYSPARK")
    print("=" * 80)

    sales_analysis_spark("sales_example.csv")
