"""
Exercício 5.2: Análise de Logs com PySpark
Arquivo: ex5_2_spark_logs.py
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    regexp_extract, col, count, desc, hour,
    to_timestamp, sum as spark_sum, avg, countDistinct
)
from pyspark.sql.types import StructType, StructField, StringType, IntegerType


def analyze_logs_spark(log_file: str):
    """
    Análise completa de logs usando PySpark
    """
    spark = SparkSession.builder \
        .appName("Log Analysis") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    try:
        # Lê arquivo de logs
        logs_df = spark.read.text(log_file)

        # Parse logs usando regexp_extract
        # Padrão: IP - - [timestamp] "METHOD URL PROTOCOL" STATUS SIZE
        parsed_logs = logs_df.select(
            regexp_extract('value', r'^(\S+)', 1).alias('ip'),
            regexp_extract('value', r'\[(.*?)\]', 1).alias('timestamp'),
            regexp_extract('value', r'"(\S+)', 1).alias('method'),
            regexp_extract('value', r'"\S+ (\S+)', 1).alias('url'),
            regexp_extract('value', r'" (\d{3})', 1).cast(
                IntegerType()).alias('status'),
            regexp_extract('value', r'" \d{3} (\d+)',
                           1).cast(IntegerType()).alias('size')
        )

        # Converte timestamp (sem fuso)
        parsed_logs = parsed_logs.withColumn(
            'timestamp_dt',
            to_timestamp('timestamp', 'dd/MMM/yyyy:HH:mm:ss')
        )

        # Cria view temporária para SQL
        parsed_logs.createOrReplaceTempView("logs")

        # ===== ANÁLISE 1: URLs MAIS ACESSADAS =====
        print("\n📊 TOP 10 URLs MAIS ACESSADAS:")
        print("-" * 80)
        top_urls = spark.sql("""
            SELECT url, COUNT(*) as access_count
            FROM logs
            WHERE url != ''
            GROUP BY url
            ORDER BY access_count DESC
            LIMIT 10
        """)
        top_urls.show(truncate=False)

        # ===== ANÁLISE 2: DISTRIBUIÇÃO DE STATUS HTTP =====
        print("\n📊 DISTRIBUIÇÃO DE STATUS HTTP:")
        print("-" * 80)
        status_dist = spark.sql("""
            SELECT 
                status,
                COUNT(*) AS count
            FROM logs
            WHERE status IS NOT NULL
            GROUP BY status
            ORDER BY count DESC
        """)
        status_dist.show()

        # ===== ANÁLISE 3: BANDWIDTH POR URL =====
        print("\n📊 TOP URLs POR BANDWIDTH (MB):")
        print("-" * 80)
        bandwidth_by_url = spark.sql("""
            SELECT 
                url,
                ROUND(SUM(size) / 1024.0 / 1024.0, 3) AS bandwidth_mb
            FROM logs
            WHERE url != '' AND size IS NOT NULL
            GROUP BY url
            ORDER BY bandwidth_mb DESC
            LIMIT 10
        """)
        bandwidth_by_url.show(truncate=False)

        # ===== ANÁLISE 4: ACESSOS POR HORA =====
        print("\n📊 DISTRIBUIÇÃO DE ACESSOS POR HORA:")
        print("-" * 80)
        accesses_by_hour = spark.sql("""
            SELECT 
                HOUR(timestamp_dt) AS hour,
                COUNT(*) AS access_count
            FROM logs
            WHERE timestamp_dt IS NOT NULL
            GROUP BY HOUR(timestamp_dt)
            ORDER BY hour
        """)
        accesses_by_hour.show()

        # ===== ANÁLISE 5: IPs ÚNICOS POR HORA =====
        print("\n📊 IPs ÚNICOS POR HORA:")
        print("-" * 80)
        unique_ips_by_hour = spark.sql("""
            SELECT 
                HOUR(timestamp_dt) AS hour,
                COUNT(DISTINCT ip) AS unique_ips
            FROM logs
            WHERE timestamp_dt IS NOT NULL
            GROUP BY HOUR(timestamp_dt)
            ORDER BY hour
        """)
        unique_ips_by_hour.show()

        # ===== ANÁLISE 6: TAXA DE ERROS =====
        print("\n📊 TAXA DE ERROS (4xx e 5xx):")
        print("-" * 80)
        error_rate = spark.sql("""
            SELECT 
                CASE 
                    WHEN status >= 400 AND status < 500 THEN '4xx Client Error'
                    WHEN status >= 500 THEN '5xx Server Error'
                    ELSE '2xx/3xx Success'
                END as status_category,
                COUNT(*) as count,
                ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM logs WHERE status IS NOT NULL), 2) as percentage
            FROM logs
            WHERE status IS NOT NULL
            GROUP BY status_category
            ORDER BY count DESC
        """)
        error_rate.show()

    finally:
        spark.stop()


if __name__ == "__main__":
    # Exemplo: criar um log de teste pequeno (opcional)
    sample_logs = [
        '192.168.1.100 - - [01/Jan/2025:08:30:45] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.101 - - [01/Jan/2025:08:31:12] "GET /about.html HTTP/1.1" 200 2345',
        '192.168.1.102 - - [01/Jan/2025:09:15:21] "POST /api/data HTTP/1.1" 201 567',
        '192.168.1.100 - - [01/Jan/2025:09:20:45] "GET /contact.html HTTP/1.1" 404 0',
        '192.168.1.103 - - [01/Jan/2025:10:05:33] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.101 - - [01/Jan/2025:10:30:12] "GET /api/users HTTP/1.1" 500 0',
        '192.168.1.104 - - [01/Jan/2025:14:45:21] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.105 - - [01/Jan/2025:15:20:45] "GET /index.html HTTP/1.1" 200 1234',
    ]

    with open("logs_example.log", "w") as f:
        for line in sample_logs:
            f.write(line + "\n")

    print("=" * 80)
    print("EXERCÍCIO 5.2: ANÁLISE DE LOGS COM PYSPARK")
    print("=" * 80)

    analyze_logs_spark("logs_example.log")
