"""
Exercício 5.1: WordCount com PySpark
Arquivo: ex5_1_spark_wordcount.py
"""

from pyspark import SparkContext
from pyspark.sql import SparkSession
from pyspark.sql.functions import explode, split, lower, regexp_replace, col, desc
import time
import re


# ==================== ABORDAGEM 1: RDD API ====================

def wordcount_rdd(input_file: str, output_dir: str):
    """
    WordCount usando RDD API (baixo nível)
    """
    # Inicializa Spark Context
    sc = SparkContext("local[*]", "WordCount RDD")

    try:
        start_time = time.time()

        # 1. Leia o arquivo
        text_file = sc.textFile(input_file)

        # 2. FlatMap para dividir em palavras (limpando pontuação)
        # 3. Map para (palavra, 1)
        # 4. ReduceByKey para somar
        # 5. SortBy para ordenar por contagem (decrescente)
        counts = (
            text_file
            .flatMap(lambda line: re.sub(r"[^a-zA-Z0-9\s]", " ", line.lower()).split())
            .filter(lambda w: w != "")
            .map(lambda word: (word, 1))
            .reduceByKey(lambda a, b: a + b)
            .sortBy(lambda x: x[1], ascending=False)
        )

        # Coleta e mostra top 20
        top_20 = counts.take(20)
        print("\nTop 20 palavras (RDD API):")
        print("-" * 40)
        for word, count in top_20:
            print(f"{word:20s}: {count:,}")

        # Salva resultados
        counts.saveAsTextFile(output_dir)

        elapsed = time.time() - start_time
        print(f"\n⏱️  Tempo de execução (RDD): {elapsed:.2f} segundos")

    finally:
        sc.stop()


# ==================== ABORDAGEM 2: DATAFRAME API ====================

def wordcount_dataframe(input_file: str, output_dir: str):
    """
    WordCount usando DataFrame API (alto nível - RECOMENDADO)
    """
    # Cria Spark Session
    spark = SparkSession.builder \
        .appName("WordCount DataFrame") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()

    try:
        start_time = time.time()

        # 1. Leia arquivo como DataFrame
        df = spark.read.text(input_file)

        # 2. Use transformações: lower, regexp_replace, split, explode
        # 3. GroupBy e count
        # 4. OrderBy
        word_counts = (
            df
            .select(lower(col("value")).alias("line"))
            .select(regexp_replace("line", r"[^a-z0-9 ]", "").alias("line"))
            .select(explode(split(col("line"), " ")).alias("word"))
            .filter(col("word") != "")
            .groupBy("word")
            .count()
            .orderBy(desc("count"))
        )

        print("\nTop 20 palavras (DataFrame API):")
        print("-" * 40)
        word_counts.show(20, truncate=False)

        # Salva em parquet (mais eficiente)
        word_counts.write.mode("overwrite").parquet(output_dir)

        elapsed = time.time() - start_time
        print(f"\n⏱️  Tempo de execução (DataFrame): {elapsed:.2f} segundos")

    finally:
        spark.stop()


# ==================== ABORDAGEM 3: SPARK SQL ====================

def wordcount_sql(input_file: str):
    """
    WordCount usando Spark SQL
    """
    spark = SparkSession.builder.appName("WordCount SQL").getOrCreate()

    try:
        # Leia dados
        df = spark.read.text(input_file)
        df.createOrReplaceTempView("documents")

        # Query SQL para wordcount
        word_counts = spark.sql("""
            SELECT
                word,
                COUNT(*) AS count
            FROM (
                SELECT
                    EXPLODE(
                        SPLIT(
                            REGEXP_REPLACE(LOWER(value), '[^a-z0-9 ]', ''),
                            ' '
                        )
                    ) AS word
                FROM documents
            )
            WHERE word <> ''
            GROUP BY word
            ORDER BY count DESC
        """)

        print("\nTop 20 palavras (Spark SQL):")
        print("-" * 40)
        word_counts.show(20, truncate=False)

    finally:
        spark.stop()


# ==================== TESTE ====================
if __name__ == "__main__":
    # Cria arquivo de teste
    test_text = """
    Big Data is the future of technology.
    Data Science uses Big Data analytics.
    The future is Data driven and Big.
    Big Data Analytics is important for business.
    Machine Learning needs Big Data.
    """ * 100  # Replica para criar dataset maior

    with open("test_input.txt", "w") as f:
        f.write(test_text)

    print("=" * 80)
    print("EXERCÍCIO 5.1: WORDCOUNT COM PYSPARK")
    print("=" * 80)

    print("\n🔥 Executando WordCount com RDD API...")
    wordcount_rdd("test_input.txt", "output_rdd")

    print("\n🔥 Executando WordCount com DataFrame API...")
    wordcount_dataframe("test_input.txt", "output_dataframe")

    print("\n🔥 Executando WordCount com Spark SQL...")
    wordcount_sql("test_input.txt")
