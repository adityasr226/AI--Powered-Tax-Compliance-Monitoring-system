"""
PySpark Big Data Analytics Module
Final Updated Version
- Auto configures Java + Spark paths on Windows
- Loads Parquet safely
- Falls back to CSV if Parquet fails
- Creates analytics outputs for Tax Compliance Project

Run:
python pyspark_analytics.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# AUTO ENVIRONMENT SETUP (Windows)
# =====================================================
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot"
os.environ["SPARK_HOME"] = r"C:\Users\ADi\AppData\Local\Programs\Python\Python311\Lib\site-packages\pyspark"

os.environ["PATH"] = (
    os.environ["JAVA_HOME"] + r"\bin;" +
    os.environ["SPARK_HOME"] + r"\bin;" +
    os.environ["PATH"]
)

# =====================================================
# IMPORTS
# =====================================================
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# =====================================================
# OUTPUT FOLDER
# =====================================================
os.makedirs("data/spark_output", exist_ok=True)

# =====================================================
# MAIN FUNCTION
# =====================================================
def run_spark_analytics():
    print("=" * 55)
    print("  PySpark Big Data Analytics Pipeline")
    print("=" * 55)

    # -------------------------------------------------
    # CREATE SPARK SESSION
    # -------------------------------------------------
    spark = SparkSession.builder \
        .appName("TaxComplianceAnalytics") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "50") \
        .config("spark.ui.showConsoleProgress", "false") \
        .config("spark.sql.parquet.int96RebaseModeInRead", "LEGACY") \
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "LEGACY") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    print("\n[1] Spark session initialised")

    # -------------------------------------------------
    # LOAD DATASET
    # -------------------------------------------------
    print("[2] Loading dataset...")

    df = None

    # Try Parquet first
    try:
        df = spark.read \
            .option("int96RebaseMode", "LEGACY") \
            .option("datetimeRebaseMode", "LEGACY") \
            .parquet("data/taxpayer_scored.parquet")

        print("    Loaded from Parquet")

    except Exception as e:
        print("    Parquet failed:", str(e)[:200])
        print("    Trying CSV fallback...")

        try:
            df = spark.read.csv(
                "data/taxpayer_scored.csv",
                header=True,
                inferSchema=True
            )
            print("    Loaded from CSV")

        except Exception as e2:
            print("❌ Failed to load both Parquet and CSV.")
            print(e2)
            spark.stop()
            return

    print(f"    Records: {df.count():,}")
    print(f"    Columns: {len(df.columns)}")

    # -------------------------------------------------
    # CLEAN NUMERIC COLUMNS
    # -------------------------------------------------
    numeric_cols = [
        "reported_income",
        "tax_paid",
        "tax_gap",
        "ml_risk_score",
        "potential_recovery",
        "effective_tax_rate",
        "ml_audit_flag",
        "is_anomaly"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df = df.withColumn(col, F.col(col).cast("double"))

    # -------------------------------------------------
    # YEARLY SUMMARY
    # -------------------------------------------------
    print("[3] Running yearly analytics...")

    yearly = df.groupBy("filing_year").agg(
        F.count("*").alias("total_records"),
        F.sum("reported_income").alias("total_income"),
        F.sum("tax_paid").alias("total_tax_paid"),
        F.sum("tax_gap").alias("total_tax_gap"),
        F.avg("ml_risk_score").alias("avg_risk_score"),
        F.sum("ml_audit_flag").alias("flagged_count"),
        F.sum("is_anomaly").alias("anomaly_count")
    ).orderBy("filing_year")

    # -------------------------------------------------
    # STATE SUMMARY
    # -------------------------------------------------
    print("[4] Running state analytics...")

    by_state = df.groupBy("state").agg(
        F.count("*").alias("count"),
        F.sum("tax_gap").alias("total_gap"),
        F.avg("ml_risk_score").alias("avg_risk"),
        F.sum("is_anomaly").alias("anomalies")
    ).orderBy(F.desc("total_gap"))

    # -------------------------------------------------
    # SECTOR SUMMARY
    # -------------------------------------------------
    print("[5] Running sector analytics...")

    by_sector = df.groupBy("sector").agg(
        F.count("*").alias("count"),
        F.avg("reported_income").alias("avg_income"),
        F.avg("effective_tax_rate").alias("avg_eff_rate"),
        F.avg("ml_risk_score").alias("avg_risk"),
        F.sum("potential_recovery").alias("total_recovery")
    ).orderBy(F.desc("avg_risk"))

    # -------------------------------------------------
    # HIGH RISK CASES
    # -------------------------------------------------
    print("[6] Extracting high-risk taxpayers...")

    high_risk = df.filter(F.col("ml_risk_score") >= 0.75) \
        .select(
            "taxpayer_id",
            "taxpayer_type",
            "state",
            "sector",
            "reported_income",
            "tax_gap",
            "ml_risk_score",
            "potential_recovery"
        ) \
        .orderBy(F.desc("potential_recovery"))

    # -------------------------------------------------
    # SAVE OUTPUTS
    # -------------------------------------------------
    print("[7] Saving outputs...")

    outputs = [
        (yearly, "yearly_summary"),
        (by_state, "state_summary"),
        (by_sector, "sector_summary")
    ]

    for spark_df, name in outputs:
        pdf = spark_df.toPandas()
        path = f"data/spark_output/{name}.csv"
        pdf.to_csv(path, index=False)
        print(f"    Saved: {path}")

    high_risk_pd = high_risk.limit(10000).toPandas()
    high_risk_pd.to_csv("data/spark_output/high_risk_cases.csv", index=False)
    print("    Saved: data/spark_output/high_risk_cases.csv")

    # -------------------------------------------------
    # FINAL INSIGHTS
    # -------------------------------------------------
    print("\n[8] Key Insights")

    yr = yearly.toPandas()

    print(f"    Total Income      : ${yr['total_income'].sum()/1e9:.2f} Billion")
    print(f"    Total Tax Gap     : ${yr['total_tax_gap'].sum()/1e9:.2f} Billion")
    print(f"    Audit Flags       : {int(yr['flagged_count'].sum()):,}")
    print(f"    Avg Risk Score    : {yr['avg_risk_score'].mean():.2f}")

    # -------------------------------------------------
    # STOP SPARK
    # -------------------------------------------------
    spark.stop()

    print("\n✅ PySpark pipeline completed successfully!")
    print("📁 Outputs saved in: data/spark_output/")


# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    run_spark_analytics()