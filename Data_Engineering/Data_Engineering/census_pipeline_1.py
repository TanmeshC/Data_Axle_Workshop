# Databricks notebook source
# MAGIC %md
# MAGIC # Census Data Pipeline
# MAGIC ### Sections 3.1 – 3.8 | Source: `dataset/census_data_raw.csv` | Target: `workshop.default.donation_data_v1`
# MAGIC
# MAGIC | Section | Description |
# MAGIC |---------|-------------|
# MAGIC | 3.1 | Ingestion Contract |
# MAGIC | 3.2 | Column Standardization |
# MAGIC | 3.3 | Data Cleaning Rules |
# MAGIC | 3.4 | Event Time Parsing |
# MAGIC | 3.5 | Label Normalization |
# MAGIC | 3.6 | Numeric Casting |
# MAGIC | 3.7 | Data Quality Metrics |
# MAGIC | 3.8 | Publish Layer (Delta) |
# MAGIC
# MAGIC **Dataset profile (observed):**
# MAGIC - 49,764 raw rows · 17 columns
# MAGIC - Mixed-case column names (`AGE`, `OCCUPATION`, `EDUCATION-NUM`, etc.)
# MAGIC - Extra columns: `random_flag`, `source_system`
# MAGIC - `AGE` has trailing `$` noise and `ERROR_*` tokens
# MAGIC - `income` contains `ERROR_*` tokens, trailing spaces, and `<=80K` / `>80K` variants
# MAGIC - `event_time` has two formats: `dd/MM/yy` and `dd/MM/yy HH:mm`
# MAGIC - Numeric columns carry `$`, `%`, `.0k` suffixes
# MAGIC - ~3,500 nulls per column · 3 duplicate rows
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup — Imports & Spark Session

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType
from pyspark.sql.utils import AnalysisException

spark = SparkSession.builder \
    .appName("CensusDataPipeline") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

#spark.sparkContext.setLogLevel("WARN")
print("Spark session ready:", spark.version)


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.1 Ingestion Contract
# MAGIC - Read CSV with headers (`inferSchema=false` — keep all columns as raw strings for safe validation)
# MAGIC - Validate schema consistency against expected columns
# MAGIC - Capture row count and column metadata
# MAGIC - Identify data quality risks: `ERROR_*` tokens, nulls, inconsistent formats, duplicates
# MAGIC

# COMMAND ----------

RAW_PATH = "/Workspace/Users/tanmeshctc30@gmail.com/DbAcademy/dataset/census_data_raw.csv"

raw_df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "false") \
    .option("multiLine", "false") \
    .option("mode", "PERMISSIVE") \
    .csv(RAW_PATH)

ingested_row_count = raw_df.count()
ingested_col_count = len(raw_df.columns)

print(f"[INGESTION] Rows ingested  : {ingested_row_count}")
print(f"[INGESTION] Columns found  : {ingested_col_count}")
print(f"[INGESTION] Column list    : {raw_df.columns}")


# COMMAND ----------

# Actual columns in census_data_raw.csv (after lowercasing + standardising):
#   age, workclass, education_level, education_num, marital_status,
#   occupation, relationship, race, sex, capital_gain, capital_loss,
#   hours_per_week, native_country, income, event_time,
#   random_flag, source_system
#
# NOTE: 'fnlwgt' is absent in this dataset.
#       Extra columns 'random_flag' and 'source_system' are present — kept as metadata.

EXPECTED_COLUMNS = [
    "age", "workclass", "education_level", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income", "event_time", "random_flag", "source_system"
]

raw_cols_norm = [c.strip().lower().replace("-", "_") for c in raw_df.columns]
missing_cols  = [c for c in EXPECTED_COLUMNS if c not in raw_cols_norm]
extra_cols    = [c for c in raw_cols_norm  if c not in EXPECTED_COLUMNS]

print(f"[SCHEMA] Missing expected columns : {missing_cols if missing_cols else 'None'}")
print(f"[SCHEMA] Extra/unexpected columns : {extra_cols   if extra_cols   else 'None'}")

if missing_cols:
    raise ValueError(f"[SCHEMA ERROR] Required columns absent: {missing_cols}")

print("\n[SCHEMA] ✓ All expected columns present.")


# COMMAND ----------

# Data quality risk scan — pre-clean baseline
# Known risks in this dataset:
#   AGE        : trailing '$' (e.g. '39$'), ERROR_* tokens
#   income     : ERROR_* tokens, trailing spaces, mixed case (<=80K / >80K)
#   workclass  : nulls / '?'
#   event_time : two formats (dd/MM/yy and dd/MM/yy HH:mm)
#   numerics   : '$', '%', '.0k' suffixes

print("[QUALITY RISKS — PRE-CLEAN]")
for col in raw_df.columns:
    null_count  = raw_df.filter(F.col(col).isNull() | (F.trim(F.col(col)) == "")).count()
    token_count = raw_df.filter(F.col(col).rlike(r"^ERROR_")).count()
    print(f"  {col:<20} nulls={null_count:<6} error_tokens={token_count}")

dup_count = ingested_row_count - raw_df.dropDuplicates().count()
print(f"\n[QUALITY RISKS] Duplicate rows (full match): {dup_count}")


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.2 Column Standardization
# MAGIC - Convert all column names to **lowercase**
# MAGIC - Replace hyphens and spaces with underscores (`marital-status` → `marital_status`)
# MAGIC - Trim whitespace from column names
# MAGIC - Enforce **deterministic schema ordering** (sorted alphabetically)
# MAGIC

# COMMAND ----------

# Normalise column names: lowercase, strip whitespace, replace - and spaces with _
rename_map = {
    orig: orig.strip().lower().replace("-", "_").replace(" ", "_")
    for orig in raw_df.columns
}

df = raw_df
for orig, new in rename_map.items():
    if orig != new:
        df = df.withColumnRenamed(orig, new)

# Enforce deterministic column ordering
df = df.select(sorted(df.columns))

print("[STANDARDIZE] Rename map applied:")
for orig, new in rename_map.items():
    marker = " ← renamed" if orig != new else ""
    print(f"  {orig:<22} → {new}{marker}")

print(f"\n[STANDARDIZE] Final column order: {df.columns}")


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.3 Data Cleaning Rules
# MAGIC - **`age`**: strip trailing `$` and other non-digit chars; null out `ERROR_*` tokens; cast to numeric
# MAGIC - **`workclass`**: replace nulls and `?` with `'Unknown'`
# MAGIC - **All categorical columns**: trim whitespace; replace `?` with `'Unknown'`
# MAGIC - **`random_flag`**: fill nulls with `'N'` (absent = not flagged)
# MAGIC - Remove duplicates on business keys
# MAGIC

# COMMAND ----------

CATEGORICAL_COLS = [
    "workclass", "education_level", "marital_status",
    "occupation", "relationship", "race",
    "sex", "native_country", "income",
    "random_flag", "source_system"
]

# Business keys for deduplication
BUSINESS_KEYS = ["age", "education_level", "occupation", "sex", "race", "native_country"]

# ── age: null out ERROR_* rows, strip non-digit chars (e.g. '39$' → 39), cast to Long ──
df = df.withColumn(
    "age",
    F.when(F.col("age").rlike(r"^ERROR_"), None)
     .otherwise(F.regexp_replace(F.col("age"), r"[^\d]", ""))
)
df = df.withColumn("age", F.col("age").cast(LongType()))

age_nulled = df.filter(F.col("age").isNull()).count()
print(f"[CLEAN] age — rows nulled (ERROR_* / unparseable): {age_nulled}")


# COMMAND ----------

# ── workclass: fill nulls and '?' with 'Unknown' ──
df = df.withColumn(
    "workclass",
    F.when(
        F.col("workclass").isNull() | (F.trim(F.col("workclass")).isin("", "?")),
        F.lit("Unknown")
    ).otherwise(F.trim(F.col("workclass")))
)

# ── Trim all categorical columns ──
for col in CATEGORICAL_COLS:
    if col in df.columns:
        df = df.withColumn(col, F.trim(F.col(col)))

# ── Replace '?' with 'Unknown' in all categorical columns ──
for col in CATEGORICAL_COLS:
    if col in df.columns:
        df = df.withColumn(
            col,
            F.when(F.col(col) == "?", "Unknown").otherwise(F.col(col))
        )

# ── random_flag: fill nulls with 'N' (not flagged) ──
df = df.withColumn(
    "random_flag",
    F.when(F.col("random_flag").isNull(), F.lit("N")).otherwise(F.col("random_flag"))
)


# COMMAND ----------

# ── Remove duplicates on business keys ──
pre_dedup_count = df.count()
df = df.dropDuplicates(BUSINESS_KEYS)
post_dedup_count = df.count()

print(f"[CLEAN] Rows before dedup : {pre_dedup_count}")
print(f"[CLEAN] Rows after  dedup : {post_dedup_count}")
print(f"[CLEAN] Duplicates removed: {pre_dedup_count - post_dedup_count}")


# COMMAND ----------

# DBTITLE 1,Fill remaining nulls in categorical columns
# ── Fill all remaining nulls in categorical columns with 'Unknown' ──
# (numeric and timestamp columns keep their nulls)
for col in CATEGORICAL_COLS:
    if col in df.columns:
        df = df.withColumn(
            col,
            F.when(F.col(col).isNull(), F.lit("Unknown")).otherwise(F.col(col))
        )

print("[CLEAN] Filled remaining nulls in categorical columns with 'Unknown'.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.4 Event Time Parsing
# MAGIC - **Observed formats** in this dataset:
# MAGIC   - `dd/MM/yy` (e.g. `20/10/24`)
# MAGIC   - `dd/MM/yy HH:mm` (e.g. `11/05/23 10:00`)
# MAGIC - Parse in priority order; track failure counts
# MAGIC - Output column: `event_time_std` (TimestampType)
# MAGIC

# COMMAND ----------

# Attempt 1 — dd/MM/yy HH:mm  (most specific first)
df = df.withColumn(
    "event_time_std",
    F.try_to_timestamp(F.col("event_time"), F.lit("dd/MM/yy HH:mm"))
)

# Attempt 2 — dd/MM/yy  (date-only short year)
df = df.withColumn(
    "event_time_std",
    F.when(
        F.col("event_time_std").isNull(),
        F.try_to_timestamp(F.col("event_time"), F.lit("dd/MM/yy"))
    ).otherwise(F.col("event_time_std"))
)

# Attempt 3 — ISO 8601 fallback (yyyy-MM-dd'T'HH:mm:ss)
df = df.withColumn(
    "event_time_std",
    F.when(
        F.col("event_time_std").isNull(),
        F.try_to_timestamp(F.col("event_time"), F.lit("yyyy-MM-dd'T'HH:mm:ss"))
    ).otherwise(F.col("event_time_std"))
)

# Attempt 4 — Unix epoch seconds (10-digit integer string)
df = df.withColumn(
    "event_time_std",
    F.when(
        F.col("event_time_std").isNull() & F.col("event_time").rlike(r"^\d{10}$"),
        F.to_timestamp(F.col("event_time").cast(LongType()))
    ).otherwise(F.col("event_time_std"))
)

ts_total    = df.count()
ts_failures = df.filter(F.col("event_time_std").isNull() & F.col("event_time").isNotNull()).count()
ts_parsed   = ts_total - df.filter(F.col("event_time_std").isNull()).count()

print(f"[TIMESTAMP] Total rows       : {ts_total}")
print(f"[TIMESTAMP] Parsed OK        : {ts_parsed}")
print(f"[TIMESTAMP] Parse failures   : {ts_failures}")
print(f"[TIMESTAMP] Null event_time  : {df.filter(F.col('event_time').isNull()).count()}")
print(f"[TIMESTAMP] Failure rate     : {round(ts_failures / ts_total * 100, 2)}%")


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.5 Label Normalization
# MAGIC - **Observed `income` values:** `<=80K`, `>80K`, `<=80K ` (trailing space), `>80K `, `ERROR_*` tokens
# MAGIC - Map all valid variants → `<=80k` / `>80k` (lowercase, no trailing space)
# MAGIC - Null out `ERROR_*` tokens in income
# MAGIC - Validate no label drift remains after normalization
# MAGIC

# COMMAND ----------

# Null out ERROR_* income tokens before mapping
df = df.withColumn(
    "income",
    F.when(F.col("income").rlike(r"^ERROR_"), None).otherwise(F.col("income"))
)

# Canonical label map — handles case variants and trailing spaces (trim already applied)
LABEL_MAP = {
    "<=80K" : "<=80k",
    "<=80k" : "<=80k",
    ">80K"  : ">80k",
    ">80k"  : ">80k",
    # legacy 50K variants (future-proofing)
    "<=50K" : "<=80k",  "<=50k" : "<=80k",
    ">50K"  : ">80k",   ">50k"  : ">80k",
    "<=50K.": "<=80k",  ">50K." : ">80k",
}

label_expr = F.trim(F.col("income"))
for raw_val, canonical in LABEL_MAP.items():
    label_expr = F.when(F.trim(F.col("income")) == raw_val, canonical).otherwise(label_expr)

df = df.withColumn("income", label_expr)


# COMMAND ----------

# Drift validation
CANONICAL_LABELS = {"<=80k", ">80k"}
label_counts   = df.groupBy("income").count().collect()
unknown_labels = [
    row["income"] for row in label_counts
    if row["income"] is not None and row["income"] not in CANONICAL_LABELS
]

print("[LABEL] Distribution after normalization:")
for row in sorted(label_counts, key=lambda r: r["income"] or ""):
    flag = " ← NULL" if row["income"] is None else ""
    print(f"         {str(row['income']):<12} → {row['count']} rows{flag}")

if unknown_labels:
    print(f"\n[LABEL WARNING] ⚠ Unmapped labels detected: {unknown_labels}")
else:
    print("\n[LABEL] ✓ No label drift — all non-null values in canonical set.")


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.6 Numeric Casting
# MAGIC - **Observed noise in this dataset:**
# MAGIC   - `capital_gain`: trailing `$` (e.g. `0.0$`)
# MAGIC   - `capital_loss`: `.0k` suffix (e.g. `0.0k`)
# MAGIC   - `hours_per_week`: `%` suffix (e.g. `40.00%`, `16.00%`)
# MAGIC   - `education_num`: `%` suffix (e.g. `9.00%`)
# MAGIC - Strip all symbols → cast to `DoubleType`
# MAGIC - Validate zero cast failures
# MAGIC

# COMMAND ----------

# Columns to clean and cast — note: no fnlwgt in this dataset
NUMERIC_COLS = ["education_num", "capital_gain", "capital_loss", "hours_per_week"]

def clean_and_cast_numeric(df, col_name):
    """
    Strip $, %, commas, k-suffix (converts '0.0k' → '0.0000'),
    remove residual non-numeric chars, then cast to DoubleType.
    Returns (df, fail_count).
    """
    tmp = f"__{col_name}_clean"
    df = df.withColumn(
        tmp,
        F.regexp_replace(
            F.regexp_replace(
                F.regexp_replace(
                    F.regexp_replace(F.col(col_name), r"[$%,]", ""),  # strip $ % ,
                    r"(?i)k$", "000"                                   # k → 000
                ),
                r"\s+", ""                                            # strip whitespace
            ),
            r"[^\d.\-]", ""                                          # strip residual noise
        )
    )
    df = df.withColumn(col_name, F.col(tmp).cast(DoubleType())).drop(tmp)
    fail_count = df.filter(F.col(col_name).isNull()).count()
    return df, fail_count

cast_failures = {}
for col in NUMERIC_COLS:
    if col in df.columns:
        df, fails = clean_and_cast_numeric(df, col)
        cast_failures[col] = fails
        status = "✓" if fails == 0 else "⚠"
        print(f"[NUMERIC] {status} {col:<22} → DoubleType | failures: {fails}")

total_cast_failures = sum(cast_failures.values())
print(f"\n[NUMERIC] Total cast failures: {total_cast_failures}")
if total_cast_failures > 0:
    print(f"[NUMERIC WARNING] Review: {[c for c,v in cast_failures.items() if v > 0]}")
else:
    print("[NUMERIC] ✓ Zero cast failures across all numeric columns.")


# COMMAND ----------

# DBTITLE 1,Fill nulls with NaN in numeric columns
# ── Fill all remaining nulls in numeric columns with NaN ──
# (categorical columns already have 'Unknown', timestamp keeps null)
import math

NUMERIC_COLS_TO_FILL = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]

for col in NUMERIC_COLS_TO_FILL:
    if col in df.columns:
        df = df.withColumn(
            col,
            F.when(F.col(col).isNull(), F.lit(float('nan'))).otherwise(F.col(col))
        )

print("[CLEAN] Filled remaining nulls in numeric columns with NaN.")

# Verify NaN counts
nan_summary = {}
for col in NUMERIC_COLS_TO_FILL:
    if col in df.columns:
        nan_count = df.filter(F.isnan(F.col(col))).count()
        nan_summary[col] = nan_count
        if nan_count > 0:
            print(f"         {col:<24}: {nan_count} NaN values")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.7 Data Quality Metrics
# MAGIC - Null counts per column (post-clean)
# MAGIC - Invalid record counts (age nulled due to `ERROR_*` / bad tokens)
# MAGIC - Timestamp parse failures
# MAGIC - Label consistency check
# MAGIC - Numeric cast failures
# MAGIC - Overall DQ score
# MAGIC

# COMMAND ----------

total_rows = df.count()

# ── Null counts per column ──
print("[DQ] Null counts (post-clean):")
null_summary = {}
for col in df.columns:
    nc = df.filter(F.col(col).isNull()).count()
    null_summary[col] = nc
    pct = round(nc / total_rows * 100, 2)
    bar = "█" * int(pct / 2)
    print(f"  {col:<24}: {nc:<6} ({pct:>5}%)  {bar}")

total_nulls = sum(null_summary.values())
print(f"\n[DQ] Total null cells         : {total_nulls}")

# ── Invalid records (age was nulled) ──
invalid_records = df.filter(F.col("age").isNull()).count()
print(f"[DQ] Invalid records (age)    : {invalid_records}")

# ── Timestamp parse failures ──
print(f"[DQ] Timestamp parse failures : {ts_failures}")

# ── Label consistency ──
label_drift = df.filter(
    F.col("income").isNotNull() & ~F.col("income").isin("<=80k", ">80k")
).count()
print(f"[DQ] Label consistency fails  : {label_drift}")

# ── Cast failures ──
print(f"[DQ] Numeric cast failures    : {total_cast_failures}")

# ── Overall DQ score ──
dq_score = round(
    (1 - (invalid_records + ts_failures + label_drift + total_cast_failures) / (total_rows * 4)) * 100,
    2
)
print(f"\n[DQ] ── OVERALL QUALITY SCORE : {dq_score}% ──")


# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3.8 Publish Layer — Delta Table
# MAGIC - Select final columns (drop raw `event_time`; retain `event_time_std`)
# MAGIC - Write to `workshop.default.donation_data_v1` in **overwrite** mode (idempotent)
# MAGIC - `overwriteSchema=true` — safe re-runs after schema changes
# MAGIC - Validate row count and schema post-write
# MAGIC

# COMMAND ----------

TARGET_TABLE = "workshop.default.donation_data_v1"

# Final column set — matches actual dataset schema (no fnlwgt)
FINAL_COLUMNS = [
    "age", "workclass", "education_level", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income", "event_time_std", "random_flag", "source_system"
]

existing_final_cols = [c for c in FINAL_COLUMNS if c in df.columns]
publish_df = df.select(existing_final_cols)

pre_publish_count = publish_df.count()
print(f"[PUBLISH] Rows to write    : {pre_publish_count}")
print(f"[PUBLISH] Columns to write : {publish_df.columns}")


# COMMAND ----------

# Ensure catalog and schema exist before writing
spark.sql("CREATE CATALOG IF NOT EXISTS workshop")
spark.sql("CREATE SCHEMA IF NOT EXISTS workshop.default")

try:
    publish_df.write \
        .format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable(TARGET_TABLE)

    # Post-write validation
    validation_df    = spark.read.table(TARGET_TABLE)
    post_write_count = validation_df.count()
    post_write_cols  = validation_df.columns

    print(f"[PUBLISH] ✓ Write complete.")
    print(f"[PUBLISH] Table            : {TARGET_TABLE}")
    print(f"[PUBLISH] Rows written     : {post_write_count}")
    print(f"[PUBLISH] Schema confirmed : {post_write_cols}")

    assert post_write_count == pre_publish_count, (
        f"[PUBLISH ERROR] Row count mismatch! "
        f"Expected {pre_publish_count}, found {post_write_count}"
    )
    print(f"\n[PUBLISH] ✓ Row count validated: {post_write_count} == {pre_publish_count}")

except AnalysisException as e:
    print(f"[PUBLISH ERROR] Delta write failed: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Pipeline Summary

# COMMAND ----------

print("=" * 65)
print("CENSUS DATA PIPELINE — COMPLETE")
print("=" * 65)
print(f"  Source              : {RAW_PATH}")
print(f"  Ingested rows       : {ingested_row_count}")
print(f"  Rows after dedup    : {post_dedup_count}")
print(f"  Rows published      : {post_write_count}")
print(f"  Target table        : {TARGET_TABLE}")
print(f"  DQ Score            : {dq_score}%")
print(f"  TS parse failures   : {ts_failures}")
print(f"  Cast failures       : {total_cast_failures}")
print(f"  Label drift         : {'YES — REVIEW' if unknown_labels else 'None'}")
print(f"  Null cells (total)  : {total_nulls}")
print("=" * 65)


# Store published DataFrame for downstream use in Unity Catalog Volume
spark.sql("CREATE VOLUME IF NOT EXISTS workshop.default.dataset")
volume_path = "/Volumes/workshop/default/dataset/publish_df"
publish_df.write.mode("overwrite").parquet(volume_path)
dbutils.widgets.text("publish_df_path", volume_path)

# COMMAND ----------

# DBTITLE 1,View cleaned data sample
# Display first 20 rows of cleaned DataFrame
display(df.limit(20))

# COMMAND ----------

/Workspace/Users/tanmeshctc30@gmail.com/DbAcademy/dataset