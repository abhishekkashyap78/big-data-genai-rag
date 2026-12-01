"""Clean NYC TLC trips with Spark and write Parquet and Delta outputs."""

from pathlib import Path

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession, functions as F

from src.config import PROCESSED_DIR, RAW_DIR, ensure_data_directories


def create_spark_session() -> SparkSession:
    """Create a resource-limited local Spark session with Delta Lake enabled."""
    builder = (
        SparkSession.builder.appName("bigdata-rag-analytics")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def transform_taxi_data(source_path: Path | None = None) -> tuple[Path, Path]:
    """Read, filter, and persist the source data in Parquet and Delta formats."""
    ensure_data_directories()
    source = source_path or next(RAW_DIR.glob("yellow_tripdata_*.parquet"), None)
    if source is None or not source.exists():
        raise FileNotFoundError(
            "No TLC Parquet file found. Run `python -m src.ingestion` first."
        )

    spark = create_spark_session()
    try:
        trips = spark.read.parquet(str(source))
        required = {
            "VendorID",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "passenger_count",
            "trip_distance",
            "payment_type",
            "fare_amount",
            "total_amount",
            "PULocationID",
        }
        missing = sorted(required.difference(trips.columns))
        if missing:
            raise ValueError(f"Source file is missing required columns: {missing}")

        cleaned = (
            trips.select(
                F.col("VendorID").cast("int").alias("vendor_id"),
                F.col("tpep_pickup_datetime").cast("timestamp").alias("pickup_at"),
                F.col("tpep_dropoff_datetime").cast("timestamp").alias("dropoff_at"),
                F.col("passenger_count").cast("int").alias("passenger_count"),
                F.col("trip_distance").cast("double").alias("trip_distance"),
                F.col("payment_type").cast("int").alias("payment_type"),
                F.col("fare_amount").cast("double").alias("fare_amount"),
                F.col("total_amount").cast("double").alias("total_amount"),
                F.col("PULocationID").cast("int").alias("pickup_location_id"),
            )
            .filter(
                F.col("pickup_at").isNotNull()
                & F.col("dropoff_at").isNotNull()
                & (F.col("dropoff_at") > F.col("pickup_at"))
                & (F.col("passenger_count") > 0)
                & (F.col("trip_distance") > 0)
                & (F.col("fare_amount") >= 0)
                & (F.col("total_amount") >= 0)
            )
        )

        parquet_path = PROCESSED_DIR / "trips_parquet"
        delta_path = PROCESSED_DIR / "trips_delta"
        cleaned.write.mode("overwrite").parquet(str(parquet_path))
        cleaned.write.format("delta").mode("overwrite").save(str(delta_path))
        return parquet_path, delta_path
    finally:
        spark.stop()


def main() -> None:
    parquet_path, delta_path = transform_taxi_data()
    print(f"Cleaned Parquet written to {parquet_path}")
    print(f"Delta table written to {delta_path}")


if __name__ == "__main__":
    main()
