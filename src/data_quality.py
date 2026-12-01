"""Basic, explicit quality checks for the cleaned trips dataset."""

from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from src.config import PROCESSED_DIR


def validate_trips(path: Path | None = None) -> dict[str, int]:
    """Return row count and invalid-value counts; raise if quality fails."""
    data_path = path or PROCESSED_DIR / "trips_parquet"
    if not data_path.exists():
        raise FileNotFoundError(
            "Cleaned trips were not found. Run `python -m src.transformation` first."
        )
    spark = SparkSession.builder.appName("taxi-data-quality").master("local[*]").getOrCreate()
    try:
        trips = spark.read.parquet(str(data_path))
        metrics = trips.agg(
            F.count("*").alias("row_count"),
            F.sum(F.when(F.col("pickup_at").isNull(), 1).otherwise(0)).alias(
                "null_pickup_count"
            ),
            F.sum(F.when(F.col("fare_amount") < 0, 1).otherwise(0)).alias(
                "negative_fare_count"
            ),
            F.sum(
                F.when(F.col("dropoff_at") <= F.col("pickup_at"), 1).otherwise(0)
            ).alias("invalid_duration_count"),
        ).first()
        result = {key: int(metrics[key] or 0) for key in metrics.asDict()}
        if result["row_count"] == 0:
            raise ValueError("Data-quality check failed: cleaned dataset is empty.")
        failures = {
            key: value
            for key, value in result.items()
            if key != "row_count" and value > 0
        }
        if failures:
            raise ValueError(f"Data-quality check failed: {failures}")
        return result
    finally:
        spark.stop()


def main() -> None:
    print(validate_trips())


if __name__ == "__main__":
    main()
