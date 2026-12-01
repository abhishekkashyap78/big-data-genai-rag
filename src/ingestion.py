"""Download public NYC TLC Yellow Taxi Parquet data."""

from urllib.request import urlretrieve

from src.config import RAW_DIR, TAXI_MONTH, TAXI_YEAR, ensure_data_directories


def download_taxi_data(year: int = TAXI_YEAR, month: int = TAXI_MONTH):
    """Download one TLC monthly Parquet file and return its local path."""
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")
    ensure_data_directories()
    filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
    destination = RAW_DIR / filename
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{filename}"
    try:
        urlretrieve(url, destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


def main() -> None:
    path = download_taxi_data()
    print(f"Downloaded taxi data to {path}")


if __name__ == "__main__":
    main()
