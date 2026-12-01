"""Aggregate cleaned trips with DuckDB and produce RAG knowledge documents."""

import json

import duckdb

from src.config import GOLD_DIR, PROCESSED_DIR, ensure_data_directories


def build_gold_layer() -> list[dict[str, object]]:
    """Write aggregate Gold data and its sourceable natural-language facts."""
    ensure_data_directories()
    parquet_glob = (PROCESSED_DIR / "trips_parquet" / "*.parquet").as_posix()
    if not list((PROCESSED_DIR / "trips_parquet").glob("*.parquet")):
        raise FileNotFoundError(
            "Cleaned Parquet was not found. Run `python -m src.transformation` first."
        )
    database = duckdb.connect()
    try:
        query = """
            SELECT
                payment_type,
                COUNT(*)::BIGINT AS trip_count,
                ROUND(AVG(fare_amount), 2) AS average_fare,
                ROUND(AVG(total_amount), 2) AS average_total,
                ROUND(AVG(trip_distance), 2) AS average_distance
            FROM read_parquet(?)
            GROUP BY payment_type
            ORDER BY payment_type
        """
        dataframe = database.execute(query, [parquet_glob]).fetchdf()
        records = dataframe.to_dict("records")
        output_path = GOLD_DIR / "payment_type_kpis.parquet"
        database.register("payment_kpis", dataframe)
        database.execute(
            f"COPY payment_kpis TO '{str(output_path).replace(chr(39), chr(39) * 2)}' "
            "(FORMAT PARQUET)"
        )
    finally:
        database.close()

    facts = [
        {
            "id": f"payment_type_{int(record['payment_type'])}",
            "text": (
                f"Payment type {int(record['payment_type'])} had "
                f"{int(record['trip_count'])} trips, an average fare of "
                f"${float(record['average_fare']):.2f}, an average total charge of "
                f"${float(record['average_total']):.2f}, and an average trip "
                f"distance of {float(record['average_distance']):.2f} miles."
            ),
        }
        for record in records
    ]
    (GOLD_DIR / "analytics_facts.json").write_text(
        json.dumps(facts, indent=2),
        encoding="utf-8",
    )
    return facts


def main() -> None:
    facts = build_gold_layer()
    print(f"Created {len(facts)} analytics facts in {GOLD_DIR}")


if __name__ == "__main__":
    main()
