"""Build the curated layer and the DuckDB database from the SAML-D CSV file.

Usage: uv run python -m aml_agent.pipeline.ingest

Labels are written to their own Parquet file and never enter the database, which is the only
source available to the investigation tools.
"""

import logging
import os
import time
from pathlib import Path

import duckdb

from aml_agent.config import DataPaths
from aml_agent.pipeline.quality import require_quality, run_checks

logger = logging.getLogger(__name__)

RAW_COLUMNS = {
    "Time": "TIME",
    "Date": "DATE",
    "Sender_account": "BIGINT",
    "Receiver_account": "BIGINT",
    "Amount": "DOUBLE",
    "Payment_currency": "VARCHAR",
    "Received_currency": "VARCHAR",
    "Sender_bank_location": "VARCHAR",
    "Receiver_bank_location": "VARCHAR",
    "Payment_type": "VARCHAR",
    "Is_laundering": "BOOLEAN",
    "Laundering_type": "VARCHAR",
}

# Amounts are rounded to cents because the generator left extra decimals on laundering
# transactions only, which would reveal the label.
NUMBER_TRANSACTIONS = """
    CREATE TEMP TABLE numbered AS
    SELECT
        row_number() OVER (
            ORDER BY "Date", "Time", Sender_account, Receiver_account, Amount, source_row
        ) AS transaction_id,
        "Date" + "Time" AS booked_at,
        Sender_account AS sender_account,
        Receiver_account AS receiver_account,
        round(Amount, 2)::DECIMAL(18, 2) AS amount,
        Payment_currency AS payment_currency,
        Received_currency AS received_currency,
        Sender_bank_location AS sender_location,
        Receiver_bank_location AS receiver_location,
        Payment_type AS payment_type,
        Is_laundering AS is_laundering,
        Laundering_type AS laundering_type
    FROM (SELECT *, rowid AS source_row FROM raw)
"""


def _quoted(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _export(connection: duckdb.DuckDBPyConnection, query: str, target: Path) -> None:
    connection.execute(f"COPY ({query}) TO {_quoted(target)} (FORMAT parquet, COMPRESSION zstd)")


def ingest(paths: DataPaths) -> int:
    """Rebuild the curated files and the database, and return the number of transactions.

    Outputs are written next to their final location and replace the previous build only after
    all quality checks pass.
    """
    if not paths.raw_csv.exists():
        raise FileNotFoundError(f"SAML-D file not found: {paths.raw_csv}")
    paths.transactions.parent.mkdir(parents=True, exist_ok=True)
    targets = (paths.transactions, paths.labels, paths.database)
    staged = {target: target.with_name(target.name + ".tmp") for target in targets}
    for path in staged.values():
        path.unlink(missing_ok=True)

    try:
        with duckdb.connect(str(staged[paths.database])) as connection:
            connection.execute(
                f"""CREATE TEMP TABLE raw AS SELECT * FROM read_csv(
                    {_quoted(paths.raw_csv)}, header = true, columns = {RAW_COLUMNS})"""
            )
            connection.execute(NUMBER_TRANSACTIONS)
            connection.execute("DROP TABLE raw")
            connection.execute(
                """CREATE TABLE transactions AS
                SELECT * EXCLUDE (is_laundering, laundering_type)
                FROM numbered ORDER BY transaction_id"""
            )
            connection.execute(
                """CREATE TEMP TABLE labels AS
                SELECT transaction_id, is_laundering, laundering_type
                FROM numbered ORDER BY transaction_id"""
            )
            connection.execute("DROP TABLE numbered")

            results = run_checks(connection)
            for result in results:
                status = "passed" if result.passed else f"FAILED ({result.violations})"
                logger.info("check %s: %s", result.name, status)
            require_quality(results)

            _export(
                connection,
                "SELECT * FROM transactions ORDER BY transaction_id",
                staged[paths.transactions],
            )
            _export(
                connection, "SELECT * FROM labels ORDER BY transaction_id", staged[paths.labels]
            )
            rows = connection.execute("SELECT count(*) FROM transactions").fetchone()[0]
        for target, path in staged.items():
            os.replace(path, target)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    paths = DataPaths.from_environment()
    rows = ingest(paths)
    logger.info("%d transactions ingested in %.1f s", rows, time.perf_counter() - start)
    for path in (paths.transactions, paths.labels, paths.database):
        logger.info("%s: %.0f MB", path, path.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
