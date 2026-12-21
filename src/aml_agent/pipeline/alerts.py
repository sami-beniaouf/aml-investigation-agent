"""Build the alert table, its features and its labels.

Usage: uv run python -m aml_agent.pipeline.alerts

An alert candidate is an account with at least one transaction in a 30-day window, whatever the
direction. Features and labels are computed separately and written to separate files.
"""

import logging
import os
import time
from collections.abc import Sequence

import duckdb

from aml_agent.config import DataPaths
from aml_agent.pipeline.features import create_window_features
from aml_agent.pipeline.windows import AlertWindow, alert_windows

logger = logging.getLogger(__name__)

ALERT_KEYS = ("alert_id", "account", "window_start", "window_end", "split")


def build_alerts(connection: duckdb.DuckDBPyConnection, windows: Sequence[AlertWindow]) -> None:
    """Create the table ``alerts`` from the relation ``transactions``."""
    for position, window in enumerate(windows):
        create_window_features(connection, window)
        statement = "CREATE TEMP TABLE alerts AS" if position == 0 else "INSERT INTO alerts"
        connection.execute(
            f"""{statement}
            SELECT account || '-' || strftime($end, '%Y%m%d') AS alert_id, account,
                $start AS window_start, $end AS window_end, $split AS split,
                * EXCLUDE (account)
            FROM window_features ORDER BY account""",
            {"start": window.start, "end": window.end, "split": window.split},
        )
        connection.execute("DROP TABLE window_features")


def build_alert_labels(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the table ``alert_labels`` from ``alerts``, ``transactions`` and ``labels``.

    An alert is suspicious if at least one laundering transaction touches the account in the
    window. Its typology is that of these transactions.
    """
    connection.execute(
        """
        CREATE TEMP TABLE alert_labels AS
        WITH laundering AS (
            SELECT * FROM transactions JOIN labels USING (transaction_id) WHERE is_laundering
        ), sides AS (
            SELECT sender_account AS account, booked_at, laundering_type FROM laundering
            UNION ALL
            SELECT receiver_account, booked_at, laundering_type FROM laundering
        ), positives AS (
            SELECT alert_id, count(*) AS laundering_count,
                min(laundering_type) AS typology,
                count(DISTINCT laundering_type) AS typology_count
            FROM alerts JOIN sides ON sides.account = alerts.account
                AND booked_at >= window_start AND booked_at < window_end + 1
            GROUP BY alert_id
        )
        SELECT alert_id, positives.alert_id IS NOT NULL AS is_suspicious, typology,
            coalesce(laundering_count, 0) AS laundering_count,
            coalesce(typology_count, 0) AS typology_count
        FROM alerts LEFT JOIN positives USING (alert_id) ORDER BY alert_id
        """
    )
    ambiguous = connection.execute(
        "SELECT count(*) FROM alert_labels WHERE typology_count > 1"
    ).fetchone()[0]
    if ambiguous:
        raise ValueError(f"{ambiguous} alerts have several typologies")
    connection.execute("ALTER TABLE alert_labels DROP COLUMN typology_count")


def build(paths: DataPaths) -> list[tuple]:
    """Write the alert files and return the alert and suspicious counts per split."""
    paths.alerts.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(f"ATTACH '{paths.database}' AS aml (READ_ONLY)")
        connection.execute("CREATE TEMP VIEW transactions AS FROM aml.transactions")
        build_alerts(connection, alert_windows())
        connection.execute(f"CREATE TEMP VIEW labels AS FROM '{paths.labels}'")
        build_alert_labels(connection)
        for table, target in (("alerts", paths.alerts), ("alert_labels", paths.alert_labels)):
            staged = target.with_name(target.name + ".tmp")
            connection.execute(
                f"COPY (FROM {table} ORDER BY alert_id) TO '{staged}' "
                "(FORMAT parquet, COMPRESSION zstd)"
            )
            os.replace(staged, target)
        return connection.execute(
            """SELECT split, count(*), count(*) FILTER (is_suspicious)
            FROM alerts JOIN alert_labels USING (alert_id) GROUP BY split
            ORDER BY min(window_start)"""
        ).fetchall()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    for split, alerts, suspicious in build(DataPaths.from_environment()):
        logger.info(
            "%s: %d alerts, %d suspicious (%.3f %%)",
            split,
            alerts,
            suspicious,
            100 * suspicious / alerts,
        )
    logger.info("alerts built in %.1f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
