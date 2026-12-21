"""Checks on the full local build, skipped where the dataset is absent."""

import duckdb
import pytest

from aml_agent.config import DataPaths
from aml_agent.pipeline.quality import run_checks

PATHS = DataPaths.from_environment()

pytestmark = pytest.mark.skipif(
    not (PATHS.database.exists() and PATHS.labels.exists()), reason="local dataset not built"
)


@pytest.fixture(scope="module")
def connection():
    with duckdb.connect() as connection:
        connection.execute(f"ATTACH '{PATHS.database}' AS aml (READ_ONLY)")
        connection.execute("CREATE VIEW transactions AS FROM aml.transactions")
        connection.execute(f"CREATE VIEW labels AS FROM '{PATHS.labels}'")
        yield connection


def test_quality_checks_pass(connection):
    assert [result for result in run_checks(connection) if not result.passed] == []


def test_volumes_match_the_published_dataset(connection):
    volumes = connection.execute(
        """SELECT count(*), count(*) FILTER (is_laundering),
            count(DISTINCT laundering_type) FILTER (is_laundering) FROM labels"""
    ).fetchone()
    assert volumes == (9_504_852, 9_873, 17)


def test_parquet_matches_the_database(connection):
    fingerprint = "SELECT count(*), sum(hash(t)) FROM {} AS t"
    from_parquet = connection.execute(fingerprint.format(f"'{PATHS.transactions}'")).fetchone()
    assert from_parquet == connection.execute(fingerprint.format("transactions")).fetchone()


@pytest.mark.skipif(not PATHS.alert_labels.exists(), reason="local alerts not built")
def test_every_alert_has_one_label_and_splits_do_not_overlap(connection):
    connection.execute(f"CREATE VIEW alerts AS FROM '{PATHS.alerts}'")
    connection.execute(f"CREATE VIEW alert_labels AS FROM '{PATHS.alert_labels}'")
    alerts, joined, distinct = connection.execute(
        """SELECT (SELECT count(*) FROM alerts), count(*), count(DISTINCT alert_id)
        FROM alerts JOIN alert_labels USING (alert_id)"""
    ).fetchone()
    assert alerts == joined == distinct
    periods = connection.execute(
        "SELECT split, min(window_start), max(window_end) FROM alerts GROUP BY split ORDER BY 2"
    ).fetchall()
    assert [split for split, *_ in periods] == ["train", "validation", "test"]
    assert periods[0][2] < periods[1][1] and periods[1][2] < periods[2][1]
