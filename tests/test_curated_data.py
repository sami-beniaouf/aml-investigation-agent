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
