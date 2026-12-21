from decimal import Decimal

import duckdb
import pytest
from conftest import SAMPLE_ROWS

from aml_agent.pipeline.ingest import ingest
from aml_agent.pipeline.quality import DataQualityError


def read(path):
    return duckdb.sql(f"SELECT * FROM '{path}' ORDER BY transaction_id").fetchall()


def replace_field(row, index, value):
    return (*row[:index], value, *row[index + 1 :])


def test_ids_follow_time_then_accounts(write_raw):
    paths = write_raw()
    assert ingest(paths) == 4
    assert [(row[0], row[2]) for row in read(paths.transactions)] == [
        (1, 101),
        (2, 102),
        (3, 103),
        (4, 104),
    ]


def test_ids_do_not_depend_on_file_order(write_raw):
    paths = write_raw()
    ingest(paths)
    first = read(paths.transactions), read(paths.labels)
    paths = write_raw(SAMPLE_ROWS[::-1])
    ingest(paths)
    assert (read(paths.transactions), read(paths.labels)) == first


def test_amounts_are_rounded_to_cents(write_raw):
    paths = write_raw()
    ingest(paths)
    assert read(paths.transactions)[3][4] == Decimal("10753.27")


def test_labels_match_their_transactions(write_raw):
    paths = write_raw()
    ingest(paths)
    assert read(paths.labels) == [
        (1, True, "Structuring"),
        (2, False, "Normal_Mutual"),
        (3, False, "Normal_Fan_Out"),
        (4, True, "Cycle"),
    ]


def test_database_contains_no_label(write_raw):
    paths = write_raw()
    ingest(paths)
    with duckdb.connect(str(paths.database), read_only=True) as connection:
        columns = connection.execute(
            "SELECT table_name, column_name FROM information_schema.columns"
        ).fetchall()
    assert {table for table, _ in columns} == {"transactions"}
    assert not [name for _, name in columns if "laundering" in name.lower()]


@pytest.mark.parametrize(
    ("index", "value", "check"),
    [
        (1, "2021-01-01", "dates_are_in_the_documented_period"),
        (3, 103, "sender_differs_from_receiver"),
        (4, "-5", "amounts_are_positive"),
        (9, "", "transactions_have_no_nulls"),
        (10, 1, "typology_agrees_with_label"),
    ],
)
def test_invalid_rows_are_rejected(write_raw, index, value, check):
    rows = [replace_field(SAMPLE_ROWS[0], index, value), *SAMPLE_ROWS[1:]]
    with pytest.raises(DataQualityError, match=check):
        ingest(write_raw(rows))


def test_duplicates_are_rejected(write_raw):
    with pytest.raises(DataQualityError, match="transactions_are_not_duplicated"):
        ingest(write_raw([*SAMPLE_ROWS, SAMPLE_ROWS[0]]))


def test_unreadable_values_are_rejected(write_raw):
    rows = [replace_field(SAMPLE_ROWS[0], 4, "abc"), *SAMPLE_ROWS[1:]]
    with pytest.raises(duckdb.Error):
        ingest(write_raw(rows))


def test_failed_build_keeps_the_previous_one(write_raw):
    paths = write_raw()
    ingest(paths)
    before = read(paths.transactions)
    with pytest.raises(DataQualityError):
        ingest(write_raw([replace_field(SAMPLE_ROWS[0], 4, "0")]))
    assert read(paths.transactions) == before
    assert not list(paths.root.rglob("*.tmp"))


def test_missing_raw_file_is_reported(tmp_path, write_raw):
    paths = write_raw()
    paths.raw_csv.unlink()
    with pytest.raises(FileNotFoundError, match="SAML-D"):
        ingest(paths)
