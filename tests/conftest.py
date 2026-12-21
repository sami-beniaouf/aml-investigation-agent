import csv

import pytest

from aml_agent.config import DataPaths
from aml_agent.pipeline.ingest import RAW_COLUMNS

UK = ("UK pounds", "UK pounds", "UK", "UK")

# The file order differs from the chronological order.
SAMPLE_ROWS = [
    ("09:00:00", "2022-10-08", 103, 201, "250.00", *UK, "ACH", 0, "Normal_Fan_Out"),
    ("10:35:20", "2022-10-07", 102, 202, "19.9", *UK, "Cheque", 0, "Normal_Mutual"),
    ("10:35:20", "2022-10-07", 101, 203, "8000", *UK, "Cash Deposit", 1, "Structuring"),
    (
        *("23:59:59", "2023-08-23", 104, 204, "10753.26726981541"),
        *("UK pounds", "Dirham", "UK", "UAE", "Cross-border", 1, "Cycle"),
    ),
]


@pytest.fixture
def write_raw(tmp_path):
    """Write rows as a raw SAML-D file and return the matching data paths."""

    def write(rows=SAMPLE_ROWS) -> DataPaths:
        paths = DataPaths(tmp_path)
        paths.raw_csv.parent.mkdir(exist_ok=True)
        with paths.raw_csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(RAW_COLUMNS)
            writer.writerows(rows)
        return paths

    return write
