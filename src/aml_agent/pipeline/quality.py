"""Quality checks on the curated transactions and their labels.

Each check is a query that counts offending rows. A check passes when the count is zero.
"""

from dataclasses import dataclass

import duckdb

PERIOD_START = "2022-10-07"
PERIOD_END = "2023-08-23"

TRANSACTION_COLUMNS = {
    "transaction_id": "BIGINT",
    "booked_at": "TIMESTAMP",
    "sender_account": "BIGINT",
    "receiver_account": "BIGINT",
    "amount": "DECIMAL(18,2)",
    "payment_currency": "VARCHAR",
    "received_currency": "VARCHAR",
    "sender_location": "VARCHAR",
    "receiver_location": "VARCHAR",
    "payment_type": "VARCHAR",
}

LABEL_COLUMNS = {
    "transaction_id": "BIGINT",
    "is_laundering": "BOOLEAN",
    "laundering_type": "VARCHAR",
}


class DataQualityError(Exception):
    """Raised when curated data violates at least one quality check."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    violations: int

    @property
    def passed(self) -> bool:
        return self.violations == 0


def _any_null(columns: dict[str, str]) -> str:
    return " OR ".join(f"{column} IS NULL" for column in columns)


CHECKS = {
    "transactions_have_no_nulls": f"""
        SELECT count(*) FROM transactions WHERE {_any_null(TRANSACTION_COLUMNS)}""",
    "transaction_ids_are_unique_and_contiguous": """
        SELECT abs(count(*) - count(DISTINCT transaction_id))
             + abs(coalesce(min(transaction_id), 1) - 1)
             + abs(coalesce(max(transaction_id), 0) - count(*))
        FROM transactions""",
    "transaction_ids_follow_time": """
        SELECT count(*) FROM (
            SELECT booked_at < lag(booked_at) OVER (ORDER BY transaction_id) AS goes_back
            FROM transactions)
        WHERE goes_back""",
    "amounts_are_positive": "SELECT count(*) FROM transactions WHERE amount <= 0",
    "dates_are_in_the_documented_period": f"""
        SELECT count(*) FROM transactions
        WHERE booked_at::DATE NOT BETWEEN DATE '{PERIOD_START}' AND DATE '{PERIOD_END}'""",
    "sender_differs_from_receiver": """
        SELECT count(*) FROM transactions WHERE sender_account = receiver_account""",
    "transactions_are_not_duplicated": """
        SELECT count(*) - count(DISTINCT (booked_at, sender_account, receiver_account, amount,
            payment_currency, received_currency, sender_location, receiver_location, payment_type))
        FROM transactions""",
    "labels_have_no_nulls": f"SELECT count(*) FROM labels WHERE {_any_null(LABEL_COLUMNS)}",
    "each_transaction_has_one_label": """
        SELECT (SELECT count(*) FROM transactions ANTI JOIN labels USING (transaction_id))
             + (SELECT count(*) FROM labels ANTI JOIN transactions USING (transaction_id))
             + (SELECT count(*) - count(DISTINCT transaction_id) FROM labels)""",
    "typology_agrees_with_label": """
        SELECT count(*) FROM labels
        WHERE is_laundering = starts_with(laundering_type, 'Normal_')""",
}


def _schema_violations(
    connection: duckdb.DuckDBPyConnection, relation: str, expected: dict[str, str]
) -> int:
    described = connection.execute(f"DESCRIBE {relation}").fetchall()
    actual = {name: column_type for name, column_type, *_ in described}
    return len(set(actual.items()) ^ set(expected.items()))


def run_checks(connection: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    """Run every check against the relations ``transactions`` and ``labels``."""
    results = [
        CheckResult(
            "transactions_schema",
            _schema_violations(connection, "transactions", TRANSACTION_COLUMNS),
        ),
        CheckResult("labels_schema", _schema_violations(connection, "labels", LABEL_COLUMNS)),
    ]
    if not all(result.passed for result in results):
        return results
    for name, query in CHECKS.items():
        results.append(CheckResult(name, connection.execute(query).fetchone()[0]))
    return results


def require_quality(results: list[CheckResult]) -> None:
    failed = [f"{result.name} ({result.violations})" for result in results if not result.passed]
    if failed:
        raise DataQualityError("Failed checks: " + ", ".join(failed))
