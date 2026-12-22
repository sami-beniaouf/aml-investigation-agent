"""Read-only data available to the investigation tools.

The tools read the transaction database, the alert features and the risk model. They have no
access to the label files, and never return a transaction booked after the alert window.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import duckdb
import numpy as np

from aml_agent.config import DataPaths
from aml_agent.pipeline.windows import LOOKBACK_DAYS
from aml_agent.risk.model import RiskModel


class ToolInputError(ValueError):
    """A tool received an argument that it cannot use."""


@dataclass(frozen=True)
class Alert:
    """Account and period under investigation, with both days included."""

    alert_id: str
    account: int
    window_start: date
    window_end: date

    @property
    def lookback_start(self) -> date:
        return self.window_start - timedelta(days=LOOKBACK_DAYS)


@dataclass(frozen=True)
class Transaction:
    """One row of the transaction database."""

    transaction_id: int
    booked_at: datetime
    sender_account: int
    receiver_account: int
    amount: float
    payment_currency: str
    received_currency: str
    sender_location: str
    receiver_location: str
    payment_type: str

    def counterparty(self, account: int) -> int:
        return self.receiver_account if self.sender_account == account else self.sender_account

    def counterparty_location(self, account: int) -> str:
        return self.receiver_location if self.sender_account == account else self.sender_location


_COLUMNS = ", ".join(
    "amount::DOUBLE" if name == "amount" else name for name in Transaction.__dataclass_fields__
)


class DataSource:
    """Queries shared by the tools. Each query uses its own cursor, so calls can be concurrent."""

    def __init__(self, paths: DataPaths) -> None:
        for path in (paths.database, paths.alerts, paths.risk_model):
            if not path.exists():
                raise FileNotFoundError(f"required file not found: {path}")
        self._alerts = str(paths.alerts)
        self._connection = duckdb.connect(str(paths.database), read_only=True)
        self.model = RiskModel.load(paths.risk_model)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "DataSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def alert(self, alert_id: str) -> Alert:
        """Return the account and window of an alert."""
        row = (
            self._connection.cursor()
            .execute(
                """SELECT alert_id, account, window_start, window_end
                FROM read_parquet($path) WHERE alert_id = $alert_id""",
                {"path": self._alerts, "alert_id": alert_id},
            )
            .fetchone()
        )
        if row is None:
            raise ToolInputError(f"unknown alert: {alert_id}")
        return Alert(*row)

    def model_features(self, alert: Alert) -> np.ndarray:
        """Return the inputs of the risk model for one alert."""
        columns = ", ".join(f"{name}::FLOAT" for name in self.model.features)
        row = (
            self._connection.cursor()
            .execute(
                f"SELECT {columns} FROM read_parquet($path) WHERE alert_id = $alert_id",
                {"path": self._alerts, "alert_id": alert.alert_id},
            )
            .fetchone()
        )
        return np.array(row, dtype=np.float32)

    def transactions(self, accounts: list[int], start: date, end: date) -> list[Transaction]:
        """Return the transactions of some accounts between two days, in chronological order."""
        rows = (
            self._connection.cursor()
            .execute(
                f"""SELECT {_COLUMNS} FROM transactions
                WHERE booked_at >= $start AND booked_at < $end::DATE + 1 AND (
                    sender_account IN (SELECT unnest($accounts::BIGINT[]))
                    OR receiver_account IN (SELECT unnest($accounts::BIGINT[])))
                ORDER BY transaction_id""",
                {"accounts": accounts, "start": start, "end": end},
            )
            .fetchall()
        )
        return [Transaction(*row) for row in rows]

    def first_activity(self, account: int, end: date) -> datetime | None:
        """Return the time of the first known transaction of an account."""
        return (
            self._connection.cursor()
            .execute(
                """SELECT min(booked_at) FROM transactions
                WHERE (sender_account = $account OR receiver_account = $account)
                    AND booked_at < $end::DATE + 1""",
                {"account": account, "end": end},
            )
            .fetchone()[0]
        )
