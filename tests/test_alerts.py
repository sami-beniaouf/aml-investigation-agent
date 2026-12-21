import random
from collections import Counter
from datetime import datetime, timedelta
from itertools import pairwise
from statistics import mean, pstdev

import duckdb
import pytest

from aml_agent.pipeline.alerts import ALERT_KEYS, build_alert_labels, build_alerts
from aml_agent.pipeline.features import FEATURES, HIGH_RISK_LOCATIONS
from aml_agent.pipeline.quality import TRANSACTION_COLUMNS
from aml_agent.pipeline.windows import LOOKBACK_DAYS, alert_windows

WINDOW = alert_windows()[0]
START = datetime.combine(WINDOW.start, datetime.min.time())
CURRENCIES = {"UK": "UK pounds", "France": "Euro", "UAE": "Dirham", "Turkey": "Turkish lira"}


def transaction(day, sender, receiver, amount, payment_type="ACH", hour=12, locations=None):
    """Return a transaction booked a number of days after the start of the window."""
    origin, destination = locations or ("UK", "UK")
    return {
        "booked_at": START + timedelta(days=day, seconds=round(hour * 3600)),
        "sender_account": sender,
        "receiver_account": receiver,
        "amount": amount,
        "payment_currency": CURRENCIES[origin],
        "received_currency": CURRENCIES[destination],
        "sender_location": origin,
        "receiver_location": destination,
        "payment_type": payment_type,
    }


@pytest.fixture
def build():
    """Build alerts in memory and return them as dictionaries keyed by account."""
    with duckdb.connect() as connection:

        def run(transactions, laundering=None):
            columns = ", ".join(f"{name} {kind}" for name, kind in TRANSACTION_COLUMNS.items())
            connection.execute(f"CREATE TABLE transactions ({columns})")
            placeholders = ", ".join("?" * len(TRANSACTION_COLUMNS))
            connection.executemany(
                f"INSERT INTO transactions VALUES ({placeholders})",
                [[number, *row.values()] for number, row in enumerate(transactions, start=1)],
            )
            build_alerts(connection, [WINDOW])
            relation = "alerts"
            if laundering is not None:
                connection.execute(
                    "CREATE TABLE labels (transaction_id BIGINT, is_laundering BOOLEAN, "
                    "laundering_type VARCHAR)"
                )
                connection.executemany(
                    "INSERT INTO labels VALUES (?, ?, ?)",
                    [
                        [number, number in laundering, laundering.get(number, "Normal_Fan_In")]
                        for number in range(1, len(transactions) + 1)
                    ],
                )
                build_alert_labels(connection)
                relation = "alerts JOIN alert_labels USING (alert_id)"
            cursor = connection.execute(f"SELECT * FROM {relation}")
            names = [column[0] for column in cursor.description]
            rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
            return {row["account"]: row for row in rows}

        yield run


def expected_features(transactions, account):
    """Compute the features of an account in plain Python, independently of the SQL queries."""

    def sides(owner, low, high):
        selected = []
        for row in transactions:
            day = (row["booked_at"] - START) / timedelta(days=1)
            if low <= day < high and owner in (row["sender_account"], row["receiver_account"]):
                incoming = row["receiver_account"] == owner
                other = "sender" if incoming else "receiver"
                selected.append(
                    {
                        **row,
                        "incoming": incoming,
                        "other": row[f"{other}_account"],
                        "place": row[f"{other}_location"],
                    }
                )
        return sorted(selected, key=lambda row: row["booked_at"])

    window = sides(account, 0, 30)
    history = sides(account, -LOOKBACK_DAYS, 0)
    amounts = [row["amount"] for row in window]
    total = sum(amounts)
    received = [row for row in window if row["incoming"]]
    sent = [row for row in window if not row["incoming"]]
    pairs = Counter(row["other"] for row in window)
    pair_amounts = Counter()
    for row in window:
        pair_amounts[row["other"]] += row["amount"]
    days = Counter(row["booked_at"].date() for row in window)
    delays = []
    for row in sent:
        earlier = [other for other in received if other["booked_at"] < row["booked_at"]]
        if earlier:
            latest = max(other["booked_at"] for other in earlier)
            amount = max(o["amount"] for o in earlier if o["booked_at"] == latest)
            hours = (row["booked_at"] - latest) / timedelta(hours=1)
            delays.append((hours, row["amount"] / amount))
    scale = 30 / LOOKBACK_DAYS
    previous_amounts = [row["amount"] for row in history]
    in_amount = sum(row["amount"] for row in received)
    out_amount = sum(row["amount"] for row in sent)

    def share(condition):
        return mean(condition(row) for row in window)

    def degree(owners, incoming):
        return max(
            (
                len({r["other"] for r in sides(owner, 0, 30) if r["incoming"] == incoming})
                for owner in owners
            ),
            default=0,
        )

    return {
        "transaction_count": len(window),
        "incoming_count": len(received),
        "outgoing_count": len(sent),
        "active_days": len(days),
        "max_daily_count": max(days.values()),
        "incoming_amount": in_amount,
        "outgoing_amount": out_amount,
        "net_flow_ratio": (in_amount - out_amount) / total,
        "mean_amount": mean(amounts),
        "max_amount": max(amounts),
        "min_amount": min(amounts),
        "amount_variation": pstdev(amounts) / mean(amounts),
        "below_10000_share": share(lambda row: 9000 <= row["amount"] < 10000),
        "sender_count": len({row["other"] for row in received}),
        "receiver_count": len({row["other"] for row in sent}),
        "top_counterparty_share": max(pair_amounts.values()) / total,
        "max_counterparty_count": max(pairs.values()),
        "cash_deposit_count": sum(row["payment_type"] == "Cash Deposit" for row in window),
        "cash_withdrawal_count": sum(row["payment_type"] == "Cash Withdrawal" for row in window),
        "cash_amount_share": sum(
            row["amount"] for row in window if row["payment_type"].startswith("Cash")
        )
        / total,
        "cross_border_count": sum(row["payment_type"] == "Cross-border" for row in window),
        "cross_border_share": share(lambda row: row["payment_type"] == "Cross-border"),
        "currency_mismatch_share": share(
            lambda row: row["payment_currency"] != row["received_currency"]
        ),
        "high_risk_location_count": sum(
            bool({row["sender_location"], row["receiver_location"]} & set(HIGH_RISK_LOCATIONS))
            for row in window
        ),
        "counterparty_location_count": len({row["place"] for row in window}),
        "pass_through_count": sum(hours <= 72 and 0.8 <= ratio <= 1 for hours, ratio in delays),
        "min_hours_in_to_out": min((hours for hours, _ in delays), default=None),
        "previous_count": len(history) * scale,
        "previous_amount": sum(previous_amounts) * scale,
        "count_change": len(window) / (len(history) * scale + 1),
        "amount_change": total / (sum(previous_amounts) * scale) if history else None,
        "max_amount_change": max(amounts) / max(previous_amounts) if history else None,
        "new_counterparty_share": mean(
            other not in {row["other"] for row in history} for other in pairs
        ),
        "new_location_count": len(
            {row["place"] for row in window} - {row["place"] for row in history}
        ),
        "max_sender_fan_out": degree({row["other"] for row in received}, incoming=False),
        "max_receiver_fan_in": degree({row["other"] for row in sent}, incoming=True),
    }


def random_transactions(seed):
    generator = random.Random(seed)
    rows = []
    for _ in range(400):
        sender, receiver = generator.sample(range(1, 21), 2)
        rows.append(
            transaction(
                generator.randint(-60, 35),
                sender,
                receiver,
                generator.choice([9500, 10000, 120.55, round(generator.uniform(5, 20000), 2)]),
                generator.choice(["ACH", "Cash Deposit", "Cash Withdrawal", "Cross-border"]),
                hour=generator.randrange(86_400) / 3600,
                locations=generator.choices(list(CURRENCIES), k=2),
            )
        )
    return rows


def test_windows_are_consecutive_and_split_chronologically():
    windows = alert_windows()
    assert [window.split for window in windows] == sorted(
        (window.split for window in windows), key=["train", "validation", "test"].index
    )
    for previous, following in pairwise(windows):
        assert following.start == previous.end + timedelta(days=1)


@pytest.mark.parametrize("seed", range(3))
def test_features_match_an_independent_computation(build, seed):
    transactions = random_transactions(seed)
    alerts = build(transactions)
    assert len(alerts) == 20
    for account, alert in alerts.items():
        expected = expected_features(transactions, account)
        assert {name: alert[name] for name in FEATURES} == pytest.approx(expected, abs=1e-6), (
            account
        )


def test_features_ignore_transactions_after_the_window(build):
    alerts = build([transaction(29, 1, 2, 100, hour=23.9), transaction(30, 1, 2, 5000, hour=0)])
    assert alerts[1]["transaction_count"] == 1
    assert alerts[1]["max_amount"] == 100


@pytest.mark.parametrize("amounts", [(100, 1000), (1000, 100)])
def test_simultaneous_payments_are_compared_through_the_largest(build, amounts):
    received = [transaction(1, sender, 1, amount) for sender, amount in enumerate(amounts, 2)]
    alerts = build([*received, transaction(2, 1, 9, 950)])
    assert alerts[1]["pass_through_count"] == 1


def test_alert_columns_are_keys_and_documented_features(build):
    alerts = build([transaction(0, 1, 2, 100)])
    assert list(alerts[1]) == [*ALERT_KEYS, *FEATURES]
    assert not [name for name in alerts[1] if "launder" in name or "suspicious" in name]


def test_accounts_active_only_before_the_window_raise_no_alert(build):
    assert set(build([transaction(-1, 1, 2, 100), transaction(0, 3, 4, 100)])) == {3, 4}


def test_labels_cover_both_directions_inside_the_window_only(build):
    alerts = build(
        [
            transaction(5, 1, 2, 100),
            transaction(-1, 3, 4, 100),
            transaction(6, 3, 4, 100),
        ],
        laundering={1: "Cycle", 2: "Smurfing"},
    )
    labels = {
        account: (alert["is_suspicious"], alert["typology"], alert["laundering_count"])
        for account, alert in alerts.items()
    }
    assert labels == {
        1: (True, "Cycle", 1),
        2: (True, "Cycle", 1),
        3: (False, None, 0),
        4: (False, None, 0),
    }


def test_several_typologies_in_one_alert_are_rejected(build):
    with pytest.raises(ValueError, match="several typologies"):
        build(
            [transaction(1, 1, 2, 100), transaction(2, 1, 3, 100)],
            laundering={1: "Cycle", 2: "Smurfing"},
        )
