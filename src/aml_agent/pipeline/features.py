"""Risk features of an account over one alert window.

Features use transactions up to the end of the window: those of the window itself, and those of
the lookback period before it. Labels are not available to this module.
"""

import duckdb

from aml_agent.pipeline.windows import LOOKBACK_DAYS, WINDOW_DAYS, AlertWindow

# Locations described as high risk by the authors of SAML-D.
HIGH_RISK_LOCATIONS = ("Mexico", "Turkey", "Morocco", "UAE")

PASS_THROUGH_HOURS = 72
PASS_THROUGH_MINIMUM_RATIO = 0.8

FEATURES = {
    "transaction_count": "Transactions in the window",
    "incoming_count": "Incoming transactions",
    "outgoing_count": "Outgoing transactions",
    "active_days": "Days with at least one transaction",
    "max_daily_count": "Highest number of transactions in one day",
    "incoming_amount": "Total incoming amount",
    "outgoing_amount": "Total outgoing amount",
    "net_flow_ratio": "Incoming minus outgoing amount, divided by their sum",
    "mean_amount": "Mean transaction amount",
    "max_amount": "Largest transaction amount",
    "min_amount": "Smallest transaction amount",
    "amount_variation": "Standard deviation of amounts divided by their mean",
    "below_10000_share": "Share of transactions between 9,000 and 9,999.99",
    "sender_count": "Distinct accounts sending money to the account",
    "receiver_count": "Distinct accounts receiving money from the account",
    "top_counterparty_share": "Share of the total amount exchanged with the main counterparty",
    "max_counterparty_count": "Highest number of transactions with one counterparty",
    "cash_deposit_count": "Cash deposit transactions",
    "cash_withdrawal_count": "Cash withdrawal transactions",
    "cash_amount_share": "Share of the total amount moved in cash",
    "cross_border_count": "Cross-border transactions",
    "cross_border_share": "Share of cross-border transactions",
    "currency_mismatch_share": "Share of transactions with different sent and received currencies",
    "high_risk_location_count": "Transactions involving a high-risk location",
    "counterparty_location_count": "Distinct locations of the counterparties",
    "pass_through_count": "Outgoing transactions forwarding most of an amount received recently",
    "min_hours_in_to_out": "Shortest delay between an incoming and the next outgoing transaction",
    "previous_count": "Transactions in the lookback period, scaled to the window length",
    "previous_amount": "Amount in the lookback period, scaled to the window length",
    "count_change": "Transaction count compared with the lookback period",
    "amount_change": "Total amount compared with the lookback period",
    "max_amount_change": "Largest amount compared with the largest amount of the lookback period",
    "new_counterparty_share": "Share of counterparties absent from the lookback period",
    "new_location_count": "Counterparty locations absent from the lookback period",
    "max_sender_fan_out": "Highest number of receivers among the accounts sending money",
    "max_receiver_fan_in": "Highest number of senders among the accounts receiving money",
}

_WINDOW_SIDES = """
    CREATE OR REPLACE TEMP TABLE sides AS
    WITH both_sides AS (
        SELECT sender_account AS account, receiver_account AS counterparty,
            false AS incoming, receiver_location AS counterparty_location, *
        FROM transactions
        UNION ALL
        SELECT receiver_account, sender_account, true, sender_location, *
        FROM transactions
    )
    SELECT account, counterparty, incoming, counterparty_location, booked_at,
        amount::DOUBLE AS amount, payment_type,
        payment_currency <> received_currency AS currency_mismatch,
        sender_location IN {locations} OR receiver_location IN {locations} AS high_risk,
        booked_at >= $start AS in_window
    FROM both_sides
    WHERE booked_at >= $start - to_days({lookback}) AND booked_at < $end + to_days(1)
"""

# Sums are rounded to cents because the order of parallel floating-point additions varies between
# runs. Among payments received in the same second, the largest is compared with the next outgoing
# transaction. Both rules make rebuilt files identical.
_ACCOUNT_FEATURES = """
    WITH activity AS (
        SELECT account,
            count(*) AS transaction_count,
            count(*) FILTER (incoming) AS incoming_count,
            count(*) FILTER (NOT incoming) AS outgoing_count,
            coalesce(round(sum(amount) FILTER (incoming), 2), 0) AS incoming_amount,
            coalesce(round(sum(amount) FILTER (NOT incoming), 2), 0) AS outgoing_amount,
            round(sum(amount), 2) AS total_amount,
            round(sum(amount), 2) / count(*) AS mean_amount,
            max(amount) AS max_amount,
            min(amount) AS min_amount,
            round(stddev_pop(amount) / avg(amount), 6) AS amount_variation,
            avg((amount >= 9000 AND amount < 10000)::INT) AS below_10000_share,
            count(DISTINCT counterparty) FILTER (incoming) AS sender_count,
            count(DISTINCT counterparty) FILTER (NOT incoming) AS receiver_count,
            count(*) FILTER (payment_type = 'Cash Deposit') AS cash_deposit_count,
            count(*) FILTER (payment_type = 'Cash Withdrawal') AS cash_withdrawal_count,
            coalesce(round(sum(amount) FILTER (starts_with(payment_type, 'Cash ')), 2), 0)
                / round(sum(amount), 2) AS cash_amount_share,
            count(*) FILTER (payment_type = 'Cross-border') AS cross_border_count,
            avg((payment_type = 'Cross-border')::INT) AS cross_border_share,
            avg(currency_mismatch::INT) AS currency_mismatch_share,
            count(*) FILTER (high_risk) AS high_risk_location_count,
            count(DISTINCT counterparty_location) AS counterparty_location_count
        FROM sides WHERE in_window GROUP BY account
    ),
    days AS (
        SELECT account, count(*) AS active_days, max(day_count) AS max_daily_count
        FROM (
            SELECT account, count(*) AS day_count FROM sides WHERE in_window
            GROUP BY account, booked_at::DATE
        ) GROUP BY account
    ),
    known AS (
        SELECT DISTINCT account, counterparty FROM sides WHERE NOT in_window
    ),
    counterparties AS (
        SELECT account, max(pair_amount) AS top_counterparty_amount,
            max(pair_count) AS max_counterparty_count,
            avg((known.counterparty IS NULL)::INT) AS new_counterparty_share
        FROM (
            SELECT account, counterparty, round(sum(amount), 2) AS pair_amount,
                count(*) AS pair_count
            FROM sides WHERE in_window GROUP BY account, counterparty
        ) LEFT JOIN known USING (account, counterparty)
        GROUP BY account
    ),
    new_locations AS (
        SELECT account, count(*) AS new_location_count FROM (
            SELECT DISTINCT account, counterparty_location FROM sides WHERE in_window
            EXCEPT
            SELECT DISTINCT account, counterparty_location FROM sides WHERE NOT in_window
        ) GROUP BY account
    ),
    history AS (
        SELECT account, count(*) * {scale} AS previous_count,
            round(sum(amount), 2) * {scale} AS previous_amount, max(amount) AS previous_max_amount
        FROM sides WHERE NOT in_window GROUP BY account
    ),
    forwarded AS (
        SELECT account,
            count(*) FILTER (
                hours <= {pass_through_hours}
                AND amount BETWEEN received * {pass_through_ratio} AND received
            ) AS pass_through_count,
            min(hours) AS min_hours_in_to_out
        FROM (
            SELECT outgoing.account, outgoing.amount, received.amount AS received,
                date_diff('second', received.booked_at, outgoing.booked_at) / 3600 AS hours
            FROM (FROM sides WHERE in_window AND NOT incoming) AS outgoing
            ASOF JOIN (
                SELECT account, booked_at, max(amount) AS amount
                FROM sides WHERE in_window AND incoming GROUP BY account, booked_at
            ) AS received
            ON outgoing.account = received.account AND outgoing.booked_at > received.booked_at
        ) GROUP BY account
    ),
    network AS (
        SELECT sides.account,
            max(other.receiver_count) FILTER (incoming) AS max_sender_fan_out,
            max(other.sender_count) FILTER (NOT incoming) AS max_receiver_fan_in
        FROM sides JOIN activity AS other ON other.account = sides.counterparty
        WHERE in_window GROUP BY sides.account
    ),
    combined AS (
        SELECT *,
            (incoming_amount - outgoing_amount) / total_amount AS net_flow_ratio,
            top_counterparty_amount / total_amount AS top_counterparty_share,
            transaction_count / (coalesce(previous_count, 0) + 1) AS count_change,
            total_amount / nullif(previous_amount, 0) AS amount_change,
            max_amount / nullif(previous_max_amount, 0) AS max_amount_change
        FROM activity JOIN days USING (account) JOIN counterparties USING (account)
        JOIN network USING (account) LEFT JOIN new_locations USING (account)
        LEFT JOIN history USING (account) LEFT JOIN forwarded USING (account)
    )
    SELECT account, {selection} FROM combined
"""

# A missing value means zero for these columns. Elsewhere it means that the quantity is undefined.
_ZERO_WHEN_MISSING = {
    "pass_through_count",
    "previous_count",
    "previous_amount",
    "new_location_count",
    "max_sender_fan_out",
    "max_receiver_fan_in",
}


def create_window_features(connection: duckdb.DuckDBPyConnection, window: AlertWindow) -> None:
    """Create the temporary table ``window_features`` with one row per active account."""
    connection.execute(
        _WINDOW_SIDES.format(locations=HIGH_RISK_LOCATIONS, lookback=LOOKBACK_DAYS),
        {"start": window.start, "end": window.end},
    )
    selection = ", ".join(
        f"coalesce({name}, 0)::DOUBLE AS {name}"
        if name in _ZERO_WHEN_MISSING
        else f"{name}::DOUBLE AS {name}"
        for name in FEATURES
    )
    query = _ACCOUNT_FEATURES.format(
        scale=WINDOW_DAYS / LOOKBACK_DAYS,
        pass_through_hours=PASS_THROUGH_HOURS,
        pass_through_ratio=PASS_THROUGH_MINIMUM_RATIO,
        selection=selection,
    )
    connection.execute(f"CREATE OR REPLACE TEMP TABLE window_features AS {query}")
    connection.execute("DROP TABLE sides")
