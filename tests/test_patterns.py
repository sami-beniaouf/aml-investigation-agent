from datetime import datetime, timedelta

import pytest

from aml_agent.tools import patterns
from aml_agent.tools.patterns import Activity, detect_transfer_chain
from aml_agent.tools.source import Transaction

START = datetime(2023, 6, 25)


def pay(day, sender, receiver, amount, kind="ACH", identifier=None, locations=("UK", "UK")):
    """Return a transaction booked some days after the start of the window."""
    return Transaction(
        transaction_id=identifier or round((day + 100) * 1000) + sender % 97,
        booked_at=START + timedelta(days=day),
        sender_account=sender,
        receiver_account=receiver,
        amount=amount,
        payment_currency="UK pounds",
        received_currency="UK pounds",
        sender_location=locations[0],
        receiver_location=locations[1],
        payment_type=kind,
    )


def activity(account, *transactions):
    return Activity.split(account, transactions, START)


def test_fan_in_counts_new_senders_within_the_period():
    payments = [pay(day, 10 + day, 1, 5_000 * (day + 1)) for day in range(4)]
    (finding,) = patterns.detect_fan_in(activity(1, *payments))
    assert finding.transactions == tuple(payments)
    assert finding.description.startswith("4 new senders paid 50,000.00")


def test_fan_in_ignores_known_senders_and_distant_payments():
    known = [pay(day - 40, 10 + day, 1, 100) for day in range(4)]
    repeated = [pay(day, 10 + day, 1, 100) for day in range(4)]
    assert not patterns.detect_fan_in(activity(1, *known, *repeated))
    assert not patterns.detect_fan_in(activity(1, *(pay(i * 9, 10 + i, 1, 100) for i in range(4))))


def test_fan_out_is_not_a_fan_in():
    payments = [pay(day, 1, 10 + day, 2_000) for day in range(5)]
    account = activity(1, *payments)
    assert len(patterns.detect_fan_out(account)[0].transactions) == 5
    assert not patterns.detect_fan_in(account)


def test_structuring_needs_similar_amounts_under_the_threshold():
    similar = [pay(day, 10 + day, 1, 4_000 + 50 * day) for day in range(5)]
    other = pay(6, 30, 1, 9_000)
    (finding,) = patterns.detect_structuring(activity(1, *similar, other))
    assert finding.transactions == tuple(similar)
    spread = [pay(day, 10 + day, 1, 1_000 * 2**day) for day in range(4)]
    assert not patterns.detect_structuring(activity(1, *spread))
    above = [pay(day, 10 + day, 1, 10_000 + day) for day in range(5)]
    assert not patterns.detect_structuring(activity(1, *above))


def test_repeated_cash_is_grouped_by_pair_of_accounts():
    deposits = [pay(day, 10, 1, 2_000, "Cash Deposit") for day in range(4)]
    single = pay(5, 11, 1, 2_000, "Cash Deposit")
    (finding,) = patterns.detect_repeated_cash_deposits(activity(1, *deposits, single))
    assert finding.transactions == tuple(deposits)
    assert not patterns.detect_repeated_cash_withdrawals(activity(1, *deposits))


def test_rapid_movement_pairs_each_payment_once():
    received = pay(1, 10, 1, 10_000)
    sent = pay(2, 1, 11, 9_500)
    (finding,) = patterns.detect_rapid_movement(
        activity(1, received, pay(1.1, 12, 1, 10_000), sent)
    )
    assert finding.transactions == (received, sent)
    assert not patterns.detect_rapid_movement(activity(1, received, pay(6, 1, 11, 9_500)))
    assert not patterns.detect_rapid_movement(activity(1, received, pay(2, 1, 11, 5_000)))
    assert not patterns.detect_rapid_movement(activity(1, pay(0.5, 1, 11, 9_500), received))


def test_unusually_large_compares_with_the_history():
    history = pay(-10, 1, 10, 1_000)
    large = pay(3, 1, 11, 60_000)
    (finding,) = patterns.detect_unusually_large(activity(1, history, large, pay(4, 1, 11, 6_000)))
    assert finding.transactions == (large,)
    assert not patterns.detect_unusually_large(activity(1, large))


def test_high_risk_location_must_be_new():
    history = pay(-10, 1, 10, 1_000)
    abroad = pay(3, 1, 11, 500, locations=("UK", "Turkey"))
    (finding,) = patterns.detect_new_high_risk_location(activity(1, history, abroad))
    assert finding.transactions == (abroad,)
    earlier = pay(-9, 1, 12, 500, locations=("UK", "Turkey"))
    assert not patterns.detect_new_high_risk_location(activity(1, earlier, abroad))


CYCLE = [pay(1, 1, 2, 10_000), pay(3, 2, 3, 9_500), pay(5, 3, 4, 9_000), pay(8, 4, 1, 8_500)]


def loader(transactions):
    return lambda accounts: [
        t for t in transactions if {t.sender_account, t.receiver_account} & set(accounts)
    ]


@pytest.mark.parametrize("account", [1, 2, 3, 4])
def test_cycle_is_found_from_each_of_its_accounts(account):
    window = [t for t in CYCLE if account in (t.sender_account, t.receiver_account)]
    (finding,) = detect_transfer_chain(account, window, loader(CYCLE))
    if account == 1:
        assert finding.pattern == "cycle"
    assert set(finding.transactions) == set(CYCLE)


@pytest.mark.parametrize("account", [1, 2, 3, 4])
def test_open_chain_is_not_a_cycle(account):
    chain = [*CYCLE[:3], pay(8, 4, 5, 8_500)]
    window = [t for t in chain if account in (t.sender_account, t.receiver_account)]
    (finding,) = detect_transfer_chain(account, window, loader(chain))
    assert finding.pattern == "transfer_chain"
    assert finding.transactions == tuple(chain)


def test_chain_stops_when_amounts_or_delays_do_not_match():
    broken = [CYCLE[0], pay(3, 2, 3, 2_000), pay(20, 2, 3, 9_500)]
    assert not detect_transfer_chain(1, broken[:1], loader(broken))
