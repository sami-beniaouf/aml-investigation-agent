"""Detectors of known laundering patterns.

Each detector is a function of the transactions of one account. A finding is an observation that
an investigator has to interpret, since legitimate accounts can show the same patterns.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from aml_agent.pipeline.features import HIGH_RISK_LOCATIONS
from aml_agent.tools.source import Transaction

REPORTING_THRESHOLD = 10_000
FAN_DAYS = 14
FAN_MINIMUM_ACCOUNTS = 3
SIMILAR_MINIMUM_COUNT = 4
SIMILAR_TOLERANCE = 0.15
CASH_MINIMUM_COUNT = 4
RAPID_HOURS = 72
RAPID_RATIO = (0.85, 1.05)
LARGE_FACTOR = 5
LARGE_MINIMUM_AMOUNT = 50_000
CHAIN_RATIO = (0.8, 1.0)
CHAIN_DAYS = 8
CHAIN_MAXIMUM_LENGTH = 15
CHAIN_MAXIMUM_PATHS = 200


@dataclass(frozen=True)
class Finding:
    """One detected pattern and the transactions that form it."""

    pattern: str
    account: int
    description: str
    transactions: tuple[Transaction, ...]


@dataclass(frozen=True)
class Activity:
    """Transactions of one account in the window, and what was known of it before."""

    account: int
    window: tuple[Transaction, ...]
    history: tuple[Transaction, ...]
    known_counterparties: frozenset[int] = field(init=False)

    def __post_init__(self) -> None:
        known = frozenset(t.counterparty(self.account) for t in self.history)
        object.__setattr__(self, "known_counterparties", known)

    @classmethod
    def split(
        cls, account: int, transactions: Iterable[Transaction], window_start: datetime
    ) -> "Activity":
        own = [t for t in transactions if account in (t.sender_account, t.receiver_account)]
        return cls(
            account=account,
            window=tuple(t for t in own if t.booked_at >= window_start),
            history=tuple(t for t in own if t.booked_at < window_start),
        )

    @property
    def incoming(self) -> list[Transaction]:
        return [t for t in self.window if t.receiver_account == self.account]

    @property
    def outgoing(self) -> list[Transaction]:
        return [t for t in self.window if t.sender_account == self.account]

    def is_new(self, transaction: Transaction) -> bool:
        return transaction.counterparty(self.account) not in self.known_counterparties


def _total(transactions: Sequence[Transaction]) -> float:
    return sum(t.amount for t in transactions)


def _days(transactions: Sequence[Transaction]) -> int:
    return (transactions[-1].booked_at.date() - transactions[0].booked_at.date()).days + 1


def _most_new_counterparties(
    activity: Activity, transactions: Sequence[Transaction]
) -> list[Transaction]:
    """Return the period of ``FAN_DAYS`` with the most new counterparties."""
    new = [t for t in transactions if activity.is_new(t) and not t.payment_type.startswith("Cash")]
    best: list[Transaction] = []
    best_count, first = 0, 0
    for last, transaction in enumerate(new):
        while transaction.booked_at - new[first].booked_at > timedelta(days=FAN_DAYS):
            first += 1
        period = new[first : last + 1]
        count = len({t.counterparty(activity.account) for t in period})
        if count > best_count:
            best, best_count = period, count
    return best if best_count >= FAN_MINIMUM_ACCOUNTS else []


def detect_fan_in(activity: Activity) -> list[Finding]:
    """Many new senders paying the account within a short period."""
    found = _most_new_counterparties(activity, activity.incoming)
    if not found:
        return []
    senders = len({t.sender_account for t in found})
    text = f"{senders} new senders paid {_total(found):,.2f} in total within {_days(found)} days"
    return [Finding("fan_in", activity.account, text, tuple(found))]


def detect_fan_out(activity: Activity) -> list[Finding]:
    """Many new receivers paid by the account within a short period."""
    found = _most_new_counterparties(activity, activity.outgoing)
    if not found:
        return []
    receivers = len({t.receiver_account for t in found})
    text = (
        f"{receivers} new receivers were paid {_total(found):,.2f} in total "
        f"within {_days(found)} days"
    )
    return [Finding("fan_out", activity.account, text, tuple(found))]


def detect_structuring(activity: Activity) -> list[Finding]:
    """Similar amounts under the reporting threshold, received from several new senders."""
    candidates = sorted(
        (
            t
            for t in activity.incoming
            if activity.is_new(t)
            and t.amount < REPORTING_THRESHOLD
            and not t.payment_type.startswith("Cash")
        ),
        key=lambda t: t.amount,
    )
    best: list[Transaction] = []
    first = 0
    for last, transaction in enumerate(candidates):
        while candidates[first].amount < transaction.amount * (1 - SIMILAR_TOLERANCE):
            first += 1
        if last + 1 - first > len(best):
            best = candidates[first : last + 1]
    senders = {t.sender_account for t in best}
    if len(senders) < SIMILAR_MINIMUM_COUNT or _total(best) < REPORTING_THRESHOLD:
        return []
    text = (
        f"{len(best)} payments between {best[0].amount:,.2f} and {best[-1].amount:,.2f}, each "
        f"under {REPORTING_THRESHOLD:,}, from {len(senders)} new senders, {_total(best):,.2f} in "
        "total"
    )
    ordered = tuple(sorted(best, key=lambda t: t.transaction_id))
    return [Finding("structuring", activity.account, text, ordered)]


def _detect_cash(activity: Activity, kind: str, pattern: str) -> list[Finding]:
    cash = [t for t in activity.window if t.payment_type == kind]
    pairs: dict[tuple[int, int], list[Transaction]] = {}
    for transaction in cash:
        key = (transaction.sender_account, transaction.receiver_account)
        pairs.setdefault(key, []).append(transaction)
    findings = []
    for found in pairs.values():
        if len(found) < CASH_MINIMUM_COUNT:
            continue
        text = (
            f"{len(found)} transactions of type {kind} between the same two accounts within "
            f"{_days(found)} days, {_total(found):,.2f} in total, largest "
            f"{max(t.amount for t in found):,.2f}"
        )
        findings.append(Finding(pattern, activity.account, text, tuple(found)))
    return findings


def detect_repeated_cash_deposits(activity: Activity) -> list[Finding]:
    """Repeated cash deposits between the same two accounts."""
    return _detect_cash(activity, "Cash Deposit", "repeated_cash_deposits")


def detect_repeated_cash_withdrawals(activity: Activity) -> list[Finding]:
    """Repeated cash withdrawals between the same two accounts."""
    return _detect_cash(activity, "Cash Withdrawal", "repeated_cash_withdrawals")


def detect_rapid_movement(activity: Activity) -> list[Finding]:
    """Received amounts sent on almost entirely within a few days, to or from a new account."""
    used: set[int] = set()
    pairs: list[Transaction] = []
    for received in activity.incoming:
        low, high = (received.amount * ratio for ratio in RAPID_RATIO)
        for sent in activity.outgoing:
            delay = sent.booked_at - received.booked_at
            if (
                timedelta(0) < delay <= timedelta(hours=RAPID_HOURS)
                and low <= sent.amount <= high
                and sent.transaction_id not in used
                and (activity.is_new(received) or activity.is_new(sent))
            ):
                used.add(sent.transaction_id)
                pairs += [received, sent]
                break
    if not pairs:
        return []
    text = (
        f"{len(pairs) // 2} received amounts, {_total(pairs[::2]):,.2f} in total, were sent on "
        f"almost entirely within {RAPID_HOURS} hours"
    )
    return [Finding("rapid_movement", activity.account, text, tuple(pairs))]


def detect_unusually_large(activity: Activity) -> list[Finding]:
    """Transactions much larger than anything in the previous activity of the account."""
    previous = max((t.amount for t in activity.history), default=0.0)
    if not previous:
        return []
    limit = max(LARGE_FACTOR * previous, LARGE_MINIMUM_AMOUNT)
    found = [t for t in activity.window if t.amount >= limit]
    if not found:
        return []
    largest = max(t.amount for t in found)
    text = (
        f"{len(found)} transactions of at least {LARGE_FACTOR} times the previous maximum "
        f"({previous:,.2f}), largest {largest:,.2f}"
    )
    return [Finding("unusually_large", activity.account, text, tuple(found))]


def detect_new_high_risk_location(activity: Activity) -> list[Finding]:
    """Payments with a high-risk location that the account never dealt with before."""
    if not activity.history:
        return []
    known = {t.counterparty_location(activity.account) for t in activity.history}
    found = [
        t
        for t in activity.window
        if t.counterparty_location(activity.account) in HIGH_RISK_LOCATIONS
        and t.counterparty_location(activity.account) not in known
    ]
    if not found:
        return []
    locations = sorted({t.counterparty_location(activity.account) for t in found})
    text = (
        f"{len(found)} transactions, {_total(found):,.2f} in total, with high-risk locations "
        f"absent from the previous activity: {', '.join(locations)}"
    )
    return [Finding("new_high_risk_location", activity.account, text, tuple(found))]


ACCOUNT_DETECTORS: tuple[Callable[[Activity], list[Finding]], ...] = (
    detect_fan_in,
    detect_fan_out,
    detect_structuring,
    detect_repeated_cash_deposits,
    detect_repeated_cash_withdrawals,
    detect_rapid_movement,
    detect_unusually_large,
    detect_new_high_risk_location,
)


def _follows(first: Transaction, second: Transaction) -> bool:
    delay = second.booked_at - first.booked_at
    ratio = second.amount / first.amount
    return (
        first.receiver_account == second.sender_account
        and timedelta(0) < delay <= timedelta(days=CHAIN_DAYS)
        and CHAIN_RATIO[0] <= ratio <= CHAIN_RATIO[1]
    )


def detect_transfer_chain(
    account: int,
    window: Sequence[Transaction],
    load: Callable[[list[int]], list[Transaction]],
) -> list[Finding]:
    """Follow the money through accounts that send on most of what they receive.

    ``load`` returns the transactions of some accounts. The longest chain through the account is
    a ``cycle`` if it returns to its first account, and a ``transfer_chain`` if it links at least
    four accounts.
    """
    cache: dict[int, list[Transaction]] = {account: list(window)}

    def extend(
        paths: list[tuple[Transaction, ...]], forward: bool
    ) -> list[tuple[Transaction, ...]]:
        edges = [path[-1] if forward else path[0] for path in paths]
        ends = {e.receiver_account if forward else e.sender_account for e in edges}
        missing = sorted(ends - cache.keys())
        if missing:
            loaded = load(missing)
            for end in missing:
                cache[end] = [t for t in loaded if end in (t.sender_account, t.receiver_account)]
        longer = []
        for path in paths:
            edge = path[-1] if forward else path[0]
            for other in cache[edge.receiver_account if forward else edge.sender_account]:
                if forward and _follows(edge, other):
                    longer.append((*path, other))
                elif not forward and _follows(other, edge):
                    longer.append((other, *path))
        return longer[:CHAIN_MAXIMUM_PATHS]

    def is_closed(path: tuple[Transaction, ...]) -> bool:
        return len(path) > 2 and path[0].sender_account == path[-1].receiver_account

    best: tuple[Transaction, ...] = ()
    paths = [(t,) for t in window if t.sender_account == account][:CHAIN_MAXIMUM_PATHS]
    paths += [(t,) for t in window if t.receiver_account == account][:CHAIN_MAXIMUM_PATHS]
    for forward in (True, False):
        growing = paths
        while growing and len(growing[0]) < CHAIN_MAXIMUM_LENGTH:
            closed = next((path for path in growing if is_closed(path)), None)
            if closed:
                text = (
                    f"{closed[0].amount:,.2f} left account {closed[0].sender_account} and "
                    f"{closed[-1].amount:,.2f} came back after {len(closed)} transfers in "
                    f"{_days(closed)} days"
                )
                return [Finding("cycle", account, text, closed)]
            growing = extend(growing, forward)
            if growing and len(growing[0]) > len(best):
                best = growing[0]
            if growing:
                paths = growing
    if len(best) < 3:
        return []
    text = (
        f"{len(best)} successive transfers in {_days(best)} days, from {best[0].amount:,.2f} to "
        f"{best[-1].amount:,.2f}, each sending on most of the amount received"
    )
    return [Finding("transfer_chain", account, text, best)]
