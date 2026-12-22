"""Investigation tools.

Every tool takes the identifier of the alert, which sets the account and the period. Results stay
small enough for a local model, and say when they have been shortened.
"""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, time
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from aml_agent.pipeline.features import FEATURES
from aml_agent.pipeline.windows import LOOKBACK_DAYS
from aml_agent.tools import patterns
from aml_agent.tools.source import Alert, DataSource, ToolInputError, Transaction

MAXIMUM_ROWS = 50
SCANNED_COUNTERPARTIES = 20
CITED_TRANSACTIONS = 10
FINDINGS_PER_PATTERN = 3

AlertId = Annotated[str, Field(description="Identifier of the alert under investigation")]
Account = Annotated[
    int | None,
    Field(description="Account to examine. The account of the alert is used if it is omitted"),
]


class TransactionRow(BaseModel):
    transaction_id: int
    booked_at: str
    direction: Literal["in", "out"]
    counterparty: int
    counterparty_location: str
    amount: float
    currency: str
    payment_type: str


class TransactionList(BaseModel):
    account: int
    period: str
    matching_count: int
    matching_amount: float
    shown_count: int
    transactions: list[TransactionRow]


class ScoreFactor(BaseModel):
    feature: str
    meaning: str
    value: float | None
    effect: float = Field(description="Effect in log-odds. A positive value raises the score")


class ScoreExplanation(BaseModel):
    alert_id: str
    account: int
    window: str
    risk_score: float = Field(description="Ranking score, not a probability")
    alert_threshold: float
    above_threshold: bool
    main_factors: list[ScoreFactor]


class PeriodActivity(BaseModel):
    days: int
    incoming_count: int
    incoming_amount: float
    outgoing_count: int
    outgoing_amount: float
    largest_amount: float
    counterparty_count: int
    payment_types: dict[str, int]
    counterparty_locations: dict[str, int]


class AccountProfile(BaseModel):
    account: int
    account_location: str | None
    first_known_transaction: str | None
    window: PeriodActivity
    before_window: PeriodActivity
    new_counterparty_count: int
    new_locations: list[str]


class Counterparty(BaseModel):
    account: int
    via: int | None = Field(description="Intermediate account, for counterparties at two hops")
    location: str
    received_from_count: int
    received_from_amount: float
    sent_to_count: int
    sent_to_amount: float
    first_in_window: str
    known_before_window: bool | None = Field(description="Only given at one hop")


class CounterpartyList(BaseModel):
    account: int
    hops: int
    total_count: int
    shown_count: int
    counterparties: list[Counterparty]


class PatternFinding(BaseModel):
    pattern: str
    account: int
    is_alert_account: bool
    description: str
    transaction_count: int
    transaction_ids: list[int]


class PatternReport(BaseModel):
    account: int
    scanned_counterparties: int
    new_counterparties: int
    findings: list[PatternFinding]
    note: str


def _resolve(source: DataSource, alert_id: str, account: int | None) -> tuple[Alert, int]:
    alert = source.alert(alert_id)
    return alert, alert.account if account is None else account


def _window_start(alert: Alert) -> datetime:
    return datetime.combine(alert.window_start, time())


def _activity(source: DataSource, alert: Alert, account: int) -> patterns.Activity:
    transactions = source.transactions([account], alert.lookback_start, alert.window_end)
    if not transactions:
        raise ToolInputError(f"account {account} has no transaction in the period of the alert")
    return patterns.Activity.split(account, transactions, _window_start(alert))


def _row(transaction: Transaction, account: int) -> TransactionRow:
    sent, received = transaction.payment_currency, transaction.received_currency
    return TransactionRow(
        transaction_id=transaction.transaction_id,
        booked_at=transaction.booked_at.strftime("%Y-%m-%d %H:%M"),
        direction="out" if transaction.sender_account == account else "in",
        counterparty=transaction.counterparty(account),
        counterparty_location=transaction.counterparty_location(account),
        amount=transaction.amount,
        currency=sent if sent == received else f"{sent} to {received}",
        payment_type=transaction.payment_type,
    )


def _amount(transactions: Sequence[Transaction]) -> float:
    return round(sum(t.amount for t in transactions), 2)


def explain_risk_score(source: DataSource, alert_id: AlertId) -> ScoreExplanation:
    """Give the account, window and risk score of the alert, with the factors behind the score."""
    alert = source.alert(alert_id)
    row = source.model_features(alert)
    score = float(source.model.score(row.reshape(1, -1))[0])
    return ScoreExplanation(
        alert_id=alert.alert_id,
        account=alert.account,
        window=f"{alert.window_start} to {alert.window_end}",
        risk_score=round(score, 4),
        alert_threshold=round(source.model.threshold, 4),
        above_threshold=score >= source.model.threshold,
        main_factors=[
            ScoreFactor(
                feature=factor.feature,
                meaning=FEATURES[factor.feature],
                value=None if factor.value is None else round(factor.value, 4),
                effect=round(factor.effect, 2),
            )
            for factor in source.model.explain(row, limit=6)
        ],
    )


def _period(activity: Sequence[Transaction], account: int, days: int) -> PeriodActivity:
    incoming = [t for t in activity if t.receiver_account == account]
    outgoing = [t for t in activity if t.sender_account == account]
    return PeriodActivity(
        days=days,
        incoming_count=len(incoming),
        incoming_amount=_amount(incoming),
        outgoing_count=len(outgoing),
        outgoing_amount=_amount(outgoing),
        largest_amount=max((t.amount for t in activity), default=0.0),
        counterparty_count=len({t.counterparty(account) for t in activity}),
        payment_types=dict(Counter(t.payment_type for t in activity).most_common()),
        counterparty_locations=dict(
            Counter(t.counterparty_location(account) for t in activity).most_common()
        ),
    )


def get_account_profile(
    source: DataSource, alert_id: AlertId, account: Account = None
) -> AccountProfile:
    """Compare the activity of an account during the alert window with the 50 days before it."""
    alert, account = _resolve(source, alert_id, account)
    activity = _activity(source, alert, account)
    latest = (activity.window or activity.history)[-1]
    location = (
        latest.sender_location if latest.sender_account == account else latest.receiver_location
    )
    first = source.first_activity(account, alert.window_end)
    known = {t.counterparty_location(account) for t in activity.history}
    return AccountProfile(
        account=account,
        account_location=location,
        first_known_transaction=first.strftime("%Y-%m-%d") if first else None,
        window=_period(activity.window, account, (alert.window_end - alert.window_start).days + 1),
        before_window=_period(activity.history, account, LOOKBACK_DAYS),
        new_counterparty_count=len(
            {t.counterparty(account) for t in activity.window} - activity.known_counterparties
        ),
        new_locations=sorted({t.counterparty_location(account) for t in activity.window} - known),
    )


def get_transactions(
    source: DataSource,
    alert_id: AlertId,
    account: Account = None,
    direction: Annotated[
        Literal["in", "out", "both"], Field(description="Direction seen from the account")
    ] = "both",
    counterparty: Annotated[
        int | None, Field(description="Only transactions with this account")
    ] = None,
    period: Annotated[
        Literal["window", "before_window"],
        Field(description="The alert window, or the 50 days before it"),
    ] = "window",
    order: Annotated[
        Literal["newest", "oldest", "largest"], Field(description="Order of the results")
    ] = "newest",
    limit: Annotated[int, Field(ge=1, le=MAXIMUM_ROWS, description="Maximum results")] = 20,
) -> TransactionList:
    """List transactions of an account. Transaction identifiers can be cited in the report."""
    alert, account = _resolve(source, alert_id, account)
    activity = _activity(source, alert, account)
    matching = [
        t
        for t in (activity.window if period == "window" else activity.history)
        if (counterparty is None or t.counterparty(account) == counterparty)
        and (direction == "both" or (direction == "out") == (t.sender_account == account))
    ]
    ordered = {
        "newest": lambda: matching[::-1],
        "oldest": lambda: matching,
        "largest": lambda: sorted(matching, key=lambda t: (-t.amount, t.transaction_id)),
    }[order]()
    shown = ordered[: min(max(limit, 1), MAXIMUM_ROWS)]
    return TransactionList(
        account=account,
        period=period,
        matching_count=len(matching),
        matching_amount=_amount(matching),
        shown_count=len(shown),
        transactions=[_row(t, account) for t in shown],
    )


def _summarise(
    account: int,
    transactions: Sequence[Transaction],
    known: frozenset[int] | None,
    via: int | None,
) -> list[Counterparty]:
    groups: dict[int, list[Transaction]] = {}
    for transaction in transactions:
        groups.setdefault(transaction.counterparty(account), []).append(transaction)
    result = []
    for counterparty, group in groups.items():
        received = [t for t in group if t.receiver_account == account]
        sent = [t for t in group if t.sender_account == account]
        result.append(
            Counterparty(
                account=counterparty,
                via=via,
                location=group[-1].counterparty_location(account),
                received_from_count=len(received),
                received_from_amount=_amount(received),
                sent_to_count=len(sent),
                sent_to_amount=_amount(sent),
                first_in_window=group[0].booked_at.strftime("%Y-%m-%d"),
                known_before_window=None if known is None else counterparty in known,
            )
        )
    return result


def _by_amount(counterparty: Counterparty) -> tuple[float, int]:
    total = counterparty.received_from_amount + counterparty.sent_to_amount
    return -total, counterparty.account


def get_counterparties(
    source: DataSource,
    alert_id: AlertId,
    account: Account = None,
    hops: Annotated[
        Literal[1, 2],
        Field(description="1 for direct counterparties, 2 for the counterparties of these"),
    ] = 1,
    limit: Annotated[int, Field(ge=1, le=MAXIMUM_ROWS, description="Maximum results")] = 15,
) -> CounterpartyList:
    """Summarise who an account dealt with during the window, new accounts then largest first.

    At two hops, amounts are those exchanged between the intermediate account and the result. Up to
    20 direct counterparties are followed.
    """
    alert, account = _resolve(source, alert_id, account)
    activity = _activity(source, alert, account)
    known = activity.known_counterparties
    direct = sorted(
        _summarise(account, activity.window, known, None),
        key=lambda c: (c.known_before_window, *_by_amount(c)),
    )
    found = direct
    if hops == 2:
        followed = [c.account for c in direct[:SCANNED_COUNTERPARTIES]]
        transactions = source.transactions(followed, alert.window_start, alert.window_end)
        excluded = {account, *(c.account for c in direct)}
        found = sorted(
            (
                c
                for middle in followed
                for c in _summarise(
                    middle,
                    [t for t in transactions if middle in (t.sender_account, t.receiver_account)],
                    None,
                    middle,
                )
                if c.account not in excluded
            ),
            key=_by_amount,
        )
    shown = found[: min(max(limit, 1), MAXIMUM_ROWS)]
    return CounterpartyList(
        account=account,
        hops=hops,
        total_count=len(found),
        shown_count=len(shown),
        counterparties=shown,
    )


def _present(findings: Sequence[patterns.Finding], alert_account: int) -> list[PatternFinding]:
    """Convert findings, those of the alert account first, with a limit for each pattern.

    A pattern seen from both of its accounts is reported once.
    """
    seen: Counter[str] = Counter()
    presented = set()
    result = []
    for finding in sorted(findings, key=lambda f: f.account != alert_account):
        content = (finding.pattern, finding.transactions)
        if content in presented:
            continue
        presented.add(content)
        seen[finding.pattern] += 1
        if seen[finding.pattern] > FINDINGS_PER_PATTERN:
            continue
        own = [
            t
            for t in finding.transactions
            if alert_account in (t.sender_account, t.receiver_account)
        ]
        others = [t for t in finding.transactions if t not in own]
        result.append(
            PatternFinding(
                pattern=finding.pattern,
                account=finding.account,
                is_alert_account=finding.account == alert_account,
                description=finding.description,
                transaction_count=len(finding.transactions),
                transaction_ids=[t.transaction_id for t in (*own, *others)[:CITED_TRANSACTIONS]],
            )
        )
    return result


def detect_patterns(source: DataSource, alert_id: AlertId) -> PatternReport:
    """Search for known laundering patterns around the account of the alert.

    The detectors run on the account and on its new counterparties, because the account may only
    be one participant of a pattern centred on another account.
    """
    alert = source.alert(alert_id)
    activity = _activity(source, alert, alert.account)
    start = _window_start(alert)
    amounts: Counter[int] = Counter()
    for transaction in activity.window:
        if activity.is_new(transaction):
            amounts[transaction.counterparty(alert.account)] += transaction.amount
    neighbours = sorted(amounts, key=lambda a: (-amounts[a], a))[:SCANNED_COUNTERPARTIES]

    findings = [f for detect in patterns.ACCOUNT_DETECTORS for f in detect(activity)]

    def load(accounts: list[int]) -> list[Transaction]:
        return source.transactions(accounts, alert.lookback_start, alert.window_end)

    findings += patterns.detect_transfer_chain(alert.account, activity.window, load)
    if neighbours:
        related = load(neighbours)
        for neighbour in neighbours:
            other = patterns.Activity.split(neighbour, related, start)
            for detect in patterns.ACCOUNT_DETECTORS:
                findings += [
                    f
                    for f in detect(other)
                    if any(
                        alert.account in (t.sender_account, t.receiver_account)
                        for t in f.transactions
                    )
                ]
    return PatternReport(
        account=alert.account,
        scanned_counterparties=len(neighbours),
        new_counterparties=len(amounts),
        findings=_present(findings, alert.account),
        note=(
            "A pattern is an observation, not a proof. Legitimate accounts can show the same "
            "patterns, and an absence of finding does not clear the account."
        ),
    )


TOOLS = (
    explain_risk_score,
    get_account_profile,
    get_transactions,
    get_counterparties,
    detect_patterns,
)
