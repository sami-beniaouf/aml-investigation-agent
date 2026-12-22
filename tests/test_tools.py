import asyncio
import os
import sys

import duckdb
import lightgbm as lgb
import numpy as np
import pytest
from mcp import Client, StdioServerParameters

from aml_agent.config import DataPaths
from aml_agent.pipeline.alerts import build
from aml_agent.pipeline.ingest import ingest
from aml_agent.risk.dataset import MODEL_FEATURES
from aml_agent.risk.model import RiskModel
from aml_agent.tools import investigation as tools
from aml_agent.tools.server import create_server
from aml_agent.tools.source import DataSource, ToolInputError

UK = ("UK pounds", "UK pounds", "UK", "UK")
HUB, SENDER, LAUNDERED = 100, 201, (1, "Structuring")
ALERT, HUB_ALERT = f"{SENDER}-20230724", f"{HUB}-20230724"
CALLS = [
    (tools.explain_risk_score, {}),
    (tools.get_account_profile, {}),
    (tools.get_account_profile, {"account": HUB}),
    (tools.get_transactions, {}),
    (tools.get_transactions, {"account": HUB, "period": "before_window"}),
    (tools.get_counterparties, {}),
    (tools.get_counterparties, {"hops": 2}),
    (tools.detect_patterns, {}),
]


def raw_rows(inverted=False):
    """Five new senders pay a hub similar amounts. The hub also has older and later payments."""

    def label(laundering, typology):
        if inverted:
            return (0, "Normal_Fan_In") if laundering else (1, "Fan_Out")
        return laundering, typology

    normal = (0, "Normal_Fan_In")
    rows = [
        ("09:00:00", "2023-06-10", 300, HUB, "800", *UK, "Cheque", *label(*normal)),
        ("09:00:00", "2023-06-12", SENDER, 400, "50", *UK, "ACH", *label(*normal)),
        ("09:00:00", "2023-08-10", SENDER, HUB, "7777", *UK, "ACH", *label(*normal)),
        ("23:59:59", "2023-07-24", 300, HUB, "900", *UK, "Cheque", *label(*normal)),
        ("00:00:00", "2023-07-25", 300, HUB, "6666", *UK, "Cheque", *label(*normal)),
    ]
    rows += [
        (
            *("10:00:00", f"2023-07-0{1 + i}", SENDER + i, HUB, f"{4000 + 50 * i}.123"),
            *(*UK, "ACH", *label(*LAUNDERED)),
        )
        for i in range(5)
    ]
    return rows


def save_model(paths):
    generator = np.random.default_rng(0)
    features = generator.random((400, len(MODEL_FEATURES)))
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "seed": 0, "num_threads": 1},
        lgb.Dataset(features, features[:, 0] > 0.5, feature_name=list(MODEL_FEATURES)),
        5,
    )
    RiskModel(booster, MODEL_FEATURES, 0.5).save(paths.risk_model)


@pytest.fixture
def make_source(write_raw):
    """Build a complete data directory, then delete every file that holds a label."""
    opened = []

    def make(rows):
        paths = write_raw(rows)
        ingest(paths)
        build(paths)
        save_model(paths)
        for path in (paths.raw_csv, paths.labels, paths.alert_labels):
            path.unlink()
        opened.append(DataSource(paths))
        return opened[-1]

    yield make
    for source in opened:
        source.close()


@pytest.fixture
def source(make_source):
    return make_source(raw_rows())


def answers(source):
    return [tool(source, ALERT, **arguments).model_dump_json() for tool, arguments in CALLS]


def test_answers_do_not_depend_on_labels(make_source):
    original = make_source(raw_rows())
    expected = answers(original)
    original.close()
    assert answers(make_source(raw_rows(inverted=True))) == expected


def test_no_label_is_readable_or_returned(source, tmp_path):
    database = DataPaths(tmp_path).database
    with duckdb.connect(str(database), read_only=True) as connection:
        columns = connection.execute("SELECT column_name FROM duckdb_columns()").fetchall()
    assert ("transaction_id",) in columns
    for text in [*(name.lower() for (name,) in columns), *(a.lower() for a in answers(source))]:
        assert "launder" not in text
        assert "typolog" not in text


def test_nothing_after_the_window_is_returned(source):
    result = tools.get_transactions(source, ALERT, account=HUB)
    assert [t.booked_at for t in result.transactions][0] == "2023-07-24 23:59"
    assert result.matching_count == 6
    assert not {6666.0, 7777.0} & {t.amount for t in result.transactions}
    assert tools.get_account_profile(source, ALERT, HUB).window.largest_amount == 4200.12


def test_profile_separates_the_window_from_the_period_before(source):
    profile = tools.get_account_profile(source, HUB_ALERT)
    assert (profile.window.incoming_count, profile.before_window.incoming_count) == (6, 1)
    assert profile.window.counterparty_count == 6
    assert profile.new_counterparty_count == 5
    assert profile.first_known_transaction == "2023-06-10"


def test_transactions_are_filtered_ordered_and_limited(source):
    result = tools.get_transactions(source, HUB_ALERT, order="largest", limit=2)
    assert [t.amount for t in result.transactions] == [4200.12, 4150.12]
    assert (result.matching_count, result.shown_count) == (6, 2)
    assert not tools.get_transactions(source, HUB_ALERT, direction="out").transactions
    only = tools.get_transactions(source, HUB_ALERT, counterparty=300)
    assert [(t.amount, t.direction) for t in only.transactions] == [(900.0, "in")]


def test_counterparties_at_one_and_two_hops(source):
    (direct,) = tools.get_counterparties(source, ALERT).counterparties
    assert (direct.account, direct.sent_to_amount, direct.known_before_window) == (
        HUB,
        4000.12,
        False,
    )
    second = tools.get_counterparties(source, ALERT, hops=2).counterparties
    assert {c.account for c in second} == {202, 203, 204, 205, 300}
    assert {c.via for c in second} == {HUB}


def test_pattern_centred_on_a_counterparty_is_reported(source):
    findings = {f.pattern: f for f in tools.detect_patterns(source, ALERT).findings}
    assert set(findings) == {"fan_in", "structuring"}
    structuring = findings["structuring"]
    assert (structuring.account, structuring.is_alert_account) == (HUB, False)
    cited = tools.get_transactions(source, ALERT).transactions[0].transaction_id
    assert structuring.transaction_ids[0] == cited
    assert structuring.transaction_count == 5


def test_explanation_matches_the_model(source):
    explanation = tools.explain_risk_score(source, ALERT)
    features = source.model_features(source.alert(ALERT))
    assert explanation.risk_score == pytest.approx(
        source.model.score(features.reshape(1, -1))[0], abs=1e-4
    )
    assert explanation.account == SENDER
    assert explanation.above_threshold == (explanation.risk_score >= 0.5)


def test_unknown_inputs_are_rejected(source):
    with pytest.raises(ToolInputError, match="unknown alert"):
        tools.get_account_profile(source, "missing")
    with pytest.raises(ToolInputError, match="no transaction"):
        tools.get_transactions(source, ALERT, account=999)


def test_mcp_client_gets_the_same_answers(source):
    async def call_all():
        async with Client(create_server(source)) as client:
            listed = (await client.list_tools()).tools
            results = [
                await client.call_tool(tool.__name__, {"alert_id": ALERT, **arguments})
                for tool, arguments in CALLS
            ]
            unknown = await client.call_tool("detect_patterns", {"alert_id": "missing"})
            invalid = await client.call_tool("get_transactions", {"alert_id": ALERT, "limit": 999})
            return listed, results, unknown, invalid

    listed, results, unknown, invalid = asyncio.run(call_all())
    assert [tool.name for tool in listed] == [tool.__name__ for tool in tools.TOOLS]
    for tool in listed:
        assert tool.description and tool.annotations.read_only_hint
        assert "source" not in tool.input_schema["properties"]
        assert tool.input_schema["required"] == ["alert_id"]
    for (tool, arguments), result in zip(CALLS, results, strict=True):
        assert not result.is_error
        assert result.structured_content == tool(source, ALERT, **arguments).model_dump(mode="json")
    assert unknown.is_error and "unknown alert: missing" in unknown.content[0].text
    assert invalid.is_error and "limit" in invalid.content[0].text


def test_server_answers_over_standard_input_and_output(source, tmp_path):
    source.close()
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "aml_agent.tools.server"],
        env={**os.environ, "AML_DATA_DIR": str(tmp_path)},
    )

    async def call():
        async with Client(server) as client:
            return await client.call_tool("detect_patterns", {"alert_id": ALERT})

    result = asyncio.run(call())
    assert {f["pattern"] for f in result.structured_content["findings"]} == {
        "fan_in",
        "structuring",
    }
