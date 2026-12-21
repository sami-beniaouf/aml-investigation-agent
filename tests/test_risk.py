import json

import duckdb
import numpy as np
import pytest

from aml_agent.config import DataPaths
from aml_agent.pipeline.features import FEATURES
from aml_agent.pipeline.windows import alert_windows
from aml_agent.risk.dataset import MODEL_FEATURES, SIMULATION_ARTEFACTS, load_split
from aml_agent.risk.metrics import budget_selection, selection_metrics, threshold_for_recall
from aml_agent.risk.model import RiskModel
from aml_agent.risk.train import run

ALERTS_PER_WINDOW = 1_500


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train on artificial alerts where suspicion depends on two features."""
    paths = DataPaths(tmp_path_factory.mktemp("data"))
    paths.alerts.parent.mkdir()
    generator = np.random.default_rng(0)
    windows = alert_windows()
    size = ALERTS_PER_WINDOW * len(windows)
    columns = {name: generator.gamma(2.0, 2.0, size) for name in FEATURES}
    columns["min_hours_in_to_out"][::3] = np.nan
    signal = columns["cash_deposit_count"] + columns["active_days"]
    suspicious = signal + generator.normal(0, 1, size) > np.quantile(signal, 0.95)
    repeated = [window for window in windows for _ in range(ALERTS_PER_WINDOW)]
    with duckdb.connect() as connection:
        connection.register(
            "alerts",
            {
                "alert_id": np.array([f"{i:06d}" for i in range(size)]),
                "window_end": np.array([str(window.end) for window in repeated]),
                "split": np.array([window.split for window in repeated]),
                **columns,
            },
        )
        connection.register(
            "labels",
            {
                "alert_id": np.array([f"{i:06d}" for i in range(size)]),
                "is_suspicious": suspicious,
                "typology": np.where(suspicious, "Smurfing", ""),
            },
        )
        connection.execute(f"COPY (FROM alerts) TO '{paths.alerts}' (FORMAT parquet)")
        connection.execute(
            f"""COPY (SELECT alert_id, is_suspicious, nullif(typology, '') AS typology FROM labels)
            TO '{paths.alert_labels}' (FORMAT parquet)"""
        )
    return paths, run(paths)


def test_threshold_is_the_highest_that_reaches_the_recall():
    is_suspicious = np.array([True, True, False, True, True, False])
    scores = np.array([0.9, 0.7, 0.8, 0.4, 0.2, 0.1])
    assert threshold_for_recall(is_suspicious, scores, 0.75) == 0.4
    assert threshold_for_recall(is_suspicious, scores, 0.76) == 0.2
    assert threshold_for_recall(is_suspicious, scores, 1.0) == 0.2


def test_threshold_needs_a_suspicious_alert():
    with pytest.raises(ValueError, match="no suspicious alert"):
        threshold_for_recall(np.array([False]), np.array([0.5]), 0.95)


def test_budget_applies_to_each_window_and_ties_keep_the_input_order():
    windows = np.array(["a", "a", "a", "b", "b", "b"])
    scores = np.array([0.5, 0.9, 0.5, 0.1, 0.1, 0.1])
    selected = budget_selection(scores, windows, 2)
    assert selected.tolist() == [True, True, False, True, True, False]


def test_selection_metrics():
    is_suspicious = np.array([True, True, False, False])
    selected = np.array([True, False, True, True])
    assert selection_metrics(is_suspicious, selected, days=2) == {
        "alerts": 3,
        "alerts_per_day": 1.5,
        "recall": 0.5,
        "precision": 1 / 3,
    }
    assert selection_metrics(is_suspicious, ~np.ones(4, dtype=bool), days=2)["precision"] == 0


def test_model_features_exclude_artefacts_labels_and_identifiers():
    assert set(MODEL_FEATURES) == set(FEATURES) - set(SIMULATION_ARTEFACTS)
    forbidden = ("launder", "typolog", "suspicious", "account", "alert_id")
    assert not [name for name in MODEL_FEATURES if any(word in name for word in forbidden)]


def test_training_learns_the_signal_and_sets_the_threshold_on_validation(trained):
    _, metrics = trained
    for result in metrics.values():
        assert result["test"]["average_precision"] > 0.6
        assert result["validation"]["at_threshold"]["recall"] >= 0.95
    assert set(list(metrics["lightgbm"]["mean_absolute_shap"])[:2]) == {
        "cash_deposit_count",
        "active_days",
    }


def test_saved_files_match_the_model(trained):
    paths, metrics = trained
    model = RiskModel.load(paths.risk_model)
    assert model.features == MODEL_FEATURES
    assert model.threshold == metrics["lightgbm"]["threshold"]
    assert json.loads(paths.risk_metrics.read_text()) == metrics
    data = load_split(paths, "test")
    with duckdb.connect() as connection:
        written = dict(connection.execute(f"FROM '{paths.alert_scores}'").fetchall())
    assert len(written) == ALERTS_PER_WINDOW * 4
    scores = model.score(data.select(MODEL_FEATURES))
    assert [written[alert_id] for alert_id in data.alert_ids] == pytest.approx(scores)


def test_explanations_add_up_to_the_score(trained):
    paths, _ = trained
    model = RiskModel.load(paths.risk_model)
    rows = load_split(paths, "test").select(MODEL_FEATURES)[:50]
    log_odds = model.shap_values(rows).sum(axis=1)
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(model.score(rows))

    contributions = model.explain(rows[0], limit=len(MODEL_FEATURES))
    effects = [abs(contribution.effect) for contribution in contributions]
    assert effects == sorted(effects, reverse=True)
    values = {contribution.feature: contribution.value for contribution in contributions}
    assert values["min_hours_in_to_out"] is None
    assert values["active_days"] == pytest.approx(rows[0][MODEL_FEATURES.index("active_days")])
