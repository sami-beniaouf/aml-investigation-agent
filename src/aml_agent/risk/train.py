"""Train the risk model, set its threshold and evaluate it on the test split.

Usage: uv run python -m aml_agent.risk.train

Writes the model, its metrics and the scores of the validation and test alerts.
"""

import json
import logging
import os
import time

import duckdb
import numpy as np

from aml_agent.config import DataPaths
from aml_agent.pipeline.features import FEATURES
from aml_agent.pipeline.windows import WINDOW_DAYS
from aml_agent.risk.dataset import MODEL_FEATURES, AlertDataset, load_split
from aml_agent.risk.metrics import (
    average_precision,
    budget_selection,
    selection_metrics,
    threshold_for_recall,
)
from aml_agent.risk.model import RiskModel, train_baseline, train_trees

logger = logging.getLogger(__name__)

TARGET_RECALL = 0.95
DAILY_BUDGETS = (20, 50, 100, 200)
TYPOLOGY_BUDGET = 100


def evaluate(data: AlertDataset, scores: np.ndarray, threshold: float) -> dict:
    """Return the metrics of one model on one split."""

    def within_budget(alerts_per_day: int) -> np.ndarray:
        return budget_selection(scores, data.windows, alerts_per_day * WINDOW_DAYS)

    above, budget = scores >= threshold, within_budget(TYPOLOGY_BUDGET)
    names = sorted(set(data.typologies[data.is_suspicious]))
    return {
        "average_precision": average_precision(data.is_suspicious, scores),
        "at_threshold": selection_metrics(data.is_suspicious, above, data.days),
        "at_daily_budget": {
            str(limit): selection_metrics(data.is_suspicious, within_budget(limit), data.days)
            for limit in DAILY_BUDGETS
        },
        "per_typology": {
            name: {
                "alerts": int((data.typologies == name).sum()),
                "recall_at_threshold": float(above[data.typologies == name].mean()),
                f"recall_at_{TYPOLOGY_BUDGET}_per_day": float(
                    budget[data.typologies == name].mean()
                ),
            }
            for name in names
        },
    }


def write_scores(paths: DataPaths, scored: list[tuple[AlertDataset, np.ndarray]]) -> None:
    """Write one row per scored alert."""
    alert_ids = np.concatenate([data.alert_ids for data, _ in scored]).astype(str)
    scores = np.concatenate([values for _, values in scored])
    staged = paths.alert_scores.with_name(paths.alert_scores.name + ".tmp")
    with duckdb.connect() as connection:
        connection.execute("CREATE TEMP TABLE result (alert_id VARCHAR, risk_score DOUBLE)")
        connection.register("rows", {"alert_id": alert_ids, "risk_score": scores})
        connection.execute("INSERT INTO result SELECT alert_id, risk_score FROM rows")
        connection.execute(
            f"COPY (FROM result ORDER BY alert_id) TO '{staged}' (FORMAT parquet, COMPRESSION zstd)"
        )
    os.replace(staged, paths.alert_scores)


def run(paths: DataPaths) -> dict:
    """Train and evaluate every model, and keep the trees without simulation artefacts."""
    train = load_split(paths, "train")
    baseline = train_baseline(train, MODEL_FEATURES)
    trees = train_trees(train, MODEL_FEATURES)
    artefact_trees = train_trees(train, tuple(FEATURES))
    del train

    splits = {name: load_split(paths, name) for name in ("validation", "test")}
    scorers = {
        "logistic_regression": lambda d: baseline.predict_proba(d.select(MODEL_FEATURES))[:, 1],
        "lightgbm": lambda d: trees.predict(d.select(MODEL_FEATURES)),
        "lightgbm_with_artefacts": lambda d: artefact_trees.predict(d.select(tuple(FEATURES))),
    }
    metrics, kept = {}, {}
    for name, scorer in scorers.items():
        scores = {split: scorer(data) for split, data in splits.items()}
        threshold = threshold_for_recall(
            splits["validation"].is_suspicious, scores["validation"], TARGET_RECALL
        )
        metrics[name] = {"threshold": threshold} | {
            split: evaluate(data, scores[split], threshold) for split, data in splits.items()
        }
        kept[name] = scores

    model = RiskModel(trees, MODEL_FEATURES, metrics["lightgbm"]["threshold"])
    model.save(paths.risk_model)
    write_scores(paths, [(data, kept["lightgbm"][split]) for split, data in splits.items()])

    test = splits["test"]
    budget = budget_selection(kept["lightgbm"]["test"], test.windows, TYPOLOGY_BUDGET * WINDOW_DAYS)
    effects = np.abs(model.shap_values(test.select(MODEL_FEATURES)[budget])[:, :-1]).mean(axis=0)
    metrics["lightgbm"]["trees"] = trees.num_trees()
    metrics["lightgbm"]["mean_absolute_shap"] = {
        MODEL_FEATURES[i]: float(effects[i]) for i in np.argsort(-effects)
    }
    paths.risk_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    for name, result in run(DataPaths.from_environment()).items():
        for split in ("validation", "test"):
            values, chosen = result[split], result[split]["at_threshold"]
            logger.info(
                "%s, %s: AP %.3f, recall %.1f %%, precision %.1f %%, %.0f alerts/day",
                name,
                split,
                values["average_precision"],
                100 * chosen["recall"],
                100 * chosen["precision"],
                chosen["alerts_per_day"],
            )
    logger.info("completed in %.1f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
