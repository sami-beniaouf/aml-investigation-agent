"""Risk models: a logistic regression baseline and gradient-boosted trees."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from aml_agent.risk.dataset import AlertDataset

PARAMETERS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 200,
    "lambda_l2": 10,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    "verbose": -1,
}
MAX_ROUNDS = 2_000
PATIENCE = 100


@dataclass(frozen=True)
class Contribution:
    """Effect of one feature on a score, in log-odds."""

    feature: str
    value: float | None
    effect: float


@dataclass(frozen=True)
class RiskModel:
    """Trained trees with their input columns and alert threshold."""

    booster: lgb.Booster
    features: tuple[str, ...]
    threshold: float

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return a ranking score between 0 and 1. It is not a calibrated probability."""
        return self.booster.predict(features)

    def shap_values(self, features: np.ndarray) -> np.ndarray:
        """Return exact TreeSHAP values in log-odds. The last column is the base value."""
        return self.booster.predict(features, pred_contrib=True)

    def explain(self, row: np.ndarray, limit: int = 5) -> list[Contribution]:
        """Return the features with the largest effect on the score of one alert."""
        effects = self.shap_values(row.reshape(1, -1))[0, :-1]
        order = np.argsort(-np.abs(effects), kind="stable")[:limit]
        return [
            Contribution(
                feature=self.features[i],
                value=None if np.isnan(row[i]) else float(row[i]),
                effect=float(effects[i]),
            )
            for i in order
        ]

    def save(self, path: Path) -> None:
        """Write the trees, the feature order and the threshold to one JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {
            "threshold": self.threshold,
            "features": self.features,
            "trees": self.booster.model_to_string(),
        }
        path.write_text(json.dumps(content), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RiskModel":
        content = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            booster=lgb.Booster(model_str=content["trees"]),
            features=tuple(content["features"]),
            threshold=content["threshold"],
        )


def _signed_log(features: np.ndarray) -> np.ndarray:
    """Compress large amounts. Undefined values become -1, outside the range of most features."""
    filled = np.nan_to_num(features, nan=-1.0)
    return np.sign(filled) * np.log1p(np.abs(filled))


def train_baseline(train: AlertDataset, features: Sequence[str]) -> Pipeline:
    """Fit a logistic regression on log-scaled, standardised features."""
    model = make_pipeline(
        FunctionTransformer(_signed_log), StandardScaler(), LogisticRegression(max_iter=1_000)
    )
    return model.fit(train.select(tuple(features)), train.is_suspicious)


def train_trees(train: AlertDataset, features: Sequence[str]) -> lgb.Booster:
    """Fit gradient-boosted trees.

    The number of trees is chosen on the last training window, then the model is fitted again on
    the whole training split. The validation split is left untouched for the threshold.
    """
    columns = tuple(features)
    matrix, labels = train.select(columns), train.is_suspicious
    recent = train.windows == train.windows.max()

    def dataset(rows: np.ndarray, reference: lgb.Dataset | None = None) -> lgb.Dataset:
        return lgb.Dataset(
            matrix[rows], labels[rows], feature_name=list(columns), reference=reference
        )

    earlier = dataset(~recent)
    selection = lgb.train(
        PARAMETERS,
        earlier,
        MAX_ROUNDS,
        valid_sets=[dataset(recent, earlier)],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    everything = np.ones(len(labels), dtype=bool)
    return lgb.train(PARAMETERS, dataset(everything), selection.best_iteration)
