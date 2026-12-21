"""Model inputs read from the alert table."""

from dataclasses import dataclass

import duckdb
import numpy as np

from aml_agent.config import DataPaths
from aml_agent.pipeline.features import FEATURES
from aml_agent.pipeline.windows import WINDOW_DAYS

# In SAML-D, legitimate accounts with several counterparties almost never pay each other, while
# laundering transactions often link two such accounts. These features detect that property of the
# simulator rather than a behaviour, so the risk model does not use them.
SIMULATION_ARTEFACTS = ("max_sender_fan_out", "max_receiver_fan_in")

MODEL_FEATURES = tuple(name for name in FEATURES if name not in SIMULATION_ARTEFACTS)


@dataclass(frozen=True)
class AlertDataset:
    """Alerts of one split, ordered by window then identifier."""

    alert_ids: np.ndarray
    windows: np.ndarray
    features: np.ndarray
    is_suspicious: np.ndarray
    typologies: np.ndarray

    @property
    def days(self) -> int:
        """Number of days covered by the windows."""
        return WINDOW_DAYS * len(np.unique(self.windows))

    def select(self, columns: tuple[str, ...]) -> np.ndarray:
        """Return the feature matrix restricted to some columns."""
        names = list(FEATURES)
        return self.features[:, [names.index(column) for column in columns]]


def load_split(paths: DataPaths, split: str) -> AlertDataset:
    """Load every feature and the label of the alerts of one split."""
    columns = ", ".join(f"{name}::FLOAT AS {name}" for name in FEATURES)
    with duckdb.connect() as connection:
        data = connection.execute(
            f"""SELECT alert_id, window_end, is_suspicious, coalesce(typology, '') AS typology,
                {columns}
            FROM read_parquet($alerts) AS alerts
            JOIN read_parquet($labels) AS labels USING (alert_id)
            WHERE split = $split ORDER BY window_end, alert_id""",
            {"alerts": str(paths.alerts), "labels": str(paths.alert_labels), "split": split},
        ).fetchnumpy()
    features = np.empty((len(data["alert_id"]), len(FEATURES)), dtype=np.float32)
    for position, name in enumerate(FEATURES):
        features[:, position] = np.ma.filled(data[name], np.nan)
    return AlertDataset(
        alert_ids=np.asarray(data["alert_id"]),
        windows=np.asarray(data["window_end"]),
        features=features,
        is_suspicious=np.asarray(data["is_suspicious"], dtype=bool),
        typologies=np.asarray(data["typology"]),
    )
