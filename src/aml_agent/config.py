"""Locations of the local data files."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataPaths:
    """Data layers under one root directory: raw, curated, features and models."""

    root: Path

    @classmethod
    def from_environment(cls) -> "DataPaths":
        return cls(Path(os.environ.get("AML_DATA_DIR", PROJECT_ROOT / "data")))

    @property
    def raw_csv(self) -> Path:
        return self.root / "raw" / "SAML-D.csv"

    @property
    def transactions(self) -> Path:
        return self.root / "curated" / "transactions.parquet"

    @property
    def labels(self) -> Path:
        return self.root / "curated" / "labels.parquet"

    @property
    def alerts(self) -> Path:
        return self.root / "features" / "alerts.parquet"

    @property
    def alert_labels(self) -> Path:
        return self.root / "features" / "alert_labels.parquet"

    @property
    def alert_scores(self) -> Path:
        return self.root / "features" / "alert_scores.parquet"

    @property
    def risk_model(self) -> Path:
        return self.root / "models" / "risk_model.json"

    @property
    def risk_metrics(self) -> Path:
        return self.root / "models" / "risk_metrics.json"

    @property
    def database(self) -> Path:
        return self.root / "aml.duckdb"
