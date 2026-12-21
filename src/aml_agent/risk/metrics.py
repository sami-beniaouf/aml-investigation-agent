"""Ranking and threshold metrics for rare positive alerts."""

import numpy as np
from sklearn.metrics import average_precision_score


def threshold_for_recall(is_suspicious: np.ndarray, scores: np.ndarray, recall: float) -> float:
    """Return the highest threshold that reaches the given recall.

    An alert is raised when its score is greater than or equal to the threshold.
    """
    positive_scores = np.sort(scores[is_suspicious])[::-1]
    if not len(positive_scores):
        raise ValueError("no suspicious alert to set a threshold")
    needed = int(np.ceil(recall * len(positive_scores) - 1e-9))
    return float(positive_scores[max(needed, 1) - 1])


def budget_selection(scores: np.ndarray, windows: np.ndarray, alerts_per_window: int) -> np.ndarray:
    """Select the highest scores of each window. Equal scores keep the input order."""
    selected = np.zeros(len(scores), dtype=bool)
    for window in np.unique(windows):
        rows = np.flatnonzero(windows == window)
        order = np.argsort(-scores[rows], kind="stable")
        selected[rows[order[:alerts_per_window]]] = True
    return selected


def selection_metrics(is_suspicious: np.ndarray, selected: np.ndarray, days: int) -> dict:
    """Describe the alerts raised by a selection."""
    found = int((is_suspicious & selected).sum())
    raised = int(selected.sum())
    return {
        "alerts": raised,
        "alerts_per_day": raised / days,
        "recall": found / int(is_suspicious.sum()),
        "precision": found / raised if raised else 0.0,
    }


def average_precision(is_suspicious: np.ndarray, scores: np.ndarray) -> float:
    """Return the average precision, which summarises the precision-recall curve."""
    return float(average_precision_score(is_suspicious, scores))
