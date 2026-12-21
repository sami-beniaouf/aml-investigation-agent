"""Alert windows and chronological split.

Windows are consecutive, do not overlap, and are aligned on the last day of the data. The days
before the first window only serve as history, so every alert has a complete lookback period.
"""

from dataclasses import dataclass
from datetime import date, timedelta

LAST_DAY = date(2023, 8, 23)
WINDOW_DAYS = 30
LOOKBACK_DAYS = 50
SPLITS = ("train",) * 5 + ("validation",) * 2 + ("test",) * 2


@dataclass(frozen=True)
class AlertWindow:
    """One alert period, with both days included."""

    index: int
    start: date
    end: date
    split: str


def alert_windows() -> list[AlertWindow]:
    windows = []
    for index, split in enumerate(SPLITS):
        end = LAST_DAY - timedelta(days=WINDOW_DAYS * (len(SPLITS) - 1 - index))
        windows.append(AlertWindow(index, end - timedelta(days=WINDOW_DAYS - 1), end, split))
    return windows
