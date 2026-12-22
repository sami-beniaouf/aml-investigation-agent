"""Measure how often the pattern detectors report something on validation alerts.

Alerts are sampled among those above the threshold of the risk model, for each typology and for
the false positives. Labels are only used here to group the results.

Usage: uv run python scripts/measure_detectors.py [--per-typology N] [--false-positives N]
"""

import argparse
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import duckdb

from aml_agent.config import DataPaths
from aml_agent.tools.investigation import detect_patterns
from aml_agent.tools.source import DataSource

FALSE_POSITIVE = "False positives"
WORKERS = 4


def sample(paths: DataPaths, threshold: float, per_typology: int, false_positives: int) -> list:
    """Return alert identifiers with their group, in a reproducible pseudo-random order."""
    with duckdb.connect() as connection:
        return connection.execute(
            """SELECT alert_id, coalesce(typology, $false_positive) FROM (
                SELECT alert_id, typology,
                    row_number() OVER (PARTITION BY typology ORDER BY md5(alert_id)) AS position
                FROM read_parquet($alerts) AS alerts
                JOIN read_parquet($labels) AS labels USING (alert_id)
                JOIN read_parquet($scores) AS scores USING (alert_id)
                WHERE split = 'validation' AND risk_score >= $threshold
            ) WHERE position <= if(typology IS NULL, $false_positives, $per_typology)
            ORDER BY alert_id""",
            {
                "alerts": str(paths.alerts),
                "labels": str(paths.alert_labels),
                "scores": str(paths.alert_scores),
                "threshold": threshold,
                "false_positive": FALSE_POSITIVE,
                "false_positives": false_positives,
                "per_typology": per_typology,
            },
        ).fetchall()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-typology", type=int, default=30)
    parser.add_argument("--false-positives", type=int, default=300)
    args = parser.parse_args()
    paths = DataPaths.from_environment()

    with DataSource(paths) as source:

        def scan(alert_id: str) -> tuple[set[str], float]:
            start = time.perf_counter()
            findings = detect_patterns(source, alert_id).findings
            return {finding.pattern for finding in findings}, time.perf_counter() - start

        alerts = sample(paths, source.model.threshold, args.per_typology, args.false_positives)
        with ThreadPoolExecutor(WORKERS) as executor:
            results = list(executor.map(scan, [alert_id for alert_id, _ in alerts]))

    groups = defaultdict(list)
    for (_, group), (found, _) in zip(alerts, results, strict=True):
        groups[group].append(found)
    print("| Alerts | Sample | With a finding | Most frequent patterns |\n|---|---|---|---|")
    for group, found in sorted(groups.items(), key=lambda item: item[0] == FALSE_POSITIVE):
        counts = Counter(pattern for patterns in found for pattern in patterns)
        frequent = ", ".join(
            f"{pattern} {count / len(found):.0%}" for pattern, count in counts.most_common(3)
        )
        print(f"| {group} | {len(found)} | {sum(map(bool, found)) / len(found):.0%} | {frequent} |")
    seconds = [duration for _, duration in results]
    print(f"\nmedian {statistics.median(seconds):.2f} s, maximum {max(seconds):.2f} s per alert")


if __name__ == "__main__":
    main()
