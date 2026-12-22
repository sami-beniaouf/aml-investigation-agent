# aml-investigation-agent

LLM agent that investigates AML transaction alerts, backed by an ML risk score and human review.

## Overview

Banks generate large volumes of transaction-monitoring alerts, most of them false positives. Each
alert requires an analyst to investigate and write a report. This project prepares that work:
a machine-learning model ranks alerts by risk, an LLM agent investigates the high-risk ones with
dedicated tools and drafts a report citing the transactions involved, and an analyst makes the
final decision.

```
Transactions -> data pipeline -> ML risk score -> LLM agent (investigation + report) -> human review
```

## Data

The project uses synthetic, labelled transaction datasets. No real personal or banking data is
involved. Results measure behaviour on synthetic data and do not establish performance on real
bank data.

The main dataset is [SAML-D](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml)
by Berkan Oztas, licensed under CC BY-NC-SA 4.0. Licence terms and citation are recorded in
[docs/data-licence.md](docs/data-licence.md).

## Repository layout

| Path | Content |
|---|---|
| `src/aml_agent/` | Package: pipeline, risk model, agent, tools |
| `notebooks/` | Data exploration |
| `tests/` | Unit tests |
| `docs/` | Architecture decisions and evaluation results |
| `scripts/` | Benchmark and measurement utilities |
| `data/` | Local datasets (not versioned) |

## Configuration

Copy `.env.example` to `.env` and fill in the values. The `.env` file is never committed.

## Data pipeline

Download SAML-D from Kaggle, place `SAML-D.csv` in `data/raw/`, then build the database and the
alerts:

```
uv run python -m aml_agent.pipeline.ingest
uv run python -m aml_agent.pipeline.alerts
```

The design and the quality checks are described in [docs/data-pipeline.md](docs/data-pipeline.md).
The alert definition, the chronological split and the features are described in
[docs/alerts-and-features.md](docs/alerts-and-features.md).
The exploration notebook opens with `uv run --group notebook jupyter lab notebooks`.

## Risk model

```
uv run python -m aml_agent.risk.train
```

A LightGBM model ranks the alert candidates. On the test period, it finds 94.7 % of the suspicious
ones with 289 alerts per day, against 823 for a logistic regression. The method, the results and the
exclusion of two features that exploit the simulator are described in the
[model card](docs/model-card.md).

## Investigation tools

Five read-only tools give the agent the risk score explanation, the account profile, the
transactions, the counterparties up to two hops and the known laundering patterns. An MCP server
exposes them:

```
uv run python -m aml_agent.tools.server
```

The tools never read a label or a transaction booked after the alert window. Their guarantees and the
measured results of the pattern detectors are described in
[docs/investigation-tools.md](docs/investigation-tools.md).

## Local model

The agent runs on a local open-weight model. The candidates, Qwen4 35B served by
[llama.cpp](https://github.com/ggml-org/llama.cpp) and `qwen3.5:9b` served by
[Ollama](https://ollama.com), are compared in [docs/local-model.md](docs/local-model.md).

## Development

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and pinned in `uv.lock`.

```
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
```

Continuous integration runs the same checks on Python 3.11 and 3.13.
