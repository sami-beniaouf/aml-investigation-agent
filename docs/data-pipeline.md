# Data pipeline

`uv run python -m aml_agent.pipeline.ingest` rebuilds the curated layer and the database from
`data/raw/SAML-D.csv`. The build takes 8 to 16 seconds on the development machine.

| Output | Content |
|---|---|
| `data/curated/transactions.parquet` | 9,504,852 transactions without labels |
| `data/curated/labels.parquet` | Label and typology per `transaction_id` |
| `data/aml.duckdb` | Table `transactions`, identical to the Parquet file |

The `AML_DATA_DIR` environment variable changes the data directory.

## Design

- **Stable identifiers.** `transaction_id` numbers the transactions from 1 after sorting by date,
  time, sender, receiver, amount and source row. Reports cite these identifiers, and they do not
  change when the database is rebuilt.
- **Labels kept apart.** The database read by the investigation tools holds no label column. Labels
  exist only in their own Parquet file, used for training and evaluation.
- **Amounts rounded to cents.** The raw file holds 1,071 amounts with more than two decimals, all
  of them on laundering transactions (11 % of the class). The number of decimals would reveal the
  label, so amounts are stored as `DECIMAL(18,2)`.
- **Safe rebuild.** Outputs are written to temporary files and replace the previous build only
  after every quality check passes.

## Quality checks

The build stops if a check fails: column names and types, missing values, unique and contiguous
identifiers in chronological order, positive amounts, dates between 2022-10-07 and 2023-08-23,
distinct sender and receiver, no duplicate transaction, exactly one label per transaction, and
agreement between label and typology. Values that cannot be converted to the expected type also
stop the build.

The test suite applies the checks to small synthetic files, and to the full build when it is
present locally.

## Observations

The exploration notebook, `notebooks/01_data_exploration.ipynb`, documents the data. Its main
observations are:

- Twelve typologies complete within 20 days for at least 90 % of the accounts with several
  laundering transactions. Structuring, Smurfing, Deposit-Send, Single_large and Cash_Withdrawal
  extend over several months.
- Median amounts are of the same order in all 13 payment currencies, so amounts are compared
  without conversion.
- No payment type or destination has a laundering rate above 1 %.
