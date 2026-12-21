# Alerts and features

`uv run python -m aml_agent.pipeline.alerts` builds the alert table from the curated layer in about
11 seconds. It requires the ingestion step.

| Output | Content |
|---|---|
| `data/features/alerts.parquet` | One row per alert candidate: keys, split and features |
| `data/features/alert_labels.parquet` | Label, typology and number of laundering transactions |

## Alert definition

An alert candidate is an account with at least one transaction, in either direction, during a
30-day window. The risk model scores every candidate; those above the threshold become alerts to
investigate. A candidate is suspicious if at least one laundering transaction touches the account
in the window, and it takes the typology of these transactions. No candidate has two typologies.

### Window size

The table compares window sizes over the whole period. The first two measures give, for accounts
with several laundering transactions, the mean share of them found in the best window. Slow
typologies are Structuring, Smurfing, Deposit-Send, Single_large and Cash_Withdrawal.

| Window | Twelve fast typologies | Five slow typologies | Candidates | Suspicious |
|---|---|---|---|---|
| 7 days | 69 % | 39 % | 5,210,906 | 0.22 % |
| 14 days | 80 % | 46 % | 4,287,688 | 0.24 % |
| **30 days** | **90 %** | **52 %** | **3,292,700** | **0.29 %** |
| 45 days | 94 % | 55 % | 2,716,282 | 0.34 % |
| 60 days | 95 % | 58 % | 2,356,318 | 0.38 % |
| 90 days | 97 % | 65 % | 1,881,417 | 0.46 % |

Thirty days captures 90 % of the activity of the fast typologies. Doubling the window adds five
points and delays detection. The slow typologies are not contained by any practical window, so
investigations use the account history before the window.

## Chronological split

Windows are consecutive and aligned on the last day of the data. The first 51 days serve only as
history, which gives every alert a complete lookback period of 50 days.

| Split | Period | Windows | Candidates | Suspicious | Rate |
|---|---|---|---|---|---|
| Train | 2022-11-27 to 2023-04-25 | 5 | 1,524,282 | 4,417 | 0.290 % |
| Validation | 2023-04-26 to 2023-06-24 | 2 | 620,551 | 1,722 | 0.277 % |
| Test | 2023-06-25 to 2023-08-23 | 2 | 617,555 | 1,899 | 0.308 % |

## Suspicious alerts per typology

| Typology | Train | Validation | Test | Test accounts | Alerts with a single laundering transaction |
|---|---|---|---|---|---|
| Structuring | 969 | 321 | 436 | 427 | 89 % |
| Deposit-Send | 631 | 253 | 268 | 251 | 72 % |
| Layered_Fan_In | 365 | 89 | 134 | 131 | 46 % |
| Layered_Fan_Out | 326 | 86 | 133 | 117 | 70 % |
| Cycle | 241 | 104 | 58 | 50 | 18 % |
| Behavioural_Change_1 | 197 | 101 | 90 | 90 | 87 % |
| Behavioural_Change_2 | 185 | 93 | 99 | 98 | 84 % |
| Single_large | 207 | 75 | 70 | 64 | 89 % |
| Fan_In | 177 | 110 | 64 | 64 | 88 % |
| Gather-Scatter | 175 | 44 | 113 | 109 | 87 % |
| Cash_Withdrawal | 178 | 76 | 76 | 68 | 1 % |
| Stacked Bipartite | 123 | 80 | 113 | 108 | 17 % |
| Scatter-Gather | 177 | 60 | 68 | 57 | 41 % |
| Bipartite | 214 | 56 | 28 | 26 | 25 % |
| Smurfing | 140 | 58 | 54 | 48 | 2 % |
| Fan_Out | 81 | 86 | 81 | 80 | 88 % |
| Over-Invoicing | 31 | 30 | 14 | 14 | 77 % |

## Features

Features describe the window and compare it with the lookback period. They use no transaction after
the end of the window, no label and no account number. High-risk locations are those named by the
authors of the dataset: Mexico, Turkey, Morocco and the UAE.

| Feature | Definition |
|---|---|
| `transaction_count` | Transactions in the window |
| `incoming_count` | Incoming transactions |
| `outgoing_count` | Outgoing transactions |
| `active_days` | Days with at least one transaction |
| `max_daily_count` | Highest number of transactions in one day |
| `incoming_amount` | Total incoming amount |
| `outgoing_amount` | Total outgoing amount |
| `net_flow_ratio` | Incoming minus outgoing amount, divided by their sum |
| `mean_amount` | Mean transaction amount |
| `max_amount` | Largest transaction amount |
| `min_amount` | Smallest transaction amount |
| `amount_variation` | Standard deviation of amounts divided by their mean |
| `below_10000_share` | Share of transactions between 9,000 and 9,999.99 |
| `sender_count` | Distinct accounts sending money to the account |
| `receiver_count` | Distinct accounts receiving money from the account |
| `top_counterparty_share` | Share of the total amount exchanged with the main counterparty |
| `max_counterparty_count` | Highest number of transactions with one counterparty |
| `cash_deposit_count` | Cash deposit transactions |
| `cash_withdrawal_count` | Cash withdrawal transactions |
| `cash_amount_share` | Share of the total amount moved in cash |
| `cross_border_count` | Cross-border transactions |
| `cross_border_share` | Share of cross-border transactions |
| `currency_mismatch_share` | Share of transactions with different sent and received currencies |
| `high_risk_location_count` | Transactions involving a high-risk location |
| `counterparty_location_count` | Distinct locations of the counterparties |
| `pass_through_count` | Outgoing transactions forwarding most of an amount received recently |
| `min_hours_in_to_out` | Shortest delay between an incoming and the next outgoing transaction |
| `previous_count` | Transactions in the lookback period, scaled to the window length |
| `previous_amount` | Amount in the lookback period, scaled to the window length |
| `count_change` | Transaction count compared with the lookback period |
| `amount_change` | Total amount compared with the lookback period |
| `max_amount_change` | Largest amount compared with the largest amount of the lookback period |
| `new_counterparty_share` | Share of counterparties absent from the lookback period |
| `new_location_count` | Counterparty locations absent from the lookback period |
| `max_sender_fan_out` | Highest number of receivers among the accounts sending money |
| `max_receiver_fan_in` | Highest number of senders among the accounts receiving money |

The test suite compares every feature with an independent computation in plain Python on random
transactions. On the training split, the best single feature reaches a ROC AUC of 0.88, so no
feature reveals the label by itself. `max_sender_fan_out` and `max_receiver_fan_in` reveal it when combined with
others, because of the way SAML-D is simulated. The risk model excludes them, as explained in the
[model card](model-card.md#two-features-excluded-as-simulation-artefacts).

## Limitations

- **Peripheral accounts.** 65 % of suspicious alerts contain a single laundering transaction. In a
  fan-in, for example, each paying account is labelled suspicious for one payment. These alerts
  carry little evidence, which makes them harder to investigate.
- **Repeated accounts.** 276 of the 1,802 suspicious accounts of the test period (15 %) are also
  suspicious in an earlier split, mainly through slow typologies. Account numbers are not
  features, but the behaviour of these accounts may be familiar to the model.
- **Schemes across windows.** A scheme that spans the end of a window is divided into two alerts.
- **Rare typologies.** Over-Invoicing has 14 test alerts and Bipartite 28. Their results are
  indicative only.
