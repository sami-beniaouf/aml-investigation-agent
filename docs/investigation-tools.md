# Investigation tools

The agent investigates an alert with five read-only tools. They are plain Python functions
(`src/aml_agent/tools/investigation.py`), exposed by an MCP server built with the official Python SDK
(version 2.4). The agent only reaches them through an MCP client.

| Tool | Answer |
|---|---|
| `explain_risk_score` | Account, window, risk score and the features that weigh most in it |
| `get_account_profile` | Activity in the window compared with the 50 days before it |
| `get_transactions` | Transactions of an account, with filters and at most 50 rows |
| `get_counterparties` | Accounts at one or two hops, with amounts and whether they are new |
| `detect_patterns` | Known laundering patterns around the account |

```
uv run python -m aml_agent.tools.server
```

The server communicates over standard input and output, and is normally started by its client. It
requires the database, the alert table and the trained risk model.

## Guarantees

- **No label.** The tools read the database, which holds no label, the alert features and the risk
  model. A test builds the same data twice with every label inverted, deletes the label files, and
  checks that all answers are identical.
- **No future information.** Every tool takes the alert identifier, and no transaction booked after
  the end of the alert window is returned, including for other accounts.
- **Bounded answers.** Lists are limited and give the total count, so the agent knows when it only
  sees a part.
- **Usable errors.** An unknown alert, an inactive account or an invalid argument returns a message
  that lets the agent correct its call.

## Pattern detectors

Most suspicious accounts are only one participant of a scheme, with a single laundering transaction.
The evidence is then found at the counterparty. `detect_patterns` therefore examines the account and
up to 20 of its new counterparties, and keeps the patterns that include a transaction of the account.

| Pattern | Rule |
|---|---|
| `fan_in`, `fan_out` | At least 3 new senders or receivers within 14 days |
| `structuring` | Amounts within 15 % of each other, each under 10,000, from at least 4 new senders, for a total of at least 10,000 |
| `repeated_cash_deposits`, `repeated_cash_withdrawals` | At least 4 cash transactions between the same two accounts |
| `rapid_movement` | 85 % to 105 % of a received amount sent on within 72 hours, with a new account on one side |
| `cycle` | Successive transfers that return to their first account |
| `transfer_chain` | At least 3 successive transfers, each sending on 80 % to 100 % of the previous one within 8 days |
| `unusually_large` | At least 50,000 and 5 times the previous maximum |
| `new_high_risk_location` | A high-risk location absent from the 50 days before the window |

An account is new when it has no transaction with the examined account in the 50 days before the
window. The rules were set on the training period.

### Measured results

`scripts/measure_detectors.py` runs the detectors on validation alerts above the threshold of the
risk model.

| Alerts | Sample | With a finding | Most frequent patterns |
|---|---|---|---|
| Structuring | 30 | 100 % | structuring 100 %, fan_in 100 % |
| Smurfing | 30 | 100 % | repeated_cash_deposits 100 % |
| Cash_Withdrawal | 30 | 100 % | repeated_cash_withdrawals 100 % |
| Over-Invoicing | 28 | 100 % | unusually_large 100 % |
| Cycle | 30 | 100 % | rapid_movement 97 %, cycle 57 %, transfer_chain 43 % |
| Scatter-Gather | 30 | 100 % | fan_out 83 %, fan_in 70 % |
| Bipartite | 30 | 100 % | fan_out 97 % |
| Behavioural_Change_1 | 30 | 100 % | fan_out 97 % |
| Fan_In | 30 | 97 % | fan_in 93 % |
| Fan_Out | 30 | 97 % | fan_out 97 % |
| Behavioural_Change_2 | 30 | 93 % | fan_out 77 %, new_high_risk_location 67 % |
| Gather-Scatter | 30 | 90 % | fan_in 57 %, fan_out 53 % |
| Deposit-Send | 30 | 83 % | rapid_movement 73 % |
| Stacked Bipartite | 30 | 83 % | fan_out 60 %, fan_in 33 % |
| Single_large | 30 | 80 % | unusually_large 63 % |
| Layered_Fan_Out | 30 | 73 % | fan_out 60 % |
| Layered_Fan_In | 30 | 67 % | fan_in 60 % |
| **False positives of the risk model** | **300** | **60 %** | fan_out 40 %, rapid_movement 17 % |

A call takes 0.24 seconds at the median and 0.91 seconds at most, with four calls in parallel.

## Limitations

- **A finding does not settle an alert.** Something is reported for 60 % of the false positives, so
  the agent has to weigh the evidence. `fan_out` is the least specific pattern.
- **Typologies that look alike.** Several typologies produce the same fan-out, and the detectors do
  not separate them.
- **Simulated data.** New counterparties are rare for the legitimate accounts of SAML-D, as noted in
  the [model card](model-card.md#limitations). The detectors would report more false patterns on real
  data.
- **Structuring.** Amounts just under the reporting threshold are not more frequent among the
  laundering transactions of SAML-D. The rule therefore looks for similar amounts instead.
- **Small samples.** With 30 alerts per typology, the shares are accurate to about 10 to 20 points.
