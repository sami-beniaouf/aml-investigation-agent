# Risk model card

The risk model ranks alert candidates, so that the investigation agent and the analysts work on the
most suspicious ones first. It does not decide whether an account launders money.

`uv run python -m aml_agent.risk.train` trains, evaluates and saves the model in about three
minutes. It requires the alert table.

| Output | Content |
|---|---|
| `data/models/risk_model.json` | Trees, feature order and alert threshold |
| `data/models/risk_metrics.json` | Every metric reported here |
| `data/features/alert_scores.parquet` | Scores of the validation and test alerts |

## Method

- **Unit:** one account over a 30-day window, described by 34 features
  ([definitions](alerts-and-features.md#features)). Labels and account numbers are not features.
- **Baseline:** logistic regression on log-scaled, standardised features.
- **Model:** LightGBM, 1,394 trees of 15 leaves. The number of trees is chosen on the last training
  window, then the model is fitted on the whole training split.
- **Threshold:** the highest score that reaches 95 % recall on validation, applied unchanged to
  test.
- **Selection:** features and parameters were chosen on the training and validation splits. The
  test split was evaluated once the configuration was fixed.

## Results on the test split

The test split covers 60 days, with 617,555 candidates of which 1,899 are suspicious (0.31 %).

| Model | Average precision | Recall at threshold | Precision | Alerts per day |
|---|---|---|---|---|
| Logistic regression | 0.341 | 95.8 % | 3.7 % | 823 |
| **LightGBM** | **0.640** | **94.7 %** | **10.4 %** | **289** |
| LightGBM with the two excluded features | 0.938 | 95.6 % | 35.2 % | 86 |

On validation, LightGBM reaches an average precision of 0.629, with 95.0 % recall, 9.5 % precision
and 286 alerts per day. The threshold therefore carries over to later months, slightly below the
target of 95 %.

With a fixed number of alerts per day, taken from the highest scores of each window:

| Daily budget | Recall | Precision |
|---|---|---|
| 20 | 48.5 % | 76.7 % |
| 50 | 67.6 % | 42.8 % |
| 100 | 78.0 % | 24.7 % |
| 200 | 89.6 % | 14.2 % |

Finding the last suspicious alerts is expensive: moving from 78 % to 95 % recall almost triples the
number of alerts.

### Recall per typology

| Typology | Test alerts | Recall at threshold | Recall at 100 alerts per day |
|---|---|---|---|
| Structuring | 436 | 95 % | 81 % |
| Deposit-Send | 268 | 96 % | 85 % |
| Layered_Fan_In | 134 | 99 % | 91 % |
| Layered_Fan_Out | 133 | 94 % | 77 % |
| Gather-Scatter | 113 | 96 % | 76 % |
| Stacked Bipartite | 113 | 96 % | 88 % |
| Behavioural_Change_2 | 99 | 100 % | 36 % |
| Behavioural_Change_1 | 90 | 70 % | 23 % |
| Fan_Out | 81 | 95 % | 81 % |
| Cash_Withdrawal | 76 | 91 % | 84 % |
| Single_large | 70 | 91 % | 83 % |
| Scatter-Gather | 68 | 99 % | 79 % |
| Fan_In | 64 | 98 % | 84 % |
| Cycle | 58 | 95 % | 90 % |
| Smurfing | 54 | 98 % | 94 % |
| Bipartite | 28 | 93 % | 86 % |
| Over-Invoicing | 14 | 100 % | 100 % |

The two behavioural changes are the weak point. Results on Bipartite and Over-Invoicing rest on
too few alerts to be conclusive.

## Two features excluded as simulation artefacts

A first model reached an average precision of 0.93 on validation and found 80 % of the suspicious
alerts with 99.9 % precision. Such a result is not credible, so its cause was investigated.

Two features carried it: `max_sender_fan_out` and `max_receiver_fan_in`, which describe how
connected the counterparties are. In SAML-D, legitimate accounts form separate star-shaped groups:
an account with several counterparties almost never pays another one. Laundering transactions are
added across these groups. In the last training window, 2 of 895,664 legitimate transactions
connect a sender with several receivers to a receiver with several senders, against 534 of 945
laundering transactions.

This is not a label leak, since the features only use past transactions. It is a shortcut created
by the simulator: in a real bank, well-connected accounts pay each other every day. The two features
are excluded from the model, and the result obtained with them is reported for comparison only.

## Explanations

Each score is decomposed into exact TreeSHAP values, computed by LightGBM. They add up to the score
in log-odds. The features with the largest mean absolute effect on the 6,000 highest-ranked test
alerts (100 per day) are:

| Feature | Mean absolute effect |
|---|---|
| `new_counterparty_share` | 2.95 |
| `top_counterparty_share` | 2.91 |
| `amount_variation` | 0.57 |
| `active_days` | 0.51 |
| `previous_count` | 0.49 |
| `max_counterparty_count` | 0.39 |

The model mainly looks for accounts that deal with new and varied counterparties. An explanation
describes the reasoning of the model, not the cause of a behaviour.

## Limitations

- **Synthetic data.** These results do not predict performance in a real bank.
- **Remaining artefacts.** Most legitimate accounts of SAML-D have a single, stable counterparty.
  The two main features, `new_counterparty_share` and `top_counterparty_share`, benefit from this
  simplicity, so the remaining results are probably optimistic too.
- **Peripheral accounts.** 1,282 of the 1,899 suspicious test alerts contain a single laundering
  transaction. Recall is 93 % for them, against 98 % for the others.
- **Repeated accounts.** 320 suspicious test alerts concern accounts already suspicious in an earlier
  split. Recall is 96 % for them and 94 % for the other accounts, so the result does not depend on
  recognising known accounts.
- **Score.** The score is meant for ranking. It has not been calibrated as a probability.
- **Validation reuse.** The decision to exclude the two features was taken after looking at the
  validation split, which also sets the threshold.
