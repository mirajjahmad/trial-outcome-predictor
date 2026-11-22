# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + isotonic | 11627 | 0.673 | 0.1558 | 0.4907 | 0.0405 |
| logistic regression | 11627 | 0.662 | 0.1588 | 0.5010 | 0.0620 |
| base rate by phase | 11627 | 0.508 | 0.1673 | 0.5174 | 0.0180 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.21 | 0.617 | 0.1702 | 0.0793 |
| 2013 | 1017 | 0.23 | 0.668 | 0.1714 | 0.0662 |
| 2014 | 1027 | 0.22 | 0.712 | 0.1633 | 0.0849 |
| 2015 | 961 | 0.20 | 0.670 | 0.1500 | 0.0491 |
| 2016 | 1053 | 0.21 | 0.683 | 0.1542 | 0.0525 |
| 2017 | 1009 | 0.22 | 0.679 | 0.1541 | 0.0284 |
| 2018 | 951 | 0.21 | 0.715 | 0.1501 | 0.0361 |
| 2019 | 1014 | 0.21 | 0.674 | 0.1534 | 0.0369 |
| 2020 | 946 | 0.23 | 0.670 | 0.1689 | 0.0550 |
| 2021 | 961 | 0.21 | 0.686 | 0.1476 | 0.0223 |
| 2022 | 1046 | 0.19 | 0.710 | 0.1399 | 0.0205 |
| 2023 | 646 | 0.19 | 0.682 | 0.1411 | 0.0313 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7982 | 0.21 | 0.670 | 0.1594 |
| P3 | 3645 | 0.21 | 0.687 | 0.1478 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 3110 | 0.064 | 0.108 |
| 0.1-0.2 | 4735 | 0.147 | 0.177 |
| 0.2-0.3 | 2433 | 0.233 | 0.267 |
| 0.3-0.4 | 842 | 0.344 | 0.409 |
| 0.4-0.5 | 203 | 0.439 | 0.557 |
| 0.5-0.6 | 154 | 0.528 | 0.597 |
| 0.6-0.7 | 57 | 0.644 | 0.561 |
| 0.7-0.8 | 53 | 0.723 | 0.547 |
| 0.8-0.9 | 32 | 0.838 | 0.719 |
| 0.9-1.0 | 8 | 0.961 | 0.750 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 9525 | 0.1429 |
| low | 271 | 0.2383 |
| medium | 1831 | 0.2104 |
