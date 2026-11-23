# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + Platt (used) | 11631 | 0.691 | 0.1685 | 0.5152 | 0.0378 |
| GBM bag + isotonic | 11631 | 0.685 | 0.1698 | 0.5235 | 0.0440 |
| logistic regression | 11631 | 0.683 | 0.1714 | 0.5288 | 0.0662 |
| base rate by phase | 11631 | 0.541 | 0.1844 | 0.5552 | 0.0104 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.25 | 0.626 | 0.1858 | 0.0851 |
| 2013 | 1017 | 0.28 | 0.692 | 0.1926 | 0.0988 |
| 2014 | 1027 | 0.26 | 0.740 | 0.1759 | 0.0876 |
| 2015 | 961 | 0.22 | 0.646 | 0.1640 | 0.0416 |
| 2016 | 1053 | 0.25 | 0.718 | 0.1656 | 0.0545 |
| 2017 | 1009 | 0.24 | 0.708 | 0.1649 | 0.0225 |
| 2018 | 951 | 0.25 | 0.753 | 0.1584 | 0.0198 |
| 2019 | 1014 | 0.23 | 0.679 | 0.1648 | 0.0270 |
| 2020 | 946 | 0.27 | 0.712 | 0.1740 | 0.0459 |
| 2021 | 961 | 0.24 | 0.686 | 0.1638 | 0.0300 |
| 2022 | 1046 | 0.23 | 0.717 | 0.1537 | 0.0210 |
| 2023 | 650 | 0.22 | 0.693 | 0.1524 | 0.0298 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7984 | 0.22 | 0.678 | 0.1612 |
| P3 | 3647 | 0.30 | 0.701 | 0.1843 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 2214 | 0.072 | 0.100 |
| 0.1-0.2 | 4398 | 0.148 | 0.190 |
| 0.2-0.3 | 2926 | 0.244 | 0.269 |
| 0.3-0.4 | 1125 | 0.341 | 0.390 |
| 0.4-0.5 | 513 | 0.446 | 0.544 |
| 0.5-0.6 | 263 | 0.543 | 0.586 |
| 0.6-0.7 | 116 | 0.645 | 0.647 |
| 0.7-0.8 | 52 | 0.744 | 0.769 |
| 0.8-0.9 | 23 | 0.846 | 0.870 |
| 0.9-1.0 | 1 | 0.910 | 1.000 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 10334 | 0.1605 |
| low | 50 | 0.2765 |
| medium | 1247 | 0.2305 |
