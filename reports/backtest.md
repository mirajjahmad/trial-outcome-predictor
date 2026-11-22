# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + Platt (used) | 11627 | 0.690 | 0.1685 | 0.5149 | 0.0375 |
| GBM bag + isotonic | 11627 | 0.685 | 0.1692 | 0.5204 | 0.0431 |
| logistic regression | 11627 | 0.683 | 0.1711 | 0.5278 | 0.0653 |
| base rate by phase | 11627 | 0.540 | 0.1841 | 0.5546 | 0.0104 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.25 | 0.631 | 0.1852 | 0.0819 |
| 2013 | 1017 | 0.28 | 0.692 | 0.1901 | 0.0864 |
| 2014 | 1027 | 0.26 | 0.735 | 0.1788 | 0.0962 |
| 2015 | 961 | 0.22 | 0.658 | 0.1623 | 0.0369 |
| 2016 | 1053 | 0.25 | 0.713 | 0.1672 | 0.0646 |
| 2017 | 1009 | 0.24 | 0.706 | 0.1651 | 0.0274 |
| 2018 | 951 | 0.25 | 0.750 | 0.1599 | 0.0224 |
| 2019 | 1014 | 0.23 | 0.678 | 0.1646 | 0.0266 |
| 2020 | 946 | 0.27 | 0.710 | 0.1746 | 0.0437 |
| 2021 | 961 | 0.24 | 0.687 | 0.1633 | 0.0229 |
| 2022 | 1046 | 0.22 | 0.717 | 0.1526 | 0.0247 |
| 2023 | 646 | 0.22 | 0.692 | 0.1524 | 0.0265 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7982 | 0.22 | 0.677 | 0.1615 |
| P3 | 3645 | 0.29 | 0.701 | 0.1838 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 2137 | 0.073 | 0.098 |
| 0.1-0.2 | 4459 | 0.148 | 0.188 |
| 0.2-0.3 | 2979 | 0.244 | 0.271 |
| 0.3-0.4 | 1152 | 0.342 | 0.405 |
| 0.4-0.5 | 476 | 0.447 | 0.523 |
| 0.5-0.6 | 229 | 0.544 | 0.594 |
| 0.6-0.7 | 118 | 0.637 | 0.644 |
| 0.7-0.8 | 54 | 0.744 | 0.796 |
| 0.8-0.9 | 22 | 0.849 | 0.864 |
| 0.9-1.0 | 1 | 0.906 | 1.000 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 10374 | 0.1612 |
| low | 57 | 0.2280 |
| medium | 1196 | 0.2293 |
