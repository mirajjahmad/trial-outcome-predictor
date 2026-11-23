# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + Platt (used) | 11631 | 0.699 | 0.1662 | 0.5087 | 0.0219 |
| GBM bag + isotonic | 11631 | 0.696 | 0.1670 | 0.5129 | 0.0256 |
| logistic regression | 11631 | 0.687 | 0.1686 | 0.5182 | 0.0508 |
| base rate by phase | 11631 | 0.541 | 0.1844 | 0.5552 | 0.0104 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.25 | 0.645 | 0.1789 | 0.0523 |
| 2013 | 1017 | 0.28 | 0.694 | 0.1826 | 0.0463 |
| 2014 | 1027 | 0.26 | 0.743 | 0.1699 | 0.0607 |
| 2015 | 961 | 0.22 | 0.664 | 0.1602 | 0.0160 |
| 2016 | 1053 | 0.25 | 0.714 | 0.1644 | 0.0216 |
| 2017 | 1009 | 0.24 | 0.704 | 0.1654 | 0.0364 |
| 2018 | 951 | 0.25 | 0.758 | 0.1569 | 0.0286 |
| 2019 | 1014 | 0.23 | 0.676 | 0.1655 | 0.0256 |
| 2020 | 946 | 0.27 | 0.706 | 0.1753 | 0.0460 |
| 2021 | 961 | 0.24 | 0.681 | 0.1642 | 0.0373 |
| 2022 | 1046 | 0.23 | 0.720 | 0.1536 | 0.0217 |
| 2023 | 650 | 0.22 | 0.696 | 0.1529 | 0.0344 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7984 | 0.22 | 0.684 | 0.1589 |
| P3 | 3647 | 0.30 | 0.713 | 0.1821 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 1798 | 0.073 | 0.088 |
| 0.1-0.2 | 3959 | 0.147 | 0.166 |
| 0.2-0.3 | 3259 | 0.245 | 0.253 |
| 0.3-0.4 | 1470 | 0.341 | 0.376 |
| 0.4-0.5 | 639 | 0.445 | 0.529 |
| 0.5-0.6 | 276 | 0.542 | 0.598 |
| 0.6-0.7 | 150 | 0.644 | 0.613 |
| 0.7-0.8 | 58 | 0.744 | 0.776 |
| 0.8-0.9 | 22 | 0.841 | 0.864 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 10721 | 0.1601 |
| low | 20 | 0.2971 |
| medium | 890 | 0.2372 |
