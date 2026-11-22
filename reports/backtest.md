# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + isotonic | 11627 | 0.690 | 0.1713 | 0.5253 | 0.0457 |
| logistic regression | 11627 | 0.687 | 0.1730 | 0.5331 | 0.0697 |
| base rate by phase | 11627 | 0.552 | 0.1866 | 0.5600 | 0.0071 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.25 | 0.631 | 0.1905 | 0.1010 |
| 2013 | 1017 | 0.28 | 0.692 | 0.1949 | 0.1011 |
| 2014 | 1027 | 0.26 | 0.728 | 0.1795 | 0.0976 |
| 2015 | 961 | 0.22 | 0.649 | 0.1655 | 0.0508 |
| 2016 | 1053 | 0.25 | 0.707 | 0.1716 | 0.0477 |
| 2017 | 1009 | 0.25 | 0.714 | 0.1676 | 0.0247 |
| 2018 | 951 | 0.26 | 0.741 | 0.1606 | 0.0261 |
| 2019 | 1014 | 0.24 | 0.684 | 0.1648 | 0.0201 |
| 2020 | 946 | 0.28 | 0.708 | 0.1776 | 0.0522 |
| 2021 | 961 | 0.25 | 0.693 | 0.1666 | 0.0379 |
| 2022 | 1046 | 0.23 | 0.718 | 0.1547 | 0.0243 |
| 2023 | 646 | 0.23 | 0.700 | 0.1563 | 0.0314 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7982 | 0.22 | 0.673 | 0.1626 |
| P3 | 3645 | 0.31 | 0.701 | 0.1903 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 1993 | 0.060 | 0.113 |
| 0.1-0.2 | 4756 | 0.147 | 0.184 |
| 0.2-0.3 | 2622 | 0.237 | 0.281 |
| 0.3-0.4 | 1212 | 0.342 | 0.386 |
| 0.4-0.5 | 511 | 0.427 | 0.526 |
| 0.5-0.6 | 257 | 0.545 | 0.580 |
| 0.6-0.7 | 124 | 0.652 | 0.548 |
| 0.7-0.8 | 73 | 0.732 | 0.781 |
| 0.8-0.9 | 27 | 0.860 | 0.815 |
| 0.9-1.0 | 52 | 0.936 | 0.846 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 9297 | 0.1600 |
| low | 228 | 0.2517 |
| medium | 2102 | 0.2125 |
