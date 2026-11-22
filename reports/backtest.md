# Walk-forward backtest

> Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials whose prediction date (90 days before primary completion) falls in Y. Labels are proxies (see PLAN.md), so this measures how well we predict the proxy, not true readouts.

## Pooled out-of-sample metrics

| model | n | AUC | Brier | log loss | ECE |
|---|---|---|---|---|---|
| GBM bag + Platt (used) | 11627 | 0.695 | 0.1703 | 0.5190 | 0.0404 |
| GBM bag + isotonic | 11627 | 0.690 | 0.1712 | 0.5251 | 0.0458 |
| logistic regression | 11627 | 0.688 | 0.1729 | 0.5329 | 0.0696 |
| base rate by phase | 11627 | 0.552 | 0.1866 | 0.5600 | 0.0071 |

## By year (GBM)

| year | n | pos rate | AUC | Brier | ECE |
|---|---|---|---|---|---|
| 2012 | 996 | 0.25 | 0.641 | 0.1862 | 0.0852 |
| 2013 | 1017 | 0.28 | 0.699 | 0.1948 | 0.0986 |
| 2014 | 1027 | 0.26 | 0.733 | 0.1799 | 0.0923 |
| 2015 | 961 | 0.22 | 0.655 | 0.1655 | 0.0448 |
| 2016 | 1053 | 0.25 | 0.713 | 0.1701 | 0.0584 |
| 2017 | 1009 | 0.25 | 0.721 | 0.1657 | 0.0307 |
| 2018 | 951 | 0.26 | 0.747 | 0.1594 | 0.0250 |
| 2019 | 1014 | 0.24 | 0.692 | 0.1635 | 0.0151 |
| 2020 | 946 | 0.28 | 0.708 | 0.1766 | 0.0482 |
| 2021 | 961 | 0.25 | 0.696 | 0.1656 | 0.0297 |
| 2022 | 1046 | 0.23 | 0.722 | 0.1539 | 0.0334 |
| 2023 | 646 | 0.23 | 0.701 | 0.1568 | 0.0401 |

## By phase group (GBM)

| phase | n | pos rate | AUC | Brier |
|---|---|---|---|---|
| P2 | 7982 | 0.22 | 0.678 | 0.1616 |
| P3 | 3645 | 0.31 | 0.706 | 0.1893 |

## Reliability (GBM, pooled)

| predicted bin | n | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 2115 | 0.073 | 0.104 |
| 0.1-0.2 | 4404 | 0.149 | 0.185 |
| 0.2-0.3 | 2960 | 0.244 | 0.280 |
| 0.3-0.4 | 1175 | 0.344 | 0.405 |
| 0.4-0.5 | 486 | 0.444 | 0.543 |
| 0.5-0.6 | 259 | 0.545 | 0.533 |
| 0.6-0.7 | 130 | 0.641 | 0.685 |
| 0.7-0.8 | 61 | 0.750 | 0.836 |
| 0.8-0.9 | 35 | 0.845 | 0.857 |
| 0.9-1.0 | 2 | 0.907 | 1.000 |

## Confidence buckets (GBM)

| confidence | n | Brier |
|---|---|---|
| high | 10664 | 0.1641 |
| low | 13 | 0.2468 |
| medium | 950 | 0.2382 |
