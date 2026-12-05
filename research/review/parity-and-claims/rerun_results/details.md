### Phase 2 as run: mechanics per mode (TradingView emulator, exact parity)

| mode | entry orders | rejected by 100% margin | rejected % | median stop % of rejected | median stop % of filled | max leverage used | margin-call lots | margin-call lots net USD | stops filled at a gap open | extra loss of gap stops (R, sum) | worst trade (R) | median loss at stop (% equity) | max loss at stop (% equity) | median win at target (% equity) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 526 | 325 | 61.787 | 0.760 | 1.319 | 0.999 | 2 | -2.680 | 3 | 2.381 | -2.084 | 1.045 | 2.084 | 1.951 |
| 2 | 434 | 212 | 48.848 | 0.840 | 1.278 | 0.996 | 4 | -3.025 | 9 | 4.838 | -3.130 | 1.046 | 3.130 | 1.953 |
| 3 | 63 | 37 | 58.730 | 0.754 | 1.141 | 0.994 | 1 | -1.692 | 4 | 1.790 | -1.921 | 1.054 | 1.921 | 1.923 |
| 4 | 564 | 323 | 57.270 | 0.688 | 1.386 | 0.999 | 4 | -29.259 | 4 | 3.312 | -2.864 | 1.043 | 2.864 | 1.954 |
| 5 | 512 | 304 | 59.375 | 0.835 | 1.323 | 0.999 | 3 | -3.937 | 10 | 6.954 | -3.130 | 1.046 | 3.130 | 1.952 |

### The intended design (margin 20% = 5x cap): leverage and holding time

| mode | trades | rejected | margin-call lots | median leverage | p95 leverage | max leverage | % trades with leverage > 1 | % trades at the 5x cap | mean holding (hours) | median notional per 1R | swap cost in R/trade per 0.01%/day (hypothetical unit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 376 | 0 | 0 | 0.988 | 1.824 | 3.054 | 48.670 | 0.000 | 12.894 | 98.817 | 0.005 |
| 2 | 343 | 0 | 0 | 0.888 | 1.723 | 3.207 | 37.901 | 0.000 | 10.397 | 88.762 | 0.004 |
| 3 | 52 | 0 | 0 | 1.003 | 2.308 | 3.384 | 51.923 | 0.000 | 8.846 | 100.327 | 0.004 |
| 4 | 524 | 0 | 2 | 1.065 | 2.377 | 4.812 | 54.962 | 0.000 | 10.651 | 106.720 | 0.005 |
| 5 | 311 | 0 | 0 | 0.874 | 1.596 | 2.594 | 36.334 | 0.000 | 10.685 | 87.446 | 0.004 |

### TradingView time-stop rows: hours from entry fill to exit fill

| run | rows | min hours | max hours |
|---|---|---|---|
| 1 | 10 | 48.0 | 48.0 |
| 4 | 13 | 48.0 | 48.0 |
| 5_margin20 | 1 | 48.0 | 48.0 |

### Binance native 1h file vs 1h aggregated from 5m (VAL)

```
{'bars_aggregated': 13128, 'bars_native': 13128, 'common': 13128, 'bars_with_any_ohlc_diff': 0, 'max_abs_diff': 0.0, 'volume_max_rel_diff': 2.2204227174647276e-16}
```
