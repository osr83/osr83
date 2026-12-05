### Phase 2 as run: mechanics per mode (TradingView emulator, exact parity)

| mode | entry orders | rejected by 100% margin | rejected % | median stop % of rejected | median stop % of filled | max leverage used | margin-call lots | margin-call lots net USD | stops filled at a gap open | extra loss of gap stops (R, sum) | worst trade (R) | median loss at stop (% equity) | max loss at stop (% equity) | median win at target (% equity) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 526 | 325 | 61.787 | 0.760 | 1.319 | 0.999 | 2 | -2.680 | 3 | 2.381 | -2.084 | 1.045 | 2.084 | 1.951 |
| 2 | 434 | 212 | 48.848 | 0.840 | 1.278 | 1.000 | 4 | -3.025 | 9 | 4.838 | -3.130 | 1.046 | 3.130 | 1.953 |
| 3 | 63 | 37 | 58.730 | 0.754 | 1.141 | 0.994 | 1 | -1.692 | 4 | 1.790 | -1.921 | 1.054 | 1.921 | 1.923 |
| 4 | 564 | 323 | 57.270 | 0.688 | 1.386 | 0.999 | 4 | -29.259 | 4 | 3.312 | -2.864 | 1.043 | 2.864 | 1.954 |
| 5 | 512 | 304 | 59.375 | 0.835 | 1.323 | 1.000 | 3 | -3.937 | 10 | 6.954 | -3.130 | 1.046 | 3.130 | 1.952 |

### The intended design (margin 20% = 5x cap): leverage and holding time

Leverage is measured per entry ORDER (lots closed by a margin call are added back to their order).

| mode | closed lots | orders | rejected | margin-call lots | median leverage | p95 leverage | max leverage | % orders with leverage > 1 | orders at the 5x cap | mean holding (hours) | median notional per 1R | swap cost in R/trade per 0.01%/day (hypothetical unit) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 376 | 376 | 0 | 0 | 0.988 | 1.824 | 3.054 | 48.670 | 0 | 12.894 | 98.817 | 0.005 |
| 2 | 343 | 343 | 0 | 0 | 0.888 | 1.723 | 3.207 | 37.901 | 0 | 10.397 | 88.762 | 0.004 |
| 3 | 52 | 52 | 0 | 0 | 1.003 | 2.308 | 3.384 | 51.923 | 0 | 8.846 | 100.327 | 0.004 |
| 4 | 524 | 522 | 0 | 2 | 1.066 | 2.390 | 5.000 | 55.172 | 1 | 10.651 | 106.720 | 0.005 |
| 5 | 311 | 311 | 0 | 0 | 0.874 | 1.596 | 2.594 | 36.334 | 0 | 10.685 | 87.446 | 0.004 |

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

### Venue outages (absent 1h bars) and the trades that span them (protocol rules, exness_base)

The engine counts EXISTING bars: a trade open across a hole is held longer in clock time than its time stop says.

| split | holes | missing 1h bars | longest hole (hours) | mode | trades | trades across missing bars | net R (all) | net R of those trades | net R without them | time stop (bars) | longest signal-to-exit (hours) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | 20 | 59 | 11.00 | 1 | 1,247 | 8 | -65.81 | 0.38 | -66.19 | 48 | 52.00 |
| dev | 20 | 59 | 11.00 | 2 | 1,121 | 4 | 35.59 | -1.18 | 36.77 | 48 | 29.00 |
| dev | 20 | 59 | 11.00 | 3 | 176 | 0 | -42.91 | 0.00 | -42.91 | 48 | 0.00 |
| dev | 20 | 59 | 11.00 | 4 | 1,458 | 10 | -143.66 | 5.39 | -149.04 | 48 | 59.00 |
| dev | 20 | 59 | 11.00 | 5 | 1,009 | 4 | 38.96 | -1.13 | 40.09 | 48 | 29.00 |
| val | 0 | 0 | 0.00 | 1 | 386 | 0 | 0.42 | 0.00 | 0.42 | 48 | 0.00 |
| val | 0 | 0 | 0.00 | 2 | 357 | 0 | 12.87 | 0.00 | 12.87 | 48 | 0.00 |
| val | 0 | 0 | 0.00 | 3 | 56 | 0 | -19.43 | 0.00 | -19.43 | 48 | 0.00 |
| val | 0 | 0 | 0.00 | 4 | 529 | 0 | -32.43 | 0.00 | -32.43 | 48 | 0.00 |
| val | 0 | 0 | 0.00 | 5 | 320 | 0 | 19.47 | 0.00 | 19.47 | 48 | 0.00 |
