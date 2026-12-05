## emulate_tv vs TradingView (Phase 2 as run), BINANCE:BTCUSDT 1h, bars 2024-01-01 00:00 .. 2025-06-30 00:00

| mode | TV trades | py trades | TV win% | py win% | TV PF | py PF | TV net | py net | net diff | margin-call lots | entry orders | rejected (margin) | py commission |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 pullback | 203 | 203 | 35.0000 | 34.9754 | 0.9150 | 0.9152 | -1,038.3300 | -1,038.3264 | 0.0036 | 2 | 526 | 325 | 804.6285 |
| 2 breakout | 225 | 225 | 31.6000 | 31.5556 | 0.8130 | 0.8135 | -2,671.3200 | -2,671.3236 | -0.0036 | 4 | 434 | 212 | 901.3274 |
| 3 meanrev | 27 | 27 | 25.9000 | 25.9259 | 0.5950 | 0.5949 | -834.0800 | -834.0775 | 0.0025 | 1 | 63 | 37 | 122.0309 |
| 4 sweep | 245 | 245 | 34.3000 | 34.2857 | 0.8980 | 0.8981 | -1,502.3600 | -1,502.3577 | 0.0023 | 4 | 564 | 323 | 914.2399 |
| 5 momentum | 211 | 211 | 33.6000 | 33.6493 | 0.8500 | 0.8499 | -2,007.2400 | -2,007.2365 | 0.0035 | 3 | 512 | 304 | 828.8956 |

## Trade-level reconciliation with the raw TradingView responses

| run | TV trades | py trades | TV net | py net | TV PF | py PF | TV comm | py comm | TV MC | py MC | TV rows | matched | differs | tv_only | py_only | max entry diff | max exit diff | max profit diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 203 | 203 | -1,038.326416 | -1,038.326416 | 0.915197 | 0.915197 | 804.628540 | 804.628540 | 2 | 2 | 127 | 127 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000011 |
| 4 | 245 | 245 | -1,502.357699 | -1,502.357699 | 0.898097 | 0.898097 | 914.239949 | 914.239949 | 4 | 4 | 127 | 127 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000012 |
| 5_margin20 | 311 | 311 | 511.187215 | 511.187215 | 1.023438 | 1.023438 | 1,813.505353 | 1,813.505353 | 0 | 0 | 30 | 30 | 0 | 0 | 0 | 0.000000 | 0.000000 | 0.000009 |

## Data and arithmetic checks on TradingView's own rows

| run | TV rows | entry == local Binance open | max |entry - open| | exit inside local bar | time-stop exits | time-stop exit == local open | max |profit - recomputed| | max |commission - 0.03% formula| |
|---|---|---|---|---|---|---|---|---|
| 1 | 127 | 127 | 0.000000 | 127 | 10 | 10 | 0.000011 | 0.000000 |
| 4 | 127 | 127 | 0.000000 | 127 | 13 | 13 | 0.000012 | 0.000000 |
| 5_margin20 | 30 | 30 | 0.000000 | 30 | 1 | 1 | 0.000009 | 0.000000 |

## Generic engine (tv_as_run) vs emulator without margin calls vs full emulator

| mode | engine trades | emulator(no MC) trades | engine net | emulator(no MC) net | diff | emulator(full) trades | emulator(full) net |
|---|---|---|---|---|---|---|---|
| 1 | 201 | 201 | -1,039.38 | -1,039.41 | 0.03 | 203 | -1,038.33 |
| 2 | 221 | 221 | -2,669.34 | -2,669.16 | -0.17 | 225 | -2,671.32 |
| 3 | 26 | 26 | -826.65 | -826.63 | -0.02 | 27 | -834.08 |
| 4 | 241 | 241 | -1,501.35 | -1,501.31 | -0.04 | 245 | -1,502.36 |
| 5 | 208 | 208 | -2,003.41 | -2,003.23 | -0.18 | 211 | -2,007.24 |
