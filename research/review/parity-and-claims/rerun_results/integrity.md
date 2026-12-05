Independent 1h bars (pandas resample of raw 5m) identical to the loader's 1h bars: True

### A. As-run trades recomputed from raw 5m bars (independent ATR, independent path walk)

| mode | trades | identical exit + P&L | same exit hour | same exit kind | levels checked | levels equal (independent ATR) | stop and target in one 5m bar | emulator net | recomputed net (5m path) | diff |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 201 | 201 | 201 | 201 | 201 | 201 | 0 | -1,039.41 | -1,039.41 | 0.00 |
| 2 | 221 | 221 | 221 | 221 | 221 | 221 | 0 | -2,669.16 | -2,669.16 | 0.00 |
| 3 | 26 | 26 | 26 | 26 | 0 | 0 | 0 | -826.63 | -826.63 | 0.00 |
| 4 | 241 | 241 | 241 | 241 | 0 | 0 | 0 | -1,501.31 | -1,501.31 | 0.00 |
| 5 | 208 | 208 | 208 | 208 | 208 | 208 | 0 | -2,003.23 | -2,003.23 | 0.00 |

### B. Engine trades (protocol rules, VAL, exness_base): P&L from the written cost definition

| mode | trades | max |pnl diff| USD | engine net | recomputed net | entry = next open | exit inside bar | equity chain ok | median risk % | max risk % | % trades at the 5x cap | bars with stop+target |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 386 | 0.0000 | -324.5410 | -324.5410 | yes | yes | yes | 1.0000 | 1.0000 | 0.0000 | 1 |
| 2 | 357 | 0.0000 | 982.7645 | 982.7645 | yes | yes | yes | 1.0000 | 1.0000 | 0.0000 | 0 |
| 3 | 56 | 0.0000 | -1,805.5425 | -1,805.5425 | yes | yes | yes | 1.0000 | 1.0000 | 0.0000 | 0 |
| 4 | 529 | 0.0000 | -3,113.3427 | -3,113.3427 | yes | yes | yes | 1.0000 | 1.0000 | 0.1890 | 0 |
| 5 | 320 | 0.0000 | 1,768.5536 | 1,768.5536 | yes | yes | yes | 1.0000 | 1.0000 | 0.0000 | 1 |

### C. Future-leak checks

| mode | engine cut test DEV | trades compared | engine cut test VAL | trades compared | emulator cut test | trades compared | signals before k unchanged when the future is replaced | long signals changed after k (sanity: must be > 0) |
|---|---|---|---|---|---|---|---|---|
| 1 | yes | 2,989 | yes | 896 | yes | 438 | yes | 414 |
| 2 | yes | 2,825 | yes | 856 | yes | 494 | yes | 221 |
| 3 | yes | 431 | yes | 148 | yes | 59 | yes | 25 |
| 4 | yes | 3,626 | yes | 1,310 | yes | 537 | yes | 201 |
| 5 | yes | 2,566 | yes | 819 | yes | 485 | yes | 427 |
