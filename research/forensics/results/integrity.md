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

Engine cut test = engine.verify_no_lookahead after the 2026-12 review: signals-only cuts right after a sample of 200 signal bars and at random bars (max(300, 3 / signal rate)), then 5 full re-runs (signals and closed trades).

| mode | engine cut test DEV | signal bars | signals-only cuts | trades compared (5 full re-runs) | engine cut test VAL | signal bars | signals-only cuts | trades compared (5 full re-runs) | emulator cut test | cuts | trades compared | signals before k unchanged when the future is replaced | points k | points where the future did change (sanity: must be > 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | 2,612 | 504 | 2,989 | yes | 750 | 499 | 896 | yes | 302 | 31,853 | yes | 40 | 40 |
| 2 | yes | 1,742 | 505 | 2,825 | yes | 570 | 500 | 856 | yes | 327 | 38,650 | yes | 40 | 40 |
| 3 | yes | 224 | 791 | 431 | yes | 71 | 628 | 148 | yes | 131 | 2,002 | yes | 40 | 38 |
| 4 | yes | 1,976 | 503 | 3,626 | yes | 686 | 501 | 1,310 | yes | 346 | 44,163 | yes | 40 | 40 |
| 5 | yes | 2,835 | 504 | 2,566 | yes | 927 | 502 | 819 | yes | 313 | 35,035 | yes | 40 | 40 |

### C2. A test of the test: deliberately leaking strategies on VAL 1h (never candidates, not logged)

| strategy | trades | PF | return % | gate before the review (5 cuts) | gate now: rejected in N of 10 seeds |
|---|---|---|---|---|---|
| peek_next_close | 506 | 3.29 | 6,590.75 | passes | 10 |
| htf_open_time_ffill | 393 | 6.74 | 7,202.18 | passes | 10 |
| suppress_on_next_bar | 283 | 1.48 | 137.75 | passes | 10 |
| stop_from_the_next_bar | 440 | 0.99 | -2.55 | rejects | 10 |
| causal_control | 529 | 1.04 | 14.97 | passes | 0 |
