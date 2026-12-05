### MAE / MFE at the Phase-2 parameters (protocol rules, 1h, exness_base)

| mode | split | trades | stop exits | target exits | time exits | median MFE R | median MAE R | % trades MFE>=1R | % trades MFE>=2R | % losers MFE>=1R | % losers MFE>=1.5R | winners median MAE R | % stopped that reach target later |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dev | 1,247 | 795 | 390 | 61 | 0.95 | 1.00 | 48.68 | 17.16 | 22.24 | 9.09 | 0.42 | 26.54 |
| 1 | val | 386 | 242 | 123 | 21 | 1.07 | 1.00 | 53.11 | 14.77 | 27.53 | 8.91 | 0.42 | 24.79 |
| 2 | dev | 1,121 | 692 | 386 | 43 | 1.11 | 1.00 | 52.81 | 17.22 | 25.28 | 9.46 | 0.37 | 25.58 |
| 2 | val | 357 | 219 | 120 | 18 | 1.05 | 1.00 | 52.38 | 16.53 | 25.99 | 9.25 | 0.38 | 23.74 |
| 3 | dev | 176 | 125 | 48 | 3 | 0.81 | 1.00 | 40.91 | 10.80 | 16.80 | 1.60 | 0.46 | 36.00 |
| 3 | val | 56 | 43 | 12 | 1 | 0.86 | 1.00 | 41.07 | 12.50 | 23.26 | 9.30 | 0.34 | 27.91 |
| 4 | dev | 1,458 | 917 | 401 | 140 | 0.96 | 1.00 | 48.49 | 14.40 | 23.72 | 7.63 | 0.39 | 32.61 |
| 4 | val | 529 | 341 | 161 | 26 | 0.82 | 1.00 | 46.50 | 16.82 | 20.74 | 9.38 | 0.36 | 32.84 |
| 5 | dev | 1,009 | 621 | 353 | 35 | 1.07 | 1.00 | 51.34 | 18.24 | 22.83 | 9.13 | 0.42 | 25.12 |
| 5 | val | 320 | 196 | 109 | 15 | 1.09 | 1.00 | 53.44 | 14.37 | 26.00 | 9.00 | 0.42 | 30.10 |

### Edge ratio (mean MFE / mean MAE in ATR, H bars after entry) vs all-bars baseline

| mode | split | e H=6 | base H=6 | e H=12 | base H=12 | e H=24 | base H=24 | e H=48 | base H=48 | fwd move H=24 (ATR) | s.e. | baseline fwd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dev | 1.055 | 0.999 | 1.023 | 1.000 | 1.054 | 1.003 | 1.043 | 1.006 | 0.018 | 0.110 | 0.017 |
| 1 | val | 1.092 | 0.996 | 1.086 | 0.999 | 1.131 | 1.000 | 1.120 | 1.001 | 0.105 | 0.197 | 0.037 |
| 2 | dev | 1.372 | 0.998 | 1.383 | 1.001 | 1.421 | 1.004 | 1.349 | 1.010 | 0.565 | 0.126 | 0.027 |
| 2 | val | 1.154 | 0.999 | 1.245 | 1.000 | 1.249 | 1.000 | 1.215 | 1.000 | 0.213 | 0.235 | 0.007 |
| 3 | dev | 0.623 | 1.004 | 0.697 | 0.999 | 0.696 | 0.991 | 0.796 | 0.979 | -1.031 | 0.540 | -0.056 |
| 3 | val | 0.905 | 1.004 | 0.658 | 1.001 | 0.606 | 1.000 | 0.589 | 0.998 | -1.070 | 0.735 | -0.041 |
| 4 | dev | 0.871 | 1.002 | 0.860 | 0.999 | 0.855 | 0.995 | 0.847 | 0.990 | -0.270 | 0.110 | -0.028 |
| 4 | val | 0.821 | 1.000 | 0.842 | 1.000 | 0.832 | 1.000 | 0.798 | 1.000 | -0.295 | 0.175 | -0.005 |
| 5 | dev | 1.241 | 0.999 | 1.286 | 1.000 | 1.335 | 1.002 | 1.326 | 1.006 | 0.413 | 0.135 | 0.015 |
| 5 | val | 1.152 | 0.998 | 1.324 | 0.999 | 1.381 | 1.000 | 1.392 | 1.001 | 0.574 | 0.238 | 0.017 |

### Mode 1 (pullback), time stop 24 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.123 / -0.054 | -0.124 / -0.014 | -0.102 / +0.003 | -0.085 / +0.001 |
| stop 1.5 | -0.069 / +0.026 | -0.042 / +0.001 | -0.040 / +0.019 | -0.008 / +0.062 |
| stop 2.0 | -0.041 / +0.016 | -0.039 / +0.001 | -0.013 / +0.021 | -0.018 / +0.021 |
| stop 3.0 | -0.016 / -0.027 | -0.005 / -0.014 | -0.009 / -0.011 | +0.012 / +0.007 |

### Mode 1 (pullback), time stop 48 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.122 / -0.054 | -0.126 / -0.021 | -0.104 / -0.001 | -0.106 / -0.047 |
| stop 1.5 | -0.074 / +0.015 | -0.045 / +0.005 | -0.053 / +0.001 | -0.012 / +0.059 |
| stop 2.0 | -0.034 / +0.009 | -0.050 / -0.007 | -0.009 / +0.023 | -0.009 / +0.007 |
| stop 3.0 | -0.017 / -0.003 | +0.008 / +0.029 | +0.014 / +0.018 | +0.035 / +0.076 |

### Mode 1 (pullback), time stop 96 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.123 / -0.054 | -0.125 / -0.019 | -0.105 / +0.003 | -0.104 / -0.033 |
| stop 1.5 | -0.077 / +0.015 | -0.050 / +0.011 | -0.057 / +0.015 | +0.006 / +0.118 |
| stop 2.0 | -0.036 / +0.015 | -0.056 / +0.017 | -0.008 / +0.057 | +0.010 / +0.017 |
| stop 3.0 | -0.018 / +0.009 | +0.032 / +0.052 | +0.015 / +0.047 | +0.028 / +0.078 |

### Mode 2 (breakout), time stop 24 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.089 / -0.044 | -0.039 / -0.025 | -0.026 / -0.018 | +0.021 / +0.047 |
| stop 1.5 | -0.007 / +0.009 | +0.015 / +0.045 | +0.045 / +0.056 | +0.073 / +0.146 |
| stop 2.0 | -0.004 / +0.030 | +0.048 / -0.003 | +0.067 / +0.044 | +0.072 / +0.107 |
| stop 3.0 | +0.048 / -0.007 | +0.062 / +0.043 | +0.076 / +0.053 | +0.100 / +0.047 |

### Mode 2 (breakout), time stop 48 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.089 / -0.045 | -0.038 / -0.028 | -0.025 / -0.030 | +0.021 / +0.020 |
| stop 1.5 | -0.012 / +0.010 | +0.003 / +0.038 | +0.032 / +0.036 | +0.046 / +0.146 |
| stop 2.0 | -0.005 / +0.014 | +0.055 / -0.007 | +0.064 / +0.062 | +0.104 / +0.151 |
| stop 3.0 | +0.077 / +0.006 | +0.066 / +0.035 | +0.118 / +0.093 | +0.126 / +0.090 |

### Mode 2 (breakout), time stop 96 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.089 / -0.045 | -0.038 / -0.030 | -0.023 / -0.034 | +0.023 / +0.021 |
| stop 1.5 | -0.009 / +0.010 | +0.011 / +0.042 | +0.039 / +0.040 | +0.067 / +0.147 |
| stop 2.0 | +0.003 / +0.012 | +0.063 / -0.001 | +0.064 / +0.066 | +0.088 / +0.142 |
| stop 3.0 | +0.068 / -0.011 | +0.069 / +0.035 | +0.110 / +0.095 | +0.187 / +0.131 |

### Mode 3 (meanrev), time stop 24 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | BB-mid target |
|---|---|
| stop 1.0 | -0.449 / -0.340 |
| stop 1.5 | -0.277 / -0.303 |
| stop 2.0 | -0.209 / -0.267 |
| stop 3.0 | -0.201 / -0.272 |

### Mode 3 (meanrev), time stop 48 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | BB-mid target |
|---|---|
| stop 1.0 | -0.414 / -0.314 |
| stop 1.5 | -0.244 / -0.347 |
| stop 2.0 | -0.210 / -0.331 |
| stop 3.0 | -0.195 / -0.332 |

### Mode 3 (meanrev), time stop 96 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | BB-mid target |
|---|---|
| stop 1.0 | -0.407 / -0.306 |
| stop 1.5 | -0.246 / -0.341 |
| stop 2.0 | -0.194 / -0.326 |
| stop 3.0 | -0.214 / -0.254 |

### Mode 4 (sweep), time stop 24 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| own stop | -0.077 / -0.094 | -0.108 / -0.054 | -0.097 / -0.062 | -0.078 / -0.134 |

### Mode 4 (sweep), time stop 48 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| own stop | -0.057 / -0.093 | -0.086 / -0.054 | -0.099 / -0.061 | -0.092 / -0.153 |

### Mode 4 (sweep), time stop 96 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| own stop | -0.059 / -0.074 | -0.075 / -0.015 | -0.072 / -0.026 | -0.057 / -0.183 |

### Mode 5 (momentum), time stop 24 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.098 / -0.071 | -0.085 / -0.059 | -0.058 / -0.001 | -0.029 / +0.023 |
| stop 1.5 | -0.035 / +0.026 | -0.003 / +0.061 | +0.032 / +0.078 | +0.058 / +0.222 |
| stop 2.0 | +0.024 / +0.083 | +0.065 / +0.061 | +0.061 / +0.151 | +0.106 / +0.188 |
| stop 3.0 | +0.054 / +0.043 | +0.056 / +0.127 | +0.080 / +0.141 | +0.090 / +0.156 |

### Mode 5 (momentum), time stop 48 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.097 / -0.068 | -0.084 / -0.056 | -0.054 / +0.004 | -0.018 / +0.021 |
| stop 1.5 | -0.036 / +0.034 | -0.005 / +0.068 | +0.039 / +0.061 | +0.069 / +0.199 |
| stop 2.0 | +0.027 / +0.066 | +0.061 / +0.033 | +0.063 / +0.139 | +0.105 / +0.193 |
| stop 3.0 | +0.064 / +0.009 | +0.074 / +0.090 | +0.102 / +0.095 | +0.135 / +0.105 |

### Mode 5 (momentum), time stop 96 bars: net R per trade, DEV / VAL (rows: stop in ATR, columns: target in R; exness_base)

|  | target 1.0R | target 1.5R | target 2.0R | target 3.0R |
|---|---|---|---|---|
| stop 1.0 | -0.097 / -0.068 | -0.083 / -0.056 | -0.052 / +0.003 | -0.012 / -0.005 |
| stop 1.5 | -0.036 / +0.033 | -0.003 / +0.053 | +0.051 / +0.039 | +0.099 / +0.166 |
| stop 2.0 | +0.028 / +0.063 | +0.068 / +0.019 | +0.069 / +0.143 | +0.125 / +0.143 |
| stop 3.0 | +0.064 / +0.001 | +0.085 / +0.068 | +0.139 / +0.061 | +0.208 / -0.004 |

### Grid summary (net R per trade after exness_base costs)

| mode | cells | DEV > 0 | VAL > 0 | both > 0 | cells with PF DEV>=1.15 and VAL>=1.10 | DEV min | DEV median | DEV max | VAL min | VAL median | VAL max | DEV best PF | VAL best PF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 48 | 9 | 34 | 9 | 0 | -0.126 | -0.040 | 0.035 | -0.054 | 0.009 | 0.118 | 1.044 | 1.130 |
| 2 | 48 | 34 | 34 | 29 | 5 | -0.089 | 0.045 | 0.187 | -0.045 | 0.035 | 0.151 | 1.250 | 1.205 |
| 3 | 12 | 0 | 0 | 0 | 0 | -0.449 | -0.229 | -0.194 | -0.347 | -0.320 | -0.254 | 0.718 | 0.632 |
| 4 | 12 | 0 | 0 | 0 | 0 | -0.108 | -0.077 | -0.057 | -0.183 | -0.068 | -0.015 | 0.919 | 0.961 |
| 5 | 48 | 30 | 39 | 29 | 5 | -0.098 | 0.053 | 0.208 | -0.071 | 0.061 | 0.222 | 1.285 | 1.359 |
