"""اختبارات المؤشرات: قيم محسوبة يدويًا + تنفيذ مستقل مباشر منقول عن مرجع Pine.

Parity tests for btcpro.quant.ta. Two kinds of evidence:
  * tiny series whose values are worked out by hand in the comments;
  * naive bar-by-bar loops written from the Pine v6 reference pseudo-code (independent of the
    vectorised implementation) compared on random data.
These prove agreement with the documented Pine formulas, not with live TradingView output.
"""
import math

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import ta

NAN = float("nan")


def frame(n=400, seed=0, freq="1h", start="2024-01-01"):
    rng = np.random.default_rng(seed)
    close = 30000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.concatenate(([30000.0], close[:-1])) * (1 + rng.normal(0, 0.0005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1, 50, n)}, index=idx)


def eq(a, b, tol=1e-9):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=tol, atol=tol, equal_nan=True)


# --------------------------------------------------------------------------- naive references (Pine pseudo-code)

def pine_sma(x, n):
    out = [NAN] * len(x)
    for i in range(len(x)):
        if i >= n - 1:
            w = x[i - n + 1:i + 1]
            out[i] = NAN if any(math.isnan(v) for v in w) else sum(w) / n
    return out


def pine_rma(x, n, alpha=None):
    """sum := na(sum[1]) ? ta.sma(src, length) : alpha*src + (1-alpha)*nz(sum[1])"""
    alpha = 1.0 / n if alpha is None else alpha
    sma = pine_sma(x, n)
    out = [NAN] * len(x)
    prev = NAN
    for i in range(len(x)):
        cur = sma[i] if math.isnan(prev) else alpha * x[i] + (1 - alpha) * prev
        out[i] = cur
        prev = cur
    return out


def pine_ema(x, n):
    return pine_rma(x, n, alpha=2.0 / (n + 1))


def pine_tr(h, l, c, handle_na):
    out = []
    for i in range(len(h)):
        if i == 0:
            out.append(h[0] - l[0] if handle_na else NAN)
        else:
            out.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    return out


def pine_rsi(x, n):
    u = [NAN] + [max(x[i] - x[i - 1], 0.0) for i in range(1, len(x))]
    d = [NAN] + [max(x[i - 1] - x[i], 0.0) for i in range(1, len(x))]
    up, dn = pine_rma(u, n), pine_rma(d, n)
    out = []
    for a, b in zip(up, dn):
        if math.isnan(a) or math.isnan(b):
            out.append(NAN)
        elif b == 0:
            out.append(100.0)
        elif a == 0:
            out.append(0.0)
        else:
            out.append(100.0 - 100.0 / (1.0 + a / b))
    return out


def pine_dmi(h, l, c, di_len, adx_len):
    n = len(h)
    plus_dm, minus_dm = [NAN], [NAN]
    for i in range(1, n):
        up, down = h[i] - h[i - 1], -(l[i] - l[i - 1])
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)
    trur = pine_rma(pine_tr(h, l, c, False), di_len)
    sp, sm = pine_rma(plus_dm, di_len), pine_rma(minus_dm, di_len)
    plus, minus, dx = [], [], []
    last_p = last_m = NAN
    for i in range(n):
        p = 100 * sp[i] / trur[i] if not math.isnan(sp[i]) and not math.isnan(trur[i]) else NAN
        m = 100 * sm[i] / trur[i] if not math.isnan(sm[i]) and not math.isnan(trur[i]) else NAN
        last_p = last_p if math.isnan(p) else p                      # fixnan
        last_m = last_m if math.isnan(m) else m
        plus.append(last_p)
        minus.append(last_m)
        s = last_p + last_m
        dx.append(NAN if math.isnan(s) else abs(last_p - last_m) / (1.0 if s == 0 else s))
    adx = [100 * v for v in pine_rma(dx, adx_len)]
    return plus, minus, adx


def pine_stdev(x, n):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        avg = sum(w) / n
        out[i] = math.sqrt(sum((v - avg) ** 2 for v in w) / n)
    return out


# --------------------------------------------------------------------------- hand-computed values

def test_sma_by_hand():
    eq(ta.sma([1, 2, 3, 4, 5], 3), [NAN, NAN, 2, 3, 4])
    eq(ta.sma([4.0, 8.0], 1), [4, 8])
    eq(ta.sma([1, 2], 3), [NAN, NAN])


def test_ema_by_hand_sma_seed():
    # n = 3 -> alpha = 0.5. seed at index 2 = (2+4+6)/3 = 4; then 0.5*8 + 0.5*4 = 6; 0.5*10 + 0.5*6 = 8
    eq(ta.ema([2, 4, 6, 8, 10], 3), [NAN, NAN, 4, 6, 8])
    # n = 4 -> alpha = 0.4. seed = (1+2+3+4)/4 = 2.5; 0.4*10 + 0.6*2.5 = 5.5; 0.4*0 + 0.6*5.5 = 3.3
    eq(ta.ema([1, 2, 3, 4, 10, 0], 4), [NAN, NAN, NAN, 2.5, 5.5, 3.3])
    # manual-pseudo-code variant: seeded with the first value
    eq(ta.ema([2, 4, 6], 3, seed="first"), [2, 3, 4.5])


def test_rma_by_hand():
    # n = 3 -> alpha = 1/3. seed = (3+6+9)/3 = 6; 12/3 + 6*2/3 = 8; 0/3 + 8*2/3 = 5.3333
    eq(ta.rma([3, 6, 9, 12, 0], 3), [NAN, NAN, 6, 8, 16 / 3])


def test_wma_by_hand():
    # weights 1,2,3 (newest heaviest): (1*1 + 2*2 + 3*3)/6 = 14/6; (2 + 6 + 12)/6 = 20/6
    eq(ta.wma([1, 2, 3, 4], 3), [NAN, NAN, 14 / 6, 20 / 6])


def test_stdev_and_bb_population_by_hand():
    x = [2, 4, 4, 4, 5, 5, 7, 9]                                     # mean 5, population sd exactly 2
    assert ta.stdev(x, 8)[-1] == pytest.approx(2.0)
    assert ta.stdev(x, 8, biased=False)[-1] == pytest.approx(math.sqrt(32 / 7))
    basis, upper, lower = ta.bb(x, 8, 2.0)
    assert (basis[-1], upper[-1], lower[-1]) == pytest.approx((5.0, 9.0, 1.0))
    assert np.isnan(basis[:7]).all() and np.isnan(upper[:7]).all()
    eq(ta.stdev([1, 3, 1, 3], 2), [NAN, 1, 1, 1])


def test_highest_lowest_by_hand():
    x = [3, 1, 4, 1, 5, 9, 2, 6]
    eq(ta.highest(x, 3), [NAN, NAN, 4, 4, 5, 9, 9, 9])
    eq(ta.lowest(x, 3), [NAN, NAN, 1, 1, 1, 1, 2, 2])
    # Pine: ta.highest(high, 3)[1] is the highest of the three PREVIOUS bars
    eq(ta.shift(ta.highest(x, 3), 1), [NAN, NAN, NAN, 4, 4, 5, 9, 9])


def test_tr_and_atr_by_hand():
    df = pd.DataFrame({"high": [10.0, 12.0, 11.0, 15.0], "low": [8.0, 9.0, 10.5, 11.0], "close": [9.0, 11.0, 10.6, 14.0]})
    # TR: bar0 na / 10-8=2 with handle_na; bar1 max(3, |12-9|=3, |9-9|=0)=3; bar2 max(0.5, 0, 0.5)=0.5;
    # bar3 max(4, |15-10.6|=4.4, |11-10.6|=0.4)=4.4
    eq(ta.tr(df), [NAN, 3, 0.5, 4.4])
    eq(ta.tr(df, handle_na=True), [2, 3, 0.5, 4.4])
    # atr(2) = rma(tr(true), 2): seed (2+3)/2 = 2.5; 0.5*0.5 + 0.5*2.5 = 1.5; 0.5*4.4 + 0.5*1.5 = 2.95
    eq(ta.atr(df, 2), [NAN, 2.5, 1.5, 2.95])


def test_rsi_by_hand():
    # closes 10, 11, 10, 12, 11 with n = 2 (alpha 0.5)
    # gains  -, 1, 0, 2, 0 ; losses -, 0, 1, 0, 1
    # index 2: avg gain (1+0)/2 = 0.5, avg loss 0.5 -> 50
    # index 3: gain 0.5*2 + 0.5*0.5 = 1.25, loss 0.25 -> 100 - 100/(1+5) = 83.3333
    # index 4: gain 0.625, loss 0.5*1 + 0.5*0.25 = 0.625 -> 50
    eq(ta.rsi([10, 11, 10, 12, 11], 2), [NAN, NAN, 50, 100 - 100 / 6, 50])
    assert ta.rsi(list(range(1, 30)), 14)[-1] == 100.0               # only gains
    assert ta.rsi(list(range(30, 1, -1)), 14)[-1] == 0.0             # only losses
    flat = ta.rsi([5.0] * 30, 14)
    assert flat[-1] == 100.0                                         # Pine: down == 0 -> 100 (checked first)
    assert np.isnan(ta.rsi(list(range(1, 30)), 14)[:14]).all() and not np.isnan(ta.rsi(list(range(1, 30)), 14)[14])


def test_dmi_by_hand_small():
    # di_len = 2, adx_len = 2
    df = pd.DataFrame({"high": [10.0, 12.0, 13.0, 12.5, 14.0], "low": [9.0, 10.0, 11.5, 10.5, 12.0],
                       "close": [9.5, 11.5, 12.0, 11.0, 13.5]})
    # up     : -, 2, 1, -0.5, 1.5        down: -, -1, -1.5, 1, -1.5
    # +DM    : -, 2, 1, 0, 1.5           -DM : -, 0, 0, 1, 0
    # TR     : -, 2.5, 1.5, 2.0, 3.0
    # rma(2) : TR  -> idx2 (2.5+1.5)/2 = 2.0 ; idx3 0.5*2 + 0.5*2 = 2.0 ; idx4 0.5*3 + 0.5*2 = 2.5
    #          +DM -> idx2 1.5 ; idx3 0.75 ; idx4 1.125
    #          -DM -> idx2 0   ; idx3 0.5  ; idx4 0.25
    # +DI    : 75, 37.5, 45              -DI : 0, 25, 10
    # DX     : 75/75 = 1 ; 12.5/62.5 = 0.2 ; 35/55 = 0.636363..
    # ADX    : rma(DX, 2)*100 -> idx3 (1+0.2)/2 = 0.6 -> 60 ; idx4 0.5*0.636363 + 0.5*0.6 = 0.618181 -> 61.8181
    plus, minus, adx = ta.dmi(df, 2, 2)
    eq(plus, [NAN, NAN, 75, 37.5, 45])
    eq(minus, [NAN, NAN, 0, 25, 10])
    eq(adx, [NAN, NAN, NAN, 60, 100 * (0.5 * 35 / 55 + 0.3)])
    eq(ta.adx(df, 2, 2), adx)


def test_dmi_equal_up_and_down_moves_count_for_neither_side():
    # outside bar: high +1 and low -1 -> up == down == 1: Pine needs a strict '>' so both DMs are 0
    df = pd.DataFrame({"high": [10.0, 11.0, 12.0], "low": [9.0, 8.0, 9.0], "close": [9.5, 9.5, 11.0]})
    # bar1: up 1, down 1 -> +DM 0, -DM 0.  bar2: up 1, down -1 -> +DM 1, -DM 0
    # TR: -, max(3, 1.5, 1.5) = 3, max(3, 2.5, 0.5) = 3 -> rma(2) at idx2 = 3
    # +DM rma(2) at idx2 = (0 + 1)/2 = 0.5 -> +DI = 100*0.5/3 ; -DI = 0
    plus, minus, _ = ta.dmi(df, 2, 2)
    eq(plus, [NAN, NAN, 100 * 0.5 / 3])
    eq(minus, [NAN, NAN, 0.0])


def test_crossover_crossunder_by_hand():
    a = [1, 2, 3, 2, 2, 1, 3]
    b = [2, 2, 2, 2, 2, 2, 2]
    # crossover: a > b and a[1] <= b[1]  -> index 2 (2<=2 then 3>2) and index 6 (1<=2 then 3>2)
    assert list(ta.crossover(a, b)) == [False, False, True, False, False, False, True]
    # crossunder: a < b and a[1] >= b[1] -> index 5 (2>=2 then 1<2)
    assert list(ta.crossunder(a, b)) == [False, False, False, False, False, True, False]
    assert list(ta.cross(a, b)) == [False, False, True, False, False, True, True]
    assert list(ta.crossover(a, 2.0)) == list(ta.crossover(a, b))    # scalar level
    # na on either side never crosses (first bar, warm-up)
    assert list(ta.crossover([NAN, 3, 1, 3], [2, 2, 2, 2])) == [False, False, False, True]
    s = pd.Series(a, index=pd.date_range("2024-01-01", periods=7, freq="1h"))
    out = ta.crossover(s, 2.0)
    assert isinstance(out, pd.Series) and out.index.equals(s.index) and out.dtype == bool


def test_change_shift_nz_fixnan():
    eq(ta.change([1, 4, 9, 16]), [NAN, 3, 5, 7])
    eq(ta.change([1, 4, 9, 16], 2), [NAN, NAN, 8, 12])
    eq(ta.shift([1, 2, 3], 2), [NAN, NAN, 1])
    eq(ta.nz([NAN, 1.0, NAN]), [0, 1, 0])
    eq(ta.fixnan([NAN, 1.0, NAN, NAN, 4.0, NAN]), [NAN, 1, 1, 1, 4, 4])
    with pytest.raises(ValueError):
        ta.shift([1, 2, 3], -1)                                      # would read the future
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError):
            ta.sma([1, 2, 3], bad)


def test_vwap_resets_each_utc_day():
    idx = pd.to_datetime(["2024-01-01 22:00", "2024-01-01 23:00", "2024-01-02 00:00", "2024-01-02 01:00"], utc=True)
    df = pd.DataFrame({"high": [12.0, 14.0, 22.0, 24.0], "low": [9.0, 11.0, 19.0, 21.0],
                       "close": [9.0, 11.0, 19.0, 21.0], "volume": [1.0, 3.0, 2.0, 2.0]}, index=idx)
    # hlc3 = 10, 12, 20, 22 (not the close). day 1: 10 ; (10*1 + 12*3)/4 = 11.5. day 2: 20 ; (40 + 44)/4 = 21
    eq(ta.vwap(df), [10, 11.5, 20, 21])
    # explicit source = close 9, 11, 19, 21: day 1: 9 ; (9 + 33)/4 = 10.5. day 2: 19 ; 20
    eq(ta.vwap(df, src=df["close"]), [9, 10.5, 19, 20])
    df.loc[idx[2], "volume"] = 0.0                                    # no volume yet in the new session
    assert math.isnan(ta.vwap(df).iloc[2]) and ta.vwap(df).iloc[3] == pytest.approx(22.0)


# --------------------------------------------------------------------------- independent implementation, random data

@pytest.mark.parametrize("n", [1, 2, 5, 14, 20, 50, 200])
def test_moving_averages_match_pine_pseudocode(n):
    df = frame(400, seed=n)
    x = df["close"].tolist()
    eq(ta.sma(df["close"], n), pine_sma(x, n))
    eq(ta.ema(df["close"], n), pine_ema(x, n))
    eq(ta.rma(df["close"], n), pine_rma(x, n))
    eq(ta.stdev(df["close"], n), pine_stdev(x, n), tol=1e-7)


@pytest.mark.parametrize("n", [2, 7, 14, 21])
def test_atr_rsi_match_pine_pseudocode(n):
    df = frame(500, seed=100 + n)
    h, l, c = df["high"].tolist(), df["low"].tolist(), df["close"].tolist()
    eq(ta.atr(df, n), pine_rma(pine_tr(h, l, c, True), n))
    eq(ta.rsi(df["close"], n), pine_rsi(c, n))


@pytest.mark.parametrize("di_len, adx_len", [(14, 14), (7, 14), (14, 5), (3, 3)])
def test_dmi_matches_pine_pseudocode(di_len, adx_len):
    df = frame(600, seed=di_len * 10 + adx_len)
    plus, minus, adx = ta.dmi(df, di_len, adx_len)
    rp, rm, ra = pine_dmi(df["high"].tolist(), df["low"].tolist(), df["close"].tolist(), di_len, adx_len)
    eq(plus, rp)
    eq(minus, rm)
    eq(adx, ra)
    assert ((adx.dropna() >= 0) & (adx.dropna() <= 100)).all()


def test_bb_matches_sma_plus_population_stdev():
    df = frame(300, seed=9)
    basis, upper, lower = ta.bb(df["close"], 20, 2.0)
    x = df["close"].tolist()
    sd = np.array(pine_stdev(x, 20))
    eq(basis, pine_sma(x, 20))
    eq(upper, np.array(pine_sma(x, 20)) + 2 * sd, tol=1e-7)
    eq(lower, np.array(pine_sma(x, 20)) - 2 * sd, tol=1e-7)
    # population, not sample: numpy ddof=0 on the last window
    assert ta.stdev(df["close"], 20).iloc[-1] == pytest.approx(np.std(df["close"].to_numpy()[-20:], ddof=0))


# --------------------------------------------------------------------------- warm-up (na) positions

def test_warmup_nan_positions_match_pine():
    df = frame(120, seed=4)
    c = df["close"]

    def first(series):
        return int(np.flatnonzero(~np.isnan(np.asarray(series, dtype=float)))[0])

    assert first(ta.sma(c, 20)) == 19 and first(ta.ema(c, 20)) == 19 and first(ta.rma(c, 14)) == 13
    assert first(ta.stdev(c, 20)) == 19 and first(ta.highest(c, 20)) == 19 and first(ta.lowest(c, 20)) == 19
    assert first(ta.atr(df, 14)) == 13                                # tr(true) is defined on bar 0
    assert first(ta.rsi(c, 14)) == 14                                 # change is na on bar 0
    plus, minus, adx = ta.dmi(df, 14, 14)
    assert first(plus) == 14 and first(minus) == 14                   # ta.tr is na on bar 0
    assert first(adx) == 27                                           # 14 + 14 - 1
    assert first(ta.bb(c, 20)[1]) == 19
    assert np.isnan(ta.ema(c, 200)).all()                             # fewer bars than the length: all na


def test_leading_nan_shifts_the_warmup_like_pine_chaining():
    x = [NAN, NAN, 2, 4, 6, 8, 10]
    eq(ta.ema(x, 3), [NAN, NAN, NAN, NAN, 4, 6, 8])                  # same as the clean series, two bars later
    eq(ta.rma(x, 3), [NAN, NAN, NAN, NAN, 4, 4 + 4 / 3, (4 + 4 / 3) * 2 / 3 + 10 / 3])
    eq(ta.sma(x, 3), [NAN, NAN, NAN, NAN, 4, 6, 8])
    # chaining: ema of an ema starts after both warm-ups
    df = frame(100, seed=2)
    inner = ta.ema(df["close"], 10)
    outer = ta.ema(inner, 5)
    assert int(np.flatnonzero(~np.isnan(outer.to_numpy()))[0]) == 13
    eq(outer, pine_ema(inner.tolist(), 5))


def test_interior_nan_behaviour_is_the_documented_one():
    x = [1.0, 2.0, 3.0, NAN, 5.0, 6.0]
    eq(ta.sma(x, 2), [NAN, 1.5, 2.5, NAN, NAN, 5.5])                 # window with a NaN -> NaN
    # ema n=2 (alpha 2/3): seed 1.5; 3*2/3 + 1.5/3 = 2.5; NaN bar skipped; 5*2/3 + 2.5/3 = 4.1667; 5.3889
    eq(ta.ema(x, 2), [NAN, 1.5, 2.5, NAN, 5 * 2 / 3 + 2.5 / 3, 6 * 2 / 3 + (5 * 2 / 3 + 2.5 / 3) / 3])


def test_sma_seed_skips_a_nan_inside_the_first_window():
    """Post-review fix. The SMA seed of ema/rma is the mean of the first n NON-NaN values and
    appears on the bar that brings the n-th of them. Before the fix a NaN inside the first
    window made the mean NaN and the recursion silently started from the first later value
    (13.0 below): a first-value seed, the convention TradingView's own totals reject."""
    x = [10.0, 11.0, NAN, 13.0, 14.0, 15.0]
    seed = (10 + 11 + 13) / 3
    e4 = 14 * 0.5 + seed * 0.5
    eq(ta.ema(x, 3), [NAN, NAN, NAN, seed, e4, 15 * 0.5 + e4 * 0.5])
    r4 = 14 / 3 + seed * 2 / 3
    eq(ta.rma(x, 3), [NAN, NAN, NAN, seed, r4, 15 / 3 + r4 * 2 / 3])
    # leading NaN and a NaN inside the window together
    eq(ta.ema([NAN, 10.0, NAN, 11.0, 13.0, 14.0], 3), [NAN, NAN, NAN, NAN, seed, e4])
    # fewer than n values: nothing to seed from
    eq(ta.ema([1.0, NAN, 2.0, NAN], 3), [NAN] * 4)
    eq(ta.rma([NAN] * 5, 3), [NAN] * 5)
    # the first-value seed is a different, explicit convention and is unchanged
    eq(ta.ema(x, 3, seed="first")[:2], [10.0, 10.5])
    # no NaN inside the window: identical to the Pine pseudo-code (the case all parity runs use)
    clean = frame(200, seed=4)["close"]
    eq(ta.ema(clean, 21), pine_ema(clean.tolist(), 21))
    eq(ta.rma(clean, 14), pine_rma(clean.tolist(), 14))


# --------------------------------------------------------------------------- containers, causality

def test_series_in_series_out_and_array_in_array_out():
    df = frame(60, seed=1)
    for fn in (lambda s: ta.sma(s, 5), lambda s: ta.ema(s, 5), lambda s: ta.rma(s, 5), lambda s: ta.rsi(s, 5),
               lambda s: ta.stdev(s, 5), lambda s: ta.highest(s, 5), lambda s: ta.lowest(s, 5)):
        out = fn(df["close"])
        assert isinstance(out, pd.Series) and out.index.equals(df.index)
        arr = fn(df["close"].to_numpy())
        assert isinstance(arr, np.ndarray)
        eq(out, arr)
    for out in (ta.atr(df, 5), ta.tr(df), ta.vwap(df), *ta.dmi(df, 5, 5)):
        assert isinstance(out, pd.Series) and out.index.equals(df.index)
    assert df["close"].iloc[0] == pytest.approx(frame(60, seed=1)["close"].iloc[0])   # inputs are not modified


def test_indicators_are_causal():
    """The value on bar i must not change when later bars are removed."""
    df = frame(300, seed=8)
    full = {
        "sma": ta.sma(df["close"], 20), "ema": ta.ema(df["close"], 20), "rma": ta.rma(df["close"], 14),
        "atr": ta.atr(df, 14), "rsi": ta.rsi(df["close"], 14), "adx": ta.adx(df, 14, 14),
        "bb_up": ta.bb(df["close"], 20)[1], "hh": ta.highest(df["high"], 20), "ll": ta.lowest(df["low"], 20),
        "vwap": ta.vwap(df), "std": ta.stdev(df["close"], 20), "wma": ta.wma(df["close"], 9),
        "xo": ta.crossover(df["close"], ta.ema(df["close"], 20)).astype(float),
    }
    for k in (50, 137, 299):
        part = df.iloc[:k]
        cut = {
            "sma": ta.sma(part["close"], 20), "ema": ta.ema(part["close"], 20), "rma": ta.rma(part["close"], 14),
            "atr": ta.atr(part, 14), "rsi": ta.rsi(part["close"], 14), "adx": ta.adx(part, 14, 14),
            "bb_up": ta.bb(part["close"], 20)[1], "hh": ta.highest(part["high"], 20), "ll": ta.lowest(part["low"], 20),
            "vwap": ta.vwap(part), "std": ta.stdev(part["close"], 20), "wma": ta.wma(part["close"], 9),
            "xo": ta.crossover(part["close"], ta.ema(part["close"], 20)).astype(float),
        }
        for name in full:
            eq(cut[name], full[name].iloc[:k], tol=1e-12)


def test_large_input_is_fast_and_stable():
    df = frame(525_600, seed=3, freq="5min", start="2019-01-01")
    import time
    t0 = time.perf_counter()
    ta.ema(df["close"], 200)
    ta.atr(df, 14)
    ta.rsi(df["close"], 14)
    ta.dmi(df, 14, 14)
    ta.bb(df["close"], 20)
    ta.highest(df["high"], 20)
    ta.vwap(df)
    assert time.perf_counter() - t0 < 10.0
    # no drift after half a million bars: compare the tail with the naive recursion restarted far back
    tail = df["close"].iloc[-3000:]
    eq(ta.ema(df["close"], 20).iloc[-100:], ta.ema(tail, 20).iloc[-100:], tol=1e-9)


# --------------------------------------------------------------------------- multi-timeframe alignment

def test_htf_asof_gives_only_closed_higher_timeframe_bars():
    ltf = pd.date_range("2024-01-01 00:00", periods=36, freq="5min", tz="UTC")      # 00:00 .. 02:55
    htf = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01 00:00", periods=3, freq="1h", tz="UTC"))
    out = ta.htf_asof(htf, ltf, htf_minutes=60, ltf_minutes=5)
    # the 00:00 hourly bar closes at 01:00. The 5m bar opened 00:50 closes 00:55: nothing known yet.
    assert out.loc["2024-01-01 00:00":"2024-01-01 00:50"].isna().all()
    # the 5m bar opened 00:55 closes exactly at 01:00: the first hourly value is known at its close
    assert out.loc["2024-01-01 00:55"] == 1.0
    assert out.loc["2024-01-01 01:00"] == 1.0 and out.loc["2024-01-01 01:50"] == 1.0
    assert out.loc["2024-01-01 01:55"] == 2.0
    assert out.loc["2024-01-01 02:55"] == 3.0
    # a naive forward-fill on the open time would leak the unfinished hourly bar
    leaky = htf.reindex(ltf, method="ffill")
    assert leaky.loc["2024-01-01 01:00"] == 2.0 and out.loc["2024-01-01 01:00"] != leaky.loc["2024-01-01 01:00"]
    with pytest.raises(ValueError):
        ta.htf_asof(htf, ltf, htf_minutes=7, ltf_minutes=5)


def test_htf_asof_is_causal_under_truncation_and_mixed_resolutions():
    df = frame(600, seed=6, freq="5min")
    hourly_close = df["close"].resample("1h").last()
    ema_h = ta.ema(hourly_close, 5)
    full = ta.htf_asof(ema_h, df.index, 60, 5)
    for k in (100, 251, 599):
        part = df.iloc[:k]
        hc = part["close"].resample("1h").last()
        # the last hourly bucket of a truncated history may be incomplete; htf_asof must not use it
        # before its close time, so the aligned values on the bars we have are unchanged
        cut = ta.htf_asof(ta.ema(hc, 5), part.index, 60, 5)
        eq(cut, full.iloc[:k], tol=1e-12)
    ms_index = df.index.as_unit("ms")
    eq(ta.htf_asof(ema_h, ms_index, 60, 5), full)


def test_htf_asof_refuses_a_bar_length_that_contradicts_the_index():
    """Post-review fix. htf_minutes / ltf_minutes decide WHEN a value becomes visible; a wrong one
    used to leak silently (a 4h series declared as 60 minutes shows each 4h close 3 hours early)."""
    h4 = pd.Series(np.arange(12.0), index=pd.date_range("2024-01-01", periods=12, freq="4h", tz="UTC"))
    h1 = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
    good = ta.htf_asof(h4, h1, 240, 60)
    assert np.isnan(good.iloc[2]) and good.iloc[3] == 0.0 and good.iloc[6] == 0.0 and good.iloc[7] == 1.0
    with pytest.raises(ValueError, match="240 minutes apart"):
        ta.htf_asof(h4, h1, 60, 60)                                  # htf shorter than it is: lookahead
    with pytest.raises(ValueError, match="htf"):
        ta.htf_asof(h4, h1, 480, 60)                                 # htf longer than it is: stale values
    with pytest.raises(ValueError, match="ltf_index"):
        ta.htf_asof(h4, h1, 240, 30)                                 # decision bars shorter than they are
    with pytest.raises(ValueError, match="ltf_index"):
        ta.htf_asof(h4, h1, 240, 120)
    # what the unchecked call used to return: the 4h bar opened 00:00 visible on the 00:00 hourly bar
    leaked = ta.htf_asof(h4, h1, 60, 60, check_spacing=False)
    assert leaked.iloc[0] == 0.0 and int((leaked.fillna(-1) > good.fillna(-1)).sum()) == 36
    # holes are fine (venue outage = absent rows), on either side
    holed = ta.htf_asof(h4.drop(h4.index[[4, 5]]), h1.delete([10, 11, 12]), 240, 60)
    eq(holed.loc[: "2024-01-01 18:00"], good.loc[: "2024-01-01 18:00"].drop(h1[[10, 11, 12]]))
    # the 16:00 and 20:00 4h bars are absent: the 12:00 bar (value 3) stays the latest known one
    # until the 00:00 bar of the next day (value 6) closes at 04:00
    assert holed.loc["2024-01-01 19:00"] == 3.0 and holed.loc["2024-01-02 02:00"] == 3.0
    assert holed.loc["2024-01-02 03:00"] == 6.0
    # a timestamp off the declared grid is refused; one or zero bars cannot be checked
    off = h4.copy()
    off.index = off.index[:-1].append(pd.DatetimeIndex([off.index[-1] + pd.Timedelta(hours=1)]))
    with pytest.raises(ValueError):
        ta.htf_asof(off, h1, 240, 60)
    assert ta.htf_asof(h4.iloc[:1], h1, 240, 60).iloc[3] == 0.0
