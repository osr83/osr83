"""بنية السوق والسيولة. كل الدوال تستعمل فقط بيانات مؤكدة (لا نظر للمستقبل / لا إعادة رسم)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .indicators import atr


@dataclass
class Swing:
    pos: int          # موضع القمة/القاع
    confirm: int      # موضع الشمعة التي أكدته (pos + right)
    price: float
    kind: str         # 'H' أو 'L'


def swings(df: pd.DataFrame, left: int = 3, right: int = 3) -> list[Swing]:
    h, l = df["high"].values, df["low"].values
    out: list[Swing] = []
    for i in range(left, len(df) - right):
        if h[i] == h[i - left:i + right + 1].max() and h[i] > h[i - left:i].max():
            out.append(Swing(i, i + right, float(h[i]), "H"))
        if l[i] == l[i - left:i + right + 1].min() and l[i] < l[i - left:i].min():
            out.append(Swing(i, i + right, float(l[i]), "L"))
    return sorted(out, key=lambda s: s.pos)


def market_structure(df: pd.DataFrame, left: int = 3, right: int = 3) -> dict:
    sw = swings(df, left, right)
    hs = [s for s in sw if s.kind == "H"][-2:]
    ls = [s for s in sw if s.kind == "L"][-2:]
    trend = "range"
    if len(hs) == 2 and len(ls) == 2:
        if hs[1].price > hs[0].price and ls[1].price > ls[0].price: trend = "up"
        elif hs[1].price < hs[0].price and ls[1].price < ls[0].price: trend = "down"
    last = float(df["close"].iloc[-1])
    bos = choch = 0
    if hs and ls:
        lh, ll = hs[-1].price, ls[-1].price
        if last > lh: bos, choch = (1, 0) if trend != "down" else (0, 1)
        elif last < ll: bos, choch = (-1, 0) if trend != "up" else (0, -1)
    return {"trend": trend, "bos": bos, "choch": choch,
            "last_high": hs[-1].price if hs else None, "last_low": ls[-1].price if ls else None,
            "swing_low_recent": ls[-1].price if ls else None, "swing_high_recent": hs[-1].price if hs else None}


def liquidity_sweep(df: pd.DataFrame, lookback: int = 20, within: int = 6) -> int:
    """+1 سحب سيولة هابط ثم استعادة (فرصة شراء)، -1 العكس، 0 لا شيء."""
    n = len(df)
    for k in range(1, min(within, n - lookback - 1) + 1):
        i = n - k
        prev = df.iloc[i - lookback:i]
        row = df.iloc[i]
        if row["low"] < prev["low"].min() and row["close"] > prev["low"].min(): return 1
        if row["high"] > prev["high"].max() and row["close"] < prev["high"].max(): return -1
    return 0


def fair_value_gaps(df: pd.DataFrame, max_age: int = 30) -> list[dict]:
    """فجوات القيمة العادلة غير المغطاة حتى آخر شمعة."""
    out = []
    h, l = df["high"].values, df["low"].values
    n = len(df)
    for i in range(max(2, n - max_age), n):
        if l[i] > h[i - 2]:                      # صاعدة
            zone = (float(h[i - 2]), float(l[i]))
            if not (l[i + 1:] < zone[0]).any():
                out.append({"side": "BUY", "lo": zone[0], "hi": zone[1], "pos": i})
        if h[i] < l[i - 2]:                      # هابطة
            zone = (float(h[i]), float(l[i - 2]))
            if not (h[i + 1:] > zone[1]).any():
                out.append({"side": "SELL", "lo": zone[0], "hi": zone[1], "pos": i})
    return out


def order_block(df: pd.DataFrame, side: str, max_age: int = 40, disp_atr: float = 1.5) -> dict | None:
    """آخر شمعة معاكسة قبل اندفاع قوي (> disp_atr × ATR خلال 3 شموع) في اتجاه side."""
    a = atr(df).values
    o, c, h, l = (df[k].values for k in ("open", "close", "high", "low"))
    n = len(df)
    for i in range(n - 4, max(n - max_age, 1), -1):
        move = (c[i + 3] - c[i]) if side == "BUY" else (c[i] - c[i + 3])
        opposite = c[i] < o[i] if side == "BUY" else c[i] > o[i]
        if opposite and move > disp_atr * a[i]:
            return {"side": side, "lo": float(l[i]), "hi": float(h[i]), "pos": i}
    return None
