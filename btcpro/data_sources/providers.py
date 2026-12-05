"""مزوّدو البيانات. frames(now) => {'5m','15m','1h','4h','1D'} شموع مغلقة فقط.
SyntheticProvider للاختبار الهندسي فقط: لا يصلح لقياس أداء أي استراتيجية."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..indicators import resample, closed_only

RULES = {"15m": ("15min", 15), "1h": ("1h", 60), "4h": ("4h", 240), "1D": ("1D", 1440)}


WINDOW = {"5m": 600, "15m": 500, "1h": 400, "4h": 300, "1D": 200}


def build_frames(base5: pd.DataFrame, now: pd.Timestamp, _cache: dict | None = None) -> dict:
    """يُمرَّر _cache لإعادة استعمال التجميع المسبق (أسرع بكثير في المحاكاة). شموع مغلقة فقط."""
    now = pd.Timestamp(now)
    if _cache is None:
        _cache = {"5m": base5, **{k: resample(base5, r) for k, (r, _) in RULES.items()}}
    mins = {"5m": 5, **{k: m for k, (_, m) in RULES.items()}}
    fr = {}
    for k, df in _cache.items():
        end = df.index.searchsorted(now - pd.Timedelta(minutes=mins[k]), side="right")   # بدايات شموع انتهت قبل now
        fr[k] = df.iloc[max(0, end - WINDOW[k]):end]
    return fr


class SyntheticProvider:
    name = "synthetic"

    def __init__(self, start="2026-06-01", days=150, seed=7, p0=60000.0):
        rng = np.random.default_rng(seed)
        n = days * 288
        idx = pd.date_range(start, periods=n, freq="5min", tz="UTC")
        # أنظمة سوق: صاعد/هابط/عرضي مع تجمعات تقلب
        drift = np.zeros(n); vol = np.zeros(n); i = 0
        while i < n:
            L = int(rng.integers(288 * 3, 288 * 14)); mu = rng.choice([-1.2e-4, 0.0, 1.2e-4]); sg = rng.choice([6e-4, 9e-4, 1.4e-3])
            drift[i:i + L] = mu; vol[i:i + L] = sg; i += L
        ret = drift + vol * rng.standard_normal(n)
        close = p0 * np.exp(np.cumsum(ret))
        open_ = np.r_[p0, close[:-1]]
        wick = np.abs(rng.standard_normal(n)) * vol * close * 0.6
        high = np.maximum(open_, close) + wick; low = np.minimum(open_, close) - np.abs(rng.standard_normal(n)) * vol * close * 0.6
        volume = rng.lognormal(3.0, 0.5, n) * (1 + 40 * np.abs(ret) / vol.mean())
        self.base = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
        self._c = {"5m": self.base, **{k: resample(self.base, r) for k, (r, _) in RULES.items()}}

    def frames(self, now): return build_frames(self.base, now, self._c)
    def last_price(self, now): f = self.base[self.base.index <= pd.Timestamp(now)]; return float(f["close"].iloc[-1])


class CSVProvider:
    """ملف شموع 5 دقائق: t(unix) أو time, open, high, low, close, volume."""
    name = "csv"

    def __init__(self, path):
        d = pd.read_csv(path)
        if "t" in d: d.index = pd.to_datetime(d["t"], unit="s", utc=True)
        else: d.index = pd.to_datetime(d["time"], utc=True)
        self.base = d[["open", "high", "low", "close", "volume"]].astype(float).sort_index()
        self._c = {"5m": self.base, **{k: resample(self.base, r) for k, (r, _) in RULES.items()}}

    def frames(self, now): return build_frames(self.base, now, self._c)
    def last_price(self, now): return float(self.base[self.base.index <= pd.Timestamp(now)]["close"].iloc[-1])


class BinancePublicProvider:
    """بيانات عامة بلا مفتاح (api.binance.com). غير مختبر داخل بيئة التطوير السحابية لأن الشبكة تحجبه؛
    يُختبر على جهازك/VPS بأمر scripts/check_connections.py."""
    name = "binance-public"
    BASE = "https://api.binance.com/api/v3/klines"
    TF = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1D": "1d"}

    def __init__(self, symbol="BTCUSDT", session=None):
        import requests
        self.symbol, self.s = symbol, session or requests.Session()

    def _klines(self, interval, limit=500) -> pd.DataFrame:
        r = self.s.get(self.BASE, params={"symbol": self.symbol, "interval": interval, "limit": limit}, timeout=10)
        r.raise_for_status()
        a = pd.DataFrame(r.json()).iloc[:, :6]; a.columns = ["t", "open", "high", "low", "close", "volume"]
        a.index = pd.to_datetime(a["t"], unit="ms", utc=True)
        return a[["open", "high", "low", "close", "volume"]].astype(float)

    def frames(self, now):
        mins = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
        return {k: closed_only(self._klines(v), mins[k], pd.Timestamp(now)) for k, v in self.TF.items()}

    def last_price(self, now): return float(self._klines("1m", 2)["close"].iloc[-1])


class MT5Provider:
    """أسعار Exness الفعلية عبر جسر القراءة فقط."""
    name = "exness-mt5"
    def __init__(self, bridge): self.b = bridge
    def frames(self, now):
        mins = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
        return {k: closed_only(self.b.rates(k, 500), m, pd.Timestamp(now)) for k, m in mins.items()}
    def last_price(self, now): t = self.b.tick(); return (t["bid"] + t["ask"]) / 2
