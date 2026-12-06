"""مزوّدو البيانات. frames(now) => {'5m','15m','1h','4h','1D'} شموع مغلقة فقط.
SyntheticProvider للاختبار الهندسي فقط: لا يصلح لقياس أداء أي استراتيجية."""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from ..indicators import resample, closed_only

RULES = {"15m": ("15min", 15), "1h": ("1h", 60), "4h": ("4h", 240), "1D": ("1D", 1440)}


WINDOW = {"5m": 600, "15m": 500, "1h": 400, "4h": 300, "1D": 200}


def last_closed_price(base5: pd.DataFrame, now) -> float:
    """آخر سعر معروف عند now من شموع 5 دقائق: إغلاق آخر شمعة انتهت (لا إغلاق الشمعة الجارية، فهو سعر من المستقبل)."""
    end = base5.index.searchsorted(pd.Timestamp(now) - pd.Timedelta(minutes=5), side="right")
    if end <= 0:
        raise ValueError("لا شمعة مغلقة قبل هذا الوقت")
    return float(base5["close"].iloc[end - 1])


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
    def last_price(self, now): return last_closed_price(self.base, now)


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
    def last_price(self, now): return last_closed_price(self.base, now)


class BinancePublicProvider:
    """بيانات سوق عامة بلا مفتاح من data-api.binance.vision (المسارات نفسها في api.binance.com/api/v3، قراءة فقط).
    - شموع مغلقة فقط: الشمعة تُعد مغلقة بساعة Binance نفسها (ساعة الجهاز + فرق مقيس) مع هامش أمان،
      فلا تدخل شمعة قيد التشكل قرارًا حتى لو كانت ساعة الجهاز متقدمة.
    - إن تعذر قياس الفرق (‎/time‎ لا يرد) فلا ثقة بساعة الجهاز: تُحذف آخر شمعة في كل رد، لأن رد ‎/klines‎
      ينتهي دائمًا بالشمعة الجارية بساعة المنصة نفسها.
    - هذه أسعار BTCUSDT في Binance وليست أسعار Exness. تصلح مرجعًا للمطابقة وللتداول الورقي التجريبي فقط."""
    name = "binance-public"
    API = "https://data-api.binance.vision/api/v3"
    BASE = API + "/klines"
    TF = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1D": "1d"}
    MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
    CLOSE_MARGIN_S = 2.0            # لا تُعد الشمعة مغلقة إلا بعد ثانيتين من نهايتها بساعة المنصة
    SKEW_TTL_S = 1800.0
    SKEW_GOOD_RTT_S = 0.5           # قياس بزمن رد أطول من هذا يُعاد مرة (أول اتصال يشمل مصافحة TLS فيميل التقدير)

    def __init__(self, symbol="BTCUSDT", session=None, api: str | None = None, timeout: float = 10, clock=time.time):
        if session is None:
            import requests
            session = requests.Session()
        self.symbol, self.s, self.api, self.timeout, self.clock = symbol, session, (api or self.API).rstrip("/"), timeout, clock
        self._cache: dict = {}; self.requests = 0; self.last_latency_ms: float | None = None
        self.skew_s: float | None = None; self._skew_at: float | None = None; self.skew_rtt_s: float | None = None

    def _get(self, path: str, **params):
        t0 = self.clock()
        r = self.s.get(f"{self.api}/{path}", params=params, timeout=self.timeout)
        r.raise_for_status()
        self.requests += 1; self.last_latency_ms = (self.clock() - t0) * 1000.0
        return r.json()

    def clock_skew_s(self, refresh: bool = False) -> float:
        """ساعة Binance ناقص ساعة هذا الجهاز بالثواني (موجب = ساعة الجهاز متأخرة). تُقاس ثم تُحدَّث كل نصف ساعة.
        دقة التقدير ± نصف زمن الرد؛ إن كان الرد بطيئًا (اتصال بارد) يُعاد القياس مرة ويُعتمد الأسرع.
        عند فشل القياس تبقى آخر قيمة مقيسة. إن لم تُقَس قط يبقى skew_s = None ويُعاد صفر هنا، وframes() تحذف
        عندها آخر شمعة في كل رد بدل الوثوق بساعة الجهاز."""
        now = self.clock()
        if refresh or self._skew_at is None or now - self._skew_at > self.SKEW_TTL_S:
            try:
                best = None
                for _ in range(2):
                    t0 = self.clock(); st = float(self._get("time")["serverTime"]) / 1000.0; t1 = self.clock()
                    if best is None or t1 - t0 < best[0]:
                        best = (t1 - t0, st - (t0 + t1) / 2, t1)
                    if t1 - t0 <= self.SKEW_GOOD_RTT_S:
                        break
                self.skew_rtt_s, self.skew_s, self._skew_at = best
            except Exception:
                self._skew_at = now if self.skew_s is not None else None
        return self.skew_s or 0.0

    def _klines(self, interval, limit=500) -> pd.DataFrame:
        a = pd.DataFrame(self._get("klines", symbol=self.symbol, interval=interval, limit=limit)).iloc[:, :6]
        a.columns = ["t", "open", "high", "low", "close", "volume"]
        a.index = pd.to_datetime(a["t"], unit="ms", utc=True)
        return a[["open", "high", "low", "close", "volume"]].astype(float)

    def frames(self, now):
        ex_now = pd.Timestamp(now) + pd.Timedelta(seconds=self.clock_skew_s() - self.CLOSE_MARGIN_S)
        trusted = self.skew_s is not None                # فرق الساعة مقيس فعلًا؟ إن لا: قاعدة بلا ساعة (حذف آخر شمعة)
        out = {}
        for k, interval in self.TF.items():
            tf = pd.Timedelta(minutes=self.MIN[k])
            df = self._cache.get(k)
            # يُعاد الجلب فقط حين تُغلق شمعة جديدة لهذا الإطار (يقلل الطلبات من 5 إلى نحو 1 في الدورة)
            if df is None or len(df) == 0 or ex_now >= df.index[-1] + 2 * tf:
                raw = self._klines(interval)
                df = closed_only(raw if trusted else raw.iloc[:-1], self.MIN[k], ex_now)
                self._cache[k] = df
            out[k] = df[df.index + tf <= ex_now]
        return out

    def book_ticker(self) -> dict:
        """أفضل عرض/طلب الآن. لا طابع زمني في رد Binance الفوري، فالوقت هو لحظة الاستلام بساعة الجهاز."""
        j = self._get("ticker/bookTicker", symbol=self.symbol)
        bid, ask = float(j["bidPrice"]), float(j["askPrice"])
        if not (bid > 0 and ask >= bid):
            raise ValueError("Binance bookTicker: bid/ask غير صالح")
        return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "spread": ask - bid, "latency_ms": self.last_latency_ms,
                "time": pd.Timestamp(self.clock(), unit="s", tz="UTC"), "source": f"{self.name} {self.symbol}"}

    def last_price(self, now):
        try:
            return self.book_ticker()["mid"]
        except Exception:                       # بديل: إغلاق آخر شمعة دقيقة (آخر صفقة)
            return float(self._klines("1m", 2)["close"].iloc[-1])


class MT5Provider:
    """أسعار Exness الفعلية عبر جسر القراءة فقط. شموع MT5 مبنية على سعر Bid.
    شموع مغلقة فقط بقاعدة لا تعتمد على ساعة الجهاز: copy_rates_from_pos(…, 0, n) ينتهي دائمًا بالشمعة الجارية،
    فتُحذف آخر شمعة في كل رد. فحص ساعة الجهاز يبقى حاجزًا إضافيًا فوقها (ساعة متأخرة تؤخر شمعة ولا تدخل جارية)."""
    name = "exness-mt5"
    def __init__(self, bridge): self.b = bridge; self.last_tick: dict | None = None
    def frames(self, now):
        mins = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
        return {k: closed_only(self.b.rates(k, 500).iloc[:-1], m, pd.Timestamp(now)) for k, m in mins.items()}
    def tick(self) -> dict:
        self.last_tick = self.b.tick(); return self.last_tick
    def last_price(self, now): t = self.tick(); return (t["bid"] + t["ask"]) / 2
    def spread(self, now) -> float:
        t = self.last_tick or self.tick(); return float(t["ask"] - t["bid"])
