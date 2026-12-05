"""اختبارات طبقة البيانات الكمية (btcpro/quant/data.py و scripts/fetch_data.py).

* الاختبارات الدائمة تعمل على بيانات اصطناعية صغيرة داخل مجلد مؤقت (لا شبكة، لا data/market).
* اختبارات البيانات الحقيقية (آخر الملف) تُتخطّى إن لم تكن data/market موجودة، ولا تلمس HOLDOUT أبدًا.
* سجل HOLDOUT يُحوَّل دائمًا إلى ملف مؤقت حتى لا يتلوث research/holdout_access.log.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
from btcpro.quant import data as qd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "market"
REAL_LOG = ROOT / "research" / "holdout_access.log"
UTC = "UTC"


# --------------------------------------------------------------------------- أدوات مساعدة

def make_bars(start: str, end: str, minutes: int = 5, seed: int = 7) -> pd.DataFrame:
    """شموع اصطناعية حتمية [start, end) بأعمدة ملف parquet الحقيقي."""
    idx = pd.date_range(start, end, freq=f"{minutes}min", tz=UTC, inclusive="left")
    rng = np.random.default_rng(seed)
    close = 30_000 + np.cumsum(rng.normal(0, 20, len(idx)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 15, len(idx))
    low = np.minimum(open_, close) - rng.uniform(0, 15, len(idx))
    vol = rng.uniform(1, 50, len(idx))
    return pd.DataFrame({
        "open_time": idx, "open": open_, "high": high, "low": low, "close": close, "volume": vol,
        "quote_volume": vol * close, "trades": rng.integers(10, 500, len(idx)),
        "taker_buy_base": vol * rng.uniform(0.2, 0.8, len(idx)), "taker_buy_quote": vol * close * 0.5,
    })


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """كل اختبار يكتب سجل HOLDOUT في مجلده المؤقت؛ السجل الحقيقي لا يُمَسّ."""
    monkeypatch.setattr(qd, "HOLDOUT_LOG", tmp_path / "holdout_access.log")


@pytest.fixture
def market(tmp_path, monkeypatch):
    """data/market اصطناعي: قطعتان من 5m حول حدّي الأقسام، وتنتهي الثانية في منتصف ساعة."""
    d = tmp_path / "market"
    d.mkdir()
    bars = pd.concat([
        make_bars("2023-12-30 00:00", "2024-01-03 00:00", seed=1),
        make_bars("2025-06-29 00:00", "2025-07-02 10:40", seed=2),      # آخر شمعة 5m: 10:35
    ], ignore_index=True)
    qd.write_parquet(bars, d / qd.FILES["spot_5m"], "open_time")
    qd.write_parquet(make_bars("2025-06-30 22:00", "2025-07-01 02:00", minutes=1, seed=3), d / qd.FILES["spot_1m"], "open_time")
    ft = pd.date_range("2023-12-30", "2025-07-02", freq="8h", tz=UTC)
    qd.write_parquet(pd.DataFrame({"funding_time": ft, "calc_time_ms": ft.as_unit("ms").asi8, "funding_rate": 1e-4,
                                   "interval_hours": 8.0}), d / qd.FILES["funding"], "funding_time")
    mt = pd.date_range("2025-06-30 12:00", "2025-07-01 12:00", freq="5min", tz=UTC)
    qd.write_parquet(pd.DataFrame({"time": mt, **{c: np.arange(len(mt), dtype=float) for c in qd.METRICS_RENAME.values()}}),
                     d / qd.FILES["metrics"], "time")
    days = pd.bdate_range("2018-12-24", "2025-07-04")
    t = (days.tz_localize(UTC) + pd.Timedelta(hours=14, minutes=30)).as_unit("s").asi8
    px = np.linspace(100, 200, len(days))
    macro = qd.macro_frame(t, px, px + 1, px - 1, px + 0.5, now="2026-01-01")
    qd.write_parquet(macro, d / qd.FILES["macro_ndx"], "date")
    qd.write_parquet(macro, d / qd.FILES["macro_dxy"], "date")
    monkeypatch.setattr(qd, "DATA_DIR", d)
    return d


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


# --------------------------------------------------------------------------- حدود الأقسام

def test_split_definitions_match_protocol():
    assert qd.SPLITS == {"dev": ("2019-01-01", "2023-12-31"), "val": ("2024-01-01", "2025-06-30"), "holdout": ("2025-07-01", None)}
    assert qd.split_bounds("dev") == (ts("2019-01-01"), ts("2024-01-01"))
    assert qd.split_bounds("val") == (ts("2024-01-01"), ts("2025-07-01"))
    assert qd.split_bounds("dev+val") == (ts("2019-01-01"), ts("2025-07-01"))
    assert qd.split_bounds("holdout") == (ts("2025-07-01"), None)
    assert qd.split_bounds("all") == (ts("2019-01-01"), None)
    with pytest.raises(ValueError):
        qd.split_bounds("test")


def test_split_boundaries_on_5m(market):
    dev, val = qd.load_klines("5m", "dev"), qd.load_klines("5m", "val")
    assert dev.index[0] == ts("2023-12-30 00:00") and dev.index[-1] == ts("2023-12-31 23:55")
    assert val.index[0] == ts("2024-01-01 00:00") and val.index[-1] == ts("2025-06-30 23:55")
    both = qd.load_klines("5m", "dev+val")
    assert len(both) == len(dev) + len(val) and both.index.max() < ts("2025-07-01")
    hold = qd.load_klines("5m", "holdout", purpose="unit test on synthetic data")
    assert hold.index[0] == ts("2025-07-01 00:00") and hold.index[-1] == ts("2025-07-02 10:35")
    everything = qd.load_klines("5m", "all", purpose="unit test on synthetic data")
    assert len(everything) == len(both) + len(hold)


@pytest.mark.parametrize("tf,last_val,first_hold", [
    ("15m", "2025-06-30 23:45", "2025-07-01 00:00"),
    ("30m", "2025-06-30 23:30", "2025-07-01 00:00"),
    ("1h", "2025-06-30 23:00", "2025-07-01 00:00"),
    ("4h", "2025-06-30 20:00", "2025-07-01 00:00"),
    ("1D", "2025-06-30 00:00", "2025-07-01 00:00"),
])
def test_split_boundaries_on_resampled_frames(market, tf, last_val, first_hold):
    val = qd.load_klines(tf, "val")
    assert val.index[0] == ts("2024-01-01 00:00") and val.index[-1] == ts(last_val)
    assert qd.load_klines(tf, "dev").index[-1] < ts("2024-01-01")
    hold = qd.load_klines(tf, "holdout", purpose="unit test on synthetic data")
    assert hold.index[0] == ts(first_hold)


def test_loader_schema(market):
    df = qd.load_klines("1h", "val")
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]
    assert all(str(t) == "float64" for t in df.dtypes)
    assert str(df.index.dtype) == "datetime64[ns, UTC]" and df.index.name == "open_time"
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates
    assert qd.load_klines("1d", "val").equals(qd.load_klines("1D", "val"))
    with pytest.raises(ValueError):
        qd.load_klines("2h", "val")
    with pytest.raises(ValueError):
        qd.load_klines("5m", "train")


def test_window_inside_split_never_escapes_it(market):
    w = qd.load_klines("5m", "val", start="2025-06-30 23:00", end="2025-07-01 06:00")
    assert w.index[0] == ts("2025-06-30 23:00") and w.index[-1] == ts("2025-06-30 23:55")
    w = qd.load_klines("1h", "holdout", purpose="unit test window", start="2025-07-01 00:20", end="2025-07-01 05:10")
    assert list(w.index) == list(pd.date_range("2025-07-01 01:00", "2025-07-01 04:00", freq="1h", tz=UTC))


def test_1m_only_where_it_exists(market):
    val = qd.load_klines("1m", "val")
    assert val.index[0] == ts("2025-06-30 22:00") and val.index[-1] == ts("2025-06-30 23:59")
    with pytest.raises(ValueError, match="no 1m bars"):
        qd.load_klines("1m", "dev")


# --------------------------------------------------------------------------- ختم HOLDOUT

LOADERS = [
    lambda split, **kw: qd.load_klines("5m", split, **kw),
    lambda split, **kw: qd.load_klines("1h", split, **kw),
    lambda split, **kw: qd.load_native_klines("1h", split, **kw),
    lambda split, **kw: qd.load_funding(split, **kw),
    lambda split, **kw: qd.load_metrics(split, **kw),
    lambda split, **kw: qd.load_macro("dxy", split, **kw),
    lambda split, **kw: qd.load_macro("ndx", split, **kw),
]


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("split", ["holdout", "all"])
@pytest.mark.parametrize("purpose", [None, "", "   \t"])
def test_sealed_splits_need_a_purpose_even_without_data(tmp_path, monkeypatch, loader, split, purpose):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path / "does-not-exist")     # الرفض يسبق أي قراءة
    with pytest.raises(PermissionError):
        loader(split) if purpose is None else loader(split, purpose=purpose)
    assert not qd.HOLDOUT_LOG.exists()


def test_open_splits_do_not_log(market):
    for split in ("dev", "val", "dev+val"):
        qd.load_klines("5m", split)
        qd.load_funding(split)
        qd.load_macro("ndx", split)
    qd.load_metrics("val")
    assert not qd.HOLDOUT_LOG.exists()


def test_holdout_access_is_logged(market):
    qd.load_klines("4h", "holdout", purpose="final judge:\n candidate X")
    qd.load_funding("all", purpose="second access")
    lines = qd.HOLDOUT_LOG.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    when, caller, purpose, tf, split, dataset = lines[0].split("\t")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", when)
    assert abs(pd.Timestamp(when) - pd.Timestamp.now(tz=UTC)) < pd.Timedelta(minutes=5)
    assert caller.startswith("tests/test_quant_data.py:") and caller.endswith(":test_holdout_access_is_logged")
    assert purpose == "final judge: candidate X"            # سطر واحد دائمًا
    assert (tf, split, dataset) == ("4h", "split=holdout", "dataset=klines")
    assert lines[1].split("\t")[2:] == ["second access", "funding", "split=all", "dataset=funding"]


def test_log_is_written_even_if_data_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="fetch_data.py"):
        qd.load_klines("5m", "holdout", purpose="attempt")
    assert "attempt" in qd.HOLDOUT_LOG.read_text(encoding="utf-8")


def test_other_datasets_respect_splits(market):
    f = qd.load_funding("val")
    assert f.index[0] == ts("2024-01-01 00:00") and f.index[-1] == ts("2025-06-30 16:00")
    assert qd.load_funding("dev").index[-1] == ts("2023-12-31 16:00")
    m = qd.load_metrics("val")
    assert m.index[-1] == ts("2025-06-30 23:55") and list(m.columns) == list(qd.METRICS_RENAME.values())
    assert qd.load_metrics("holdout", purpose="unit test").index[0] == ts("2025-07-01 00:00")
    # محاذاة لوقت افتتاح الشمعة: صف اللقطة 00:00 يصف شمعة 23:55 فينتمي إلى val
    a = qd.load_metrics("val", align_to_bar_open=True)
    assert a.index[0] == ts("2025-06-30 11:55") and a.index[-1] == ts("2025-06-30 23:55") and a.index.name == "open_time"
    assert len(a) == len(m) + 1 and a["oi"].iloc[1] == m["oi"].iloc[1] and a["oi"].iloc[-1] == m["oi"].iloc[-1] + 1
    h = qd.load_metrics("holdout", purpose="unit test", align_to_bar_open=True)
    assert h.index[0] == ts("2025-07-01 00:00") and not a.index.intersection(h.index).size
    # القيم المستحيلة (oi = 0 في أول صف اصطناعي) تصير NaN افتراضيًا وتبقى كما هي مع clean=False
    assert np.isnan(a["oi"].iloc[0]) and np.isnan(a["taker_ls_vol"].iloc[0]) and a["top_ls_accounts"].iloc[0] == 0
    assert qd.load_metrics("val", clean=False)["oi"].iloc[0] == 0 and m["oi"].isna().sum() == 1
    for name in ("dxy", "ndx"):
        dev, val = qd.load_macro(name, "dev"), qd.load_macro(name, "val")
        assert dev.index[0] == ts("2018-12-24") and dev.index[-1] == ts("2023-12-29")     # تاريخ ما قبل 2019 للتسخين
        assert val.index[0] == ts("2024-01-01") and val.index[-1] == ts("2025-06-30")
        assert qd.load_macro(name, "dev+val").index[-1] == ts("2025-06-30")
        assert qd.load_macro(name, "holdout", purpose="unit test").index[0] == ts("2025-07-01")
        assert (val["available_at"] == val.index + pd.Timedelta(days=1)).all()
    with pytest.raises(ValueError):
        qd.load_macro("spx")


# --------------------------------------------------------------------------- إعادة التجميع

def tiny() -> pd.DataFrame:
    """24 شمعة 5m (ساعتان) بقيم يسهل حسابها يدويًا."""
    idx = pd.date_range("2024-03-01 10:00", periods=24, freq="5min", tz=UTC)
    i = np.arange(24, dtype=float)
    return pd.DataFrame({"open": 100 + i, "high": 101 + i, "low": 99 + i, "close": 100.5 + i, "volume": 1 + i,
                         "quote_volume": 10 * (1 + i), "trades": 2 * (1 + i), "taker_buy_base": 0.5 * (1 + i)}, index=idx)


def test_resample_values_on_tiny_frame():
    out = qd.resample_ohlcv(tiny(), "1h")
    assert list(out.index) == [ts("2024-03-01 10:00"), ts("2024-03-01 11:00")]     # label=left
    a, b = out.iloc[0], out.iloc[1]
    assert (a.open, a.high, a.low, a.close) == (100.0, 112.0, 99.0, 111.5)
    assert (b.open, b.high, b.low, b.close) == (112.0, 124.0, 111.0, 123.5)
    assert a.volume == sum(range(1, 13)) and b.volume == sum(range(13, 25))
    assert a.quote_volume == 10 * 78 and a.trades == 2 * 78 and a.taker_buy_base == 0.5 * 78
    m15 = qd.resample_ohlcv(tiny(), "15m")
    assert len(m15) == 8 and m15.index[1] == ts("2024-03-01 10:15")
    assert (m15.iloc[1].open, m15.iloc[1].close, m15.iloc[1].high, m15.iloc[1].low) == (103.0, 105.5, 106.0, 102.0)
    assert qd.resample_ohlcv(tiny(), "5m").equals(tiny())
    with pytest.raises(ValueError):
        qd.resample_ohlcv(tiny(), "1m")


def test_bar_at_t_uses_only_its_own_window():
    """closed=left: شمعة 11:00 لا تدخل في شمعة 10:00، وتغيير المستقبل لا يغيّر الماضي."""
    base = tiny()
    changed = base.copy()
    changed.loc[ts("2024-03-01 11:00"):, ["open", "high", "low", "close", "volume"]] *= 5
    assert qd.resample_ohlcv(base, "1h").iloc[0].equals(qd.resample_ohlcv(changed, "1h").iloc[0])


def test_partial_edge_bars_are_never_emitted():
    df = tiny().iloc[:-1]                                   # ينقص 11:55 -> ساعة 11:00 ناقصة
    assert list(qd.resample_ohlcv(df, "1h").index) == [ts("2024-03-01 10:00")]
    assert qd.resample_ohlcv(df, "15m").index[-1] == ts("2024-03-01 11:30")
    assert qd.resample_ohlcv(df, "4h").empty and qd.resample_ohlcv(df, "1D").empty
    df = tiny().iloc[1:]                                    # يبدأ 10:05 -> ساعة 10:00 ناقصة
    assert list(qd.resample_ohlcv(df, "1h").index) == [ts("2024-03-01 11:00")]


def test_resample_refuses_a_source_finer_than_src_minutes():
    """إصلاح بعد المراجعة: resample_ohlcv كانت تثق بـ src_minutes (الافتراضي 5). مصدر 1m ينتهي عند
    10:56 كان يُعامل كأنه يغطي حتى 11:01 فتخرج شمعة 10:00 ناقصة كأنها مغلقة. الآن ValueError."""
    idx = pd.date_range("2024-03-05 08:00", "2024-03-05 10:56", freq="1min", tz=UTC)
    px = 60_000.0 + np.arange(len(idx), dtype=float)
    m1 = pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px + 0.25, "volume": 1.0}, index=idx)
    with pytest.raises(ValueError, match="src_minutes"):
        qd.resample_ohlcv(m1, "1h")                                   # نسي المستدعي src_minutes=1
    with pytest.raises(ValueError, match="src_minutes"):
        qd.resample_ohlcv(m1, "15m", src_minutes=3)
    out = qd.resample_ohlcv(m1, "1h", src_minutes=1)                  # القيمة الصحيحة: ساعة 10:00 لا تخرج
    assert list(out.index) == [ts("2024-03-05 08:00"), ts("2024-03-05 09:00")]
    assert out["close"].iloc[-1] == m1["close"].loc[ts("2024-03-05 09:59")]
    # الاتجاه المعاكس (مصدر أخشن من المعلَن) لا يسرّب: المدى المغطى يُقدَّر أقصر فتسقط شمعة لا أكثر
    m5 = m1[m1.index.minute % 5 == 0]                                 # 08:00 .. 10:55
    assert qd.resample_ohlcv(m5, "1h", src_minutes=1).index[-1] == ts("2024-03-05 09:00")
    # الفجوات داخل الشبكة مقبولة كما كانت
    assert len(qd.resample_ohlcv(tiny().drop(tiny().index[[3, 4]]), "1h")) == 2


def test_macro_asof_joins_on_available_at_never_on_the_date():
    """إصلاح بعد المراجعة: فهرس load_macro هو يوم الجلسة، والربط عليه يُظهر إغلاق اليوم من 00:00
    لليوم نفسه. macro_asof يربط على available_at <= إغلاق الشمعة."""
    t = [pd.Timestamp(d, tz=UTC).timestamp() for d in ("2024-03-04", "2024-03-05", "2024-03-06", "2024-03-08")]
    m = qd.macro_frame(t, [1, 2, 3, 4], [2, 3, 4, 5], [0, 1, 2, 3], [10.0, 20.0, 30.0, 40.0], [None] * 4,
                       now="2024-03-12").set_index("date")
    h1 = pd.date_range("2024-03-04 00:00", "2024-03-09 23:00", freq="1h", tz=UTC)
    j = qd.macro_asof(m, h1, 60, columns=["close"])
    assert list(j.columns) == ["close", "date", "available_at"] and j.index.equals(h1)
    # إغلاق جلسة 03-04 متاح عند 03-05 00:00: الشمعة 22:00 (تغلق 23:00) لا تراه، والشمعة 23:00 (تغلق 00:00) تراه
    assert j["close"].loc[: "2024-03-04 22:00"].isna().all() and j["available_at"].loc[: "2024-03-04 22:00"].isna().all()
    assert j["close"].loc["2024-03-04 23:00"] == 10.0 and j["date"].loc["2024-03-04 23:00"] == ts("2024-03-04")
    assert j["close"].loc["2024-03-05 22:00"] == 10.0 and j["close"].loc["2024-03-05 23:00"] == 20.0
    # لا جلسة يوم 03-07: آخر قيمة متاحة تبقى (30) حتى يتاح إغلاق 03-08 عند 03-09 00:00
    assert j["close"].loc["2024-03-08 22:00"] == 30.0 and j["close"].loc["2024-03-08 23:00"] == 40.0
    # الخاصية نفسها على كل الصفوف: available_at <= لحظة إغلاق الشمعة
    known = j["close"].notna()
    assert (j.loc[known, "available_at"] <= (h1 + pd.Timedelta(hours=1))[known.to_numpy()]).all()
    # الربط الساذج على التاريخ يسبق: يُظهر إغلاق 03-05 من أول ساعة فيه
    naive = m["close"].reindex(h1, method="ffill")
    assert naive.loc["2024-03-05 00:00"] == 20.0 and j["close"].loc["2024-03-05 00:00"] == 10.0
    # كل الأعمدة الرقمية افتراضيًا؛ وشموع 5m تأخذ القيمة عند الشمعة التي تغلق 00:00 بالضبط
    full = qd.macro_asof(m, h1, 60)
    assert {"open", "high", "low", "close", "volume", "date", "available_at"} <= set(full.columns)
    m5 = pd.date_range("2024-03-04 23:00", periods=24, freq="5min", tz=UTC)
    j5 = qd.macro_asof(m, m5, 5, columns=["close"])["close"]
    assert j5.loc[: "2024-03-04 23:50"].isna().all() and j5.loc["2024-03-04 23:55"] == 10.0
    # مدة الشمعة تُطابَق مع الفهرس: قيمة أكبر من الحقيقة كانت ستُظهر الإغلاق قبل أوانه
    with pytest.raises(ValueError, match="bar_minutes"):
        qd.macro_asof(m, h1, 240)
    with pytest.raises(ValueError):
        qd.macro_asof(m.drop(columns=["available_at"]), h1, 60)
    with pytest.raises(ValueError):
        qd.macro_asof(m, h1.tz_localize(None), 60)


def test_loader_drops_partial_last_bar_at_end_of_data(market):
    """ملف 5m ينتهي عند 10:35: لا شمعة 10:00 للساعة، ولا 08:00 للأربع ساعات، ولا 2025-07-02 لليومي."""
    kw = {"purpose": "unit test on synthetic data"}
    assert qd.load_klines("5m", "holdout", **kw).index[-1] == ts("2025-07-02 10:35")
    assert qd.load_klines("15m", "holdout", **kw).index[-1] == ts("2025-07-02 10:15")
    assert qd.load_klines("30m", "holdout", **kw).index[-1] == ts("2025-07-02 10:00")
    assert qd.load_klines("1h", "holdout", **kw).index[-1] == ts("2025-07-02 09:00")
    assert qd.load_klines("4h", "holdout", **kw).index[-1] == ts("2025-07-02 04:00")
    assert qd.load_klines("1D", "holdout", **kw).index[-1] == ts("2025-07-01 00:00")
    counts = qd.load_klines("1h", "holdout", with_counts=True, **kw)
    assert (counts["n_src"] == 12).all() and (counts["n_live"] == 12).all()
    assert list(qd.load_klines("5m", "val", with_counts=True).columns[-2:]) == ["n_src", "n_live"]


def test_gaps_are_exposed_not_filled():
    df = tiny().drop(tiny().index[3:9])                     # انقطاع 10:15..10:40
    gaps = qd.find_gaps(df, "5m")
    assert len(gaps) == 1
    g = gaps.iloc[0]
    assert (g.first_missing, g.last_missing, g.missing_bars) == (ts("2024-03-01 10:15"), ts("2024-03-01 10:40"), 6)
    assert (g.prev_bar, g.next_bar) == (ts("2024-03-01 10:10"), ts("2024-03-01 10:45"))
    m15 = qd.resample_ohlcv(df, "15m", with_counts=True)
    assert ts("2024-03-01 10:15") not in m15.index and ts("2024-03-01 10:30") not in m15.index   # لا تعبئة أمامية
    assert not m15.isna().any().any()
    h1 = qd.resample_ohlcv(df, "1h", with_counts=True)
    assert h1.loc[ts("2024-03-01 10:00"), "n_src"] == 6 and h1.loc[ts("2024-03-01 11:00"), "n_src"] == 12
    assert h1.loc[ts("2024-03-01 10:00"), "volume"] == df.loc[:ts("2024-03-01 10:55"), "volume"].sum()
    assert qd.find_gaps(tiny(), "5m").empty and qd.find_gaps(tiny().iloc[:1], "5m").empty
    # شموع التوقف (حجم صفر) تُعدّ في n_src لا في n_live
    halted = tiny()
    halted.iloc[12:15, halted.columns.get_loc("volume")] = 0.0
    c = qd.resample_ohlcv(halted, "1h", with_counts=True)
    assert c["n_src"].tolist() == [12, 12] and c["n_live"].tolist() == [12, 9]


def test_gap_at_window_edge_keeps_the_bar_inside_a_known_window(market):
    """ثغرة في أول الساعة لا تُسقط الشمعة ما دام مدى التغطية معروفًا (كما في شموع Binance الأصلية)."""
    bars = make_bars("2024-02-01 00:00", "2024-02-01 06:00").iloc[2:]          # تغيب 00:00 و 00:05
    qd.write_parquet(bars, market / qd.FILES["spot_5m"], "open_time")
    h1 = qd.load_klines("1h", "val", with_counts=True)
    assert h1.index[0] == ts("2024-02-01 00:00") and h1["n_src"].iloc[0] == 10


def test_ohlc_violations():
    df = tiny()
    assert not qd.ohlc_violations(df).any()
    df.iloc[2, df.columns.get_loc("high")] = df.iloc[2]["close"] - 1
    df.iloc[5, df.columns.get_loc("low")] = df.iloc[5]["open"] + 1
    df.iloc[7, df.columns.get_loc("close")] = np.nan
    assert list(np.flatnonzero(qd.ohlc_violations(df))) == [2, 5, 7]


# --------------------------------------------------------------------------- توحيد وحدة الطابع الزمني

def test_epoch_units_are_normalised_to_milliseconds():
    sec, ms = 1_735_689_600, 1_735_689_600_000                    # 2025-01-01 00:00:00 UTC
    assert [qd.epoch_unit(v) for v in (sec, ms, ms * 1000, ms * 10**6)] == ["s", "ms", "us", "ns"]
    out = qd.normalise_epoch_ms([sec, ms, ms * 1000, ms * 10**6, 1_546_300_800_000, 1_796_474_700])
    assert out.dtype == np.int64
    assert out.tolist() == [ms, ms, ms, ms, 1_546_300_800_000, 1_796_474_700_000]
    assert qd.normalise_epoch_ms([1_735_689_899_999_999]).tolist() == [1_735_689_899_999]     # close_time بالميكرو


KLINE_MS = b"""1735689600000,93576.00,93702.15,93537.50,93661.20,45.94160,1735689899999,4301907.48,7448,16.87967,1580504.06,0
1735689900000,93661.20,93678.02,93600.00,93607.10,71.94585,1735690199999,6736120.65,4165,16.66761,1560680.29,0
"""


def test_kline_csv_in_micro_and_milliseconds_parse_identically():
    micro = KLINE_MS.replace(b"000,93", b"000000,93").replace(b"99999,", b"99999999,")
    assert b"1735689600000000," in micro and b"1735689899999999," in micro
    a, b = qd.parse_kline_csv(KLINE_MS), qd.parse_kline_csv(micro)
    assert a.attrs["ts_units"] == ["ms"] and b.attrs["ts_units"] == ["us"]
    pd.testing.assert_frame_equal(a, b)
    assert a["open_time"].tolist() == [1735689600000, 1735689900000]
    assert pd.to_datetime(b["open_time"], unit="ms", utc=True)[0] == ts("2025-01-01 00:00")
    assert (b["close_time"] - b["open_time"] == 299_999).all()
    assert b["trades"].dtype == np.int64 and b["taker_buy_base"].tolist() == [16.87967, 16.66761]
    header = b"open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    pd.testing.assert_frame_equal(qd.parse_kline_csv(header + KLINE_MS), a)
    rest = [[int(x) if i in (0, 6, 8) else x for i, x in enumerate(line.split(","))] for line in KLINE_MS.decode().splitlines()]
    pd.testing.assert_frame_equal(qd.klines_from_rest(rest), a)


def test_funding_and_metrics_parsers():
    f = qd.parse_funding_csv(b"calc_time,funding_interval_hours,last_funding_rate\n1793491200000,8,0.0001\n1793520000003,8,-0.00002\n")
    assert f["funding_time"].tolist() == [ts("2026-11-01 00:00"), ts("2026-11-01 08:00")]      # 3ms تُقرَّب
    assert f["calc_time_ms"].tolist() == [1793491200000, 1793520000003] and f["funding_rate"].tolist() == [0.0001, -0.00002]
    m = qd.parse_metrics_csv(
        b"create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
        b"sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        b"2021-12-01 00:05:00,BTCUSDT,59192.9,3365451460.6,4.12,1.13,3.99,0.82\n"
        b"2021-12-01 00:00:00,BTCUSDT,59230.0,3372488777.5,4.15,1.13,4.02,\n")
    assert m["time"].tolist() == [ts("2021-12-01 00:05"), ts("2021-12-01 00:00")]
    assert m["oi"].tolist() == [59192.9, 59230.0] and np.isnan(m["taker_ls_vol"].iloc[1])


def test_macro_frame_dates_and_availability():
    t = [pd.Timestamp(s, tz=UTC).timestamp() for s in
         ("2024-03-03 23:00", "2024-03-05 00:00", "2024-03-06 14:30", "2024-03-07 21:00")]
    df = qd.macro_frame(t, [1, 2, 3, 4], [2, 3, 4, 5], [0, 1, 2, 3], [1.5, 2.5, 3.5, 4.5], [None] * 4, now="2024-03-08 12:00")
    # فتح مساء الأحد 23:00 = جلسة الاثنين؛ فتح 21:00 الخميس = جلسة الجمعة (لم تُغلق بعد عند now فتُحذف)
    assert df["date"].tolist() == [ts("2024-03-04"), ts("2024-03-05"), ts("2024-03-06")]
    assert df["available_at"].tolist() == [ts("2024-03-05"), ts("2024-03-06"), ts("2024-03-07")]
    assert df["volume"].isna().all() and df["close"].tolist() == [1.5, 2.5, 3.5]


def test_write_parquet_refuses_duplicates(tmp_path):
    bars = make_bars("2024-01-01", "2024-01-01 01:00")
    with pytest.raises(ValueError, match="duplicate"):
        qd.write_parquet(pd.concat([bars, bars.iloc[:1]]), tmp_path / "x.parquet", "open_time")


# --------------------------------------------------------------------------- سكربت التنزيل (بلا شبكة)

def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_data_under_test", ROOT / "scripts" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeResp:
    def __init__(self, body: bytes):
        self.body, self.text = body, body.decode("latin-1")

    def iter_content(self, n):
        yield self.body

    def close(self):
        pass


class FakeHttp:
    """خادم وهمي: قاموس url -> bytes. يعدّ الطلبات."""

    def __init__(self, files: dict[str, bytes]):
        self.files, self.calls = files, []

    def get(self, url, *, params=None, stream=False):
        self.calls.append(url)
        return FakeResp(self.files[url]) if url in self.files else None


def _zip(name: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, payload)
    return buf.getvalue()


def test_fetch_archive_verifies_checksums_and_resumes(tmp_path):
    fd = _fetch_module()
    rel = "spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2025-01.zip"
    url = f"{fd.ARCHIVE}/{rel}"
    blob = _zip("BTCUSDT-5m-2025-01.csv", KLINE_MS)
    good = FakeHttp({url: blob, url + ".CHECKSUM": f"{hashlib.sha256(blob).hexdigest()}  x.zip\n".encode()})
    res = fd.fetch_archive(good, rel, tmp_path)
    assert res["status"] == "downloaded" and res["verified"] and (tmp_path / rel).read_bytes() == blob
    assert qd.parse_kline_csv(fd.read_zip(tmp_path / rel))["open_time"].tolist() == [1735689600000, 1735689900000]
    # التشغيل الثاني: لا طلب شبكي واحد
    again = FakeHttp({})
    assert fd.fetch_archive(again, rel, tmp_path) == {"rel": rel, "status": "cached", "verified": True}
    assert again.calls == [] and fd.fetch_archive(None, rel, tmp_path)["status"] == "cached"
    # ملف تالف على القرص يُكتشف ويُعاد تنزيله
    (tmp_path / rel).write_bytes(blob[:-5] + b"xxxxx")
    assert fd.fetch_archive(good, rel, tmp_path)["status"] == "downloaded" and (tmp_path / rel).read_bytes() == blob
    # غير منشور -> absent، وبلا شبكة -> offline-missing
    assert fd.fetch_archive(FakeHttp({}), "spot/x/none.zip", tmp_path)["status"] == "absent"
    assert fd.fetch_archive(None, "spot/x/none.zip", tmp_path)["status"] == "offline-missing"


def test_fetch_archive_rejects_wrong_checksum(tmp_path, monkeypatch):
    fd = _fetch_module()
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    rel = "spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2025-02.zip"
    url = f"{fd.ARCHIVE}/{rel}"
    bad = FakeHttp({url: _zip("a.csv", KLINE_MS), url + ".CHECKSUM": b"00" * 32 + b"  x.zip\n"})
    with pytest.raises(RuntimeError, match="checksum-valid"):
        fd.fetch_archive(bad, rel, tmp_path)
    assert not (tmp_path / rel).exists() and not list(tmp_path.rglob("*.part"))


def _kline_rows(bars: pd.DataFrame, unit: int = 1) -> list[list]:
    """صفوف بصيغة Binance (12 حقلًا). unit=1 ملّي ثانية، unit=1000 ميكروثانية."""
    ms = bars["open_time"].dt.as_unit("ms").astype("int64").to_numpy()
    return [[int(o) * unit, f"{r.open:.2f}", f"{r.high:.2f}", f"{r.low:.2f}", f"{r.close:.2f}", f"{r.volume:.5f}",
             (int(o) + 300_000) * unit - 1, f"{r.quote_volume:.2f}", int(r.trades), f"{r.taker_buy_base:.5f}",
             f"{r.taker_buy_quote:.2f}", "0"] for o, r in zip(ms, bars.itertuples())]


def _csv(rows: list[list]) -> bytes:
    return "\n".join(",".join(str(x) for x in r) for r in rows).encode() + b"\n"


class FakeBinance(FakeHttp):
    """أرشيف + REST وهميان فوق سلسلة شموع واحدة؛ serverTime ثابت."""

    def __init__(self, files, bars, server_ms):
        super().__init__(files)
        self.rows, self.server_ms = _kline_rows(bars), server_ms

    def get(self, url, *, params=None, stream=False):
        if url.endswith("/time"):
            return type("R", (), {"json": lambda self_: {"serverTime": self.server_ms}})()
        if url.endswith("/klines"):
            self.calls.append(url)
            batch = [r for r in self.rows if r[0] >= params["startTime"] and r[0] <= self.server_ms][: params["limit"]]
            return type("R", (), {"json": lambda self_: batch})()
        return super().get(url, params=params, stream=stream)


def test_build_klines_monthly_daily_rest_and_offline_rebuild(tmp_path, monkeypatch):
    """شهري (ملّي ثم ميكرو) -> يومي للشهر غير المنشور -> REST لليوم غير المؤرشف، والشمعة المفتوحة تُحذف،
    ثم إعادة بناء بلا شبكة لا تفقد ذيل REST."""
    from argparse import Namespace
    from datetime import date

    fd = _fetch_module()
    monkeypatch.setattr(fd, "KLINES", {"spot_5m": ("5m", "2025-01")})
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    bars = make_bars("2025-01-01", "2025-03-03 00:15")                 # آخر شمعة 00:10 ما زالت مفتوحة
    server_ms = int(ts("2025-03-03 00:12").timestamp() * 1000)
    base = f"{fd.ARCHIVE}/spot"

    def pack(sel, name, unit):
        blob = _zip(name + ".csv", _csv(_kline_rows(bars[sel], unit)))
        return {name + ".zip": blob, name + ".zip.CHECKSUM": f"{hashlib.sha256(blob).hexdigest()}  {name}.zip\n".encode()}

    day = bars["open_time"].dt.strftime("%Y-%m-%d")
    files = {}
    for k, v in pack(day.str.startswith("2025-01"), "BTCUSDT-5m-2025-01", 1).items():
        files[f"{base}/monthly/klines/BTCUSDT/5m/{k}"] = v
    for k, v in pack(day.str.startswith("2025-02"), "BTCUSDT-5m-2025-02", 1000).items():
        files[f"{base}/monthly/klines/BTCUSDT/5m/{k}"] = v
    for k, v in pack(day == "2025-03-01", "BTCUSDT-5m-2025-03-01", 1000).items():
        files[f"{base}/daily/klines/BTCUSDT/5m/{k}"] = v
    http = FakeBinance(files, bars, server_ms)
    args = Namespace(workers=2, refresh_checksums=False, no_rest=False)
    out, raw, today = tmp_path / "market", tmp_path / "market" / "raw", date(2025, 3, 3)
    info = fd.build_klines("spot_5m", http, raw, out, fd.Absent({}, today, False), args, today)

    expected = bars[bars["open_time"] <= ts("2025-03-03 00:05")]
    assert info["rows"] == len(expected) and info["missing_bars_total"] == 0 and info["duplicates_dropped"] == 0
    assert (info["monthly_files"], info["daily_files"], info["rest_rows"]) == (2, 1, 288 + 2)
    assert info["months_without_monthly_file"] == ["2025-03"] and info["checksum_verified"] == 3
    assert info["ts_unit_file_ends"] == {"ms": 1, "us": 2}
    assert info["last_open"].startswith("2025-03-03T00:05")
    monkeypatch.setattr(qd, "DATA_DIR", out)
    got = qd.load_klines("5m", "val")
    assert got.index.equals(pd.DatetimeIndex(expected["open_time"]).as_unit("ns")) and qd.find_gaps(got, "5m").empty
    assert np.allclose(got["close"], expected["close"].round(2)) and np.allclose(got["trades"], expected["trades"])
    assert qd.load_klines("1h", "val").index[-1] == ts("2025-03-02 23:00")       # ساعة 00:00 ناقصة فلا تُصدر

    again = fd.build_klines("spot_5m", None, raw, out, fd.Absent({}, today, False), args, today)   # --offline
    assert again["rows"] == info["rows"] and again["rest_rows"] == 290 and again["rest_rows_fetched_this_run"] == 0
    assert qd.load_klines("5m", "val").equals(got)


def test_fetch_calendar_helpers():
    fd = _fetch_module()
    from datetime import date
    assert fd.months("2024-11", date(2025, 2, 3)) == ["2024-11", "2024-12", "2025-01", "2025-02"]
    assert fd.days_of("2024-02", date(2030, 1, 1))[-1] == "2024-02-29" and fd.days_of("2025-02", date(2025, 2, 3)) == ["2025-02-01", "2025-02-02", "2025-02-03"]
    assert fd.month_end("2024-12") == date(2024, 12, 31)
    cols = fd._find_columns([{"type": "text", "text": '{"bars": {"t": [1], "o": [1], "h": [1], "l": [1], "c": [1], "v": [null]}}'}])
    assert cols["t"] == [1]


def test_no_order_execution_code_in_data_layer():
    """قاعدة المشروع: تحليل فقط. لا نقاط نهاية أوامر/حساب ولا مفاتيح API في طبقة البيانات."""
    for path in (ROOT / "btcpro" / "quant" / "data.py", ROOT / "scripts" / "fetch_data.py"):
        src = path.read_text(encoding="utf-8").lower()
        for banned in ("/api/v3/order", "/fapi/", "x-mbx-apikey", "api_secret", "signature=", "order_send"):
            assert banned not in src, f"{banned} found in {path.name}"


# --------------------------------------------------------------------------- بيانات حقيقية (تُتخطّى إن غابت)

def _need(*names: str) -> None:
    missing = [n for n in names if not (REAL_DIR / qd.FILES[n]).exists()]
    if missing:
        pytest.skip(f"data/market missing {missing}; run python scripts/fetch_data.py")


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setattr(qd, "DATA_DIR", REAL_DIR)
    before = REAL_LOG.read_bytes() if REAL_LOG.exists() else None
    yield
    assert (REAL_LOG.read_bytes() if REAL_LOG.exists() else None) == before      # لم يُفتح HOLDOUT


def test_real_5m_structure_dev_val(real):
    _need("spot_5m")
    dev, val = qd.load_klines("5m", "dev"), qd.load_klines("5m", "val")
    assert dev.index[0] == ts("2019-01-01 00:00") and dev.index[-1] == ts("2023-12-31 23:55")
    assert val.index[0] == ts("2024-01-01 00:00") and val.index[-1] == ts("2025-06-30 23:55")
    for df in (dev, val):
        assert df.index.is_monotonic_increasing and not df.index.has_duplicates
        assert (df.index.asi8 % (300 * 10**9) == 0).all()
        assert not df.isna().any().any() and not qd.ohlc_violations(df).any()
    # ملفات 2025 بالميكروثانية: لو لم تُوحَّد لما وُجدت شموع 2025 أصلًا أو لخرجت عن المدى
    y2025 = val.loc["2025-01-01":"2025-06-30"]
    assert len(y2025) == 181 * 288 and qd.find_gaps(y2025, "5m").empty


@pytest.mark.parametrize("tf", ["1h", "1D"])
def test_real_resample_matches_native(real, tf):
    """الفهرس والأسعار يطابقان شموع Binance الأصلية تمامًا. الأحجام تختلف في شموع معدودة موثّقة
    في docs/DATA_QUALITY.md (تناقض داخل أرشيف Binance نفسه بين الأطر)، فنحدّها ولا نتجاهلها."""
    _need("spot_5m", "spot_1h", "spot_1d")
    mine, native = qd.load_klines(tf, "dev+val"), qd.load_native_klines(tf, "dev+val")
    assert mine.index.equals(native.index)
    for col in ("open", "high", "low", "close"):
        assert (mine[col] == native[col]).all(), col
    for col in ("volume", "quote_volume", "taker_buy_base", "trades"):
        differ = ~np.isclose(mine[col], native[col], rtol=1e-9, atol=1e-6)
        assert differ.sum() <= 10, (col, int(differ.sum()))
        assert ((mine[col] - native[col]).abs()[differ] / native[col][differ]).max() < 0.05 if differ.any() else True


def test_real_1m_rebuilds_5m(real):
    _need("spot_5m", "spot_1m")
    m1 = qd.load_klines("1m", "val", start="2025-03-01", end="2025-04-01")
    m5 = qd.load_klines("5m", "val", start="2025-03-01", end="2025-04-01")
    rebuilt = qd.resample_ohlcv(m1, "5m", src_minutes=1)
    assert rebuilt.index.equals(m5.index)
    assert (rebuilt[["open", "high", "low", "close"]] == m5[["open", "high", "low", "close"]]).all().all()
    assert np.allclose(rebuilt["volume"], m5["volume"], rtol=1e-9, atol=1e-6)


def test_real_derivatives_and_macro_respect_seal(real):
    _need("funding", "metrics")
    end = ts("2025-07-01")
    f, m = qd.load_funding("dev+val"), qd.load_metrics("dev+val")
    assert f.index.max() < end and m.index.max() < end
    assert f.index.is_monotonic_increasing and not f.index.has_duplicates
    assert m.index.is_monotonic_increasing and not m.index.has_duplicates
    for name in ("dxy", "ndx"):
        if (REAL_DIR / qd.FILES[f"macro_{name}"]).exists():
            x = qd.load_macro(name, "dev+val")
            assert x.index.max() < end and (x["available_at"] > x.index).all()
