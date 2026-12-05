"""طبقة البيانات الكمية لمشروع BTC INTELLIGENCE PRO (تحليل فقط، لا تنفيذ أوامر).

القواعد التي تفرضها هذه الوحدة:
  * كل الأوقات UTC، والشموع مفهرسة بوقت **الافتتاح**، ولا تُحفظ إلا الشموع **المغلقة**.
  * التقسيم الزمني ثابت (SPLITS). قسم HOLDOUT مختوم: تحميله (أو تحميل "all") يتطلب
    purpose نصيًا غير فارغ ويُسجَّل في research/holdout_access.log، وإلا PermissionError.
  * الأطر الأعلى تُبنى من شموع 5m (label=left, closed=left). لا تُصدر شمعة أخيرة ناقصة.
  * الفجوات (انقطاعات Binance الحقيقية) لا تُملأ أبدًا: الشمعة المفقودة = صف غائب.
    استعمل find_gaps() لكشفها، و with_counts=True لمعرفة عدد شموع 5m داخل كل شمعة مجمَّعة.

الملفات تُنشأ بـ `python scripts/fetch_data.py` داخل data/market/ (خارج git).
"""
from __future__ import annotations

import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BTCPRO_DATA_DIR") or ROOT / "data" / "market")
HOLDOUT_LOG = Path(os.environ.get("BTCPRO_HOLDOUT_LOG") or ROOT / "research" / "holdout_access.log")

# حدود الأقسام بتواريخ UTC شاملة للطرفين (docs/RESEARCH_PROTOCOL.md). None = حتى آخر البيانات.
SPLITS: dict[str, tuple[str, str | None]] = {
    "dev": ("2019-01-01", "2023-12-31"),
    "val": ("2024-01-01", "2025-06-30"),
    "holdout": ("2025-07-01", None),
}
VALID_SPLITS = ("dev", "val", "dev+val", "holdout", "all")
SEALED_SPLITS = ("holdout", "all")          # تتطلب purpose وتُسجَّل

TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1D": 1440}
KLINE_COLS = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]
RAW_KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                  "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        "quote_volume": "sum", "trades": "sum", "taker_buy_base": "sum", "taker_buy_quote": "sum"}

FILES = {
    "spot_5m": "btcusdt_spot_5m.parquet",
    "spot_1m": "btcusdt_spot_1m.parquet",
    "spot_1h": "btcusdt_spot_1h_native.parquet",     # للمطابقة مع إعادة التجميع فقط
    "spot_1d": "btcusdt_spot_1d_native.parquet",     # للمطابقة مع إعادة التجميع فقط
    "funding": "btcusdt_um_funding.parquet",
    "metrics": "btcusdt_um_metrics.parquet",
    "macro_dxy": "macro_dxy_1d.parquet",
    "macro_ndx": "macro_ndx_1d.parquet",
}
# أسماء أعمدة metrics في ملفات Binance -> أسماء أوضح
METRICS_RENAME = {
    "sum_open_interest": "oi",                               # الفائدة المفتوحة (BTC)
    "sum_open_interest_value": "oi_value",                   # الفائدة المفتوحة (USDT)
    "count_toptrader_long_short_ratio": "top_ls_accounts",   # كبار المتداولين، نسبة حسابات long/short
    "sum_toptrader_long_short_ratio": "top_ls_positions",    # كبار المتداولين، نسبة مراكز long/short
    "count_long_short_ratio": "global_ls_accounts",          # كل الحسابات، نسبة long/short
    "sum_taker_long_short_vol_ratio": "taker_ls_vol",        # حجم شراء/بيع المبادِر (taker)
}


# --------------------------------------------------------------------------- الأقسام والختم

def split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """(البداية شاملة، النهاية غير شاملة أو None) بتوقيت UTC."""
    if split not in VALID_SPLITS:
        raise ValueError(f"unknown split {split!r}; valid: {', '.join(VALID_SPLITS)}")
    first, last = {"dev+val": ("dev", "val"), "all": ("dev", "holdout")}.get(split, (split, split))
    start = pd.Timestamp(SPLITS[first][0], tz="UTC")
    last_day = SPLITS[last][1]
    end = None if last_day is None else pd.Timestamp(last_day, tz="UTC") + pd.Timedelta(days=1)
    return start, end


def _caller() -> str:
    """أول إطار خارج هذا الملف، بمسار نسبي للمستودع (لا مسارات مطلقة في سجل علني)."""
    here = Path(__file__).resolve()
    f = sys._getframe(1)
    while f is not None:
        try:
            p = Path(f.f_code.co_filename).resolve()
        except OSError:
            p = Path(f.f_code.co_filename)
        if p != here:
            try:
                name = p.relative_to(ROOT).as_posix()
            except ValueError:
                name = p.name
            return f"{name}:{f.f_lineno}:{f.f_code.co_name}"
        f = f.f_back
    return "unknown"


def _authorise(split: str, purpose: str | None, *, tf: str, dataset: str) -> None:
    """بوابة HOLDOUT: تُنفَّذ قبل أي قراءة من القرص."""
    if split not in VALID_SPLITS:
        raise ValueError(f"unknown split {split!r}; valid: {', '.join(VALID_SPLITS)}")
    if split not in SEALED_SPLITS:
        return
    if not isinstance(purpose, str) or not purpose.strip():
        raise PermissionError(
            f"split={split!r} is sealed (HOLDOUT from {SPLITS['holdout'][0]}). Pass a non-empty "
            "purpose=...; every access is logged in research/holdout_access.log")
    clean = " ".join(purpose.split())
    line = "\t".join([datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), _caller(), clean,
                      tf, f"split={split}", f"dataset={dataset}"])
    log = Path(HOLDOUT_LOG)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# --------------------------------------------------------------------------- توحيد الطوابع الزمنية

def epoch_unit(value) -> str:
    """وحدة طابع زمني (s/ms/us/ns) من مقداره. صالح لتواريخ 1973..5138."""
    v = abs(int(value))
    return "s" if v < 10**11 else "ms" if v < 10**14 else "us" if v < 10**17 else "ns"


def normalise_epoch_ms(values) -> np.ndarray:
    """تحويل طوابع epoch (ثوانٍ/ملّي/ميكرو/نانو، وحتى لو اختلطت) إلى ملّي ثانية int64.

    ملفات Binance الفورية من 2025-01 صارت بالميكروثانية بعد أن كانت بالملّي ثانية.
    """
    a = np.asarray(values, dtype="int64").copy()
    mag = np.abs(a)
    ns, us, sec = mag >= 10**17, (mag >= 10**14) & (mag < 10**17), mag < 10**11
    a[ns] //= 10**6
    a[us] //= 10**3
    a[sec] *= 1000
    return a


# --------------------------------------------------------------------------- تحليل ملفات Binance الخام

def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """CSV شموع Binance (مع ترويسة أو بدونها) -> إطار بأعمدة ثابتة و open_time بالملّي ثانية."""
    has_header = not raw.lstrip()[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=RAW_KLINE_COLS)
    return _klines_frame(df)


def klines_from_rest(rows: list) -> pd.DataFrame:
    """ردّ ‎/api/v3/klines‎ (قوائم من 12 عنصرًا) -> الإطار نفسه."""
    return _klines_frame(pd.DataFrame(rows, columns=RAW_KLINE_COLS))


def _klines_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "open_time": normalise_epoch_ms(df["open_time"]),
        "close_time": normalise_epoch_ms(df["close_time"]),
    })
    for c in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
        out[c] = pd.to_numeric(df[c].to_numpy(), errors="raise").astype("float64")
    out["trades"] = pd.to_numeric(df["trades"].to_numpy(), errors="raise").astype("int64")
    units = sorted({epoch_unit(v) for v in df["open_time"].iloc[[0, -1]]}) if len(df) else []
    out.attrs["ts_units"] = units
    return out[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades",
                "taker_buy_base", "taker_buy_quote", "close_time"]]


def parse_funding_csv(raw: bytes) -> pd.DataFrame:
    """calc_time,funding_interval_hours,last_funding_rate -> funding_time (مقرَّب لأقرب دقيقة)."""
    df = pd.read_csv(io.BytesIO(raw))
    ms = normalise_epoch_ms(df["calc_time"])
    return pd.DataFrame({
        "funding_time": pd.to_datetime((ms + 30_000) // 60_000 * 60_000, unit="ms", utc=True),
        "calc_time_ms": ms,
        "funding_rate": df["last_funding_rate"].astype("float64").to_numpy(),
        "interval_hours": df["funding_interval_hours"].astype("float64").to_numpy(),
    })


def parse_metrics_csv(raw: bytes) -> pd.DataFrame:
    """ملف metrics اليومي (صفوف كل 5 دقائق، قد تكون غير مرتبة) -> time + أعمدة رقمية."""
    df = pd.read_csv(io.BytesIO(raw))
    out = pd.DataFrame({"time": pd.to_datetime(df["create_time"], utc=True).dt.as_unit("ms")})
    for src, dst in METRICS_RENAME.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce").astype("float64").to_numpy()
    return out


# --------------------------------------------------------------------------- parquet

def write_parquet(df: pd.DataFrame, path: Path, time_col: str) -> None:
    """كتابة ذرّية، مرتبة زمنيًا، بمجموعات صفوف صغيرة ليعمل ترشيح الأقسام عند القراءة."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = df.sort_values(time_col).reset_index(drop=True)
    if df[time_col].duplicated().any():
        raise ValueError(f"duplicate {time_col} values; refuse to write {path}")
    ts = df[time_col]
    ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    df = df.assign(**{time_col: ts.dt.as_unit("ms")})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd",
                   row_group_size=50_000)
    os.replace(tmp, path)


def _path(name: str) -> Path:
    p = Path(DATA_DIR) / FILES[name]
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Run: python scripts/fetch_data.py")
    return p


def dataset_coverage(name: str, time_col: str = "open_time") -> tuple[pd.Timestamp, pd.Timestamp, int]:
    """(أول وقت، آخر وقت، عدد الصفوف) من بيانات parquet الوصفية فقط: لا تُقرأ أي قيمة سعرية."""
    import pyarrow.parquet as pq

    md = pq.ParquetFile(_path(name)).metadata
    col = md.schema.names.index(time_col)
    stats = [md.row_group(i).column(col).statistics for i in range(md.num_row_groups)]
    lo, hi = min(s.min for s in stats), max(s.max for s in stats)
    return _utc(lo), _utc(hi), md.num_rows


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _read(name: str, lo, hi, time_col: str) -> pd.DataFrame:
    """قراءة [lo, hi) فقط. الترشيح يتم داخل قارئ parquet فلا تصل صفوف HOLDOUT إلى الذاكرة لغير طالبها."""
    import pyarrow.parquet as pq

    filters = []
    if lo is not None:
        filters.append((time_col, ">=", _utc(lo)))
    if hi is not None:
        filters.append((time_col, "<", _utc(hi)))
    df = pq.read_table(_path(name), filters=filters or None).to_pandas()
    idx = pd.DatetimeIndex(df.pop(time_col))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx.as_unit("ns").rename(time_col)
    return df.sort_index()


def _window(split: str, start, end) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    lo, hi = split_bounds(split)
    if start is not None:
        lo = max(lo, _utc(start))
    if end is not None:
        hi = _utc(end) if hi is None else min(hi, _utc(end))
    return lo, hi


# --------------------------------------------------------------------------- إعادة التجميع والفجوات

def canon_tf(tf: str) -> str:
    t = "1D" if str(tf).lower() in ("1d", "d") else str(tf).lower()
    if t not in TF_MINUTES:
        raise ValueError(f"unknown timeframe {tf!r}; valid: {', '.join(TF_MINUTES)}")
    return t


def resample_ohlcv(df: pd.DataFrame, tf: str, *, src_minutes: int = 5, lo=None, hi=None,
                   with_counts: bool = False) -> pd.DataFrame:
    """تجميع شموع مفهرسة بوقت الافتتاح إلى إطار أعلى (label=left, closed=left، حدود UTC).

    * [lo, hi) هو المدى الذي تغطيه البيانات المصدر فعلًا؛ الافتراضي من أول شمعة إلى نهاية آخر شمعة.
      أي شمعة مجمَّعة تخرج عن هذا المدى (أول/آخر شمعة ناقصة) تُحذف.
    * الشموع التي لا تحوي أي شمعة مصدر لا تُصدر (لا تعبئة أمامية). الشمعة التي ينقصها بعض
      شموع المصدر بسبب انقطاع تُبنى مما وُجد (كما تفعل Binance في شموعها الأصلية).
    * with_counts=True يضيف n_src (عدد شموع المصدر الموجودة) و n_live (ما حجمه > 0 منها؛
      Binance تضع أحيانًا شموعًا مسطّحة بحجم صفر أثناء توقف التداول). الشمعة "سليمة" إذا
      n_live == دقائق الإطار / دقائق المصدر.
    * src_minutes يحدد نهاية المدى المغطى (آخر شمعة + src_minutes)، فيُتحقق منه مقابل الفهرس:
      كل طابع زمني يجب أن يقع على شبكة src_minutes، وإلا ValueError. (قبل مراجعة 2026-12 كانت
      شموع 1m تُقبل بالقيمة الافتراضية 5 فتخرج شمعة أخيرة ناقصة كأنها مغلقة.) الاتجاه المعاكس
      (مصدر أخشن من المعلَن) لا يسرّب: تُحذف الشمعة الأخيرة فقط.
    """
    tf = canon_tf(tf)
    minutes = TF_MINUTES[tf]
    if minutes < src_minutes or minutes % src_minutes:
        raise ValueError(f"cannot build {tf} from {src_minutes}m bars")
    cols = [c for c in df.columns if c in _AGG]
    if df.empty:
        out = df[cols].copy()
        return out.assign(n_src=np.array([], dtype="int64"), n_live=np.array([], dtype="int64")) if with_counts else out
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("source index must be strictly increasing")
    off_grid = pd.DatetimeIndex(df.index).as_unit("ns").asi8 % (int(src_minutes) * 60 * 10**9) != 0
    if off_grid.any():
        raise ValueError(
            f"source bars are not on the {src_minutes}-minute grid ({int(off_grid.sum())} of {len(df)} open "
            f"times, first {df.index[int(np.argmax(off_grid))]}): the source is finer than src_minutes="
            f"{src_minutes}, so the end of the covered range would be overstated and a PARTIAL last bar "
            "would be emitted as closed. Pass the true src_minutes (e.g. src_minutes=1 for 1m bars).")
    step, width = pd.Timedelta(minutes=src_minutes), pd.Timedelta(minutes=minutes)
    lo = df.index[0] if lo is None else _utc(lo)
    hi = df.index[-1] + step if hi is None else _utc(hi)
    grouped = df[cols].resample(width, label="left", closed="left", origin="epoch")
    out = grouped.agg({c: _AGG[c] for c in cols})
    n = grouped.size()
    keep = (n.to_numpy() > 0) & (out.index >= lo) & (out.index + width <= hi)
    out = out[keep].astype("float64")
    if with_counts:
        out["n_src"] = n.to_numpy()[keep].astype("int64")
        traded = df["volume"] > 0 if "volume" in df.columns else pd.Series(True, index=df.index)
        live = traded.resample(width, label="left", closed="left", origin="epoch").sum()
        out["n_live"] = live.to_numpy()[keep].astype("int64")
    return out


def find_gaps(index, tf: str) -> pd.DataFrame:
    """كل فجوة (شمعة مفقودة فأكثر) في فهرس شموع: أول/آخر شمعة مفقودة وعددها والشمعتان المحيطتان."""
    idx = pd.DatetimeIndex(index.index if isinstance(index, (pd.DataFrame, pd.Series)) else index)
    step = pd.Timedelta(minutes=TF_MINUTES[canon_tf(tf)])
    if len(idx) < 2:
        pos = np.array([], dtype=int)
    else:
        delta = idx[1:] - idx[:-1]
        pos = np.flatnonzero(delta > step)
    prev_bar, next_bar = idx[pos], idx[pos + 1] if len(pos) else idx[:0]
    return pd.DataFrame({
        "first_missing": prev_bar + step,
        "last_missing": next_bar - step,
        "missing_bars": ((next_bar - prev_bar) // step - 1).astype("int64"),
        "prev_bar": prev_bar,
        "next_bar": next_bar,
    })


def ohlc_violations(df: pd.DataFrame) -> pd.Series:
    """True حيث تخالف الشمعة high>=max(o,c) أو low<=min(o,c) أو high>=low أو سعر <= 0 أو NaN."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    bad = (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    return bad | df[["open", "high", "low", "close"]].isna().any(axis=1)


# --------------------------------------------------------------------------- واجهات التحميل

def load_klines(tf: str, split: str = "dev", *, purpose: str | None = None, start=None, end=None,
                with_counts: bool = False) -> pd.DataFrame:
    """شموع BTCUSDT الفورية (Binance) للقسم المطلوب، مفهرسة بوقت الافتتاح UTC (datetime64[ns, UTC]).

    tf: 1m (من ملف 1m، متاح من 2024-01-01 فقط) أو 5m أو 15m/30m/1h/4h/1D (مجمَّعة من 5m).
    split: dev | val | dev+val | holdout | all. الأخيران يتطلبان purpose ويُسجَّلان.
    start/end: نافذة اختيارية داخل القسم (تُقرَّب إلى حدود الإطار؛ end غير شامل).
    الأعمدة (float64): open, high, low, close, volume, quote_volume, trades, taker_buy_base.
    with_counts=True يضيف n_src و n_live (انظر resample_ohlcv) لكشف الشموع المتأثرة بانقطاع.
    الفجوات لا تُملأ. آخر شمعة ناقصة لا تُصدر أبدًا.
    """
    tf = canon_tf(tf)
    _authorise(split, purpose, tf=tf, dataset="klines")
    width = pd.Timedelta(minutes=TF_MINUTES[tf])
    lo, hi = _window(split, start, end)
    lo = lo.ceil(width)
    hi = None if hi is None else hi.floor(width)
    name, src_minutes = ("spot_1m", 1) if tf == "1m" else ("spot_5m", 5)
    raw = _read(name, lo, hi, "open_time")
    df = raw[[c for c in KLINE_COLS if c in raw.columns]].astype("float64")
    if df.empty:
        first, last, _ = dataset_coverage(name)
        raise ValueError(f"no {tf} bars in split={split!r} window [{lo}, {hi}); "
                         f"{FILES[name]} starts at {first}")
    if TF_MINUTES[tf] == src_minutes:
        out = df.assign(n_src=1, n_live=(df["volume"] > 0).astype("int64")) if with_counts else df
    else:
        # مدى التغطية المعروف: حتى نهاية النافذة إن كان الملف يمتد بعدها، وإلا حتى نهاية آخر شمعة مصدر.
        _, last, _ = dataset_coverage(name)
        data_end = last + pd.Timedelta(minutes=src_minutes)
        cover_hi = data_end if hi is None else min(hi, data_end)
        out = resample_ohlcv(df, tf, src_minutes=src_minutes, lo=lo, hi=cover_hi, with_counts=with_counts)
    out.attrs.update({"tf": tf, "split": split, "source": FILES[name]})
    return out


def load_native_klines(tf: str, split: str = "dev", *, purpose: str | None = None) -> pd.DataFrame:
    """شموع 1h أو 1D الأصلية من Binance. للمطابقة مع إعادة التجميع فقط، لا للبحث."""
    tf = canon_tf(tf)
    if tf not in ("1h", "1D"):
        raise ValueError("native klines are stored for 1h and 1D only")
    _authorise(split, purpose, tf=tf, dataset="klines-native")
    lo, hi = split_bounds(split)
    raw = _read("spot_1h" if tf == "1h" else "spot_1d", lo, hi, "open_time")
    return raw[[c for c in KLINE_COLS if c in raw.columns]].astype("float64")


def load_funding(split: str = "dev", *, purpose: str | None = None) -> pd.DataFrame:
    """معدلات تمويل عقود BTCUSDT الدائمة (USD-M). الفهرس funding_time = لحظة التسوية (UTC).

    الأعمدة: funding_rate (كسر عشري لكل فترة)، interval_hours. القيمة عند T تُعرف عند T
    لا قبلها: لا تُلصق بشمعة تُغلق قبل T.
    """
    _authorise(split, purpose, tf="funding", dataset="funding")
    lo, hi = split_bounds(split)
    df = _read("funding", lo, hi, "funding_time")
    return df[["funding_rate", "interval_hours"]].astype("float64")


def load_metrics(split: str = "dev", *, purpose: str | None = None, align_to_bar_open: bool = False,
                 clean: bool = True) -> pd.DataFrame:
    """مقاييس عقود BTCUSDT (USD-M) كل 5 دقائق: الفائدة المفتوحة ونسب long/short.

    الفهرس time = وقت اللقطة (UTC). الأعمدة: oi, oi_value, top_ls_accounts, top_ls_positions,
    global_ls_accounts, taker_ls_vol (انظر METRICS_RENAME). صف اللحظة T يلخّص الفترة [T-5m, T)
    ويُعرف عند T (تحقّقنا من ذلك على taker_ls_vol مقابل شموع العقود، docs/DATA_QUALITY.md):
    أي أنه متاح عند **إغلاق** شمعة 5m التي افتتاحها T-5m، لا عند افتتاح شمعة T.
    align_to_bar_open=True يزيح الفهرس 5 دقائق للخلف ليطابق فهرس الشموع (وقت الافتتاح)، فيصير
    الصف كأعمدة الشمعة نفسها: لا يُستعمل إلا بعد إغلاقها.
    clean=True (الافتراضي) يحوّل القيم المستحيلة في ملفات Binance (oi/oi_value/taker_ls_vol <= 0)
    إلى NaN؛ clean=False يعيد القيم كما هي. الصفوف المفقودة لا تُملأ أبدًا، وأعمدة النسب فيها
    NaN كثير في 2022 (docs/DATA_QUALITY.md).
    """
    _authorise(split, purpose, tf="5m", dataset="metrics")
    lo, hi = split_bounds(split)
    shift = pd.Timedelta(minutes=5 if align_to_bar_open else 0)
    df = _read("metrics", lo + shift, None if hi is None else hi + shift, "time").astype("float64")
    if align_to_bar_open:
        df.index = (df.index - shift).rename("open_time")
    if clean:
        for c in ("oi", "oi_value", "taker_ls_vol"):
            df[c] = df[c].where(df[c] > 0)
    return df


def load_macro(name: str, split: str = "dev", *, purpose: str | None = None) -> pd.DataFrame:
    """شموع يومية لسوق مرتبط: "dxy" (TVC:DXY) أو "ndx" (NASDAQ:NDX)، مصدرها TradingView.

    الفهرس date = يوم الجلسة (منتصف الليل UTC). الأعمدة: open, high, low, close, volume,
    و available_at = أول لحظة UTC يُعدّ فيها إغلاق ذلك اليوم معروفًا بأمان (منتصف ليل اليوم
    التالي UTC). **اربط دائمًا على available_at** لا على date حتى لا يتسرب إغلاق اليوم إلى ساعاته.
    الربط الوحيد المدعوم بالشموع هو ``macro_asof(frame, bar_index, bar_minutes)``. الصيغة
    المعتادة ``m["close"].reindex(bars.index, method="ffill")`` تربط على date فتُظهر إغلاق اليوم
    من 00:00 UTC لليوم نفسه: في مراجعة 2026-12 حملت 66% إلى 68% من شموع 1h في VAL إغلاقًا لم
    يكن متاحًا بعد (وسيط 12 ساعة قبل أوانه، وأقصاه 23).
    قواعد الأقسام نفسها (حسب date)، مع فرق واحد: dev و dev+val و all تشمل التاريخ السابق
    لـ 2019 (للتسخين فقط؛ لا توجد شموع BTC قبله).
    """
    key = f"macro_{str(name).lower()}"
    if key not in FILES:
        raise ValueError(f"unknown macro series {name!r}; valid: dxy, ndx")
    _authorise(split, purpose, tf="1D", dataset=key)
    lo, hi = split_bounds(split)
    if split in ("dev", "dev+val", "all"):
        lo = None
    df = _read(key, lo, hi, "date")
    cols = ["open", "high", "low", "close", "volume"]
    out = df[cols].astype("float64")
    out["available_at"] = pd.DatetimeIndex(df["available_at"]).tz_convert("UTC").as_unit("ns")
    return out


def macro_asof(macro: pd.DataFrame, bar_index, bar_minutes: int, columns=None) -> pd.DataFrame:
    """ربط سلسلة يومية (ناتج load_macro) بشموع أدنى **بلا تسرب**: الطريقة الوحيدة المدعومة.

    الشمعة التي افتتاحها t يُتخذ قرارها عند إغلاقها t + bar_minutes، فتأخذ آخر صف يومي
    available_at له <= t + bar_minutes. الشموع السابقة لأول صف متاح تأخذ NaN.
    يعيد إطارًا بفهرس الشموع وفيه الأعمدة المطلوبة (الافتراضي: كل الأعمدة الرقمية) مع
    date (يوم الجلسة المستعمل) و available_at، ليتحقق الباحث بنفسه أن available_at <= الإغلاق.
    bar_minutes يُطابَق مع تباعد الفهرس (أصغر فاصل = bar_minutes، وكل فاصل مضاعف له) لأن قيمة
    أكبر من الحقيقة تُظهر الإغلاق اليومي قبل أوانه؛ ValueError عند التناقض.
    """
    if "available_at" not in macro.columns:
        raise ValueError("macro frame needs an 'available_at' column (use load_macro)")
    idx = pd.DatetimeIndex(bar_index)
    if idx.tz is None:
        raise ValueError("bar_index must be timezone-aware (UTC bar-open times)")
    close_ns = (idx.as_unit("ns") + pd.Timedelta(minutes=int(bar_minutes))).asi8
    d = np.diff(np.unique(close_ns))
    step = int(bar_minutes) * 60 * 10**9
    if d.size and (int(d.min()) != step or np.any(d % step != 0)):
        raise ValueError(f"bar_index is spaced {int(d.min()) / 6e10:g} minutes (smallest step) but bar_minutes="
                         f"{bar_minutes}: a wrong bar length would show daily closes before they are available")
    m = macro.sort_values("available_at")
    avail = pd.DatetimeIndex(m["available_at"]).tz_convert("UTC").as_unit("ns").asi8
    if np.any(np.diff(avail) <= 0):
        raise ValueError("available_at must be strictly increasing")
    pos = np.searchsorted(avail, close_ns, side="right") - 1          # last row with available_at <= bar close
    cols = [c for c in m.columns if c != "available_at"] if columns is None else list(columns)
    take = np.clip(pos, 0, None)
    out = pd.DataFrame(index=idx)
    for c in cols:
        out[c] = np.where(pos >= 0, m[c].to_numpy(dtype="float64")[take], np.nan)
    dates = pd.DatetimeIndex(m.index).tz_convert("UTC").as_unit("ns")
    out["date"] = pd.DatetimeIndex(dates[take]).where(pos >= 0)
    out["available_at"] = pd.DatetimeIndex(m["available_at"]).tz_convert("UTC").as_unit("ns")[take].where(pos >= 0)
    return out


def macro_frame(t_unix_sec, o, h, l, c, v=None, *, now=None) -> pd.DataFrame:
    """أعمدة TradingView اليومية (t بالثواني = افتتاح الجلسة) -> إطار جاهز لـ write_parquet(…, "date").

    * جلسة تفتح مساء اليوم السابق (21:00..23:00 UTC، كما في TVC:DXY) تُنسب إلى يوم إغلاقها:
      date = (t + 6 ساعات) مقصوصًا إلى منتصف الليل.
    * available_at = date + يوم (منتصف ليل UTC التالي، بعد إغلاق نيويورك 21:00/22:00 UTC).
    * الشمعة التي لم يحِن available_at لها عند الاستيراد (ما زالت تتشكل) تُحذف.
    """
    ms = normalise_epoch_ms(np.asarray(t_unix_sec, dtype="int64"))
    bar_open = pd.to_datetime(ms, unit="ms", utc=True)
    date = (bar_open + pd.Timedelta(hours=6)).normalize()
    vol = np.full(len(ms), np.nan) if v is None else pd.to_numeric(pd.Series(v, dtype="object"), errors="coerce").to_numpy("float64")
    df = pd.DataFrame({
        "date": date, "open": np.asarray(o, dtype="float64"), "high": np.asarray(h, dtype="float64"),
        "low": np.asarray(l, dtype="float64"), "close": np.asarray(c, dtype="float64"), "volume": vol,
        "bar_open": bar_open, "available_at": date + pd.Timedelta(days=1),
    })
    now = pd.Timestamp.now(tz="UTC") if now is None else _utc(now)
    df = df[df["available_at"] <= now]
    return df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- تقرير الجودة

def _iso(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


def _kline_quality(df: pd.DataFrame, tf: str, lo: pd.Timestamp, hi: pd.Timestamp | None) -> dict:
    step = pd.Timedelta(minutes=TF_MINUTES[tf])
    gaps = find_gaps(df, tf)
    end = df.index[-1] + step if hi is None else hi
    expected = int((end - max(lo, df.index[0])) / step)
    zero = df.index[df["volume"] <= 0]
    bad = df.index[ohlc_violations(df)]
    return {
        "rows": len(df), "first_open": _iso(df.index[0]), "last_open": _iso(df.index[-1]),
        "expected_rows": expected, "missing_bars": expected - len(df), "n_gaps": len(gaps),
        "gaps": [{"first_missing": _iso(g.first_missing), "last_missing": _iso(g.last_missing),
                  "missing_bars": int(g.missing_bars)} for g in gaps.itertuples()],
        "duplicate_index": int(df.index.duplicated().sum()),
        "off_grid": int((df.index.asi8 % step.value != 0).sum()),
        "nan_cells": int(df.isna().sum().sum()),
        "zero_volume_bars": [_iso(t) for t in zero], "zero_trade_bars": int((df["trades"] <= 0).sum()),
        "ohlc_violations": [_iso(t) for t in bad],
        "flat_bars_h_eq_l": int((df["high"] == df["low"]).sum()),
        "taker_buy_gt_volume": int((df["taker_buy_base"] > df["volume"] * (1 + 1e-12)).sum()),
    }


def _compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """a (مُعاد تجميعه) مقابل b (أصلي): فروق الفهرس وأقصى فرق مطلق/نسبي وعدد الصفوف المختلفة لكل عمود."""
    common = a.index.intersection(b.index)
    out = {"rows_a": len(a), "rows_b": len(b), "only_in_a": [_iso(t) for t in a.index.difference(b.index)],
           "only_in_b": [_iso(t) for t in b.index.difference(a.index)], "columns": {}}
    x, y = a.loc[common], b.loc[common]
    for c in [c for c in KLINE_COLS if c in a.columns and c in b.columns]:
        d = (x[c] - y[c]).abs()
        diff = d > np.maximum(1e-6, 1e-9 * y[c].abs())
        out["columns"][c] = {"max_abs": float(d.max()), "max_rel": float((d / y[c].abs().where(y[c] != 0)).max()),
                             "rows_differ": int(diff.sum()), "where": [_iso(t) for t in common[diff.to_numpy()][:20]]}
    return out


def quality_report(split: str = "dev+val", *, purpose: str | None = None) -> dict:
    """فحوص الجودة لقسم واحد (الافتراضي dev+val). فحص holdout/all يخضع للبوابة والتسجيل كأي تحميل."""
    lo, hi = split_bounds(split)
    rep: dict = {"split": split, "window": [_iso(lo), None if hi is None else _iso(hi)]}
    m5 = load_klines("5m", split, purpose=purpose)
    rep["spot_5m"] = _kline_quality(m5, "5m", lo, hi)
    for part in ("dev", "val", "holdout"):
        plo, phi = split_bounds(part)
        sub = m5[(m5.index >= plo) & (m5.index < phi)] if phi is not None else m5[m5.index >= plo]
        rep["spot_5m"][f"rows_{part}"] = len(sub)
    for tf in ("1h", "1D"):
        rep[f"resample_vs_native_{tf}"] = _compare(resample_ohlcv(m5, tf, lo=lo, hi=hi), load_native_klines(tf, split, purpose=purpose))
    try:
        m1 = load_klines("1m", split, purpose=purpose)
    except ValueError:
        m1 = None
    if m1 is not None:
        rep["spot_1m"] = _kline_quality(m1, "1m", lo, hi)
        rep["rebuild_5m_from_1m"] = _compare(resample_ohlcv(m1, "5m", src_minutes=1), m5[m5.index >= m1.index[0]])
    f = load_funding(split, purpose=purpose)
    step = pd.Series(f.index[1:] - f.index[:-1]) / pd.Timedelta(hours=1)
    rep["funding"] = {
        "rows": len(f), "first": _iso(f.index[0]), "last": _iso(f.index[-1]),
        "spacing_hours": {str(k): int(v) for k, v in step.value_counts().sort_index().items()},
        "interval_hours": {str(k): int(v) for k, v in f["interval_hours"].value_counts().sort_index().items()},
        "nan": int(f["funding_rate"].isna().sum()), "min": float(f["funding_rate"].min()), "max": float(f["funding_rate"].max()),
        "off_8h_grid": int(((f.index.hour % 8 != 0) | (f.index.minute != 0)).sum()),
    }
    m = load_metrics(split, purpose=purpose, clean=False)
    g = find_gaps(m, "5m")
    mend = m.index[-1] + pd.Timedelta(minutes=5) if hi is None else hi
    exp = int((mend - m.index[0]) / pd.Timedelta(minutes=5))
    rep["metrics"] = {
        "rows": len(m), "first": _iso(m.index[0]), "last": _iso(m.index[-1]), "expected_rows": exp,
        "missing_rows": exp - len(m), "n_gaps": len(g), "off_grid": int((m.index.asi8 % (300 * 10**9) != 0).sum()),
        "largest_gaps": [{"first_missing": _iso(r.first_missing), "last_missing": _iso(r.last_missing), "missing_rows": int(r.missing_bars)}
                         for r in g.sort_values("missing_bars", ascending=False).head(15).itertuples()],
        "gap_size_histogram": {str(k): int(v) for k, v in pd.cut(g["missing_bars"], [0, 1, 2, 12, 288, 10**9],
                               labels=["1", "2", "3-12", "13-288", ">288"]).value_counts().sort_index().items()},
        "nan_by_column": {c: int(m[c].isna().sum()) for c in m.columns},
        "nonpositive_by_column": {c: int((m[c] <= 0).sum()) for c in m.columns},
    }
    for name in ("dxy", "ndx"):
        try:
            x = load_macro(name, split, purpose=purpose)
        except FileNotFoundError:
            continue
        d = pd.Series(x.index[1:] - x.index[:-1]).dt.days
        rep[f"macro_{name}"] = {
            "rows": len(x), "first": _iso(x.index[0]), "last": _iso(x.index[-1]),
            "rows_from_2019": int((x.index >= lo).sum()), "ohlc_violations": int(ohlc_violations(x).sum()),
            "nan_close": int(x["close"].isna().sum()), "volume_all_nan": bool(x["volume"].isna().all()),
            "weekend_dates": int((x.index.dayofweek >= 5).sum()), "max_calendar_gap_days": int(d.max()),
        }
    return rep


def compare_with_tv_fixture(csv_path, *, purpose: str | None = None) -> dict:
    """مطابقة شموع 5m مُصدَّرة من TradingView (t بالثواني، open/high/low/close) مع شموع Binance.

    تقرأ من القرص نافذة الملف فقط. إن وقعت النافذة في HOLDOUT فالبوابة والتسجيل يعملان كالمعتاد.
    """
    tv = pd.read_csv(csv_path)
    tv.index = pd.to_datetime(normalise_epoch_ms(tv["t"]), unit="ms", utc=True).as_unit("ns")
    lo, hi = tv.index[0], tv.index[-1] + pd.Timedelta(minutes=5)
    split = "dev+val" if hi <= split_bounds("dev+val")[1] else "all" if lo < split_bounds("holdout")[0] else "holdout"
    bn = load_klines("5m", split, purpose=purpose, start=lo, end=hi)
    common = tv.index.intersection(bn.index)
    out = {"fixture_bars": len(tv), "first": _iso(lo), "last": _iso(tv.index[-1]), "split": split,
           "matched_bars": len(common), "missing_in_binance": [_iso(t) for t in tv.index.difference(bn.index)]}
    for c in ("open", "high", "low", "close"):
        d = (tv.loc[common, c] - bn.loc[common, c]).abs()
        out[c] = {"max_abs_diff": float(d.max()), "bars_differ": int((d > 1e-9).sum())}
    return out


if __name__ == "__main__":      # python -m btcpro.quant.data  ->  تقرير جودة dev+val بصيغة JSON
    import json

    print(json.dumps(quality_report("dev+val"), indent=1, ensure_ascii=False))
