#!/usr/bin/env python
"""تنزيل بيانات Binance العامة لـ BTCUSDT إلى data/market/ بصيغة parquet (بيانات سوق فقط، لا أوامر).

المصادر (كلها عامة وبلا مفاتيح):
  * https://data.binance.vision      أرشيف شهري/يومي (zip + ملف ‎.CHECKSUM‎ بصيغة sha256)
  * https://data-api.binance.vision  REST لبيانات السوق: لإكمال آخر الشموع التي لم تُؤرشف بعد

ما يُنزَّل:
  spot_5m  شموع فورية 5m من 2019-01      spot_1m  شموع 1m من 2024-01 (للتحقق داخل الشمعة)
  spot_1h / spot_1d  شموع أصلية لمطابقة إعادة التجميع
  funding  معدلات تمويل العقود الدائمة USD-M (شهري)
  metrics  الفائدة المفتوحة ونسب long/short كل 5 دقائق (يومي)

الخصائص:
  * قابل للإعادة والاستئناف: كل zip يُحفظ في data/market/raw/ مع ملف CHECKSUM؛ ما تطابق
    بصمته لا يُنزَّل ثانية، والتنزيل الناقص يُكتب في ملف ‎.part‎ ولا يُعتمد.
  * مهذّب: عدد عمّال قليل (افتراضي 6) وإعادة محاولة بتراجع أُسّي.
  * الشهر الذي لا ملف شهريًا له يُؤخذ من الملفات اليومية، وما بعدها من REST (شموع مغلقة فقط).
  * يطبع أعدادًا وتغطية زمنية فقط؛ لا يطبع أي قيمة سعرية (قسم HOLDOUT مختوم).

أمثلة:
  python scripts/fetch_data.py                      # كل شيء
  python scripts/fetch_data.py --only spot_5m,funding
  python scripts/fetch_data.py --offline            # إعادة بناء parquet من الملفات المخزنة فقط
  python scripts/fetch_data.py --refresh-checksums  # إعادة فحص بصمات Binance وتنزيل ما تغيّر
  python scripts/fetch_data.py --import-macro dxy=/path/to/tradingview_columns.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from btcpro.quant import data as qd  # noqa: E402

ARCHIVE = "https://data.binance.vision/data"
REST = "https://data-api.binance.vision/api/v3"
SYMBOL = "BTCUSDT"
KLINES = {  # dataset -> (Binance interval, first month)
    "spot_5m": ("5m", "2019-01"),
    "spot_1m": ("1m", "2024-01"),
    "spot_1h": ("1h", "2019-01"),
    "spot_1d": ("1d", "2019-01"),
}
TF_MS = {"1m": 60_000, "5m": 300_000, "1h": 3_600_000, "1d": 86_400_000}
FUTURES_LAUNCH = "2019-09"          # أقدم شهر نبحث فيه عن بيانات العقود
RECENT_DAYS = 45                    # ملف غائب أحدث من هذا قد يُنشر لاحقًا فنعيد السؤال عنه
ALL = [*KLINES, "funding", "metrics"]


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- HTTP مهذّب

class _Retry(Exception):
    def __init__(self, wait: float):
        self.wait = wait


class Http:
    """جلسة لكل خيط، وإعادة محاولة بتراجع أُسّي عند 429/5xx وأخطاء الاتصال."""

    def __init__(self, retries: int = 6, timeout: int = 60):
        self.retries, self.timeout = retries, timeout
        self._local = threading.local()

    @property
    def session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
            s.headers["User-Agent"] = "market-data-research/1.0 (python-requests)"
        return s

    def _request(self, method: str, url: str, **kw) -> requests.Response | None:
        """يعيد None عند 404 (الملف غير منشور)."""
        delay = 1.0
        for attempt in range(1, self.retries + 1):
            try:
                r = self.session.request(method, url, timeout=self.timeout, **kw)
                if r.status_code == 404:
                    r.close()
                    return None
                if r.status_code in (418, 429) or r.status_code >= 500:
                    wait = float(r.headers.get("Retry-After") or delay)
                    r.close()
                    if attempt == self.retries:
                        r.raise_for_status()
                    raise _Retry(wait)
                r.raise_for_status()
                return r
            except _Retry as e:
                time.sleep(min(e.wait, 60.0) + random.random())
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                if attempt == self.retries:
                    raise
                time.sleep(delay + random.random())
            delay = min(delay * 2, 30.0)
        raise RuntimeError(f"gave up on {url}")

    def get(self, url: str, *, params=None, stream: bool = False) -> requests.Response | None:
        return self._request("GET", url, params=params, stream=stream)

    def exists(self, url: str) -> bool:
        r = self._request("HEAD", url)
        if r is None:
            return False
        r.close()
        return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_archive(http: Http | None, rel: str, raw_dir: Path, *, refresh: bool = False) -> dict:
    """تنزيل ملف أرشيف واحد مع التحقق من sha256.

    الحالة: cached | downloaded | absent | offline-missing. verified=True إن طابق ملف CHECKSUM.
    """
    local, side = raw_dir / rel, raw_dir / (rel + ".CHECKSUM")
    url = f"{ARCHIVE}/{rel}"
    if local.exists() and side.exists() and not refresh:
        expected = side.read_text().split()[0] if side.read_text().strip() else ""
        if not expected:                      # لا ملف CHECKSUM عند المصدر: نكتفي بسلامة zip
            return {"rel": rel, "status": "cached", "verified": False}
        if sha256_file(local) == expected:
            return {"rel": rel, "status": "cached", "verified": True}
        log(f"checksum mismatch on cached {rel}; re-downloading")
    if http is None:
        return {"rel": rel, "status": "offline-missing", "verified": False}
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        expected = None
        if refresh and local.exists():
            expected = _remote_checksum(http, url)
            if expected and sha256_file(local) == expected:
                side.write_text(f"{expected}  {local.name}\n")
                return {"rel": rel, "status": "cached", "verified": True}
        r = http.get(url, stream=True)
        if r is None:
            return {"rel": rel, "status": "absent", "verified": False}
        part, h = local.with_suffix(local.suffix + ".part"), hashlib.sha256()
        try:
            with part.open("wb") as fh:
                for chunk in r.iter_content(1 << 16):
                    fh.write(chunk)
                    h.update(chunk)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            part.unlink(missing_ok=True)
            time.sleep(2 * (attempt + 1))
            continue
        finally:
            r.close()
        if expected is None:
            expected = _remote_checksum(http, url)
        if zipfile.is_zipfile(part) and (not expected or h.hexdigest() == expected):
            part.replace(local)
            side.write_text(f"{expected}  {local.name}\n" if expected else "")
            return {"rel": rel, "status": "downloaded", "verified": bool(expected)}
        part.unlink(missing_ok=True)
        log(f"bad download for {rel} (attempt {attempt + 1}); retrying")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download a checksum-valid copy of {rel}")


def _remote_checksum(http: Http, url: str) -> str:
    """sha256 المنشور بجانب الملف، أو "" إن لم يوجد ملف CHECKSUM."""
    r = http.get(url + ".CHECKSUM")
    return r.text.split()[0] if r is not None and r.text.strip() else ""


def fetch_many(http: Http | None, rels: list[str], raw_dir: Path, workers: int, refresh: bool, label: str) -> dict[str, dict]:
    if not rels:
        return {}
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, res in enumerate(pool.map(lambda r: fetch_archive(http, r, raw_dir, refresh=refresh), rels), 1):
            out[res["rel"]] = res
            if i % 250 == 0:
                log(f"  {label}: {i}/{len(rels)} files")
    n = {s: sum(1 for r in out.values() if r["status"] == s) for s in ("cached", "downloaded", "absent", "offline-missing")}
    log(f"  {label}: {n['downloaded']} downloaded, {n['cached']} cached, {n['absent']} absent"
        + (f", {n['offline-missing']} not on disk (offline)" if n["offline-missing"] else ""))
    return out


def _ok(results: dict[str, dict], rel: str) -> bool:
    """الملف صالح للاستعمال فقط إن أكّد fetch_archive سلامته في هذا التشغيل (لا يكفي وجوده على القرص)."""
    return results.get(rel, {}).get("status") in ("cached", "downloaded")


def read_zip(path: Path) -> bytes:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"{path}: expected one csv, found {names}")
        return z.read(names[0])


# --------------------------------------------------------------------------- تقويم الملفات

def months(first: str, last: date) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while (y, m) <= (last.year, last.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def days_of(month: str, last: date) -> list[str]:
    y, m = map(int, month.split("-"))
    d, out = date(y, m, 1), []
    while d.month == m and d <= last:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def is_recent(period_end: date, today: date) -> bool:
    return (today - period_end).days <= RECENT_DAYS


def month_end(month: str) -> date:
    y, m = map(int, month.split("-"))
    return (date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)) - timedelta(days=1)


class Absent:
    """ذاكرة الملفات غير الموجودة عند المصدر، حتى لا نسأل عنها في كل تشغيل (إلا الحديثة)."""

    def __init__(self, manifest: dict, today: date, reprobe: bool):
        self.known = {} if reprobe else dict(manifest.get("absent", {}))
        self.today = today

    def skip(self, rel: str, period_end: date) -> bool:
        return rel in self.known and not is_recent(period_end, self.today)

    def update(self, results: dict[str, dict]) -> None:
        for rel, res in results.items():
            if res["status"] == "absent":
                self.known[rel] = self.today.isoformat()
            elif res["status"] in ("cached", "downloaded"):
                self.known.pop(rel, None)


# --------------------------------------------------------------------------- الشموع

def rest_klines(http: Http, interval: str, start_ms: int) -> tuple[pd.DataFrame, int]:
    """شموع REST من start_ms حتى الآن. تُحذف الشمعة التي لم تُغلق (close_time >= وقت الخادم)."""
    server_ms = int(http.get(f"{REST}/time").json()["serverTime"])
    rows, cursor = [], start_ms
    while cursor < server_ms:
        r = http.get(f"{REST}/klines", params={"symbol": SYMBOL, "interval": interval, "startTime": cursor, "limit": 1000})
        batch = r.json() if r is not None else []
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + TF_MS[interval]
        if len(batch) < 1000:
            break
        time.sleep(0.25)
    if not rows:
        return qd.klines_from_rest([]).iloc[:0], server_ms
    df = qd.klines_from_rest(rows)
    return df[df["close_time"] < server_ms].reset_index(drop=True), server_ms


def build_klines(name: str, http: Http | None, raw_dir: Path, out_dir: Path, absent: Absent, args, today: date) -> dict:
    interval, first_month = KLINES[name]
    log(f"{name}: planning {interval} from {first_month}")
    step = TF_MS[interval]
    yesterday = today - timedelta(days=1)
    all_months = months(first_month, today)
    m_rel = {m: f"spot/monthly/klines/{SYMBOL}/{interval}/{SYMBOL}-{interval}-{m}.zip" for m in all_months}
    res = fetch_many(http, [r for m, r in m_rel.items() if not absent.skip(r, month_end(m))], raw_dir,
                     args.workers, args.refresh_checksums, f"{name} monthly")
    absent.update(res)
    have_month = [m for m in all_months if _ok(res, m_rel[m])]
    no_month = [m for m in all_months if m not in have_month]
    d_rel = {d: f"spot/daily/klines/{SYMBOL}/{interval}/{SYMBOL}-{interval}-{d}.zip" for m in no_month for d in days_of(m, yesterday)}
    res_d = fetch_many(http, [r for d, r in d_rel.items() if not absent.skip(r, date.fromisoformat(d))], raw_dir,
                       args.workers, args.refresh_checksums, f"{name} daily")
    absent.update(res_d)
    have_day = [d for d in d_rel if _ok(res_d, d_rel[d])]
    res.update(res_d)

    frames, units, per_file_rows = [], {}, 0
    for path in [raw_dir / m_rel[m] for m in have_month] + [raw_dir / d_rel[d] for d in have_day]:
        f = qd.parse_kline_csv(read_zip(path))
        for u in f.attrs["ts_units"]:
            units[u] = units.get(u, 0) + 1
        per_file_rows += len(f)
        frames.append(f)
    arch = pd.concat(frames, ignore_index=True) if frames else qd.klines_from_rest([]).iloc[:0]

    if arch.empty:
        raise RuntimeError(f"{name}: no archive data on disk; run without --offline first")
    dup = int(arch["open_time"].duplicated().sum())
    arch = arch.drop_duplicates("open_time", keep="first")

    # REST: من أول يوم بلا ملف يومي (أو بعد آخر شمعة مؤرشفة) حتى آخر شمعة مغلقة. الذيل يُحفظ في
    # raw/rest حتى لا يضيع عند --offline أو --no-rest أو تعطل REST؛ ويُستغنى عنه حين يصل الأرشيف.
    tail_path = raw_dir / "rest" / f"{SYMBOL}-{interval}-tail.parquet"
    tail = pd.read_parquet(tail_path) if tail_path.exists() else arch.iloc[:0]
    rest_new, rest_from, now_ms = 0, None, int(time.time() * 1000)
    if http is not None and not args.no_rest:
        missing_days = [d for d in d_rel if d not in have_day]
        cursor = int(arch["open_time"].max()) + step
        if missing_days:
            cursor = min(cursor, int(pd.Timestamp(missing_days[0], tz="UTC").timestamp() * 1000))
        try:
            fresh, now_ms = rest_klines(http, interval, cursor)
            rest_new, rest_from = len(fresh), cursor
            tail = pd.concat([fresh, tail], ignore_index=True).drop_duplicates("open_time", keep="first")
        except Exception as e:  # noqa: BLE001  REST اختياري: الأرشيف والذيل المحفوظ يكفيان
            log(f"  {name}: REST tail failed ({type(e).__name__}: {e}); using archives + cached tail")
    tail = tail[~tail["open_time"].isin(arch["open_time"])].sort_values("open_time").reset_index(drop=True)
    if len(tail) or tail_path.exists():
        tail_path.parent.mkdir(parents=True, exist_ok=True)
        tail.to_parquet(tail_path, index=False)
    rest_rows = len(tail)
    arch = pd.concat([arch, tail], ignore_index=True).sort_values("open_time").reset_index(drop=True)
    unclosed = int((arch["close_time"] >= now_ms).sum())
    arch = arch[arch["close_time"] < now_ms]
    off_grid = int((arch["open_time"] % step != 0).sum())
    bad_close = int(((arch["close_time"] - arch["open_time"]) != step - 1).sum())
    ms = arch["open_time"].to_numpy()
    missing = int((ms[-1] - ms[0]) // step + 1 - len(ms))
    df = arch.drop(columns=["close_time"])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    qd.write_parquet(df, out_dir / qd.FILES[name], "open_time")
    verified = _used(raw_dir, [m_rel[m] for m in have_month] + [d_rel[d] for d in have_day])
    info = {
        "file": qd.FILES[name], "interval": interval, "rows": len(df),
        "first_open": df["open_time"].iloc[0].isoformat(), "last_open": df["open_time"].iloc[-1].isoformat(),
        "monthly_files": len(have_month), "daily_files": len(have_day),
        "months_without_monthly_file": no_month,
        "rest_rows": rest_rows, "rest_rows_fetched_this_run": rest_new,
        "rest_from": None if rest_from is None else pd.Timestamp(rest_from, unit="ms", tz="UTC").isoformat(),
        "raw_rows_in_archives": per_file_rows, "duplicates_dropped": dup, "unclosed_dropped": unclosed,
        "missing_bars_total": missing, "off_grid_open_times": off_grid, "close_time_anomalies": bad_close,
        "ts_unit_file_ends": units,
        "checksum_verified": sum(verified), "checksum_unavailable": len(verified) - sum(verified),
    }
    log(f"  {name}: {info['rows']:,} rows  {info['first_open']} .. {info['last_open']}  "
        f"(monthly {len(have_month)}, daily {len(have_day)}, REST {rest_rows}, dup {dup}, missing bars {missing})")
    return info


def _used(raw_dir: Path, rels: list[str]) -> list[bool]:
    """لكل ملف مستعمل: هل له بصمة CHECKSUM محفوظة (تحقّقنا منها عند التنزيل)؟"""
    out = []
    for rel in rels:
        side = raw_dir / (rel + ".CHECKSUM")
        out.append(side.exists() and bool(side.read_text().strip()))
    return out


# --------------------------------------------------------------------------- التمويل والمقاييس

def build_funding(http: Http | None, raw_dir: Path, out_dir: Path, absent: Absent, args, today: date) -> dict:
    log("funding: planning monthly files")
    rels = {m: f"futures/um/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{m}.zip" for m in months(FUTURES_LAUNCH, today)}
    res = fetch_many(http, [r for m, r in rels.items() if not absent.skip(r, month_end(m))], raw_dir,
                     args.workers, args.refresh_checksums, "funding monthly")
    absent.update(res)
    have = [m for m in rels if _ok(res, rels[m])]
    if not have:
        raise RuntimeError("funding: no data on disk; run without --offline first")
    raw = pd.concat([qd.parse_funding_csv(read_zip(raw_dir / rels[m])) for m in have], ignore_index=True)
    dup = int(raw["funding_time"].duplicated().sum())
    df = raw.drop_duplicates("funding_time", keep="first").sort_values("funding_time").reset_index(drop=True)
    qd.write_parquet(df, out_dir / qd.FILES["funding"], "funding_time")
    gaps = [m for m in months(have[0], today) if m not in have]
    info = {"file": qd.FILES["funding"], "rows": len(df), "first": df["funding_time"].iloc[0].isoformat(),
            "last": df["funding_time"].iloc[-1].isoformat(), "monthly_files": len(have), "first_month": have[0],
            "last_month": have[-1], "months_missing_after_first": gaps, "duplicates_dropped": dup,
            "checksum_verified": sum(_used(raw_dir, [rels[m] for m in have]))}
    log(f"  funding: {len(df):,} rows  {info['first']} .. {info['last']}  ({len(have)} monthly files, missing months {gaps})")
    return info


def discover_metrics_start(http: Http, rel_of) -> date:
    """أول يوم له ملف metrics: نجسّ أول كل شهر منذ إطلاق العقود، ثم نمسح الشهرين السابقين يومًا يومًا."""
    today = datetime.now(timezone.utc).date()
    first_hit = None
    for m in months(FUTURES_LAUNCH, today):
        if http.exists(f"{ARCHIVE}/{rel_of(m + '-01')}"):
            first_hit = date.fromisoformat(m + "-01")
            break
    if first_hit is None:
        raise RuntimeError("metrics: no file found at any month start")
    d = first_hit - timedelta(days=62)
    earliest = first_hit
    while d < first_hit:
        if http.exists(f"{ARCHIVE}/{rel_of(d.isoformat())}"):
            earliest = d
            break
        d += timedelta(days=1)
    return earliest


def build_metrics(http: Http | None, raw_dir: Path, out_dir: Path, absent: Absent, args, today: date, manifest: dict) -> dict:
    def rel_of(d: str) -> str:
        return f"futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{d}.zip"

    start = manifest.get("metrics_first_day")
    if start is None and http is not None:
        start = discover_metrics_start(http, rel_of).isoformat()
        manifest["metrics_first_day"] = start
    if start is None:
        raise RuntimeError("metrics: first day unknown; run once online")
    log(f"metrics: daily files from {start}")
    yesterday = today - timedelta(days=1)
    all_days = [d.date().isoformat() for d in pd.date_range(start, yesterday, freq="D")]
    rels = {d: rel_of(d) for d in all_days}
    res = fetch_many(http, [r for d, r in rels.items() if not absent.skip(r, date.fromisoformat(d))], raw_dir,
                     args.workers, args.refresh_checksums, "metrics daily")
    absent.update(res)
    have = [d for d in all_days if _ok(res, rels[d])]
    if not have:
        raise RuntimeError("metrics: no data on disk; run without --offline first")
    raw = pd.concat([qd.parse_metrics_csv(read_zip(raw_dir / rels[d])) for d in have], ignore_index=True)
    dup = int(raw["time"].duplicated().sum())
    df = raw.drop_duplicates("time", keep="first").sort_values("time").reset_index(drop=True)
    qd.write_parquet(df, out_dir / qd.FILES["metrics"], "time")
    missing_days = [d for d in all_days if d not in have and d >= have[0]]
    info = {"file": qd.FILES["metrics"], "rows": len(df), "first": df["time"].iloc[0].isoformat(),
            "last": df["time"].iloc[-1].isoformat(), "daily_files": len(have), "first_day": have[0], "last_day": have[-1],
            "days_without_file": missing_days, "duplicates_dropped": dup,
            "checksum_verified": sum(_used(raw_dir, [rels[d] for d in have]))}
    log(f"  metrics: {len(df):,} rows  {info['first']} .. {info['last']}  ({len(have)} daily files, {len(missing_days)} days without a file)")
    return info


# --------------------------------------------------------------------------- الأسواق المرتبطة (TradingView)

def import_macro(spec: str, out_dir: Path) -> dict:
    """name=path لملف JSON من أداة TradingView ‎get-ohlcv‎ بصيغة columns (t,o,h,l,c,v).

    بيانات TradingView لا تُجلب من هذا السكربت (لا وصول شبكي لها)؛ تُستورد من ملف محفوظ.
    """
    name, _, path = spec.partition("=")
    key = f"macro_{name.strip().lower()}"
    if key not in qd.FILES or not path:
        raise SystemExit(f"--import-macro expects dxy=PATH or ndx=PATH, got {spec!r}")
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    cols = _find_columns(obj)
    if cols is None:
        raise SystemExit(f"{path}: no t/o/h/l/c column arrays found")
    df = qd.macro_frame(cols["t"], cols["o"], cols["h"], cols["l"], cols["c"], cols.get("v"))
    qd.write_parquet(df, out_dir / qd.FILES[key], "date")
    info = {"file": qd.FILES[key], "rows": len(df), "first": df["date"].iloc[0].date().isoformat(),
            "last": df["date"].iloc[-1].date().isoformat(), "source": "TradingView get-ohlcv (1D, columns)"}
    log(f"{key}: {info['rows']:,} daily bars  {info['first']} .. {info['last']}")
    return info


def _find_columns(obj):
    """ابحث في JSON (قد يكون مغلّفًا) عن قاموس فيه مصفوفات t,o,h,l,c بالطول نفسه."""
    if isinstance(obj, dict):
        if all(isinstance(obj.get(k), list) for k in "tohlc") and len({len(obj[k]) for k in "tohlc"}) == 1:
            return obj
        for v in obj.values():
            found = _find_columns(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                found = _find_columns(v)
                if found is not None:
                    return found
            elif isinstance(v, str) and v.lstrip().startswith("{"):
                try:
                    found = _find_columns(json.loads(v))
                except ValueError:
                    found = None
                if found is not None:
                    return found
    elif isinstance(obj, str) and obj.lstrip().startswith("{"):
        try:
            return _find_columns(json.loads(obj))
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download Binance public BTCUSDT data into data/market (parquet).")
    ap.add_argument("--only", default=",".join(ALL), help=f"comma list from: {','.join(ALL)}")
    ap.add_argument("--out", default=str(qd.DATA_DIR), help="output directory (default data/market)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent downloads (keep modest)")
    ap.add_argument("--offline", action="store_true", help="no network: rebuild parquet from cached zips")
    ap.add_argument("--no-rest", action="store_true", help="archives only, skip the REST tail")
    ap.add_argument("--refresh-checksums", action="store_true", help="re-fetch every .CHECKSUM and re-download changed files")
    ap.add_argument("--reprobe", action="store_true", help="ask again for files previously recorded as absent")
    ap.add_argument("--import-macro", action="append", default=[], metavar="NAME=JSON", help="import TradingView daily columns JSON (dxy|ndx)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    manifest.setdefault("datasets", {})

    if args.import_macro:
        for spec in args.import_macro:
            info = import_macro(spec, out_dir)
            manifest["datasets"][Path(info["file"]).stem] = info
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    wanted = [w.strip() for w in args.only.split(",") if w.strip()]
    unknown = [w for w in wanted if w not in ALL]
    if unknown:
        ap.error(f"unknown dataset(s): {unknown}")
    today = datetime.now(timezone.utc).date()
    http = None if args.offline else Http()
    absent = Absent(manifest, today, args.reprobe)
    t0 = time.time()
    for name in wanted:
        if name in KLINES:
            info = build_klines(name, http, raw_dir, out_dir, absent, args, today)
        elif name == "funding":
            info = build_funding(http, raw_dir, out_dir, absent, args, today)
        else:
            info = build_metrics(http, raw_dir, out_dir, absent, args, today, manifest)
        info["built_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest["datasets"][name] = info
        manifest["absent"] = dict(sorted(absent.known.items()))
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")   # حفظ بعد كل مجموعة (استئناف)
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    log(f"done in {time.time() - t0:.0f}s; data/market size {size / 1e6:.0f} MB; manifest {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
