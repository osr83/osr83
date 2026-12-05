"""جسر MetaTrader 5 للقراءة فقط (Windows / VPS Windows). يستخدم كلمة مرور المستثمر (Investor) حصرًا.
أي دالة تداول تُحجب برمجيًا: ReadOnlyMT5 لا يسمح إلا بقائمة بيضاء من دوال القراءة."""
from __future__ import annotations
import json, os
from pathlib import Path
import pandas as pd
from .config import Account, load_account, save_account, CONFIG_PATH

ALLOWED = {"initialize", "shutdown", "symbol_info", "symbol_info_tick", "symbol_select", "copy_rates_from_pos",
           "account_info", "last_error", "terminal_info", "version"}
TF_NAMES = {"1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "30m": "TIMEFRAME_M30",
            "1h": "TIMEFRAME_H1", "4h": "TIMEFRAME_H4", "1D": "TIMEFRAME_D1"}


class ReadOnlyMT5:
    def __init__(self, mt5): self._m = mt5
    def __getattr__(self, name):
        if name.startswith("TIMEFRAME_"): return getattr(self._m, name)
        if name not in ALLOWED:
            raise PermissionError(f"محظور: الدالة '{name}' غير مسموحة (الجسر للقراءة فقط)")
        return getattr(self._m, name)


class MT5Bridge:
    def __init__(self, mt5_module=None, symbol: str | None = None):
        if mt5_module is None:
            import MetaTrader5 as mt5_module  # noqa
        self.m = ReadOnlyMT5(mt5_module); self.symbol = symbol or "BTCUSD"

    def connect(self) -> None:
        login, pw, server = os.getenv("MT5_LOGIN"), os.getenv("MT5_INVESTOR_PASSWORD"), os.getenv("MT5_SERVER")
        if not (login and pw and server):
            raise RuntimeError("اضبط MT5_LOGIN وMT5_INVESTOR_PASSWORD وMT5_SERVER في متغيرات البيئة (كلمة مرور المستثمر فقط)")
        if not self.m.initialize(login=int(login), password=pw, server=server):
            raise RuntimeError(f"فشل الاتصال: {self.m.last_error()}")
        self.m.symbol_select(self.symbol, True)

    def spec(self) -> dict:
        i = self.m.symbol_info(self.symbol)
        if i is None: raise RuntimeError(f"الرمز {self.symbol} غير موجود: {self.m.last_error()}")
        acc = self.m.account_info()
        return {"symbol": self.symbol, "contract_size": i.trade_contract_size, "min_lot": i.volume_min,
                "lot_step": i.volume_step, "max_lot": i.volume_max, "spread_points": i.spread, "digits": i.digits,
                "point": i.point, "stops_level": i.trade_stops_level, "currency_profit": i.currency_profit,
                "balance": getattr(acc, "balance", None), "leverage": getattr(acc, "leverage", None),
                "currency": getattr(acc, "currency", None), "margin_so_call": getattr(acc, "margin_so_call", None),
                "margin_so_so": getattr(acc, "margin_so_so", None)}

    def tick(self) -> dict:
        t = self.m.symbol_info_tick(self.symbol)
        return {"bid": t.bid, "ask": t.ask, "time": pd.Timestamp(t.time, unit="s", tz="UTC"), "spread": t.ask - t.bid}

    def rates(self, tf: str, n: int = 500) -> pd.DataFrame:
        r = self.m.copy_rates_from_pos(self.symbol, getattr(self.m, TF_NAMES[tf]), 0, n)
        d = pd.DataFrame(r); d.index = pd.to_datetime(d["time"], unit="s", utc=True)
        d["volume"] = d.get("tick_volume", d.get("real_volume", 0))
        return d[["open", "high", "low", "close", "volume"]].astype(float)

    def sync_account_config(self, path=CONFIG_PATH) -> Account:
        """يحدّث config/account.json بالمواصفات الفعلية ويضع verified=true. الحجم الدقيق للوت يأتي من الحساب لا من المعلومات العامة."""
        s, a = self.spec(), load_account(path)
        tk = self.tick()
        new = a.with_(contract_size=s["contract_size"], min_lot=s["min_lot"], lot_step=s["lot_step"], max_lot=s["max_lot"],
                      spread=tk["spread"], balance=s["balance"] or a.balance, leverage=int(s["leverage"] or a.leverage),
                      symbol=s["symbol"], verified=True)
        save_account(new, path)
        (Path(path).parent.parent / "data" / "exness_spec.json").write_text(json.dumps(s, ensure_ascii=False, indent=2, default=str))
        return new
