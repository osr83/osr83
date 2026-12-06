"""Adversarial security and safety review of the live path (reviewer-owned file; it changes no product code).

How to read this file
- A test whose name starts with ``test_defect_`` encodes a CONFIRMED defect and FAILS today on purpose. Each one carries a
  ``# DEFECT`` comment with the observed behaviour and the behaviour that would make it pass. Do not weaken them: fix the code.
- Every other test passes today and records something that was attacked and held.

Honest limits: everything here runs against fakes (tests/mock_telegram.py, the fake terminal in tests/test_exness_verify.py).
Nothing in this file proves behaviour on the real Telegram service, on Windows, or on a real MetaTrader 5 terminal.
Every secret-shaped value below is assembled at run time, so this file holds no token-shaped or password-shaped literal.
"""
from __future__ import annotations
import ast, base64, copy, hashlib, importlib.util, json, logging, os, re, shutil, stat, subprocess, sys, time, traceback, types
from datetime import timedelta
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pytest
import requests
import urllib3

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_connections  # noqa: E402
import exness_verify as ev  # noqa: E402
import run as runner  # noqa: E402
from mock_telegram import FOREIGN_ID, GROUP_ID, MockTelegram  # noqa: E402
from test_exness_verify import HOLDER, LOGIN, SECRET, FakeTerminal, Ref  # noqa: E402
from btcpro import secrets_store  # noqa: E402
from btcpro import telegram_bot as tb  # noqa: E402
from btcpro.config import Account, load_account, load_env, save_account  # noqa: E402
from btcpro.data_sources import SyntheticProvider  # noqa: E402
from btcpro.ledger import Ledger  # noqa: E402
from btcpro.monitor import Monitor  # noqa: E402
from btcpro.mt5_bridge import ALLOWED, MT5Bridge, ReadOnlyMT5  # noqa: E402
from btcpro.paper import PaperAccount  # noqa: E402
from btcpro.telegram_bot import Telegram, TelegramError  # noqa: E402


def _load_file(key: str, path: Path):
    """Loads a script as a module without touching sys.path (same idea as tests/test_repo_guards.py)."""
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[key] = mod; spec.loader.exec_module(mod)
    return mod


scan = _load_file("btcpro_review_secret_scan", ROOT / "scripts" / "secret_scan.py")
dash = _load_file("btcpro_review_dashboard_build", ROOT / "dashboard" / "build.py")

MT5_ENV = ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER", "MT5_TERMINAL_PATH", "BTCPRO_ALLOW_TRADING_SESSION",
           "MT5_SERVER_UTC_OFFSET_HOURS")
NODE = shutil.which("node") or ("/opt/node22/bin/node" if Path("/opt/node22/bin/node").exists() else None)
P110 = SyntheticProvider(days=110, seed=7)               # synthetic candles; a known SELL setup exists at 2026-08-20 18:00
ts = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()


def fake_token(seed: str = "A") -> str:
    """A bot-token-shaped value with realistic randomness, derived at run time (never a literal in this file)."""
    body = base64.urlsafe_b64encode(hashlib.sha256(("review-canary-" + seed).encode()).digest()).decode().rstrip("=")[:33]
    return "".join(["7654", "32198"]) + ":" + "AA" + body


def fake_password(*parts: str) -> str:
    return "".join(parts)


@pytest.fixture
def clean_env(monkeypatch):
    """No MT5 or Telegram value leaks in from the developer's shell, and nothing set by load_env() survives the test."""
    for k in (*MT5_ENV, *secrets_store.KEYS, "TELEGRAM_API_BASE"):
        monkeypatch.setenv(k, "x"); monkeypatch.delenv(k)       # registers "absent" as the state to restore
    monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    return monkeypatch


def start_mt5_source(term, tmp_path):
    """scripts/run.py --source mt5, up to the point where the runner would start (fake terminal, scratch config)."""
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        save_account(Account(), cfg)
    said: list = []
    got = runner.build_source("mt5", said.append, config_path=cfg, mt5_module=term, ref=Ref(term), clock=term.clock,
                              sleep=term.sleep, csv_path=tmp_path / "price_diff.csv")
    return got, said, cfg


def run_verify(term, tmp_path, capsys, argv=("--samples", "2", "--pause", "1"), data_dir=None):
    """scripts/exness_verify.py main() against the fake terminal. Returns (exit code, console text, config path, data dir)."""
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        save_account(Account(), cfg)
    data = Path(data_dir) if data_dir else tmp_path / "data"
    code = ev.main(list(argv), mt5_module=term, data_dir=data, config_path=cfg, ref=Ref(term), sleep=term.sleep, clock=term.clock)
    return code, capsys.readouterr().out, cfg, data


# =====================================================================================================================
# 1. No real order, no trading-enabled session
# =====================================================================================================================
BLOCKED_NAMES = ("order_send", "order_check", "positions_get", "positions_total", "orders_get", "orders_total",
                 "history_deals_get", "history_orders_get", "history_deals_total", "login", "copy_ticks_from",
                 "copy_rates_range", "market_book_add", "Buy", "Sell", "Close", "_RawOrder", "anything_else")


def test_wrapper_blocks_every_non_whitelisted_name_before_touching_the_terminal():
    term = FakeTerminal(); w = ReadOnlyMT5(term)
    for name in BLOCKED_NAMES:
        with pytest.raises(PermissionError):
            getattr(w, name)
    for name in ("__dict__", "__wrapped__", "__deepcopy__", "__copy__", "__call__"):
        with pytest.raises(AttributeError):
            getattr(w, name)
    with pytest.raises(PermissionError):                     # the wrapper cannot be cloned into a looser one
        copy.copy(w)
    assert term.calls == []                                  # a refused name never reaches the raw module, not even a lookup
    with pytest.raises(PermissionError):
        setattr(w, "order" + "_send", print)                 # the gate cannot be extended by assignment
    with pytest.raises(PermissionError):
        w.symbol = "x"
    assert w.TIMEFRAME_M5 == 5 and w.ORDER_TYPE_BUY == 0     # numeric constants only
    with pytest.raises(PermissionError):                     # a callable hiding behind a constant prefix is refused
        getattr(ReadOnlyMT5(types.SimpleNamespace(ORDER_TYPE_BUY_NOW=lambda *a: 1)), "ORDER_TYPE_BUY_NOW")
    assert ALLOWED == {"initialize", "shutdown", "symbol_info", "symbol_info_tick", "symbol_select", "copy_rates_from_pos",
                       "account_info", "last_error", "terminal_info", "version", "symbols_get", "symbols_total",
                       "order_calc_margin", "order_calc_profit"}
    # Known limit, reported as INFO (not asserted as a defect). At review time the wrapper returned the terminal's own bound
    # functions, so function.__self__ reached the raw module and the AST guard did not flag those attribute names.
    # After the fix (S15): allowed functions come back as thin wrappers (no __self__; pinned in tests/test_integrations.py)
    # and tests/test_repo_guards.py flags __self__/__closure__/cell_contents/__globals__ in non-test code. The closure
    # cell still holds the raw function, so the limit itself remains and docs/EXNESS_VERIFY_AR.md states it honestly:
    limit = (ROOT / "docs" / "EXNESS_VERIFY_AR.md").read_text(encoding="utf-8")
    assert "الغلاف يحمي من الخطأ البرمجي لا من شخص يعدّل الكود" in limit


def test_master_password_session_is_refused_by_bridge_and_runner_and_terminal_is_released(tmp_path, clean_env):
    term = FakeTerminal(trade_allowed=True); b = MT5Bridge(term)
    with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"):
        b.connect(attach=True)
    assert term.calls[-1] == "shutdown" and set(term.calls) <= ALLOWED
    bad = FakeTerminal(trade_allowed=True)
    with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"):
        start_mt5_source(bad, tmp_path)
    assert "shutdown" in bad.calls and set(bad.calls) <= ALLOWED
    assert load_account(tmp_path / "config" / "account.json") == Account()          # nothing was written for a refused session
    good = FakeTerminal(trade_allowed=False)
    (prov, acct, gate, bridge), said, _ = start_mt5_source(good, tmp_path)
    assert bridge.readonly_session is True and "قراءة فقط" in said[0] and str(LOGIN) not in "".join(said)
    assert set(good.calls) <= ALLOWED


# DEFECT (major): the session guard only refuses when trade_allowed IS the Python object True (``ta is True``).
# Observed: trade_allowed=1 or numpy.bool_(True) (a session that allows trading) is accepted, readonly_session becomes None,
# and scripts/run.py goes on to print "Exness (قراءة فقط)". No real terminal was ever read here, so the real type of the
# field is unverified. Passes when: any truthy trade_allowed is refused (only an explicit False is a read-only session).
@pytest.mark.parametrize("value", [1, "numpy_true"], ids=["int_1", "numpy_bool_true"])
def test_defect_session_guard_fails_open_when_trade_allowed_is_truthy_but_not_a_python_bool(tmp_path, clean_env, value):
    import numpy as np
    value = np.bool_(True) if value == "numpy_true" else value
    term = FakeTerminal(trade_allowed=value)
    with pytest.raises(RuntimeError):
        MT5Bridge(term).connect(attach=True)
    with pytest.raises(RuntimeError):
        start_mt5_source(FakeTerminal(trade_allowed=value), tmp_path)


# DEFECT (major): when the terminal does not report trade_allowed at all, the runner cannot know the session is read-only,
# yet it starts and prints the line "Exness (قراءة فقط): …". Passes when: the runner refuses an unknown session, or at
# least starts without the read-only claim and with an explicit warning that the session type is unknown.
def test_defect_runner_claims_read_only_for_a_session_whose_type_is_unknown(tmp_path, clean_env):
    term = FakeTerminal(trade_allowed=None)
    try:
        (prov, acct, gate, bridge), said, _ = start_mt5_source(term, tmp_path)
    except RuntimeError:
        return                                               # refusing is the safe outcome
    text = "\n".join(said)
    assert bridge.readonly_session is None
    assert "قراءة فقط" not in text, "the runner states (قراءة فقط) although trade_allowed was not available"


# DEFECT (major): BTCPRO_ALLOW_TRADING_SESSION=1 is read from the environment, and scripts/run.py loads .env into the
# environment first, so one line in .env turns the refusal off. Observed: the runner then accepts a master-password
# session, prints "Exness (قراءة فقط)" and no warning at all, while the docstring of run.py and three user guides say it
# refuses such a session. Passes when: the override is removed, or the start line stops claiming read-only and a clear
# warning ("الجلسة تسمح بالتداول") is printed.
def test_defect_env_override_lets_the_runner_accept_a_trading_session_silently(tmp_path, clean_env):
    env = tmp_path / ".env"; env.write_text("BTCPRO_ALLOW_TRADING_SESSION=1\n", encoding="utf-8")
    assert load_env(env) == ["BTCPRO_ALLOW_TRADING_SESSION"]                         # the override can live in .env
    term = FakeTerminal(trade_allowed=True)
    try:
        (prov, acct, gate, bridge), said, _ = start_mt5_source(term, tmp_path)
    except RuntimeError:
        return
    text = "\n".join(said)
    assert bridge.readonly_session is False
    assert "قراءة فقط" not in text and "تسمح بالتداول" in text, "trading-enabled session accepted with a read-only claim and no warning"


def test_guides_promise_refusal_of_trading_sessions_and_never_mention_an_override():
    """Evidence for the defect above: the promise is unconditional in the guides, and the override is undocumented there."""
    for name in ("QUICKSTART_AR.md", "EXNESS_VERIFY_AR.md"):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert "يرفض" in text and "تسمح بالتداول" in text and "BTCPRO_ALLOW_TRADING_SESSION" not in text, name
    assert "يرفض العمل إن كانت الجلسة تسمح بالتداول" in (ROOT / "scripts" / "run.py").read_text(encoding="utf-8")


# DEFECT (minor): exness_verify.py --apply writes the specs and verified=true into config/account.json even when the same
# run flagged the session as trading-enabled (master password). Observed: exit code 1, yet "كُتبت المواصفات الفعلية … verified=True".
# Passes when: --apply writes nothing unless the session is confirmed read-only.
def test_defect_verify_apply_marks_the_config_verified_from_a_master_password_session(tmp_path, capsys, clean_env):
    code, out, cfg, _ = run_verify(FakeTerminal(trade_allowed=True), tmp_path, capsys, argv=("--samples", "1", "--apply"))
    assert code == 1 and "هذه الجلسة تسمح بالتداول" in out                           # the checklist does flag it
    assert load_account(cfg).verified is False and "كُتبت المواصفات الفعلية" not in out


def test_verify_and_connection_check_never_call_anything_outside_the_whitelist(tmp_path, capsys, clean_env):
    for kw in ({}, {"trade_allowed": True}, {"currency": "USC"}, {"frozen": True}):
        term = FakeTerminal(**kw)
        run_verify(term, tmp_path / str(len(kw)) / next(iter(kw), "default"), capsys, argv=("--samples", "1", "--apply"))
        assert set(term.calls) <= ALLOWED, kw
    term = FakeTerminal(trade_allowed=True)
    line = check_connections.mt5(False, mt5_module=term, sleep=term.sleep, clock=term.clock)
    assert set(term.calls) <= ALLOWED and "الجلسة تسمح بالتداول" in line          # diagnosed, not hidden


# =====================================================================================================================
# 2. Privacy: what the user is told to send back, and what reaches the console
# =====================================================================================================================
def test_share_file_and_optional_csv_hold_no_balance_password_full_login_or_holder_name(tmp_path, capsys, clean_env):
    clean_env.setenv("MT5_LOGIN", str(LOGIN)); clean_env.setenv("MT5_INVESTOR_PASSWORD", SECRET); clean_env.setenv("MT5_SERVER", "Exness-MT5Trial9")
    code, out, cfg, data = run_verify(FakeTerminal(), tmp_path, capsys)
    share = (data / "exness_share.json").read_text(encoding="utf-8"); csv_text = (data / "price_diff.csv").read_text(encoding="utf-8")
    for leak in (SECRET, str(LOGIN), str(LOGIN)[:6], HOLDER, "1234.56", "1,234.56", "1230.12", "1200.34", "27705.4"):
        assert leak not in share and leak not in csv_text, leak
    everything = out + "".join(p.read_text(encoding="utf-8-sig") for p in data.iterdir()) + cfg.read_text(encoding="utf-8")
    for leak in (SECRET, str(LOGIN), HOLDER):                                        # not even in the local-only files
        assert leak not in everything, leak
    acc = json.loads(share)["account"]
    assert acc["login_masked"].endswith(str(LOGIN)[-2:]) and "login" not in acc and "name" not in acc
    assert not set(ev.LOCAL_ONLY) & set(acc)


# DEFECT (major): data/exness_share.json is the one file the guides tell the user to send back ("بلا رصيد، ورقم الحساب مخفي").
# Observed: reconciliation.csv holds the ABSOLUTE path of data/price_diff.csv. On Windows that path normally contains the
# account name of the PC user (C:\Users\<name>\…), often the person's real name. terminal_summary() drops terminal paths
# for exactly this reason. Passes when: the share block carries no absolute local path (a bare file name is enough).
def test_defect_share_file_carries_the_absolute_local_path_with_the_pc_user_name(tmp_path, capsys, clean_env):
    home = tmp_path / "Users" / "Owner Fullname" / "Downloads" / "project" / "data"
    code, out, cfg, data = run_verify(FakeTerminal(), tmp_path, capsys, data_dir=home)
    share = (data / "exness_share.json").read_text(encoding="utf-8")
    assert json.loads(share)["reconciliation"]["compared"] == 2                      # the reconciliation block is really there
    assert "Owner Fullname" not in share and str(tmp_path) not in share


# DEFECT (minor): the same shareable file names the broker trade server twice (account.server and the first checklist line).
# The guides describe the file as "specs only: no balance, login masked" and never say the server name is inside. Server
# plus the last two login digits narrows down the account. Passes when: the server is left out of the share block (or masked),
# or the guides say plainly that it is included and why it is needed.
def test_defect_share_file_names_the_trade_server_although_guides_call_it_specs_only(tmp_path, capsys, clean_env):
    code, out, cfg, data = run_verify(FakeTerminal(), tmp_path, capsys)
    share = (data / "exness_share.json").read_text(encoding="utf-8")
    guides = "".join((ROOT / "docs" / n).read_text(encoding="utf-8") for n in ("QUICKSTART_AR.md", "EXNESS_VERIFY_AR.md"))
    disclosed = re.search(r"exness_share\.json[^\n]*(الخادم|server)", guides) is not None
    assert "Exness-MT5Trial9" not in share or disclosed


def test_connection_check_hides_balance_unless_asked(clean_env):
    term = FakeTerminal()
    hidden = check_connections.mt5(False, mt5_module=term, sleep=term.sleep, clock=term.clock)
    assert "مخفي" in hidden and not re.search(r"1,?234\.56|1,?230\.12", hidden) and str(LOGIN) not in hidden and HOLDER not in hidden
    shown = check_connections.mt5(True, mt5_module=FakeTerminal(), sleep=term.sleep, clock=term.clock)
    assert "1,234.56" in shown and str(LOGIN) not in shown


def test_default_paper_mode_keeps_the_configured_balance_out_of_state_dashboard_outbox_and_answers(tmp_path):
    """After --source mt5 the balance in config/account.json is the real one. In the default paper mode it must not travel:
    the paper ledger starts from paper_balance. (INFO, measured in a scratch probe and not asserted here: with --no-paper the
    configured balance is written to data/state.json, dashboard/index.html and the report text sent to Telegram; none of
    those files is on the guides' never-send list, and docs/PAPER_TRADING_AR.md does not say so.)"""
    acct = Account(balance=8317.29)                          # a made-up stand-in for a real balance
    led = Ledger(tmp_path / "ledger.db"); tg = Telegram(token="", chat_id="", outbox=tmp_path / "outbox.jsonl")
    paper = PaperAccount(led, acct, now=ts("2026-08-20 17:00"))
    mon = Monitor(P110, acct, led, tg, state_path=tmp_path / "state.json", paper=paper)
    t = ts("2026-08-20 17:30")
    while t <= ts("2026-08-20 18:30"):
        mon.step(t); t += timedelta(minutes=15)
    dash.build(tmp_path / "state.json", tmp_path / "dashboard.html")
    said = paper.summary_ar()
    led.db.close()
    assert paper.mode == "paper" and paper.start_balance == Account().paper_balance != acct.balance
    texts = said + "".join(p.read_text(encoding="utf-8", errors="replace") for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".png")
    assert (tmp_path / "outbox.jsonl").exists() and (tmp_path / "dashboard.html").exists() and "SELL" in texts
    assert not re.search(r"8,?317(\.29)?\b", texts)


def test_every_default_runtime_file_is_ignored_by_git_including_temporary_names():
    if not scan.git_available(ROOT):
        pytest.skip("not a git checkout")
    local = [".env", ".btcpro-ab12cd.env", "config/account.json", "config/account.tmp.bak", "data/ledger.db", "data/ledger.db-journal",
             "data/ledger.db-wal", "data/outbox.jsonl", "data/state.json", "data/runner_state.json", "data/runner_state.tmp.json",
             "data/telegram_state.json", "data/telegram_state.tmp.json", "data/runner_lock.log", "data/exness_spec.json",
             "data/exness_share.json", "data/exness_verify.log", "data/price_diff.csv", "data/charts/20260820-180000.png",
             "dashboard/index.html", "data/sim_state.json", "data/sim_outbox.jsonl"]
    for rel in local:
        r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=str(ROOT), capture_output=True, timeout=30)
        assert r.returncode == 0, f"{rel} is not ignored by git"
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=str(ROOT), capture_output=True, timeout=30).stdout.decode("utf-8", "replace").split("\0")
    assert not [p for p in tracked if p in local or (p.startswith("data/") and p != "data/.gitkeep")]


# =====================================================================================================================
# 3. Secrets: token and investor password
# =====================================================================================================================
class Ticker:
    """Clock and stop-event in one: waiting advances time at once, so the runner never really sleeps."""
    def __init__(self): self.t = 0.0
    def __call__(self): self.t += 0.4; return self.t
    def is_set(self): return False
    def set(self): pass
    def wait(self, s): self.t += float(s); return False


def all_bytes_under(folder: Path) -> bytes:
    return b"\n".join(p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file())


def test_live_runner_session_leaves_no_token_or_telegram_id_in_any_file_console_line_or_log(tmp_path, clean_env, caplog):
    """Monitor + Runner + real HTTP to the local mock: a recommendation with a chart, owner questions, failed sends, a
    poll conflict and a revoked token. Then every byte written to disk, every console line and every log record is searched."""
    token = fake_token("B"); owner = 7700112233
    with MockTelegram(token=token, owner_id=owner) as mock:
        clean_env.setenv("TELEGRAM_API_BASE", mock.base_url)
        caplog.set_level(logging.DEBUG)
        led = Ledger(tmp_path / "ledger.db")
        tg = Telegram(token=token, chat_id=owner, user_id=owner, outbox=tmp_path / "outbox.jsonl", sleep=lambda s: None, max_retries=1)
        console: list = []
        mon = Monitor(P110, Account(), led, tg, state_path=tmp_path / "state.json",
                      paper=PaperAccount(led, Account(), now=ts("2026-08-20 17:30")), console=console.append)
        clock = {"now": ts("2026-08-20 17:45")}; tick = Ticker()
        r = runner.Runner(mon, tg, interval=60, state_path=tmp_path / "runner_state.json", now_fn=lambda: clock["now"], clock=tick,
                          stop=tick, out=console.append, dashboard=lambda sp: dash.build(sp, tmp_path / "dashboard.html"))
        r.step_once()
        mock.push_message("أعطني ملخص السوق"); mock.push_message("أعطني نتائج توصيات اليوم"); r.wait(4)
        clock["now"] = ts("2026-08-20 18:00"); r.step_once()                         # the SELL recommendation and its chart
        mock.fail_next("sendMessage", 500, times=2); assert r.send("رسالة لن تصل") is False
        mock.fail_next("getUpdates", 409); r.wait(4)
        clock["now"] = ts("2026-08-20 18:15"); r.step_once(); summary = r.finish()
        revoked = Telegram(token=fake_token("C"), chat_id=owner, user_id=owner, outbox=tmp_path / "outbox.jsonl", sleep=lambda s: None, max_retries=0)
        with pytest.raises(TelegramError) as ei:
            revoked.get_me()
        led.db.close()
        sent_texts = mock.texts()
    assert summary["ledger_ok"] and summary["outcomes"].get("ISSUED") == 1 and mock.photos and len(sent_texts) >= 4
    assert summary["telegram"]["failed"] >= 1 and summary["telegram"]["poll_errors"] >= 1
    assert any("HTTP 500" in line for line in console) and any(line.startswith("telegram (1): TelegramError") for line in console)
    disk = all_bytes_under(tmp_path)
    assert b"SELL" in disk and (tmp_path / "dashboard.html").exists() and (tmp_path / "telegram_state.json").exists()
    spoken = "\n".join(console) + caplog.text + str(ei.value) + repr(ei.value) + "".join(traceback.format_exception(ei.value)) + repr(tg) + "\n".join(sent_texts)
    for tok in (token, fake_token("C")):
        for needle in (tok, tok.split(":")[1], quote(tok, safe=""), tok.replace(":", "%3a")):
            assert needle.encode() not in disk, "token text found in a file written by the session"
            assert needle not in spoken, "token text found in console, log, exception or outgoing message"
    assert str(owner).encode() not in disk and str(owner) not in "\n".join(console) + caplog.text       # chat id and user id stay out too
    assert ei.value.__cause__ is None and ei.value.__context__ is None and "401" in str(ei.value)
    # Known limit, reported as INFO: the URL with the token is a local variable of Telegram._request, so a crash reporter that
    # prints frame locals (traceback capture_locals=True, pytest -l, rich show_locals) would show it. Plain tracebacks do not.


# DEFECT (minor): api_base() promises "http only for localhost, so the token is never sent unencrypted". It validates with
# urllib.parse, but requests/urllib3 parse the authority differently: for "http://HOST\@127.0.0.1" urlparse sees host
# 127.0.0.1 (accepted) while requests connects to HOST over plain http and puts the token in the path.
# TELEGRAM_API_BASE is read from the environment and scripts/run.py loads .env into it. Passes when: the host that will
# really be contacted is the one that was validated (reject backslash/userinfo, or validate with the HTTP library's parser).
@pytest.mark.parametrize("value", ["http://attacker.example\\@127.0.0.1", "http://attacker.example\\@localhost:8081"])
def test_defect_api_base_http_guard_is_bypassed_by_a_backslash_before_the_at_sign(value):
    try:
        base = tb.api_base(value)
    except ValueError:
        return                                               # rejecting the value is the fix
    url = requests.Request("GET", f"{base}/bot{fake_token()}/getMe").prepare().url
    contacted = urllib3.util.parse_url(url)
    assert contacted.host in ("127.0.0.1", "localhost", "[::1]"), f"plain-http request would go to {contacted.host!r}"


def test_api_base_rejects_plain_http_and_non_http_schemes_for_remote_hosts(clean_env):
    for bad in ("http://example.com", "http://127.0.0.1.example.com", "http://localhost.example.com", "http://localhost@example.com",
                "http://example.com#@localhost", "http://example.com/@localhost", "ftp://localhost", "file:///etc/passwd", "localhost:8081", ""):
        if bad == "":
            continue
        with pytest.raises(ValueError):
            tb.api_base(bad)
    assert tb.api_base() == "https://api.telegram.org"
    # INFO: any https host is accepted (TELEGRAM_API_BASE=https://other.example sends the token there) and nothing at
    # start-up says that the API base is not Telegram's own. Reported, not asserted as a defect.
    assert tb.api_base("https://other.example") == "https://other.example"


# DEFECT (major): the user's rule is "secrets stay local in a secure store". On Windows chmod protects nothing, keyring is an
# optional install, and the default setup (backend auto) then writes the bot token as plain text into .env inside the
# project folder with only a warning afterwards. The quick start suggests a folder like C:\btcpro, outside the user profile.
# Passes when: on Windows the default refuses the plain-text fallback (clear message: install keyring, or pass
# --backend dotenv knowingly) and stores the token only in a real keyring backend.
def test_defect_default_setup_on_windows_without_keyring_writes_the_token_to_a_plain_text_file(tmp_path, clean_env):
    clean_env.setattr(secrets_store, "IS_WINDOWS", True); clean_env.setattr(secrets_store, "keyring_module", lambda: None)
    token = fake_token("D"); env = tmp_path / ".env"
    try:
        res = secrets_store.save({secrets_store.TOKEN: token, secrets_store.CHAT_ID: "1", secrets_store.USER_ID: "1"}, env_path=env, backend="auto")
    except RuntimeError as e:
        assert token not in str(e) and (not env.exists() or token not in env.read_text(encoding="utf-8"))
        return
    assert res.backend == "keyring" and (not env.exists() or token not in env.read_text(encoding="utf-8")), \
        "default backend stored the token in a plain-text file on Windows"


# DEFECT (minor): the alternative MT5 method in docs/EXNESS_VERIFY_AR.md has the user type MT5_INVESTOR_PASSWORD into .env by
# hand. A hand-made file is group/world readable (0644) on POSIX, and load_env() (used by run.py, exness_verify.py and
# check_connections.py) loads it without tightening the mode and without a word. Only telegram_setup.py ever chmods .env.
# Passes when: load_env() tightens a secret-bearing .env to 0600, or warns (without the value) that others can read it.
@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_defect_world_readable_env_file_with_the_investor_password_is_loaded_without_warning(tmp_path, clean_env, capsys, caplog, recwarn):
    pw = fake_password("Zx9", "kLm", "Q2w!"); env = tmp_path / ".env"
    env.write_text(f"MT5_LOGIN={LOGIN}\nMT5_INVESTOR_PASSWORD={pw}\nMT5_SERVER=Demo-Server\n", encoding="utf-8"); os.chmod(env, 0o644)
    with caplog.at_level(logging.DEBUG):
        loaded = load_env(env)
    io = capsys.readouterr(); noise = io.out + io.err + caplog.text + "".join(str(w.message) for w in recwarn.list)
    assert set(loaded) == {"MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER"} and pw not in noise and pw not in repr(loaded)
    mode = stat.S_IMODE(os.stat(env).st_mode)
    assert mode & 0o077 == 0 or re.search(r"0600|chmod|صلاحي", noise), f".env left at {oct(mode)} and nothing was said"


def test_no_script_accepts_a_secret_or_an_account_number_on_the_command_line():
    names = []
    for path in sorted((ROOT / "scripts").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                names += [(path.name, a.value) for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    assert len(names) > 30
    bad = [n for n in names if re.search(r"token|pass|pwd|secret|api|key|login|chat|user", n[1], re.I)]
    assert bad == [], bad


# ---------------------------------------------------------------------- the pre-commit scanner
def rules_hit(text: str, path: str) -> set:
    return {f.rule for f in scan.filter_findings(scan.scan_text(text, path))}


def test_scanner_catches_common_shapes_and_never_prints_the_secret(tmp_path):
    token = fake_token("E"); pw = fake_password("Zx9", "kLm", "Q2w!")
    cases = {
        "token in dotenv": (".env.example", "TELEGRAM_BOT_TOKEN=" + token),
        "token in a pasted request line": ("notes.md", "GET /bot" + token + "/getMe 200"),
        "token url-encoded (caught only by the entropy rule, not by the token format rule)": ("debug.txt", "url=/bot" + quote(token, safe="") + "/sendMessage"),
        "token in a python comment": ("x.py", "# " + token),
        "investor password in dotenv": (".env.example", "MT5_INVESTOR_PASSWORD=" + pw),
        "login and password side by side": ("notes.md", f"login: {LOGIN}\npass: {pw}"),
        "password keyword argument in python": ("x.py", f"connect(login={LOGIN}, password={pw!r}, server='S')"),
        "private key header": ("id.txt", "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5),
    }
    for label, (path, text) in cases.items():
        assert rules_hit(text, path), label
    leak = tmp_path / "leak.txt"; leak.write_text("TELEGRAM_BOT_TOKEN=" + token + "\nMT5_INVESTOR_PASSWORD=" + pw + "\n", encoding="utf-8")
    said: list = []
    assert scan.main([str(leak)], out=said.append) == 1
    printed = "\n".join(said)
    assert token not in printed and token.split(":")[1] not in printed and pw not in printed and "leak.txt:1" in printed and "leak.txt:2" in printed
    for label, (path, text) in {"placeholder": ("a.md", "MT5_INVESTOR_PASSWORD=كلمة_مرور_المستثمر"), "empty": (".env.example", "MT5_INVESTOR_PASSWORD="),
                                "format hint": ("a.md", "الرمز بصيغة `123456789:AA…`"), "env read": ("a.py", 'pw = os.getenv("MT5_INVESTOR_PASSWORD")')}.items():
        assert not rules_hit(text, path), label


# DEFECT (major): scripts/secret_scan.py is the only gate the pre-commit hook runs on a PUBLIC repository, and it lets
# realistic investor-password lines through. Exness/MT5 passwords must contain a special character; the scanner treats a
# value as a "placeholder" when it starts with one of { $ < % [ ( , contains "{", or is cut short by "#" (taken as a comment)
# within its first three characters. It also has no rule for the most natural hard-coding in Python,
# os.environ["MT5_INVESTOR_PASSWORD"] = "…". Passes when: every line below is reported (best fix: besides patterns, compare
# staged text with the real local values from .env / keyring / config, without printing them).
MISSED_PASSWORD_LINES = [
    ("hash_inside_first_three_chars", ".env.example", ("MT5_INVESTOR_PASSWORD=", "Xy", "#93k", "LmQ2")),
    ("starts_with_dollar", ".env.example", ("MT5_INVESTOR_PASSWORD=", "$", "Tr0ub4", "dorZ")),
    ("starts_with_parenthesis", ".env.example", ("MT5_INVESTOR_PASSWORD=", "(", "Qw7", "!zzLp9")),
    ("starts_with_percent", "notes.txt", ("MT5_INVESTOR_PASSWORD=", "%", "Qw7", "zzLp9a")),
    ("contains_brace", ".env.example", ("MT5_INVESTOR_PASSWORD=", "Qw7", "{", "zzLp9a")),
    ("python_environ_item_assignment", "scripts/debug_login.py", ("os.environ['MT5_INVESTOR_PASSWORD'] = '", "Zx9", "kLm", "Q2w!", "'")),
]


@pytest.mark.parametrize("label, path, parts", MISSED_PASSWORD_LINES, ids=[c[0] for c in MISSED_PASSWORD_LINES])
def test_defect_scanner_misses_realistic_investor_password_lines(label, path, parts):
    assert rules_hit("".join(parts), path), f"secret_scan.py reports nothing for: {label}"


# DEFECT (minor): the user's own "never send" list includes the full account number, and the repository rule is "no real
# account values in a tracked file", but the scanner has no rule for an account number or a Telegram id on its own. A filled-in
# .env.example (the easiest mistake: the file says "copy me to .env") passes the hook as long as the password line is empty.
# Passes when: a numeric value assigned to MT5_LOGIN / TELEGRAM_CHAT_ID / TELEGRAM_USER_ID in a committed file is reported.
@pytest.mark.parametrize("key", ["MT5_LOGIN", "TELEGRAM_CHAT_ID", "TELEGRAM_USER_ID"])
def test_defect_scanner_ignores_a_real_account_number_or_telegram_id_in_a_committed_env_file(key):
    text = f"{key}={LOGIN}\nMT5_INVESTOR_PASSWORD=\nMT5_SERVER=\n"
    assert rules_hit(text, ".env.example"), f"{key}=<digits> in .env.example is not reported"


# DEFECT (minor): the generic assignment rule backtracks quadratically on a long run of '-', '.' or '_' (every position can
# start a match and scans to the end of the run). Measured here: 5,000 dashes 0.8 s, 20,000 dashes 12.8 s; the scanner
# cuts lines at 200,000 characters, where one such line would take about twenty minutes. A commit containing a long ruler
# or minified path data would hang the hook. Passes when: scanning is linear in line length.
def test_defect_scanner_takes_quadratic_time_on_a_long_separator_line():
    t0 = time.perf_counter(); scan.scan_text("-" * 8000, "table.md"); took = time.perf_counter() - t0
    assert took < 0.5, f"8,000 dashes took {took:.2f}s (expected a few milliseconds)"


# =====================================================================================================================
# 4. Owner-only Telegram
# =====================================================================================================================
class Ctx:
    def __init__(self): self.calls = []
    def analyze(self, intent): self.calls.append(("analyze", intent)); return "WAIT"
    def market_summary(self): self.calls.append(("market", None)); return "ok"
    def stats(self, period): self.calls.append(("stats", period)); return "ok"
    def set_alerts(self, on): self.calls.append(("set_alerts", on))
    def cancel_last(self): self.calls.append(("cancel", None)); return "ok"
    def news(self): self.calls.append(("news", None)); return "ok"
    def why(self, d): self.calls.append(("why", d)); return "ok"


def push_raw(mock, kind="message", **fields):
    """Adds an update with arbitrary message fields (forward flags, via_bot, sender_chat…)."""
    with mock.lock:
        msg = {"message_id": mock.next_message_id, "date": int(time.time()), "chat": {"id": mock.owner_id, "type": "private"},
               "from": {"id": mock.owner_id, "is_bot": False}, "text": "أوقف التنبيهات"}
        msg.update(fields); mock.next_message_id += 1
        uid = mock.next_update_id; mock.next_update_id += 1
        mock.updates.append({"update_id": uid, kind: msg}); mock.lock.notify_all()
    return uid


def drain(tg, ctx, mock, rounds=6):
    off = 0
    for _ in range(rounds):
        off = tg.serve_once(ctx, off, timeout=0)
    return off


def test_strangers_groups_channels_bots_and_edits_get_no_reply_even_when_flooding(tmp_path, clean_env):
    with MockTelegram() as mock:
        clean_env.setenv("TELEGRAM_API_BASE", mock.base_url); mock.honor_allowed_updates = False
        owner = mock.owner_id
        tg = Telegram(token=mock.token, chat_id=owner, user_id=owner, outbox=tmp_path / "o.jsonl", sleep=lambda s: None); ctx = Ctx()
        for i in range(150):                                                         # a stranger floods the bot
            mock.push_message("أوقف التنبيهات", chat_id=FOREIGN_ID + i % 7)
        mock.push_message("أوقف التنبيهات", chat_id=owner, from_id=FOREIGN_ID)        # another user "inside" the owner's chat id
        mock.push_message("أوقف التنبيهات", chat_id=GROUP_ID, from_id=owner, chat_type="supergroup")    # the owner, but in a group
        mock.push_message("أوقف التنبيهات", chat_id=GROUP_ID, from_id=owner, chat_type="channel")
        mock.push_message("أوقف التنبيهات", kind="channel_post"); mock.push_message("أوقف التنبيهات", kind="edited_message")
        mock.push_message("أوقف التنبيهات", is_bot=True); mock.push_message("أوقف التنبيهات", with_from=False)
        push_raw(mock, sender_chat={"id": GROUP_ID, "type": "channel"})              # anonymous admin / linked channel
        push_raw(mock, kind="business_message"); push_raw(mock, text=None, caption="أوقف التنبيهات")
        push_raw(mock, **{"from": {"id": float(owner) + 0.5, "is_bot": False}})
        drain(tg, ctx, mock)
        assert ctx.calls == [] and mock.sent == [] and tg.ignored == 161 and mock.updates == []
        # legacy configuration (no TELEGRAM_USER_ID): still the owner's private chat only
        old = Telegram(token=mock.token, chat_id=owner, user_id=None, outbox=tmp_path / "o2.jsonl", state_path=tmp_path / "s2.json", sleep=lambda s: None)
        mock.push_message("أوقف التنبيهات", chat_id=owner, from_id=FOREIGN_ID)
        mock.push_message("أوقف التنبيهات", chat_id=owner, from_id=owner, chat_type="group")
        mock.push_message("أوقف التنبيهات", chat_id=GROUP_ID, from_id=owner, chat_type="supergroup")
        drain(old, ctx, mock, rounds=2)
        assert ctx.calls == [] and mock.sent == []
        group_bot = Telegram(token=mock.token, chat_id=GROUP_ID, user_id=owner, outbox=tmp_path / "o3.jsonl", state_path=tmp_path / "s3.json")
        assert group_bot._owner_message({"message": {"chat": {"id": GROUP_ID, "type": "supergroup"}, "from": {"id": owner}, "text": "x"}}) is None


def test_owner_flood_is_capped_old_commands_are_dropped_and_nothing_is_replayed_after_restart(tmp_path, clean_env):
    with MockTelegram() as mock:
        clean_env.setenv("TELEGRAM_API_BASE", mock.base_url)
        owner = mock.owner_id; ctx = Ctx()
        tg = Telegram(token=mock.token, chat_id=owner, user_id=owner, outbox=tmp_path / "o.jsonl", sleep=lambda s: None)
        for _ in range(40):
            mock.push_message("حلل البيتكوين الآن")
        off = drain(tg, ctx, mock, rounds=3)
        assert len(ctx.calls) == 12 and sum("طلبات كثيرة" in t for t in mock.texts()) == 1 and len(mock.sent) == 13       # default cap: 12 a minute
        mock.push_message("أوقف التنبيهات", date=time.time() - 11 * 60)             # sent while the assistant was down
        tg.serve_once(ctx, off, timeout=0)
        assert ("set_alerts", False) not in ctx.calls and sum("رسالة قديمة" in t for t in mock.texts()) == 1
        before = list(ctx.calls)
        again = Telegram(token=mock.token, chat_id=owner, user_id=owner, outbox=tmp_path / "o.jsonl", sleep=lambda s: None)   # restart
        drain(again, ctx, mock, rounds=2)
        assert ctx.calls == before and mock.updates == []
        state = (tmp_path / "telegram_state.json").read_text(encoding="utf-8")
        assert mock.token not in state and mock.token.split(":")[0] not in state and str(owner) not in state


def test_forwarded_and_inline_messages_sent_by_the_owner_count_as_owner_commands(tmp_path):
    """INFO, not a defect: the filter looks at who sent the message, not at who wrote the text. A message the owner forwards
    to the bot is executed as the owner's own command. The available commands only analyse, pause/resume alerts or close a
    paper recommendation, so the effect is limited; the guides should say that forwarding a text to the bot runs it."""
    owner = 424242
    tg = Telegram(token=fake_token("F"), chat_id=owner, user_id=owner, outbox=tmp_path / "o.jsonl")
    base = {"message_id": 1, "date": int(time.time()), "chat": {"id": owner, "type": "private"}, "from": {"id": owner, "is_bot": False}, "text": "أوقف التنبيهات"}
    fwd = dict(base, forward_origin={"type": "user", "sender_user": {"id": FOREIGN_ID}}, forward_from={"id": FOREIGN_ID}, forward_date=1)
    assert tg._owner_message({"update_id": 1, "message": fwd}) is not None
    assert tg._owner_message({"update_id": 2, "message": dict(base, via_bot={"id": 77, "is_bot": True})}) is not None


# =====================================================================================================================
# 5. Dashboard HTML built from state JSON
# =====================================================================================================================
PAYLOAD = ('"><img src=x onerror=PWN(1)><svg/onload=PWN(2)>\'</script><script>PWN(3)</script><!--<script> '
           'onmouseover=PWN(4) style="background:url(http://attacker.example/x)" x="')
HARNESS = r"""
const fs = require('fs'); const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script>([\s\S]*)<\/script>/); const els = {}; let pwned = 0; global.PWN = () => { pwned++; };
const el = id => ({ innerHTML: '', textContent: '', style: {}, offsetWidth: 0, setAttribute() {}, addEventListener() {},
  querySelector(q) { return (els[id + ' ' + q] = els[id + ' ' + q] || el(id + ' ' + q)); },
  getBoundingClientRect() { return { width: 0, left: 0, height: 0 }; } });
global.document = { getElementById: id => (els[id] = els[id] || el(id)) };
const S = new Function(m[1] + '\n;return S;')();
const out = {}; for (const k of Object.keys(els)) out[k] = els[k].innerHTML;
process.stdout.write(JSON.stringify({ els: out, state: S, pwned }));
"""
TAGS_OK = {"span", "div", "section", "h2", "code", "b", "bdi", "ul", "li", "table", "thead", "tbody", "tr", "td", "th", "svg", "polyline", "i"}
ATTRS_OK = {"class", "style", "dir", "id", "viewbox", "preserveaspectratio", "role", "aria-label", "fill", "stroke", "stroke-width",
            "vector-effect", "stroke-linejoin", "data-l"}
MAP_KEYS = ("outcomes", "outcomes_total", "veto_codes", "veto_labels", "connections", "agents")


class Markup(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.bad = []

    def handle_starttag(self, tag, attrs):
        if tag not in TAGS_OK:
            self.bad.append(("tag", tag))
        for name, value in attrs:
            if name not in ATTRS_OK or name.startswith("on"):
                self.bad.append(("attr", tag, name))
            elif "PWN" in (value or "") or "attacker" in (value or "") or "url(" in (value or ""):
                self.bad.append(("value", tag, name))

    def handle_comment(self, data):
        self.bad.append(("comment", data[:20]))


def real_state(tmp: Path, acct: Account, end: str) -> dict:
    led = Ledger(":memory:"); tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    mon = Monitor(P110, acct, led, tg, state_path=tmp / "state.json", paper=PaperAccount(led, acct, now=ts("2026-08-20 17:00")))
    t = ts("2026-08-20 17:30")
    while t <= ts(end):
        mon.step(t); t += timedelta(minutes=15)
    return json.loads((tmp / "state.json").read_text(encoding="utf-8"))


def poison(node, mode: str):
    """Replaces leaves with the payload: every string; in 'all' mode also every number, boolean and null."""
    if isinstance(node, dict):
        return {k: poison(v, mode) for k, v in node.items()}
    if isinstance(node, list):
        return [poison(v, mode) for v in node]
    if isinstance(node, str):
        return PAYLOAD
    if isinstance(node, bool) or node is None:
        return PAYLOAD if mode == "all" else node
    return PAYLOAD if mode in ("numbers", "all") else node


def render(tmp: Path, state: dict, label: str) -> dict:
    page = tmp / f"{label}.html"; html = dash.render(state); page.write_text(html, encoding="utf-8")
    assert len(re.findall(r"</script", html, re.I)) == 1, label                     # the payload cannot close the script element
    assert "<!--" not in html, label                                                 # nor open an HTML comment around it
    (tmp / "harness.js").write_text(HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp / "harness.js"), str(page)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, f"{label}: page script crashed: {r.stderr[-300:]}"
    return json.loads(r.stdout)


def test_dashboard_stays_inert_when_every_value_in_the_state_is_hostile(tmp_path):
    """State JSON is the only input of the page. Each string, then each number, then each key of the free-form maps, then
    everything at once is replaced by one markup/script payload. Nothing from the payload may become a tag, an attribute, a
    style or a comment, and no injected handler may run. (Also checked once by hand in headless Chrome: same result.)"""
    if NODE is None:
        pytest.skip("node is not available: the page script cannot be executed here")
    states = [real_state(tmp_path, Account(min_lot=1.0, lot_step=1.0), "2026-08-20 18:45"),     # WAIT with rejected setups
              real_state(tmp_path, Account(), "2026-08-20 18:00")]                              # an issued SELL recommendation
    assert states[0]["rejected"] and states[1]["decision"]["decision"] == "SELL" and states[1]["recs"]
    checked = 0
    for n, base in enumerate(states):
        for mode in ("strings", "numbers", "keys", "all"):
            st = poison(copy.deepcopy(base), mode)
            if mode in ("keys", "all"):
                for k in MAP_KEYS:
                    st[k] = {PAYLOAD + str(i): v for i, v in enumerate(st.get(k, {}).values())}
            got = render(tmp_path, st, f"s{n}_{mode}")
            assert got["pwned"] == 0 and got["state"] == st
            for name, html in got["els"].items():
                p = Markup(); p.feed(html)
                assert p.bad == [], (n, mode, name, p.bad[:3])
            checked += 1
            assert "&lt;img src=x onerror=PWN(1)&gt;" in got["els"]["m"]             # the payload is shown as text
    assert checked == 8
    odd = copy.deepcopy(states[1])
    odd["decision"].update(decision=PAYLOAD, tps=[PAYLOAD] * 3, candidate={"side": PAYLOAD}, quality=PAYLOAD, score=PAYLOAD, valid_until=PAYLOAD)
    odd["stats"] = {k: PAYLOAD for k in ("closed", "win_rate", "net_pnl", "profit_factor", "expectancy", "max_drawdown", "open")}
    odd["telegram"] = {"dry": PAYLOAD, "sent": PAYLOAD, "failed": "9" + PAYLOAD}; odd["closes"] = [PAYLOAD, 1, 2]
    odd["veto_codes"] = {"A": "5", "B": "7" + PAYLOAD}; odd["updated"] = PAYLOAD; odd["mode"] = PAYLOAD
    got = render(tmp_path, odd, "odd")
    for name, html in got["els"].items():
        p = Markup(); p.feed(html)
        assert p.bad == [] and got["pwned"] == 0, (name, p.bad[:3])


def test_dashboard_template_loads_nothing_and_talks_to_nothing():
    shell = dash.HTML.replace("__STATE__", "{}")
    for bad in ("http://", "https://", "//", "<link", "<img", "<iframe", "<object", "<embed", "<base", "<form", "http-equiv", "@import", "url(",
                " src=", " href=", "srcset", "fetch(", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon", "import(", "eval(",
                "new Function", "document.write", "document.cookie", "localStorage", "sessionStorage", "window.open", "location", "postMessage"):
        hits = [line for line in shell.splitlines() if bad in line and not (bad == "//" and line.lstrip().startswith("//"))]
        if bad == "//":                                      # allow JS line comments only
            hits = [line for line in hits if re.search(r"[^\s:]\s*//[A-Za-z0-9]", line) or re.search(r"[\"'(=]//", line)]
        assert hits == [], (bad, hits[:1])
    assert shell.count("<script") == 1 and shell.count("innerHTML=") >= 4


# =====================================================================================================================
# 6. The four user guides
# =====================================================================================================================
GUIDES = ("QUICKSTART_AR.md", "SETUP_AR.md", "TELEGRAM_AR.md", "EXNESS_VERIFY_AR.md")


def test_guides_never_ask_for_the_main_password_a_pasted_token_or_a_third_party_bot():
    for name in GUIDES:
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        for bad in ("TELEGRAM_BOT_TOKEN=", "MT5_PASSWORD", "MT5_MASTER", "@userinfobot", "@getidsbot", "@RawDataBot", "--token", "--password"):
            assert bad not in text, (name, bad)
        for line in text.splitlines():
            cmd = line.strip().strip("`")
            if cmd.startswith(("python ", "set ", "$env:", "export ", "setx ")):       # no secret as an option or a shell variable
                assert not re.search(r"\s--?[\w-]*(token|pass|secret|login)|\d{6,}:[\w-]{20,}|(TOKEN|PASSWORD|LOGIN)\s*=", cmd, re.I), (name, cmd)
            if "الرئيسية" in line:                           # the main trading password is only ever mentioned to forbid it
                assert re.search(r"لا |ولا |دخلت|دخلتَ|الدخول تم|ما لا ترسله|^- كلمة مرور التداول الرئيسية\.$", line), (name, line)
    quick = (ROOT / "docs" / "QUICKSTART_AR.md").read_text(encoding="utf-8")
    never = quick.split("## 10.", 1)[1].split("\n## ", 1)[0] if "## 10." in quick else quick.split("ما لا ترسله أبدًا", 1)[1]
    for item in ("كلمة مرور التداول الرئيسية", "كلمة مرور المستثمر", "رمز البوت", ".env", "رقم الحساب كاملًا", "exness_spec.json",
                 "exness_verify.log", "config/account.json", "لقطة شاشة"):
        assert item in never, item
    verify = (ROOT / "docs" / "EXNESS_VERIFY_AR.md").read_text(encoding="utf-8")
    assert "غير موصى بها" in verify and "نصًّا صريحًا" in verify and "لا تكتب كلمة مرور التداول الرئيسية في أي مكان أبدًا" in verify
    # Reported as findings without a test (they need wording, not code): the guides do not say how to bring the token from
    # the phone (BotFather) to the PC without sending it through another app, and they call the share file "specs only".
