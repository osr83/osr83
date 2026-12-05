# BTC INTELLIGENCE PRO

مساعد تحليل وتوصيات للبيتكوين (Exness × TradingView × Telegram). **تحليل فقط: لا ينفّذ أي صفقة، ولا يوجد في الكود مسار لتنفيذ أوامر.**

## الحالة الفعلية (5 ديسمبر 2026)

| معيار التسليم | الحالة | الدليل |
|---|---|---|
| اتصال TradingView | يعمل داخل جلسة Claude | أسعار لحظية، 6 اختبارات Deep Backtesting، سكربت محفوظ في الحساب |
| مواصفات Exness | جزئي | مستنتجة من لقطة الشاشة؛ الحد الأدنى للوت غير مؤكد (`docs/EXNESS_ACCOUNT.md`) |
| جسر MT5 للقراءة فقط | مكتوب ومختبر بمحاكي فقط | لم يتصل بحساب حقيقي بعد (يحتاج Windows وكلمة مرور المستثمر) |
| اختبار الاستراتيجيات | تم، والنتيجة سلبية | 6 استراتيجيات خسرت كلها (`docs/STRATEGY_LAB.md`) |
| محرك التوصيات | يعمل، **غير مُثبت الربحية** | اختبارات آلية + محاكاة |
| تنبيهات Telegram | وضع المحاكاة فقط | لم تُرسل أي رسالة حقيقية (لا يوجد رمز بوت بعد) |
| المحادثة مع المساعد | منطق الأسئلة مختبر | 16 صيغة سؤال عربية؛ لم يُجرَّب على Telegram حقيقي |
| لوحة التحكم | تعمل | `docs/img/dashboard_iphone.png` |
| سجل التوصيات | يعمل | SQLite + اختبارات |
| انقطاع الاتصال واستعادته | مختبر بمحاكاة | `tests/test_monitor.py` |
| قواعد المخاطر | مختبرة | `tests/test_risk.py`, `tests/test_engine.py` |
| تشغيل 24/7 | **غير منشور** | لا VPS بعد |

## البنية

```
btcpro/
  config.py          إعدادات الحساب (config/account.json)
  risk.py            حجم اللوت، التكاليف، حواجز الخسارة (Agent 06)
  indicators.py      EMA/RSI/ATR/ADX/VWAP، شموع مغلقة فقط
  structure.py       Swings/BOS/CHoCH/FVG/Order Block/Sweep (Agents 01-03)
  engine.py          القرار النهائي والفيتو (Agent 08)، حتمي بلا نموذج لغوي
  ledger.py          سجل التوصيات ومتابعتها (Agent 07)
  monitor.py         المراقبة المستمرة والتنبيهات والمساعد
  telegram_bot.py    الإرسال والأسئلة العربية
  mt5_bridge.py      جسر Exness للقراءة فقط
  data_sources/      Synthetic / CSV / Binance العام / MT5
pine/                سكربت مختبر الاستراتيجيات (Agent 05)
dashboard/build.py   لوحة التحكم (ملف HTML واحد)
scripts/             run.py | simulate.py | check_connections.py
tests/               31 اختبارًا
```

الأخبار (Agent 04) والتحليل المتقدم يعملان عبر جلسة Claude مع TradingView، لا داخل المشغّل المستقل.

## بيانات مباشرة أم مستنتجة

- **مباشرة:** الأسعار والشموع والأحجام (TradingView/Binance/MT5)، التقويم الاقتصادي، العناوين الإخبارية.
- **مستنتجة من الشموع:** السيولة، Order Blocks، FVG، سحب السيولة. ليست بيانات دفتر أوامر.
- **غير متاحة:** دفتر الأوامر، Volume Profile الحقيقي، الفائدة المفتوحة، معدلات التمويل، التصفيات، Webhooks.

## التشغيل

```bash
pip install -r requirements.txt
python -m pytest -q                      # الاختبارات
python scripts/simulate.py               # محاكاة كاملة على بيانات اصطناعية
python scripts/check_connections.py      # فحص الاتصالات على جهازك
python scripts/run.py --source binance   # تشغيل حي ببيانات عامة
python scripts/run.py --source mt5       # أسعار Exness (Windows)
```

الإعداد خطوة بخطوة: `docs/SETUP_AR.md`.
