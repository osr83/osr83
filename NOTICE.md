# NOTICE — المصادر والشروط والتراخيص

آخر تحديث: 6 ديسمبر 2026.

هذا الملف يلخّص بكلام بسيط من أين تأتي البيانات والأدوات التي يستعملها BTC INTELLIGENCE PRO وما شروطها.
هو تلخيص لما قرأه المشروع، **وليس استشارة قانونية**. مصدر كل معلومة هنا: `docs/DATA_SOURCES_AR.md` (البيانات)
و`docs/TOOLING_REVIEW_AR.md` (المكتبات).

## 1. ترخيص كود هذا المستودع

- صاحب المستودع **لم يختر ترخيصًا للكود بعد**. (The repository owner has not chosen a licence for the code yet.)
- لا يوجد ملف `LICENSE`. إلى أن يُضاف، وجود الكود على GitHub لا يمنح إذنًا بنسخه أو إعادة استعماله أو توزيعه.
- المشروع أداة تحليل شخصية. لا ينفّذ أي صفقة، وليس نصيحة استثمارية، ولا يَعِد بربح.

## 2. بيانات السوق: Binance public data

| البند | القيمة |
|---|---|
| المصدر | Binance Vision: الأرشيف `data.binance.vision`، وواجهة السوق الفوري العامة `data-api.binance.vision` (بلا مفتاح) |
| الشروط | **Binance Vision Dataset Terms**، الإصدار 1.0 (Version 1.0, Last Updated: August 26, 2026) |
| الرخصة | **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International) |
| الاستعمال هنا | بحث شخصي غير تجاري (personal non-commercial research): اختبار خلفي تاريخي وتداول ورقي |
| نص الشروط | <https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf> |

ما يلتزم به المشروع:

1. **البيانات الخام لا يُعاد توزيعها في هذا المستودع.** المجلد `data/market/` وكل ملفات `*.parquet` و`*.zip` مستثناة من git.
   من يريد البيانات ينزّلها بنفسه من المصدر: `python scripts/fetch_data.py`.
2. **كل جدول أو رسم مشتق من هذه البيانات** منشور في هذا المستودع (في `research/` و`docs/`) تسري عليه هذه النسبة، ويبقى
   بالرخصة نفسها (CC BY-NC-SA 4.0):

   > Source: Binance Vision (https://data.binance.vision), under the Binance Vision Dataset Terms v1.0, licensed CC BY-NC-SA 4.0.
   >
   > المصدر: Binance Vision، بشروط Binance Vision Dataset Terms الإصدار 1.0، برخصة CC BY-NC-SA 4.0.

   النسبة مكتوبة هنا مرة واحدة. ملفات التقارير نفسها لا تكرر هذا السطر بعد؛ من ينسخ جدولًا أو رسمًا خارج المستودع ينسخ السطر معه.

3. **لا استعمال تجاري.** التوصيات لصاحب المشروع وحده. لا تُباع ولا تُوزَّع بمقابل.
4. اسم Binance يُذكر هنا لنسبة المصدر فقط، لا لتسويق أي شيء. هذا المشروع لا علاقة له بـBinance.
5. البيانات تأتي بلا ضمان دقة أو اكتمال. فحص جودتها في `docs/DATA_QUALITY.md`.

ما لم يُحسم بعد (نذكره بصدق):

- هل تسري شروط Binance Vision على واجهة `data-api.binance.vision` أيضًا أم على الأرشيف فقط؟ غير معروف.
- الشروط تمنع "live proprietary trading execution" ولا تعرّف العبارة. النظام لا ينفّذ شيئًا. قبل الاعتماد على مال حقيقي
  يُعاد قراءة البند 4.2 من الشروط.
- الرخصة تُلزم العمل المشتق المُعاد توزيعه بالرخصة نفسها. أثر ذلك على اختيار ترخيص للمستودع قرار لصاحبه، ولم يُتخذ.

ملفان صغيران في المستودع ليسا من أرشيف Binance Vision، نذكرهما للأمانة:

- `tests/fixtures/btcusdt_5m_real_ohlc_72bars.csv`: 72 شمعة (ست ساعات، بلا أحجام) للرمز `BINANCE:BTCUSDT` كما عرضه TradingView. تُستعمل في اختبار آلي فقط.
- `research/forensics/tv_raw/*.json`: مخرجات اختبار خلفي (قوائم صفقات) من TradingView Strategy Tester.

شروط TradingView في إعادة نشر مثل هذين الملفين لم تُراجَع في هذا المشروع بعد.

## 3. TradingView

- TradingView يُستعمل هنا **أداة عرض واختبار** (display and backtest tool): عرض الشارت، وتشغيل Strategy Tester للتحقق المستقل من نتائج محرك المشروع.
- الملف `pine/btcpro_strategy_lab.pine` كُتب لهذا المشروع. لا يُنسخ إلى المستودع كود Pine من سكربتات الآخرين.
- TradingView وPine Script اسمان تجاريان لأصحابهما. هذا المشروع لا علاقة رسمية له بـTradingView.

## 4. Exness وMetaTrader 5

- لا تُخزَّن في المستودع أي بيانات من حساب Exness. ما يقرؤه النظام من الحساب يبقى على جهاز صاحبه في `data/` و`config/account.json` (مستثنيان من git).
- حزمة **MetaTrader5** (من MetaQuotes) اختيارية وتعمل على Windows فقط. PyPI يذكر ترخيصها MIT، وتوزيعها ثنائي مغلق. لا تُرفق هنا؛ يثبّتها المستخدم بنفسه.
- المشروع يستعملها للقراءة فقط عبر قائمة بيضاء (`btcpro/mt5_bridge.py`)، وبكلمة مرور المستثمر.
- Exness وMetaTrader اسمان تجاريان لأصحابهما. هذا المشروع لا علاقة رسمية له بهما.

## 5. Telegram

المشروع يتصل بـTelegram Bot API مباشرة عبر HTTPS بمكتبة `requests`. لا تُستعمل مكتبة Telegram خارجية.

## 6. مكتبات الطرف الثالث (third-party libraries)

لا تُرفق أي مكتبة داخل المستودع. يثبّتها `pip` من PyPI، ولكل منها ترخيصها. الترخيص أدناه مقروء من بيانات الحزمة
المثبتة على جهاز التطوير، إلا حيث ذُكر غير ذلك.

| المكتبة | الحد الأدنى | الترخيص | أين تُطلب |
|---|---|---|---|
| pandas | 3.0.5 | BSD-3-Clause | `requirements.txt` |
| numpy | 2.5.3 | BSD-3-Clause (مع مكوّنات مضمّنة متساهلة) | `requirements.txt` |
| requests | 2.34.2 | Apache-2.0 | `requirements.txt` |
| matplotlib | 3.11.2 | ترخيص matplotlib (على نمط PSF) | `requirements.txt` |
| pyarrow | 26.0.1 | Apache-2.0 | `requirements.txt` |
| pytest | 9.1.1 | MIT | `requirements.txt` |
| scipy | 1.18.1 | BSD-3-Clause | `requirements-research.txt` |
| scikit-learn | 1.9.1 | BSD-3-Clause | `requirements-research.txt` |
| lightgbm | 4.7.0 | MIT | `requirements-research.txt` |
| statsmodels | 0.15.0 | BSD-3-Clause | `requirements-research.txt` |
| keyring (اختيارية) | — | MIT (من بيانات PyPI؛ غير مثبتة على جهاز التطوير) | تعليق في `requirements.txt` |
| MetaTrader5 (اختيارية، Windows) | — | MIT بحسب PyPI؛ ثنائي مغلق | تعليق في `requirements.txt` |

كل هذه التراخيص متساهلة: لا تفرض ترخيصًا معيّنًا على كود المشروع.
