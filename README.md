# Stock Research Tools (אישי)

מערכת מחקר מניות אישית: נתונים, איתותי חריגות, base rates, ניתוח Gemini בכמה ריצות + סקפטיקן, גודל פוזיציה, יומן כיול ודשבורד פרטי.
כלי מחקר בלבד, לא ייעוץ השקעות.

## הקמה (כ-20 דקות, הכל חינם)
1. צור ב-GitHub repo **פרטי (Private)** והעלה אליו את כל הקבצים האלה. חשוב: פרטי, כי הפלט כולל המלצות והסכום שלך.
2. מפתחות חינמיים:
   - Gemini: aistudio.google.com ואז Get API key
   - Finnhub: finnhub.io ואז Sign up ואז API key
3. ב-GitHub: Settings > Secrets and variables > Actions
   - Secrets: `GEMINI_API_KEY`, `FINNHUB_API_KEY`, `CAPITAL` (הסכום שאתה מוכן שהמערכת תשקול, למשל 10000)
   - Variables: `WATCHLIST` (למשל `AAPL,MSFT,NVDA,GOOGL,AMZN,META,JPM,XOM,LLY,COST`)
4. Actions > daily-analysis > Run workflow. אחרי דקה-שתיים יופיע `output/latest.json`.
   מאותו רגע הוא רץ לבד כל יום חול אחרי סגירת וול סטריט.
5. דשבורד פרטי: share.streamlit.io > New app > בחר את ה-repo (app.py) > Deploy.
   אחר כך App settings > Sharing > "Only specific people can view this app" והוסף רק את המייל שלך.
   ה-app לא מחזיק שום מפתח, הוא רק קורא קבצים.

## הרצה מקומית (אופציונלי)
```
pip install -r requirements.txt
python tests/smoke_test.py                  # בדיקה שהכל תקין (offline)
python -m stock_tools.backtest --drop 0.15 --window 21 --hold 63 --stop 0.15
GEMINI_API_KEY=... python -m stock_tools.run_daily --only-triggered
python -m stock_tools.calibrate
```

## איך זה עובד
- `data.py` נתונים אמיתיים בלבד. כל מספר מגיע מ-API, לא מה-AI.
- `features.py` תנודתיות, ירידה משיא, RSI, z-score ו"למה עכשיו".
- `base_rates.py` איך מצבים דומים הסתיימו בעבר מול SPY (כניסה ביום אחרי האיתות, בלי הצצה לעתיד).
- `analyze.py` 3 ריצות אנליסט + סקפטיקן. טענות בלי מקור נמחקות. שערי איכות בקוד: נתונים ישנים, נזילות, דוחות קרובים.
- `sizing.py` סכום לפי סיכון לעסקה, תקרה לפוזיציה ותקרת חשיפה, ומוקטן בביטחון נמוך.
- `calibrate.py` בודק אחרי 5/21/63 ימים אם "High" באמת עדיף על "Low".

## כללי אצבע
- 3 החודשים הראשונים: ללא כסף אמיתי. השווה ל-SPY ביומן.
- backtest על מניות גדולות של היום מוטה כלפי מעלה (survivorship bias). התייחס לתוצאות כאופטימיות.
- מגבלות חינם: Gemini ו-Finnhub מגבילים קריאות. `--only-triggered` מנתח רק מניות עם תנועה חריגה.
- שם המודל (`GEMINI_MODEL`) משתנה עם הזמן. אם יש שגיאה, בדוק ב-AI Studio את המודל החינמי העדכני.
- הוראות בטיחות: לעולם אל תכניס מפתחות לקוד או לדשבורד.
