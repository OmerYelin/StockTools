# Stock Research Tools (אישי)

מערכת מחקר מניות אישית: נתונים, מצב שוק, ציון כמותי, איתותי חריגות, base rates מול בסיס (edge),
ניתוח Gemini חסכוני עם סקפטיקן, גודל פוזיציה מותאם סיכון ומתאם, אירועי עולם וסקטורים, יומן כיול ודשבורד פרטי.
כלי מחקר בלבד, לא ייעוץ השקעות.

## הקמה (הכל חינם)
1. repo **פרטי** ב-GitHub עם כל הקבצים (כולל `.github/workflows/daily.yml`).
2. מפתחות: Gemini (aistudio.google.com) ו-Finnhub (finnhub.io).
3. Settings > Secrets and variables > Actions:
   - Secrets: `GEMINI_API_KEY`, `FINNHUB_API_KEY`, `CAPITAL`
   - Variables (אופציונלי): `WATCHLIST`, `GEMINI_MODEL`, `ANALYST_RUNS`, `AI_MAX_STOCKS`
   - Settings > Actions > General > Workflow permissions: Read and write
4. Actions > daily-analysis > Run workflow (בפעם הראשונה ידנית, אחר כך רץ לבד בימי חול).
5. דשבורד: share.streamlit.io > New app > `app.py`. Sharing > רק המייל שלך.
   לצ'אט: Manage app > Settings > Secrets > `GEMINI_API_KEY = "..."`.

## מה השתנה בגרסה זו
- **ציון כמותי (0-100)** לכל מניה בלי עלות AI: מומנטום, מגמה, כוח יחסי, תיקון מחיר, איכות, סיכון (heuristic, לא מותאם).
- **מצב שוק** (risk_on / neutral / risk_off) מקטין גודל פוזיציה כשהשוק בסיכון.
- **Edge:** base rate של המצב פחות הממוצע הלא-מותנה. edge קרוב לאפס = אין ראיה שהמצב עוזר.
- **קשר לאירועי עולם:** אירועים מסווגים מקושרים לסקטור של המניה ונכנסים כראיה ל-AI.
- **חיסכון בקריאות Gemini:** 2 ריצות אנליסט (שלישית רק לשבירת שוויון), סקפטיקן רק למקרי קנייה, תקציב `AI_MAX_STOCKS`.
- **עמידות:** מעבר אוטומטי למודל אחר בחריגת מכסה, ריצה שלא קורסת, וכיבוי AI אחרי שני כשלים רצופים.
- **מתאם:** מניה שמתואמת מעל 0.8 עם הצעה קודמת מקבלת חצי סכום.
- **Backtest:** פיצול מדגם פנימי / מחוץ למדגם לזיהוי overfitting.
- **כיול:** בודק גם את רמת הביטחון של ה-AI וגם את הציון הכמותי.

## בדיקות (offline)
```
python tests/smoke_test.py
python tests/e2e_test.py      # דורש: pip install -r requirements.txt
```

## כללי אצבע
- 3 החודשים הראשונים: ללא כסף אמיתי. השווה ל-SPY ביומן ובלשונית הכיול.
- backtest על מניות גדולות של היום מוטה כלפי מעלה (survivorship bias).
- רשימת האירועים ההיסטוריים ב-`stock_tools/events.py` נכתבה ידנית: בדוק תאריכים.
- לעולם אל תכניס מפתחות לקוד או לדשבורד.
