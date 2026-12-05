"""Sector reaction to events (event study vs SPY) + curated historical event list.
The curated list is a starting point written from memory: verify dates and edit freely."""
from __future__ import annotations

import pandas as pd

SECTOR_ETFS = {
    "XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care",
    "XLY": "Consumer Discretionary", "XLP": "Consumer Staples", "XLI": "Industrials",
    "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real Estate", "XLC": "Communication",
}
SECTOR_HE = {
    "XLK": "טכנולוגיה", "XLF": "פיננסים", "XLE": "אנרגיה", "XLV": "בריאות",
    "XLY": "צריכה מחזורית", "XLP": "צריכה בסיסית", "XLI": "תעשייה",
    "XLU": "שירותים (חשמל/מים)", "XLB": "חומרי גלם", "XLRE": "נדל\"ן", "XLC": "תקשורת",
}
TYPE_HE = {
    "rates": "ריבית", "inflation": "אינפלציה", "geopolitics": "גיאופוליטיקה", "energy": "אנרגיה",
    "banking": "בנקאות", "trade": "סחר ומכסים", "politics": "פוליטיקה/בחירות",
    "pandemic": "מגפה", "markets": "שוק", "earnings": "דוחות", "other": "אחר",
}

# date = first market reaction day (day 0). Return is measured from the prior close.
EVENTS = [
    {"date": "2016-06-24", "type": "politics", "name": "Brexit: תוצאות משאל העם"},
    {"date": "2016-11-09", "type": "politics", "name": "בחירות בארה\"ב 2016"},
    {"date": "2018-03-22", "type": "trade", "name": "הכרזת מכסים על סין"},
    {"date": "2019-08-05", "type": "trade", "name": "החרפת מלחמת הסחר עם סין"},
    {"date": "2020-03-09", "type": "energy", "name": "מלחמת מחירי נפט סעודיה-רוסיה"},
    {"date": "2020-03-12", "type": "pandemic", "name": "ארגון הבריאות מכריז על מגפה"},
    {"date": "2020-03-16", "type": "rates", "name": "הפד מוריד ריבית לאפס + QE"},
    {"date": "2020-04-20", "type": "energy", "name": "מחיר נפט WTI שלילי"},
    {"date": "2020-11-09", "type": "pandemic", "name": "פייזר: חיסון יעיל"},
    {"date": "2022-02-24", "type": "geopolitics", "name": "פלישת רוסיה לאוקראינה"},
    {"date": "2022-03-16", "type": "rates", "name": "הפד: העלאת ריבית ראשונה"},
    {"date": "2022-06-15", "type": "rates", "name": "הפד: העלאה של 0.75%"},
    {"date": "2022-11-10", "type": "inflation", "name": "אינפלציה נמוכה מהצפוי (CPI)"},
    {"date": "2023-03-13", "type": "banking", "name": "קריסת SVB"},
    {"date": "2023-10-09", "type": "geopolitics", "name": "מתקפת 7 באוקטובר"},
    {"date": "2024-08-05", "type": "markets", "name": "קריסת ה-carry trade של היין"},
    {"date": "2024-09-18", "type": "rates", "name": "הפד: הורדת ריבית ראשונה"},
    {"date": "2024-11-06", "type": "politics", "name": "בחירות בארה\"ב 2024"},
    {"date": "2025-04-03", "type": "trade", "name": "מכסי \"יום השחרור\""},
    {"date": "2025-04-09", "type": "trade", "name": "הקפאת המכסים"},
]
WINDOWS = (0, 4, 20)
WINDOW_HE = {0: "יום האירוע", 4: "כשבוע (5 ימים)", 20: "כחודש (21 ימים)"}


def reaction(prices: pd.DataFrame, date, windows=WINDOWS):
    """Excess return of each sector ETF vs SPY from the close before the event day.
    Returns (excess DataFrame [sector x window], SPY series [window]) or (None, None)."""
    idx = prices.index
    pos = int(idx.searchsorted(pd.Timestamp(date)))
    if pos <= 0 or pos >= len(idx) or "SPY" not in prices.columns:
        return None, None
    spy = prices["SPY"]
    rows, spy_ret = {}, {}
    for w in windows:
        if pos + w >= len(idx):
            continue
        spy_ret[w] = float(spy.iloc[pos + w] / spy.iloc[pos - 1] - 1)
    for etf in SECTOR_ETFS:
        if etf not in prices.columns:
            continue
        s = prices[etf]
        r = {}
        for w in windows:
            if w in spy_ret and pd.notna(s.iloc[pos - 1]) and pd.notna(s.iloc[pos + w]):
                r[w] = float(s.iloc[pos + w] / s.iloc[pos - 1] - 1) - spy_ret[w]
        if r:
            rows[etf] = r
    if not rows:
        return None, None
    return pd.DataFrame(rows).T.reindex(columns=list(windows)), pd.Series(spy_ret)


def aggregate(prices: pd.DataFrame, event_type: str, windows=WINDOWS):
    """Average excess reaction per sector across curated events of one type."""
    frames, n = [], 0
    for e in EVENTS:
        if e["type"] != event_type:
            continue
        df, _ = reaction(prices, e["date"], windows)
        if df is not None:
            frames.append(df)
            n += 1
    if not frames:
        return None, 0
    return pd.concat(frames).groupby(level=0).mean(), n


# yfinance sector names -> sector ETF
YF_SECTOR_TO_ETF = {
    "Technology": "XLK", "Financial Services": "XLF", "Energy": "XLE", "Healthcare": "XLV",
    "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Industrials": "XLI",
    "Utilities": "XLU", "Basic Materials": "XLB", "Real Estate": "XLRE",
    "Communication Services": "XLC",
}
