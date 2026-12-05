"""Data access. Every number the system shows comes from here, never from the AI."""
from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import requests

FINNHUB = "https://finnhub.io/api/v1"


def _key() -> str:
    return os.getenv("FINNHUB_API_KEY", "")


def get_prices(tickers, years: int = 6):
    """Adjusted close + volume. auto_adjust=True fixes splits and dividends."""
    import yfinance as yf
    tickers = list(dict.fromkeys(tickers))
    raw = yf.download(tickers, period=f"{years}y", auto_adjust=True,
                      progress=False, threads=True)
    close, vol = raw["Close"], raw["Volume"]
    if isinstance(close, pd.Series):
        close, vol = close.to_frame(tickers[0]), vol.to_frame(tickers[0])
    close = close.dropna(how="all").sort_index()
    return close, vol.reindex(close.index)


def _news(params: dict, path: str, limit: int):
    if not _key():
        return []
    try:
        r = requests.get(f"{FINNHUB}/{path}", params={**params, "token": _key()}, timeout=20)
        r.raise_for_status()
        items = r.json()[:limit]
    except Exception:
        return []
    out = []
    for i in items:
        try:
            d = dt.datetime.fromtimestamp(i["datetime"]).date().isoformat()
        except Exception:
            d = ""
        out.append({"date": d, "source": i.get("source", ""), "headline": i.get("headline", "")})
    return out


def get_news(ticker: str, days: int = 7, limit: int = 8):
    to = dt.date.today()
    frm = to - dt.timedelta(days=days)
    return _news({"symbol": ticker, "from": frm.isoformat(), "to": to.isoformat()},
                 "company-news", limit)


def get_world_news(limit: int = 20):
    return _news({"category": "general"}, "news", limit)


def get_fundamentals(ticker: str) -> dict:
    keys = ["trailingPE", "forwardPE", "priceToBook", "profitMargins", "revenueGrowth",
            "earningsGrowth", "debtToEquity", "returnOnEquity", "marketCap", "sector",
            "targetMeanPrice", "recommendationMean"]
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        return {k: info[k] for k in keys if info.get(k) is not None}
    except Exception:
        return {}


def next_earnings_date(ticker: str):
    try:
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            d = cal["Earnings Date"][0]
            return d if isinstance(d, dt.date) else pd.to_datetime(d).date()
    except Exception:
        pass
    return None


def prefetch(tickers, max_workers: int = 5) -> dict:
    """Fetch fundamentals, news and next earnings for many tickers in parallel (I/O bound)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(t):
        return t, {"fund": get_fundamentals(t), "news": get_news(t), "earnings": next_earnings_date(t)}

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return dict(ex.map(one, list(tickers)))
