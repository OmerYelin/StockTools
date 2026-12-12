"""SEC EDGAR access (free). Structured financials from XBRL 'company facts' + full filing text.
SEC requires a descriptive User-Agent with contact info: set SEC_USER_AGENT="Your Name you@email.com"."""
from __future__ import annotations

import datetime as dt
import html
import os
import re
import time

import requests

_TICKERS = None
TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "op_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "equity": ["StockholdersEquity"],
}
UNITS = {"eps_diluted": "USD/shares", "shares_diluted": "shares"}


def _ua() -> str:
    return os.getenv("SEC_USER_AGENT") or "StockTools personal research (set SEC_USER_AGENT in GitHub variables)"


def _get(url: str, as_json: bool = True, retries: int = 3):
    last = None
    for a in range(retries):
        time.sleep(0.15)                                  # SEC allows ~10 requests/second
        r = requests.get(url, headers={"User-Agent": _ua(), "Accept-Encoding": "gzip, deflate"}, timeout=60)
        if r.status_code in (429, 503):
            last = r.status_code
            time.sleep(2 * (a + 1))
            continue
        r.raise_for_status()
        return r.json() if as_json else r.text
    raise RuntimeError(f"SEC request failed ({last}): {url}")


def cik_for(ticker: str) -> str | None:
    global _TICKERS
    if _TICKERS is None:
        data = _get("https://www.sec.gov/files/company_tickers.json")
        _TICKERS = {v["ticker"].upper(): (str(v["cik_str"]).zfill(10), v.get("title", "")) for v in data.values()}
    hit = _TICKERS.get(ticker.upper().replace("-", "."))
    return hit[0] if hit else None


def company_name(ticker: str) -> str:
    cik_for(ticker)
    return (_TICKERS or {}).get(ticker.upper().replace("-", "."), ("", ""))[1]


def get_facts(cik: str) -> dict:
    return _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")


def _series_for_tag(facts: dict, tag: str, unit: str) -> dict:
    node = ((facts.get("facts", {}).get("us-gaap", {}).get(tag) or {}).get("units", {}) or {}).get(unit, [])
    best = {}
    for e in node:
        if e.get("form") not in ("10-K", "10-K/A") or e.get("fp") != "FY":
            continue
        if "start" in e:                                  # keep ~12-month periods only
            try:
                d = (dt.date.fromisoformat(e["end"]) - dt.date.fromisoformat(e["start"])).days
            except ValueError:
                continue
            if not 340 <= d <= 380:
                continue
        end = e["end"]
        if end not in best or e.get("filed", "") > best[end].get("filed", ""):
            best[end] = e
    return {k: v["val"] for k, v in best.items()}


def annual_series(facts: dict, tags: list[str], unit: str = "USD") -> dict:
    merged = {}
    for tag in reversed(tags):                            # first tag in the list wins
        merged.update(_series_for_tag(facts, tag, unit))
    return dict(sorted(merged.items()))


def financials(facts: dict, years: int = 6) -> dict:
    series = {k: annual_series(facts, v, UNITS.get(k, "USD")) for k, v in TAGS.items()}
    base = series["revenue"] or series["op_cash_flow"]
    ends = list(base)[-years:]
    out = {"years": ends}
    for k, s in series.items():
        out[k] = {e: s[e] for e in ends if e in s}
    out["fcf"] = {e: series["op_cash_flow"][e] - abs(series["capex"].get(e, 0.0))
                  for e in ends if e in series["op_cash_flow"]}
    return out


def latest_filings(cik: str, forms=("10-K", "10-Q"), n: int = 3) -> list[dict]:
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    rec = sub.get("filings", {}).get("recent", {})
    rows = []
    for i, form in enumerate(rec.get("form", [])):
        if form in forms:
            acc = rec["accessionNumber"][i]
            doc = rec["primaryDocument"][i]
            rows.append({"form": form, "filed": rec["filingDate"][i], "report_date": rec.get("reportDate", [""] * 9999)[i],
                         "accession": acc,
                         "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"})
    return rows[:n * 2]


def html_to_text(raw: str) -> str:
    t = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def fetch_text(url: str) -> str:
    return html_to_text(_get(url, as_json=False))


def section(text: str, start_pat: str, end_pat: str, max_chars: int = 20000, min_len: int = 1500) -> str | None:
    """Longest span between a start and the next end heading (skips the table of contents)."""
    best = None
    for m in re.finditer(start_pat, text, re.I):
        e = re.search(end_pat, text[m.end() + 200:], re.I)
        end = m.end() + 200 + e.start() if e else min(len(text), m.start() + max_chars)
        span = end - m.start()
        if span >= min_len and (best is None or span > best[1] - best[0]):
            best = (m.start(), end)
    return text[best[0]:best[0] + max_chars] if best else None


def tenk_sections(text: str) -> dict:
    return {
        "business": section(text, r"item\s*1\.?\s*business", r"item\s*1a\.?\s*risk\s*factors", 20000),
        "risks": section(text, r"item\s*1a\.?\s*risk\s*factors", r"item\s*1b\.?\s*unresolved|item\s*2\.?\s*properties", 20000),
        "mdna": section(text, r"item\s*7\.?\s*management.{0,3}s\s*discussion", r"item\s*7a\.?\s*quantitative|item\s*8\.?\s*financial\s*statements", 25000),
    }


def tenq_mdna(text: str) -> str | None:
    return section(text, r"item\s*2\.?\s*management.{0,3}s\s*discussion", r"item\s*3\.?\s*quantitative|item\s*4\.?\s*controls", 15000)
