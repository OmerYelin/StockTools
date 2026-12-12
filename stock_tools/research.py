"""Deep research per stock, like an analyst's file: SEC filings + web research by the AI + code-computed valuation
-> a written thesis with kill criteria, re-checked whenever a new filing appears.
Usage: python -m stock_tools.research [--tickers AAPL,MSFT] [--max 3] [--force]"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

from . import analyze, config, data, edgar, valuation

DIR = os.path.join(config.OUTPUT_DIR, "research")

WEB_PROMPT = """Research {name} ({ticker}) on the web as of today ({today}). Be factual and concise, cite what you find.
Cover: (1) the most recent earnings call: guidance, what management emphasized, tone; (2) major news in the last 90 days;
(3) competitive position and main competitors; (4) notable insider buying/selling; (5) regulatory, legal or supply risks;
(6) what skeptics and bulls argue. Separate facts from opinions. If you cannot find something, say so. Do not invent numbers."""

FILING_PROMPT = """You are reading excerpts of {ticker}'s SEC filings. Use ONLY the text below.
Return ONLY JSON: {{"business_summary":"2-4 sentences","moat":"what protects the business, or 'none evident'",
"growth_drivers":[""],"risks_from_filing":[{{"text":"","section":"Item 1A"}}],"accounting_flags":[""],
"mdna_takeaways":[""],"management_tone":"cautious|neutral|confident","missing":[""]}}

BUSINESS (Item 1):
{business}

RISK FACTORS (Item 1A):
{risks}

MD&A (latest 10-K):
{mdna}

MD&A (latest 10-Q):
{mdna_q}"""

SYNTH_PROMPT = """You are a senior equity analyst writing the research file for {ticker} ({name}).
Use ONLY the inputs below. Numbers (financials, valuation) come from SEC filings and code: do not alter them.
Web notes are AI-collected and may contain errors: attribute them ("per web research") and treat as unverified.

FINANCIALS (annual, from SEC XBRL):
{fin}

VALUATION (computed in code):
{val}

FILING ANALYSIS (from the 10-K/10-Q text):
{filing}

WEB RESEARCH NOTES (unverified):
{web}

PREVIOUS THESIS (for thesis monitoring; may be empty):
{prev}

Return ONLY JSON:
{{"stance":"attractive|fair|expensive|avoid","confidence":"Low|Medium|High","horizon":"short|medium|long",
"thesis":"3-5 sentences: what the business is, why it could be a good/bad investment at this price",
"bull":[""],"bear":[""],"priced_in":"what the current price implies",
"valuation_comment":"how the DCF range, multiples and peers compare to the price; mention model limits",
"kill_criteria":["specific, measurable conditions that would break the thesis"],
"watch_items":["what to check in the next report"],"what_would_make_me_wrong":"",
"thesis_status":"new|intact|weakened|broken","status_reason":"if previous thesis exists: what changed since"}}
Rules: be conservative; if inputs are missing say so; prefer 'fair' or 'avoid' over weak conviction."""


def _path(t):
    return os.path.join(DIR, f"{t}.json")


def save(t: str, res: dict) -> None:
    os.makedirs(DIR, exist_ok=True)
    with open(_path(t), "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False, default=str)


def save_if_better(t: str, res: dict) -> bool:
    """Never let a failed run (no AI result) overwrite a good earlier research file."""
    old = load(t)
    if res.get("ai") is None and old and old.get("ai"):
        return False
    save(t, res)
    return True


def load(t: str) -> dict | None:
    try:
        with open(_path(t)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def load_all() -> dict:
    out = {}
    if os.path.isdir(DIR):
        for f in os.listdir(DIR):
            if f.endswith(".json"):
                d = load(f[:-5])
                if d:
                    out[f[:-5]] = d
    return out


def age_days(r: dict) -> int:
    try:
        return (dt.date.today() - dt.date.fromisoformat(r["date"])).days
    except Exception:
        return 9999


def _compact_fin(fin: dict) -> str:
    if not fin:
        return "unavailable"
    rows = []
    for k in ("revenue", "operating_income", "net_income", "op_cash_flow", "fcf", "eps_diluted", "cash", "debt", "equity"):
        s = fin.get(k) or {}
        if s:
            rows.append(f"{k}: " + ", ".join(f"{y[:4]}={v / 1e9:.2f}B" if abs(v) > 1e6 else f"{y[:4]}={v}"
                                              for y, v in s.items()))
    return "\n".join(rows) or "unavailable"


def research_ticker(t: str, price: float, sector: str | None, peer_pes: list, previous: dict | None) -> dict:
    errors, out = [], {"ticker": t, "date": dt.date.today().isoformat(), "price": price, "sector": sector}
    fin, filings, texts, cik, name = None, [], {}, None, t
    try:
        cik = edgar.cik_for(t)
        name = edgar.company_name(t) or t
        if not cik:
            raise RuntimeError("ticker not found in SEC list (ADR/foreign issuer?)")
        fin = edgar.financials(edgar.get_facts(cik))
        filings = edgar.latest_filings(cik)
        k = next((f for f in filings if f["form"] == "10-K"), None)
        q = next((f for f in filings if f["form"] == "10-Q"), None)
        if k:
            texts.update(edgar.tenk_sections(edgar.fetch_text(k["url"])))
        if q:
            texts["mdna_q"] = edgar.tenq_mdna(edgar.fetch_text(q["url"]))
    except Exception as e:
        errors.append(f"SEC: {e}")
    out.update({"company": name, "cik": cik, "filings": filings[:4],
                "last_accession": filings[0]["accession"] if filings else None, "financials": fin})
    out["valuation"] = valuation.snapshot(price, fin, sector, peer_pes) if fin and fin.get("revenue") else None

    web, sources = "", []
    try:
        if not config.WEB_RESEARCH:
            raise RuntimeError("web research disabled (WEB_RESEARCH=0)")
        web, sources = analyze.gemini_grounded(WEB_PROMPT.format(name=name, ticker=t, today=dt.date.today().isoformat()))
        time.sleep(config.SECONDS_BETWEEN_CALLS)
    except Exception as e:
        errors.append(f"web research: {e}")
    out["web_notes"], out["sources"] = web, sources

    filing = None
    if any(texts.values()):
        try:
            filing = analyze.gemini_json(FILING_PROMPT.format(
                ticker=t, business=texts.get("business") or "n/a", risks=texts.get("risks") or "n/a",
                mdna=texts.get("mdna") or "n/a", mdna_q=texts.get("mdna_q") or "n/a"), 0.2)
            time.sleep(config.SECONDS_BETWEEN_CALLS)
        except Exception as e:
            errors.append(f"filing analysis: {e}")
    out["filing_analysis"] = filing

    prev = ""
    if previous and previous.get("ai"):
        p = previous["ai"]
        prev = json.dumps({"date": previous.get("date"), "stance": p.get("stance"), "thesis": p.get("thesis"),
                           "kill_criteria": p.get("kill_criteria")}, ensure_ascii=False)
    try:
        out["ai"] = analyze.gemini_json(SYNTH_PROMPT.format(
            ticker=t, name=name, fin=_compact_fin(fin),
            val=json.dumps(out["valuation"], ensure_ascii=False, default=str),
            filing=json.dumps(filing, ensure_ascii=False) if filing else "unavailable",
            web=(web or "unavailable")[:9000], prev=prev or "none"), 0.2)
    except Exception as e:
        errors.append(f"synthesis: {e}")
        out["ai"] = None
    out["errors"] = errors
    return out


def _price(t: str):
    p = os.path.join(config.OUTPUT_DIR, "prices.csv")
    try:
        import pandas as pd
        s = pd.read_csv(p, index_col=0, parse_dates=True)[t].dropna()
        return float(s.iloc[-1])
    except Exception:
        close, _ = data.get_prices([t], years=1)
        return float(close[t].dropna().iloc[-1])


def main():
    from . import __version__
    print("stock_tools version", __version__, flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(config.WATCHLIST))
    ap.add_argument("--max", type=int, default=config.RESEARCH_MAX)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(DIR, exist_ok=True)
    tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    from . import picks
    tickers += [t for t in picks.tickers() if t not in tickers]

    # who needs research? never researched > new filing > oldest
    todo = []
    for t in tickers:
        prev = load(t)
        reason, key = None, None
        if not prev or not prev.get("ai"):                 # missing, or an earlier run failed: (re)try
            reason, key = ("new" if not prev else "retry"), (0, 0)
        else:
            if age_days(prev) > config.RESEARCH_MAX_AGE_DAYS:
                reason, key = "stale", (2, -age_days(prev))
            try:
                cik = prev.get("cik") or edgar.cik_for(t)
                latest = edgar.latest_filings(cik)[:1]
                if latest and latest[0]["accession"] != prev.get("last_accession"):
                    reason, key = "new filing", (1, 0)
            except Exception as e:
                print("filing check failed for", t, e, flush=True)
        if a.force and not reason:
            reason, key = "forced", (3, -age_days(prev) if prev else 0)
        if reason:
            todo.append((key, t, reason))
    todo.sort()
    todo = todo[:a.max]
    print("Research queue:", [(t, r) for _, t, r in todo], flush=True)
    if not todo:
        return
    pre = data.prefetch(tickers)                                 # also gives peer multiples from the watchlist
    peers = {t: pre[t]["fund"] for t in tickers}
    fails = 0
    for _, t, reason in todo:
        sector = pre.get(t, {}).get("fund", {}).get("sector")
        peer_pes = [f.get("forwardPE") for tt, f in peers.items() if tt != t and f.get("sector") == sector]
        print(f"Researching {t} ({reason})", flush=True)
        try:
            res = research_ticker(t, _price(t), sector, peer_pes, load(t))
        except Exception as e:
            print(f"research failed for {t}: {e}", flush=True)
            fails += 1
            if fails >= 2:
                print("stopping research run (repeated failures)", flush=True)
                break
            continue
        if not save_if_better(t, res):
            print(f"{t}: research failed again, keeping the previous file", flush=True)
        print(f"{t}: stance={(res.get('ai') or {}).get('stance')} status={(res.get('ai') or {}).get('thesis_status')} "
              f"errors={res['errors']}", flush=True)


if __name__ == "__main__":
    main()
