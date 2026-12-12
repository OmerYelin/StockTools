"""Stock DISCOVERY: finds new candidates from the whole US market, including tiny stocks.
Funnel:  all SEC-listed companies -> fundamentals for ALL of them at once (SEC XBRL 'frames', free)
         -> top ~400 by growth/quality -> market data (price, liquidity, momentum) -> composite score
         -> shortlist -> deep AI research (SEC filings + web) on the best -> promotion to daily tracking.
Usage: python -m stock_tools.discover [--top 30] [--research-max 2] [--no-research]"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import requests

from . import config, data, edgar, picks, research

FRAMES = "https://data.sec.gov/api/xbrl/frames/us-gaap"
REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax"]
PRE_KEEP = 400


# ------------------------------------------------------------------ data access (network)
def universe() -> pd.DataFrame:
    """Every listed SEC company with its exchange (one row per CIK)."""
    d = edgar._get("https://www.sec.gov/files/company_tickers_exchange.json")
    df = pd.DataFrame(d["data"], columns=d["fields"])
    df = df[df["exchange"].isin(config.DISCOVERY_EXCHANGES)]
    df = df[~df["ticker"].str.contains(r"[-.]", regex=True, na=True)]     # skip warrants / preferred / share-class suffixes
    return df.drop_duplicates("cik").astype({"cik": int})[["cik", "ticker", "name", "exchange"]]


def frame(tag: str, period: str, unit: str = "USD") -> dict:
    """All companies' value for one XBRL concept and period, in ONE request."""
    try:
        rows = edgar._get(f"{FRAMES}/{tag}/{unit}/{period}.json").get("data", [])
    except (requests.HTTPError, RuntimeError):
        return {}
    return {int(r["cik"]): r["val"] for r in rows if r.get("val") is not None}


def merged(tags: list[str], period: str, unit: str = "USD") -> dict:
    out = {}
    for tag in reversed(tags):                      # first tag wins
        out.update(frame(tag, period, unit))
    return out


def market_data(tickers: list[str], period: str = "1y", batch: int = 100):
    """Prices and volume for the shortlisted candidates only (Yahoo, in batches)."""
    import yfinance as yf
    closes, vols = [], []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            raw = yf.download([t.replace(".", "-") for t in chunk], period=period, auto_adjust=True,
                              progress=False, threads=True)
            c, v = raw["Close"], raw["Volume"]
            if isinstance(c, pd.Series):
                c, v = c.to_frame(chunk[0]), v.to_frame(chunk[0])
            c.columns = [x.replace("-", ".") for x in c.columns]
            v.columns = c.columns
            closes.append(c)
            vols.append(v)
        except Exception as e:
            print("price batch failed:", e, flush=True)
    if not closes:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(closes, axis=1), pd.concat(vols, axis=1)


# ------------------------------------------------------------------ pure computation (tested offline)
def default_year(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    return today.year - 1 if today.month >= 5 else today.year - 2     # latest year with 10-Ks filed


def fundamentals_table(year: int) -> pd.DataFrame:
    cy, p1, p2, inst = f"CY{year}", f"CY{year - 1}", f"CY{year - 2}", f"CY{year}Q4I"
    cols = {
        "revenue": merged(REV_TAGS, cy), "revenue_prev": merged(REV_TAGS, p1), "revenue_2y": merged(REV_TAGS, p2),
        "net_income": merged(["NetIncomeLoss"], cy),
        "ocf": merged(["NetCashProvidedByUsedInOperatingActivities"], cy),
        "capex": merged(["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"], cy),
        "shares": merged(["WeightedAverageNumberOfDilutedSharesOutstanding"], cy, "shares"),
        "shares_prev": merged(["WeightedAverageNumberOfDilutedSharesOutstanding"], p1, "shares"),
        "equity": merged(["StockholdersEquity"], inst),
        "debt": merged(["LongTermDebt", "LongTermDebtNoncurrent"], inst),
    }
    df = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in cols.items()})
    df["fcf"] = df.ocf - df.capex.abs().fillna(0)
    df["rev_growth"] = (df.revenue / df.revenue_prev - 1).where(df.revenue_prev > 0)
    df["rev_cagr2"] = ((df.revenue / df.revenue_2y) ** 0.5 - 1).where((df.revenue_2y > 0) & (df.revenue > 0))
    df["net_margin"] = df.net_income / df.revenue
    df["fcf_margin"] = df.fcf / df.revenue
    df["roe"] = (df.net_income / df.equity).where(df.equity > 0)
    df["debt_to_equity"] = (df.debt.fillna(0) / df.equity).where(df.equity > 0)
    df["share_growth"] = (df.shares / df.shares_prev - 1).where(df.shares_prev > 0)
    return df


def prefilter(df: pd.DataFrame, keep: int = PRE_KEEP) -> pd.DataFrame:
    """Cheap fundamental screen on ALL companies: real businesses that grow and/or make cash."""
    d = df[(df.revenue >= config.MIN_REVENUE) & (df.revenue_prev > 0) & (df.shares > 0)
           & ((df.ocf > 0) | (df.rev_growth > 0.25))].copy()
    if d.empty:
        return d
    pr = lambda s: s.rank(pct=True).fillna(0.5)
    d["pre"] = 0.5 * pr(d.rev_growth.clip(-0.5, 1.0)) + 0.5 * pr(d.fcf_margin.clip(-1, 0.5))
    return d.sort_values("pre", ascending=False).head(keep)


def market_features(close: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for t in close.columns:
        c = close[t].dropna()
        if len(c) < 120:
            continue
        v = vol[t].reindex(c.index) if t in vol.columns else pd.Series(0.0, index=c.index)
        last = float(c.iloc[-1])
        rows[t] = {"price": last,
                   "ret_6m": last / float(c.iloc[-127]) - 1 if len(c) > 127 else np.nan,
                   "ret_12m": last / float(c.iloc[0]) - 1 if len(c) >= 240 else np.nan,
                   "dd_52w": last / float(c.max()) - 1,
                   "adv": float((c.iloc[-20:] * v.iloc[-20:]).mean())}
    return pd.DataFrame(rows).T


def rank_candidates(df: pd.DataFrame, top: int) -> pd.DataFrame:
    """df: fundamentals + market features indexed by ticker. Returns scored shortlist."""
    d = df.copy()
    d["mcap"] = d.price * d.shares
    d["fcf_yield"] = d.fcf / d.mcap
    d["ps"] = d.mcap / d.revenue
    d["pe"] = (d.mcap / d.net_income).where(d.net_income > 0)
    d = d[(d.price >= 1) & d.mcap.between(config.MIN_MCAP, config.MAX_MCAP) & (d.adv >= config.DISCOVERY_MIN_ADV)]
    if d.empty:
        return d
    pr = lambda s: s.rank(pct=True).fillna(0.5)
    d["value"] = (pr(d.fcf_yield.clip(-0.2, 0.3)) + pr(-d.ps.clip(upper=50))) / 2
    d["quality"] = (pr(d.fcf_margin.clip(-1, 0.5)) + pr(d.roe.clip(-1, 1)) + pr(-d.debt_to_equity.clip(0, 10))) / 3
    d["growth"] = pr(d.rev_growth.clip(-0.5, 1.0))
    d["momentum"] = pr(d.ret_6m)
    score, flags = [], []
    for _, r in d.iterrows():
        s = 100 * (0.30 * r.value + 0.30 * r.quality + 0.25 * r.growth + 0.15 * r.momentum)
        f = []
        if pd.notna(r.share_growth) and r.share_growth > 0.10:
            s -= 8; f.append("דילול מניות מעל 10%")
        if pd.notna(r.fcf) and r.fcf < 0:
            s -= 5; f.append("תזרים חופשי שלילי")
        if pd.notna(r.debt_to_equity) and r.debt_to_equity > 2:
            s -= 5; f.append("מינוף גבוה")
        if pd.notna(r.ret_12m) and r.ret_12m < -0.40:
            s -= 8; f.append("ירידה של מעל 40% בשנה (אולי value trap)")
        if r.mcap < 100e6:
            f.append("מיקרו-קאפ: סיכון גבוה")
        if r.adv < 1e6:
            f.append("נזילות נמוכה")
        score.append(round(s, 1)); flags.append(f)
    d["score"], d["flags"] = score, flags
    return d.sort_values("score", ascending=False).head(top)


def run_screen(top: int | None = None, year: int | None = None):
    top = top or config.DISCOVERY_SHORTLIST
    year = year or default_year()
    uni = universe()
    print(f"Universe: {len(uni)} companies on {config.DISCOVERY_EXCHANGES}", flush=True)
    fund = fundamentals_table(year)
    print(f"Fundamentals found for {len(fund)} companies (FY{year})", flush=True)
    cand = prefilter(fund).join(uni.set_index("cik"), how="inner")
    cand = cand[~cand.ticker.duplicated()].set_index("ticker")
    print(f"After fundamental screen: {len(cand)}", flush=True)
    if cand.empty:
        return pd.DataFrame(), {"universe": len(uni), "fundamentals": len(fund), "candidates": 0, "year": year}
    close, vol = market_data(list(cand.index))
    mf = market_features(close, vol)
    joined = cand.join(mf, how="inner")
    print(f"With market data: {len(joined)}", flush=True)
    sl = rank_candidates(joined, top)
    meta = {"universe": len(uni), "fundamentals": len(fund), "candidates": len(cand), "with_market": len(joined),
            "shortlist": len(sl), "year": year}
    return sl, meta


# ------------------------------------------------------------------ output, research, promotion
COLS = ["name", "exchange", "score", "mcap", "price", "revenue", "rev_growth", "net_margin", "fcf_margin",
        "fcf_yield", "ps", "pe", "roe", "debt_to_equity", "share_growth", "ret_6m", "ret_12m", "adv",
        "value", "quality", "growth", "momentum", "flags"]


def to_records(sl: pd.DataFrame) -> list[dict]:
    out = []
    for t, r in sl.iterrows():
        rec = {"ticker": t}
        for c in COLS:
            v = r.get(c)
            rec[c] = v if c in ("name", "exchange", "flags") else (None if v is None or pd.isna(v) else round(float(v), 4))
        out.append(rec)
    return out


def research_top(records: list[dict], max_n: int) -> list[str]:
    done, fails = [], 0
    for r in records:
        if len(done) >= max_n or fails >= 2:
            break
        t, prev = r["ticker"], research.load(r["ticker"])
        if prev and prev.get("ai") and research.age_days(prev) < config.RESEARCH_MAX_AGE_DAYS:
            continue                                   # fresh AND successful: skip (failed files are retried)
        print(f"Deep research on discovered stock {t} (score {r['score']})", flush=True)
        try:
            sector = data.get_fundamentals(t).get("sector")
            res = research.research_ticker(t, r["price"], sector, [], prev)
            res["discovery"] = {"score": r["score"], "flags": r["flags"], "mcap": r["mcap"]}
            research.save_if_better(t, res)
            done.append(t)
            print(f"{t}: stance={(res.get('ai') or {}).get('stance')} errors={res['errors']}", flush=True)
        except Exception as e:
            fails += 1
            print(f"research failed for {t}: {e}", flush=True)
    return done


def update_picks(records: list[dict]) -> list[dict]:
    """Promote researched, attractive, unbroken candidates to daily tracking; demote the rest."""
    today = dt.date.today().isoformat()
    old = {p["ticker"]: p for p in picks.load()}
    new = {}
    for r in records:
        rs = research.load(r["ticker"])
        ai = (rs or {}).get("ai") or {}
        if not ai or ai.get("thesis_status") == "broken" or ai.get("stance") not in ("attractive", "fair"):
            continue
        promote = ai.get("stance") == "attractive" and ai.get("confidence") in ("Medium", "High")
        if promote or r["ticker"] in old:
            new[r["ticker"]] = {"ticker": r["ticker"], "name": r["name"], "since": old.get(r["ticker"], {}).get("since", today),
                                "stance": ai.get("stance"), "confidence": ai.get("confidence"), "score": r["score"],
                                "mcap": r["mcap"], "flags": r["flags"], "reason": str(ai.get("thesis", ""))[:300]}
    keep = sorted(new.values(), key=lambda p: -p["score"])[:config.DISCOVERY_PICKS_MAX]
    picks.save(keep)
    return keep


def main():
    from . import __version__
    print("stock_tools version", __version__, flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=config.DISCOVERY_SHORTLIST)
    ap.add_argument("--research-max", type=int, default=config.DISCOVERY_RESEARCH_MAX)
    ap.add_argument("--no-research", action="store_true")
    a = ap.parse_args()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    sl, meta = run_screen(a.top)
    recs = to_records(sl) if len(sl) else []
    with open(os.path.join(config.OUTPUT_DIR, "discovery.json"), "w") as fh:
        json.dump({"date": dt.date.today().isoformat(), "meta": meta,
                   "criteria": {"exchanges": config.DISCOVERY_EXCHANGES, "min_mcap": config.MIN_MCAP, "max_mcap": config.MAX_MCAP,
                                "min_revenue": config.MIN_REVENUE, "min_adv": config.DISCOVERY_MIN_ADV},
                   "shortlist": recs}, fh, indent=2, ensure_ascii=False)
    print("Shortlist:", [(r["ticker"], r["score"]) for r in recs[:10]], flush=True)
    if not a.no_research and config.GEMINI_API_KEY and recs:
        research_top(recs, a.research_max)
    print("Picks:", [p["ticker"] for p in update_picks(recs)], flush=True)


if __name__ == "__main__":
    main()
