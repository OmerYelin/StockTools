"""Offline test of the deep-research pipeline (synthetic SEC data + mocked Gemini): python tests/research_test.py"""
import json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
tmp = tempfile.mkdtemp(); os.chdir(tmp)
os.environ.update({"GEMINI_API_KEY": "x", "OUTPUT_DIR": "output", "SECONDS_BETWEEN_CALLS": "0", "WATCHLIST": "AAA,BBB"})
from unittest import mock
import pandas as pd
from stock_tools import analyze, data, edgar, research, valuation, config

# ---- synthetic XBRL company facts (6 fiscal years) with a duplicate/restated value and quarterly noise
def entry(end, val, filed, start=None, form="10-K", fp="FY"):
    e = {"end": end, "val": val, "filed": filed, "form": form, "fp": fp}
    if start: e["start"] = start
    return e
facts = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [entry(f"{y}-12-31", 100e9 * 1.1 ** (y - 2019), f"{y+1}-02-01", f"{y}-01-01") for y in range(2019, 2025)]
                                   + [entry("2024-12-31", 1.0, "2025-01-05", "2024-10-01", "10-Q", "Q4")]}},
    "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [entry(f"{y}-12-31", 30e9 * 1.1 ** (y - 2019), f"{y+1}-02-01", f"{y}-01-01") for y in range(2019, 2025)]}},
    "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [entry(f"{y}-12-31", 5e9, f"{y+1}-02-01", f"{y}-01-01") for y in range(2019, 2025)]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [entry(f"{y}-12-31", 5.0, f"{y+1}-02-01", f"{y}-01-01") for y in range(2019, 2025)]}},
    "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": [entry(f"{y}-12-31", 2e9, f"{y+1}-02-01", f"{y}-01-01") for y in range(2019, 2025)]}},
    "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [entry("2024-12-31", 40e9, "2025-02-01")]}},
    "LongTermDebt": {"units": {"USD": [entry("2024-12-31", 30e9, "2025-02-01")]}},
}}}
fin = edgar.financials(facts)
assert len(fin["years"]) == 6 and fin["years"][-1] == "2024-12-31", fin["years"]
assert abs(fin["revenue"]["2024-12-31"] - 100e9 * 1.1 ** 5) < 1, "quarterly noise leaked into annual series"
assert abs(fin["fcf"]["2024-12-31"] - (30e9 * 1.1 ** 5 - 5e9)) < 1
print("edgar.financials ok")

# ---- section extraction (table of contents must be skipped)
filler = " lorem ipsum" * 400
doc = ("Table of contents Item 1. Business 3 Item 1A. Risk Factors 9 Item 7. Management's Discussion 30 Item 8. Financial Statements 40 "
       f"Item 1. Business We make widgets.{filler} Item 1A. Risk Factors Our risk is competition.{filler} Item 1B. Unresolved Staff Comments none "
       f"Item 7. Management’s Discussion and Analysis Revenue grew.{filler} Item 7A. Quantitative disclosures")
sec = edgar.tenk_sections(edgar.html_to_text("<html><body>" + doc.replace(" Item", "<p>Item") + "</body></html>"))
assert "We make widgets" in sec["business"] and "competition" in sec["risks"] and "Revenue grew" in sec["mdna"], {k: (v or "")[:60] for k, v in sec.items()}
print("section extraction ok")

# ---- valuation
v = valuation.snapshot(150.0, fin, "Technology", [20, 25, 30])
d = v["dcf"]
assert d["low"]["value_per_share"] < d["base"]["value_per_share"] < d["high"]["value_per_share"], d
assert v["fcf_yield"] > 0 and v["pe"] == 30 and v["peer_median_pe"] == 25
assert valuation.snapshot(150.0, fin, "Financial Services")["dcf"] is None
print("valuation ok", {k: x["value_per_share"] for k, x in d.items()}, round(v["margin_of_safety_base"], 2))

# ---- research pipeline with mocks
acc = {"v": "0001-24-000001"}
def filings(cik): return [{"form": "10-K", "filed": "2025-02-01", "report_date": "2024-12-31", "accession": acc["v"], "url": "https://sec/x"},
                          {"form": "10-Q", "filed": "2025-05-01", "report_date": "2025-03-31", "accession": "q", "url": "https://sec/q"}]
prompts = []
def fake_json(prompt, temperature=0.3, retries=3):
    prompts.append(prompt)
    if "reading excerpts" in prompt:
        return {"business_summary": "Widgets.", "moat": "brand", "growth_drivers": ["x"], "risks_from_filing": [{"text": "competition", "section": "Item 1A"}],
                "accounting_flags": [], "mdna_takeaways": ["rev up"], "management_tone": "neutral", "missing": []}
    return {"stance": "fair", "confidence": "Medium", "horizon": "long", "thesis": "Good business at a fair price.", "bull": ["a"], "bear": ["b"],
            "priced_in": "growth", "valuation_comment": "near base DCF", "kill_criteria": ["FCF margin < 15%"], "watch_items": ["capex"],
            "what_would_make_me_wrong": "share loss", "thesis_status": "new" if "none" in prompt.split("PREVIOUS THESIS")[1][:120] else "intact",
            "status_reason": "unchanged"}
pd.DataFrame({"AAA": [150.0] * 5, "BBB": [50.0] * 5}, index=pd.bdate_range(end=pd.Timestamp.today(), periods=5)).to_csv("output/prices.csv") if os.makedirs("output", exist_ok=True) is None else None
patches = [mock.patch.object(edgar, "cik_for", lambda t: "0000000001"), mock.patch.object(edgar, "company_name", lambda t: "Test Corp"),
           mock.patch.object(edgar, "get_facts", lambda c: facts), mock.patch.object(edgar, "latest_filings", filings),
           mock.patch.object(edgar, "fetch_text", lambda u: doc),
           mock.patch.object(analyze, "gemini_json", fake_json),
           mock.patch.object(analyze, "gemini_grounded", lambda p, system="", retries=2: ("Earnings call was upbeat.", [{"title": "site.com", "uri": "https://site.com/a"}])),
           mock.patch.object(data, "prefetch", lambda ts, max_workers=5: {t: {"fund": {"sector": "Technology", "forwardPE": 22}, "news": [], "earnings": None} for t in ts}),
           mock.patch("time.sleep", lambda *_: None)]
for p in patches: p.start()
try:
    sys.argv = ["x", "--max", "2"]
    research.main()
    r = research.load("AAA")
    assert r and r["ai"]["stance"] == "fair" and r["ai"]["thesis_status"] == "new" and r["valuation"]["dcf"] and r["sources"], r
    assert r["filing_analysis"]["moat"] == "brand" and not r["errors"], r["errors"]
    print("research run 1 ok:", r["ai"]["stance"], r["ai"]["thesis_status"], "| files:", sorted(os.listdir("output/research")))
    n_before = len(prompts)
    research.main()                                    # nothing changed: must not re-research
    assert len(prompts) == n_before, "re-researched without a reason"
    acc["v"] = "0001-25-000002"                        # new filing appears -> thesis check against previous thesis
    research.main()
    r2 = research.load("AAA")
    assert r2["last_accession"] == "0001-25-000002" and r2["ai"]["thesis_status"] == "intact", r2["ai"]
    assert any("Good business at a fair price." in p for p in prompts[n_before:]), "previous thesis not passed to the AI"
    print("research re-check on new filing ok")
finally:
    for p in patches: p.stop()
print("RESEARCH OK")
