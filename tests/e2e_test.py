"""End-to-end test with mocked data + mocked Gemini: python tests/e2e_test.py
Runs run_daily.main(), calibrate.main() and the Streamlit app on the produced files."""
import json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
tmp = tempfile.mkdtemp(); os.chdir(tmp)
os.environ.update({"GEMINI_API_KEY": "x", "OUTPUT_DIR": "output", "SECONDS_BETWEEN_CALLS": "0",
                   "WATCHLIST": "AAA,BBB,CCC,DDD,EEE,FFF,GGG,HHH", "AI_MAX_STOCKS": "4", "CAPITAL": "10000"})
from unittest import mock
import numpy as np, pandas as pd
from stock_tools import analyze, calibrate, data, events, run_daily, config

rng = np.random.default_rng(7)
idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=2700)
cols = list(config.WATCHLIST) + ["NEW1", "SPY"] + list(events.SECTOR_ETFS)
close = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(idx)))) for c in cols}, index=idx)
close.iloc[-5:, 0] *= np.linspace(0.99, 0.88, 5)           # AAA drops ~12% in 5 days -> trigger
vol = pd.DataFrame(5e6, index=idx, columns=close.columns)
calls = {"n": 0}
os.makedirs("output", exist_ok=True)
json.dump({"picks": [{"ticker": "NEW1", "name": "New One Inc", "since": "2026-12-01", "stance": "attractive", "score": 70, "mcap": 80e6, "flags": ["מיקרו-קאפ: סיכון גבוה"], "reason": "x"}]},
          open("output/discovery_picks.json", "w"))

# a deep-research file whose thesis is BROKEN for AAA (the AI will say invest_now: code must veto it)
os.makedirs("output/research", exist_ok=True)
json.dump({"ticker": "AAA", "date": pd.Timestamp.today().date().isoformat(), "company": "AAA Corp", "price": 100.0,
           "ai": {"stance": "avoid", "confidence": "Medium", "thesis": "Margins collapsing.", "thesis_status": "broken",
                  "kill_criteria": ["gross margin < 30%"], "bull": [], "bear": ["x"], "watch_items": []},
           "valuation": {"price": 100.0, "dcf": {"low": {"value_per_share": 60}, "base": {"value_per_share": 80}, "high": {"value_per_share": 110}},
                         "margin_of_safety_base": -0.2, "fcf_yield": 0.02, "pe": 30, "notes": []},
           "filing_analysis": {"risks_from_filing": [{"text": "competition", "section": "Item 1A"}]}, "errors": []},
          open("output/research/AAA.json", "w"))


def fake_json(prompt, temperature=0.3, retries=3):
    calls["n"] += 1
    if "classify world/market" in prompt:
        return {"events": [{"id": 1, "type": "rates", "summary_he": "הפד", "importance": "high",
                            "sectors_up": ["XLF"], "sectors_down": ["XLU", "BAD"]}]}
    if "hostile reviewer" in prompt:
        return {"refutation_strength": "weak", "flaws": [{"text": "x", "evidence": ["P1"]}], "missing_data": []}
    return {"decision": "invest_now", "horizon": "medium", "confidence": "Medium", "move_type": "overreaction",
            "bull": [{"text": "a", "evidence": ["P1", "Q1"]}, {"text": "no-source", "evidence": ["ZZ"]}],
            "bear": [{"text": "b", "evidence": ["R1"]}], "catalysts": [], "priced_in": "x",
            "entry_condition": "", "main_risk": "r", "change_my_mind": "c"}


with mock.patch.object(data, "get_prices", lambda tk, years=6: (close[[c for c in tk if c in close.columns]], vol)), \
     mock.patch.object(data, "get_world_news", lambda limit=20: [{"date": "2026-12-05", "source": "t", "headline": "Fed holds rates"}]), \
     mock.patch.object(data, "get_fundamentals", lambda t: {"sector": "Technology", "profitMargins": 0.25, "revenueGrowth": 0.1, "forwardPE": 20}), \
     mock.patch.object(data, "get_news", lambda t, days=7, limit=8: []), \
     mock.patch.object(data, "next_earnings_date", lambda t: None), \
     mock.patch.object(analyze, "gemini_json", fake_json), \
     mock.patch("time.sleep", lambda *_: None), mock.patch.object(sys, "argv", ["x"]):
    run_daily.main()
    d = json.load(open("output/latest.json"))
    assert len(d["results"]) == 9, len(d["results"])
    assert d["regime"]["label"] and d["ai_budget"] == {"used": 4, "of": 9}, d["ai_budget"]
    ai = [r for r in d["results"] if r["decision"] != "no_ai"]
    assert len(ai) == 4 and ai[0]["ticker"] == "AAA" or any(r["ticker"] == "AAA" and r["decision"] != "no_ai" for r in d["results"])
    buys = [r for r in d["results"] if r["decision"] == "invest_now"]
    assert buys and all(r["sizing"]["amount_usd"] > 0 for r in buys), "no sized buys"
    assert all(r["dropped_unsupported_claims"] == 1 for r in buys)       # the unsupported claim was removed
    assert calls["n"] <= 1 + 4 * 3, calls                                  # events + <=3 calls per AI stock
    aaa = next(r for r in d["results"] if r["ticker"] == "AAA")
    assert aaa["decision"] == "wait" and any("שבורה" in n for n in aaa["notes"]), (aaa["decision"], aaa.get("notes"))
    assert all(k in aaa["evidence"] for k in ("D1", "D2", "D3")), list(aaa["evidence"])
    new1 = next(r for r in d["results"] if r["ticker"] == "NEW1")
    assert new1["source"] == "discovery" and all(r["source"] == "watchlist" for r in d["results"] if r["ticker"] != "NEW1")
    print("research evidence + broken-thesis veto + discovery picks ok")
    ev = json.load(open("output/events.json"))["events"][0]
    assert ev["sectors_down"] == ["XLU"], ev                                # invalid sector code filtered
    log = pd.read_csv("output/log.csv"); assert len(log) == 9 and "quant" in log.columns
    assert os.path.exists("output/prices.csv")
    print("run_daily ok:", {r["ticker"]: r["decision"] for r in d["results"]}, "AI calls:", calls["n"])

    # calibration: add old rows so outcomes exist
    old = log.copy(); old["date"] = str(idx[-100].date())
    pd.concat([old, log]).to_csv("output/log.csv", index=False)
    calibrate.main()
    assert os.path.exists("output/calibration_quant.json"), "quant calibration missing"
    print("calibrate ok")

json.dump({"date": "2026-12-06", "meta": {"universe": 5000, "fundamentals": 4200, "candidates": 400, "with_market": 380, "shortlist": 2, "year": 2025},
           "criteria": {"min_mcap": 30e6}, "shortlist": [
    {"ticker": "NEW1", "name": "New One Inc", "exchange": "Nasdaq", "score": 70.1, "mcap": 80e6, "price": 4.2, "revenue": 50e6, "rev_growth": 0.3,
     "fcf_yield": 0.08, "ps": 1.6, "pe": 12.0, "ret_6m": 0.1, "flags": ["מיקרו-קאפ: סיכון גבוה"]},
    {"ticker": "NEW2", "name": "New Two", "exchange": "NYSE", "score": 65.0, "mcap": 900e6, "price": 20.0, "revenue": 400e6, "rev_growth": 0.1,
     "fcf_yield": None, "ps": 2.0, "pe": None, "ret_6m": -0.1, "flags": []}]}, open("output/discovery.json", "w"))
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
assert not at.exception, [e.value for e in at.exception]
print("app ok: tabs", len(at.tabs), "metrics", len(at.metric))
print("E2E OK")
