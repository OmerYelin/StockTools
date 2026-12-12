"""Offline test of the discovery funnel (synthetic SEC frames + mocked market data + mocked research)."""
import json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
tmp = tempfile.mkdtemp(); os.chdir(tmp)
os.environ.update({"GEMINI_API_KEY": "x", "OUTPUT_DIR": "output", "SECONDS_BETWEEN_CALLS": "0"})
from unittest import mock
import numpy as np, pandas as pd
from stock_tools import discover, research, picks, config, data

rng = np.random.default_rng(11)
N = 120
ciks = list(range(1000, 1000 + N))
uni = pd.DataFrame({"cik": ciks, "ticker": [f"T{i:03d}" for i in range(N)], "name": [f"Co {i}" for i in range(N)],
                    "exchange": "Nasdaq"})
P = {}
for i, c in enumerate(ciks):
    rev = float(rng.uniform(20e6, 2e9)); g = float(rng.uniform(-0.2, 0.6)); m = float(rng.uniform(-0.1, 0.25))
    P[c] = dict(rev=rev, g=g, m=m, sh=float(rng.uniform(10e6, 300e6)), dil=float(rng.uniform(-0.02, 0.2)),
                de=float(rng.uniform(0, 3)), eq=rev * 0.6)
P[ciks[0]]["rev"] = 2e6                      # too small: must be filtered out (revenue < 10M)
P[ciks[1]].update(rev=1e9, g=0.3, m=0.2, sh=1e6)   # market cap tiny vs. revenue -> price*shares small; see below


def fake_frame(tag, period, unit="USD"):
    out = {}
    yr = int(period[2:6])
    for c, p in P.items():
        if tag == "Revenues":
            k = {2025: 0, 2024: 1, 2023: 2}[yr]
            out[c] = p["rev"] / (1 + p["g"]) ** k
        elif tag == "NetIncomeLoss":
            out[c] = p["rev"] * p["m"]
        elif tag == "NetCashProvidedByUsedInOperatingActivities":
            out[c] = p["rev"] * (p["m"] + 0.04)
        elif tag == "PaymentsToAcquirePropertyPlantAndEquipment":
            out[c] = p["rev"] * 0.03
        elif tag == "WeightedAverageNumberOfDilutedSharesOutstanding":
            out[c] = p["sh"] / (1 + p["dil"]) if yr == 2024 else p["sh"]
        elif tag == "StockholdersEquity":
            out[c] = p["eq"]
        elif tag == "LongTermDebt":
            out[c] = p["eq"] * p["de"]
    return out


days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=260)
def fake_market(tickers, period="1y", batch=100):
    close = pd.DataFrame({t: 10 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(days)))) for t in tickers}, index=days)
    vol = pd.DataFrame({t: 2e5 for t in tickers}, index=days)          # ~$2M/day
    vol[tickers[2]] = 100.0                                               # untradeable -> filtered by liquidity
    return close, vol


with mock.patch.object(discover, "universe", lambda: uni), mock.patch.object(discover, "frame", fake_frame), \
     mock.patch.object(discover, "market_data", fake_market):
    sl, meta = discover.run_screen(top=15, year=2025)
assert meta["universe"] == N and meta["fundamentals"] >= N - 1, meta
assert len(sl) <= 15 and len(sl) > 0, len(sl)
assert list(sl.score) == sorted(sl.score, reverse=True), "shortlist not sorted"
assert "T000" not in sl.index, "company with revenue < 10M leaked through"
assert (sl.adv >= config.DISCOVERY_MIN_ADV).all() and (sl.price >= 1).all() and sl.mcap.between(config.MIN_MCAP, config.MAX_MCAP).all()
assert all(isinstance(f, list) for f in sl["flags"])
print("screen ok:", meta, "| top:", [(t, r.score) for t, r in sl.head(3).iterrows()])

recs = discover.to_records(sl)
json.dumps(recs)                                                          # JSON-serializable (no NaN objects)
assert recs[0]["ticker"] == sl.index[0]

# ---- research + promotion (mocked AI)
calls = []
def fake_research(t, price, sector, peers, prev):
    calls.append(t)
    stance = "attractive" if len(calls) == 1 else "fair"
    return {"ticker": t, "date": pd.Timestamp.today().date().isoformat(), "ai": {"stance": stance, "confidence": "Medium",
            "thesis": f"thesis {t}", "thesis_status": "new"}, "errors": []}
with mock.patch.object(research, "research_ticker", fake_research), mock.patch.object(data, "get_fundamentals", lambda t: {"sector": "Technology"}):
    done = discover.research_top(recs, 2)
    assert len(done) == 2 and len(calls) == 2, (done, calls)
    again = discover.research_top(recs, 2)                                # fresh files: only NEW tickers get researched
    assert not set(again) & set(done), "re-researched fresh files"
picked = discover.update_picks(recs)
assert [p["ticker"] for p in picked] == [done[0]], picked                 # only the 'attractive' one is promoted
assert picks.tickers() == [done[0]]
# demotion: stance turns bad -> dropped from picks
r0 = research.load(done[0]); r0["ai"]["thesis_status"] = "broken"; research.save(done[0], r0)
assert discover.update_picks(recs) == [] and picks.tickers() == []
print("research + promotion + demotion ok")
# failed research (ai=None) is retried, and a failure never overwrites a good file
junk_t = recs[-1]["ticker"]
research.save(junk_t, {"ticker": junk_t, "date": pd.Timestamp.today().date().isoformat(), "ai": None, "errors": ["quota"]})
calls.clear()
with mock.patch.object(research, "research_ticker", fake_research), mock.patch.object(data, "get_fundamentals", lambda t: {}):
    discover.research_top([recs[-1]], 1)
assert calls == [junk_t], "failed research file was not retried"
good = research.load(junk_t); assert good["ai"]
assert research.save_if_better(junk_t, {"ticker": junk_t, "ai": None, "errors": ["x"]}) is False and research.load(junk_t)["ai"]
print("retry-after-failure ok")
print("DISCOVER OK")
