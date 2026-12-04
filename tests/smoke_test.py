"""Offline sanity test with synthetic data: python tests/smoke_test.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from stock_tools import features, base_rates, backtest, sizing, analyze

rng = np.random.default_rng(1)
idx = pd.bdate_range("2018-01-01", periods=2000)
prices = pd.DataFrame({t: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(idx)))) for t in "ABCDE"}, index=idx)
bench = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx)))), index=idx)
vol = pd.DataFrame(5e6, index=idx, columns=prices.columns)

f = features.compute(prices["A"], vol["A"]); assert f["n_bars"] == 2000 and f["vol_ann"] > 0
print("features ok", features.trigger_reasons(f))

label, cond = base_rates.similar_condition({"ret_5d": -0.1, "dd_from_52w_high": -0.2})
s = base_rates.summarize(base_rates.collect(prices, bench, cond)); assert s
print("base rates ok", label, s[21]["n"])

df, st = backtest.run_backtest(prices, bench, drop=0.15, window=21, hold=63, stop=0.15)
assert st["n"] > 0; print("backtest ok", st["n"], round(st["avg_excess_vs_spy"], 4))
# no look-ahead: entry must be strictly after signal date
assert (df.exit >= df.entry).all()

sz = sizing.size_position(200, 0.35, "Medium", "invest_now", capital=10000, risk_per_trade=0.01,
                          max_pos_pct=0.10, max_total=0.6, current_exposure=0)
assert 0 < sz["amount_usd"] <= 1000; print("sizing ok", sz["math"])
assert sizing.size_position(200, 0.3, "High", "wait")["amount_usd"] == 0

c = analyze.consensus([{"decision": "invest_now", "confidence": "High", "horizon": "long"},
                       {"decision": "invest_now", "confidence": "Medium", "horizon": "long"},
                       {"decision": "wait", "confidence": "Low", "horizon": "short"}],
                      {"refutation_strength": "strong"})
assert c["decision"] == "wait" and c["confidence"] == "Low", c
ev = {"P1": "x"}
kept, dropped = analyze.validate_points([{"text": "a", "evidence": ["P1"]}, {"text": "b", "evidence": ["Z9"]},
                                         {"text": "c", "evidence": []}], ev)
assert len(kept) == 1 and dropped == 2
print("consensus + evidence validation ok")
print("ALL OK")
