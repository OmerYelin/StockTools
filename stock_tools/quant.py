"""Quantitative layer: market regime, heuristic stock score, correlation.
The score is a transparent HEURISTIC (weights are not fitted). calibrate.py tests whether it predicts."""
from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTS = {"momentum": .20, "trend": .20, "rel_strength": .15, "reversion": .15, "quality": .20, "risk": .10}


def _t(x: float, scale: float) -> float:
    return float(np.tanh(x / scale))


def regime(spy: pd.Series) -> dict:
    """Market backdrop from SPY: trend, realized volatility, drawdown."""
    c = spy.dropna()
    if len(c) < 210:
        return {"label": "unknown", "size_mult": 0.7}
    last = float(c.iloc[-1])
    ma200, ma50 = float(c.iloc[-200:].mean()), float(c.iloc[-50:].mean())
    ret63 = float(c.iloc[-1] / c.iloc[-64] - 1)
    vol20 = float(c.pct_change().iloc[-20:].std() * np.sqrt(252))
    dd = float(last / c.iloc[-252:].max() - 1)
    above = last > ma200
    if (not above and ret63 < 0) or dd <= -0.15 or vol20 > 0.30:
        label, mult = "risk_off", 0.5
    elif above and ma50 > ma200 and vol20 < 0.20:
        label, mult = "risk_on", 1.0
    else:
        label, mult = "neutral", 0.75
    return {"label": label, "size_mult": mult, "spy_above_ma200": bool(above),
            "spy_ret_63d": ret63, "spy_vol_20d": vol20, "spy_dd": dd}


def _quality(fund: dict):
    s, cov = 0.0, 0

    def has(k):
        return fund.get(k) is not None

    if has("profitMargins"):
        cov += 1; s += 0.4 if fund["profitMargins"] > 0.15 else (-0.4 if fund["profitMargins"] < 0.05 else 0)
    if has("revenueGrowth"):
        cov += 1; s += 0.3 if fund["revenueGrowth"] > 0.08 else (-0.4 if fund["revenueGrowth"] < 0 else 0)
    if has("debtToEquity"):
        cov += 1; s += -0.3 if fund["debtToEquity"] > 150 else 0
    if has("forwardPE"):
        cov += 1; pe = fund["forwardPE"]; s += 0.3 if 0 < pe < 22 else (-0.3 if pe > 40 or pe < 0 else 0)
    if has("returnOnEquity"):
        cov += 1; s += 0.3 if fund["returnOnEquity"] > 0.15 else 0
    return float(np.clip(s, -1, 1)), cov


def score(close: pd.Series, bench: pd.Series, f: dict, fund: dict | None = None) -> dict:
    """0-100 heuristic score (50 = neutral) with its components, for transparency."""
    c = close.dropna()
    b = bench.reindex(c.index).ffill()
    comp = {}
    if len(c) >= 253:
        comp["momentum"] = _t(c.iloc[-22] / c.iloc[-253] - 1, 0.35)          # 12-1 month momentum
    if f.get("above_ma200") is not None and len(c) >= 200:
        ma200 = c.iloc[-200:].mean()
        comp["trend"] = 0.6 * _t(f["last_price"] / ma200 - 1, 0.15) + (0.4 if f.get("ma50_above_ma200") else -0.4)
    if len(c) > 64 and pd.notna(b.iloc[-1]) and pd.notna(b.iloc[-64]):
        comp["rel_strength"] = _t((c.iloc[-1] / c.iloc[-64] - 1) - (b.iloc[-1] / b.iloc[-64] - 1), 0.10)
    if f.get("dd_from_52w_high") is not None:
        r = 0.0
        dd, rsi, up = f["dd_from_52w_high"], f.get("rsi14"), bool(f.get("above_ma200"))
        if dd <= -0.15:
            r += 0.6 if up else -0.2          # pullback in an uptrend vs. falling knife
        if rsi is not None and rsi < 30 and up:
            r += 0.4
        if rsi is not None and rsi > 75:
            r -= 0.5
        comp["reversion"] = float(np.clip(r, -1, 1))
    q, cov = _quality(fund or {})
    if cov:
        comp["quality"] = q
    v = f.get("vol_ann")
    if v is not None:
        comp["risk"] = -0.5 if v > 0.55 else (-0.25 if v > 0.40 else (0.15 if v < 0.25 else 0.0))
    if not comp:
        return {"score": 50.0, "label": "neutral", "components": {}, "fundamentals_coverage": cov}
    tot = sum(WEIGHTS[k] * comp[k] for k in comp) / sum(WEIGHTS[k] for k in comp)
    sc = round(50 + 50 * tot, 1)
    return {"score": sc, "label": "strong" if sc >= 65 else ("weak" if sc <= 40 else "neutral"),
            "components": {k: round(v, 2) for k, v in comp.items()}, "fundamentals_coverage": cov}


def correlation(close: pd.DataFrame, a: str, b: str, window: int = 120) -> float:
    r = close[[a, b]].pct_change().dropna().iloc[-window:]
    return float(r[a].corr(r[b])) if len(r) > 30 else 0.0
