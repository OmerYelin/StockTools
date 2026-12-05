"""Base rates: how did similar setups perform historically vs SPY, compared with the
UNCONDITIONAL average (edge = setup minus baseline). Entry is the NEXT close after the signal."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def drop_condition(drop: float, window: int = 5) -> Callable[[pd.Series], pd.Series]:
    return lambda c: c.pct_change(window) <= -drop


def surge_condition(rise: float, window: int = 5) -> Callable[[pd.Series], pd.Series]:
    return lambda c: c.pct_change(window) >= rise


def drawdown_condition(dd: float) -> Callable[[pd.Series], pd.Series]:
    return lambda c: (c / c.rolling(252, min_periods=120).max() - 1) <= -dd


def similar_condition(f: dict):
    """Build a historical condition that resembles the stock's current situation."""
    r5, dd = f.get("ret_5d"), f.get("dd_from_52w_high")
    if r5 is not None and r5 <= -0.05:
        th = max(0.04, 0.7 * abs(r5))
        return f"5-day drop of at least {th:.0%}", drop_condition(th, 5)
    if r5 is not None and r5 >= 0.05:
        th = max(0.04, 0.7 * r5)
        return f"5-day surge of at least {th:.0%}", surge_condition(th, 5)
    if dd is not None and dd <= -0.15:
        th = 0.7 * abs(dd)
        return f"price at least {th:.0%} below 52-week high", drawdown_condition(th)
    return None, None


def collect(prices: pd.DataFrame, bench: pd.Series, condition, horizons=(5, 21, 63),
            cooldown: int = 10) -> pd.DataFrame:
    bench = bench.reindex(prices.index).ffill()
    rows = []
    for t in prices.columns:
        c = prices[t].dropna()
        if len(c) < 300:
            continue
        sig = condition(c).fillna(False).values
        last = -10 ** 9
        for p in np.where(sig)[0]:
            if p - last < cooldown:
                continue
            last = p
            e = p + 1
            if e >= len(c):
                continue
            for h in horizons:
                x = e + h
                if x >= len(c):
                    continue
                r = c.iloc[x] / c.iloc[e] - 1
                b = bench.loc[c.index[x]] / bench.loc[c.index[e]] - 1
                rows.append({"ticker": t, "date": c.index[p], "h": h, "ret": r, "excess": r - b})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, baseline: dict | None = None) -> dict:
    out = {}
    if df.empty:
        return out
    for h, g in df.groupby("h"):
        h = int(h)
        d = {"n": int(len(g)), "mean_excess": float(g["excess"].mean()),
             "median_excess": float(g["excess"].median()),
             "beat_spy_rate": float((g["excess"] > 0).mean()),
             "worst": float(g["ret"].min()), "weak_evidence": bool(len(g) < 30)}
        if baseline and h in baseline:
            d["baseline_excess"] = baseline[h]["mean_excess"]
            d["edge"] = d["mean_excess"] - baseline[h]["mean_excess"]
        out[h] = d
    return out


def baseline(prices: pd.DataFrame, bench: pd.Series, horizons=(5, 21, 63)) -> dict:
    """Average excess return of ANY day (sampled every 21 days): what 'doing nothing special' earns."""
    df = collect(prices, bench, lambda c: pd.Series(True, index=c.index), horizons, cooldown=21)
    return summarize(df)


def base_rate_for(prices: pd.DataFrame, bench: pd.Series, features: dict, baseline_map: dict | None = None):
    label, cond = similar_condition(features)
    if cond is None:
        return None, {}
    return label, summarize(collect(prices, bench, cond), baseline_map)
