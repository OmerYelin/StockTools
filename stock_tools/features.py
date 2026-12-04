"""Price-behaviour features and 'something unusual happened' triggers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    val = 100 - 100 / (1 + up / dn)
    return float(val.iloc[-1])


def compute(close: pd.Series, volume: pd.Series | None = None) -> dict:
    c = close.dropna()
    if len(c) < 30:
        return {"n_bars": len(c)}
    r = c.pct_change()

    def ret(n):
        return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None

    vol_d = float(r.iloc[-61:-1].std())
    hi, lo = float(c.iloc[-252:].max()), float(c.iloc[-252:].min())
    ma200 = float(c.iloc[-200:].mean()) if len(c) >= 200 else None
    ma50 = float(c.iloc[-50:].mean())
    adv = None
    if volume is not None:
        v = volume.reindex(c.index).iloc[-20:]
        adv = float((c.iloc[-20:] * v).mean())
    last = float(c.iloc[-1])
    return {
        "n_bars": int(len(c)),
        "last_date": c.index[-1].date().isoformat(),
        "last_price": last,
        "ret_1d": ret(1), "ret_5d": ret(5), "ret_21d": ret(21),
        "ret_63d": ret(63), "ret_252d": ret(252),
        "vol_ann": vol_d * np.sqrt(252),
        "z_1d": float(r.iloc[-1] / vol_d) if vol_d > 0 else 0.0,
        "dd_from_52w_high": last / hi - 1,
        "above_52w_low": last / lo - 1,
        "rsi14": rsi(c),
        "above_ma200": None if ma200 is None else last > ma200,
        "ma50_above_ma200": None if ma200 is None else ma50 > ma200,
        "avg_dollar_volume": adv,
    }


def trigger_reasons(f: dict) -> list[str]:
    """Why this stock deserves a closer look today (empty list = nothing unusual)."""
    out = []
    if f.get("z_1d") is not None and abs(f["z_1d"]) >= 2.5:
        out.append(f"1-day move {f['ret_1d']:+.1%} is {f['z_1d']:+.1f} sigma")
    if f.get("ret_5d") is not None and f.get("vol_ann"):
        band = 2.0 * f["vol_ann"] * np.sqrt(5 / 252)
        if abs(f["ret_5d"]) > band:
            out.append(f"5-day move {f['ret_5d']:+.1%} exceeds 2 sigma band (+/-{band:.1%})")
    if f.get("dd_from_52w_high") is not None and f["dd_from_52w_high"] <= -0.20:
        out.append(f"{f['dd_from_52w_high']:.0%} below 52-week high")
    if f.get("rsi14") is not None and (f["rsi14"] < 25 or f["rsi14"] > 78):
        out.append(f"RSI {f['rsi14']:.0f}")
    return out
