"""Backtest a simple rule with no look-ahead (signal at close t, entry at close t+1).
Usage: python -m stock_tools.backtest --drop 0.15 --window 21 --hold 63 --stop 0.15

IMPORTANT: if you test only today's big names, results are biased upward
(survivorship bias: companies that failed are not in the list). Treat as optimistic."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def run_backtest(prices: pd.DataFrame, bench: pd.Series, drop=0.15, window=21,
                 hold=63, stop=0.15, cost_bps=10, cooldown=21):
    bench = bench.reindex(prices.index).ffill()
    trades = []
    for t in prices.columns:
        c = prices[t].dropna()
        if len(c) < window + hold + 10:
            continue
        sig = (c.pct_change(window) <= -drop).fillna(False).values
        last = -10 ** 9
        for p in np.where(sig)[0]:
            if p - last < cooldown:
                continue
            last = p
            e = p + 1
            if e + hold >= len(c):
                continue
            entry = c.iloc[e]
            path = c.iloc[e:e + hold + 1].values
            x = hold
            if stop:
                hit = np.where(path <= entry * (1 - stop))[0]
                if len(hit):
                    x = int(hit[0])
            ret = path[x] / entry - 1 - 2 * cost_bps / 1e4
            b = bench.loc[c.index[e + x]] / bench.loc[c.index[e]] - 1
            trades.append({"ticker": t, "entry": c.index[e], "exit": c.index[e + x],
                           "ret": float(ret), "excess": float(ret - b), "stopped": x < hold})
    df = pd.DataFrame(trades)
    return df, stats(df)


def _brief(d: pd.DataFrame) -> dict:
    return {"n": int(len(d)), "win_rate": float((d.ret > 0).mean()), "avg_return": float(d.ret.mean()),
            "avg_excess_vs_spy": float(d.excess.mean()), "beat_spy_rate": float((d.excess > 0).mean())}


def _split(df: pd.DataFrame) -> dict:
    """Out-of-sample check: first 60% of entry dates vs the last 40%. A rule that only works
    in the first part is probably overfit."""
    if len(df) < 20:
        return {}
    cut = df.entry.quantile(0.6)
    a, b = df[df.entry <= cut], df[df.entry > cut]
    if len(a) < 5 or len(b) < 5:
        return {}
    return {"in_sample": _brief(a), "out_of_sample": _brief(b), "split_date": str(cut.date())}


def stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    wins, losses = df.loc[df.ret > 0, "ret"].sum(), df.loc[df.ret <= 0, "ret"].sum()
    eq, peak, mdd = 1.0, 1.0, 0.0
    for r in df.sort_values("exit")["ret"]:
        eq *= 1 + 0.10 * r          # 10% of capital per trade, sequential approximation
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    by_year = (df.assign(y=df.entry.dt.year).groupby("y")
               .agg(n=("ret", "size"), mean_excess=("excess", "mean")).round(4).to_dict("index"))
    return {
        "n": int(len(df)), "win_rate": float((df.ret > 0).mean()),
        "avg_return": float(df.ret.mean()), "median_return": float(df.ret.median()),
        "avg_excess_vs_spy": float(df.excess.mean()),
        "beat_spy_rate": float((df.excess > 0).mean()),
        "worst_trade": float(df.ret.min()), "best_trade": float(df.ret.max()),
        "profit_factor": float(wins / abs(losses)) if losses != 0 else None,
        "stopped_out_rate": float(df.stopped.mean()),
        "approx_max_drawdown": float(mdd),
        "by_year": by_year, "weak_evidence": bool(len(df) < 30),
        **_split(df),
    }


if __name__ == "__main__":
    from . import config, data
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(config.WATCHLIST))
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--hold", type=int, default=63)
    ap.add_argument("--stop", type=float, default=0.15)
    ap.add_argument("--cost-bps", type=float, default=10)
    a = ap.parse_args()
    tk = [t.strip().upper() for t in a.tickers.split(",")]
    close, _ = data.get_prices(tk + [config.BENCHMARK], a.years)
    _, s = run_backtest(close[tk], close[config.BENCHMARK], a.drop, a.window, a.hold, a.stop, a.cost_bps)
    print(json.dumps(s, indent=2, default=str))
