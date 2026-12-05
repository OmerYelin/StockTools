"""Fill in outcomes for past rows and test whether the AI's confidence AND the quant score mean anything.
Usage: python -m stock_tools.calibrate"""
from __future__ import annotations

import json
import os

import pandas as pd

from . import config, data

HORIZONS = (5, 21, 63)


def main():
    path = os.path.join(config.OUTPUT_DIR, "log.csv")
    if not os.path.exists(path):
        print("no log yet")
        return
    log = pd.read_csv(path, parse_dates=["date"])
    if "quant" not in log.columns:
        log["quant"] = float("nan")
    tickers = sorted(set(log.ticker) | {config.BENCHMARK})
    close, _ = data.get_prices(tickers, years=3)
    bench = close[config.BENCHMARK]
    rows = []
    for _, r in log.iterrows():
        c = close.get(r.ticker)
        if c is None:
            continue
        c = c.dropna()
        idx = c.index.searchsorted(r.date)
        if idx >= len(c) or c.index[idx] != r.date:
            continue
        for h in HORIZONS:
            if idx + h < len(c):
                d0, d1 = c.index[idx], c.index[idx + h]
                ret = c.iloc[idx + h] / c.iloc[idx] - 1
                b = bench.loc[d1] / bench.loc[d0] - 1
                rows.append({"ticker": r.ticker, "decision": r.decision, "confidence": r.confidence,
                             "quant": r.quant, "h": h, "ret": ret, "excess": ret - b})
    df = pd.DataFrame(rows)
    if df.empty:
        print("not enough elapsed time yet")
        return
    ai = df[df.decision.isin(["invest_now", "wait", "avoid"])]
    if not ai.empty:
        s1 = (ai.groupby(["decision", "confidence", "h"])
              .agg(n=("excess", "size"), mean_excess=("excess", "mean"),
                   beat_spy=("excess", lambda s: (s > 0).mean())).round(4).reset_index())
        s1.to_json(os.path.join(config.OUTPUT_DIR, "calibration.json"), orient="records", indent=2)
        print("AI decisions:\n", s1.to_string(index=False))
    q = df.dropna(subset=["quant"]).copy()
    if not q.empty:
        q["bucket"] = pd.cut(q.quant, [0, 40, 60, 100], labels=["weak (<=40)", "neutral", "strong (>=60)"])
        s2 = (q.groupby(["bucket", "h"], observed=True)
              .agg(n=("excess", "size"), mean_excess=("excess", "mean"),
                   beat_spy=("excess", lambda s: (s > 0).mean())).round(4).reset_index())
        s2["bucket"] = s2["bucket"].astype(str)
        s2.to_json(os.path.join(config.OUTPUT_DIR, "calibration_quant.json"), orient="records", indent=2)
        print("\nQuant score buckets:\n", s2.to_string(index=False))
    print("\nRead: do higher-confidence / higher-score groups beat SPY more often? If not, they are noise.")


if __name__ == "__main__":
    main()
