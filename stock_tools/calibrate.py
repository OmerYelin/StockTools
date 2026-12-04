"""Fill in outcomes for past recommendations and show whether confidence levels mean anything.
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
                             "h": h, "ret": ret, "excess": ret - b})
    df = pd.DataFrame(rows)
    if df.empty:
        print("not enough elapsed time yet")
        return
    summary = (df.groupby(["decision", "confidence", "h"])
               .agg(n=("excess", "size"), mean_excess=("excess", "mean"),
                    beat_spy=("excess", lambda s: (s > 0).mean())).round(4).reset_index())
    print(summary.to_string(index=False))
    summary.to_json(os.path.join(config.OUTPUT_DIR, "calibration.json"), orient="records", indent=2)
    print("\nRead: does 'invest_now' + High beat SPY more often than Low? If not, confidence is noise.")


if __name__ == "__main__":
    main()
