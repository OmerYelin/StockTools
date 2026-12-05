"""Daily pipeline: data -> features -> triggers -> base rates -> AI -> sizing -> files.
Usage: python -m stock_tools.run_daily [--only-triggered] [--no-ai] [--tickers AAPL,MSFT]"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time

import requests

from . import analyze, base_rates, config, data, features, sizing


def append_log(rows, path):
    exists = os.path.exists(path)
    seen = set()
    if exists:
        with open(path, newline="") as fh:
            seen = {(r["date"], r["ticker"]) for r in csv.DictReader(fh)}
    new = [r for r in rows if (r["date"], r["ticker"]) not in seen]
    if not new:
        return
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(config.WATCHLIST))
    ap.add_argument("--only-triggered", action="store_true",
                    help="analyze only stocks with an unusual move (saves AI quota)")
    ap.add_argument("--no-ai", action="store_true")
    a = ap.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    wanted = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    print("Downloading prices for", wanted, flush=True)
    close, vol = data.get_prices(wanted + [config.BENCHMARK], years=8)
    print("Prices ready:", close.shape, flush=True)
    tickers = [t for t in wanted if t in close.columns]
    bench = close[config.BENCHMARK]
    world = data.get_world_news()
    today = dt.date.today().isoformat()

    results, log_rows, exposure = [], [], config.CURRENT_EXPOSURE_USD
    for t in tickers:
        f = features.compute(close[t], vol[t])
        trig = features.trigger_reasons(f) if f.get("n_bars", 0) >= 30 else []
        if a.only_triggered and not trig:
            continue
        label, base = ((None, {}) if f.get("n_bars", 0) < 300
                       else base_rates.base_rate_for(close[tickers], bench, f))
        print("Analyzing", t, flush=True)
        res = analyze.analyze_ticker(t, f, data.get_fundamentals(t), data.get_news(t), label, base,
                                     world, data.next_earnings_date(t), trig, use_ai=not a.no_ai)
        sz = sizing.size_position(f.get("last_price", 0), f.get("vol_ann"),
                                  res.get("confidence", "Low"), res["decision"], current_exposure=exposure)
        exposure += sz["amount_usd"]
        res.update({"features": f, "triggers": trig, "sizing": sz,
                    "base_rate": {"label": label, "stats": base}})
        results.append(res)
        log_rows.append({"date": today, "ticker": t, "price": f.get("last_price"),
                         "decision": res["decision"], "horizon": res.get("horizon", ""),
                         "confidence": res.get("confidence", ""), "split": res.get("run_decisions", ""),
                         "trigger": "; ".join(trig), "amount_usd": sz["amount_usd"]})
        print(f"{t}: {res['decision']} ({res.get('confidence')}) trig={trig} {res.get('reason', '')}", flush=True)

    order = {"invest_now": 0, "wait": 1, "avoid": 2}
    results.sort(key=lambda r: (order.get(r["decision"], 3), r.get("confidence") != "High"))
    payload = {"date": today, "disclaimer": "Research tool, not financial advice.", "results": results}
    for name in (f"recommendations_{today}.json", "latest.json"):
        with open(os.path.join(config.OUTPUT_DIR, name), "w") as fh:
            json.dump(payload, fh, indent=2, default=str, ensure_ascii=False)
    if log_rows:
        append_log(log_rows, os.path.join(config.OUTPUT_DIR, "log.csv"))

    url = os.getenv("WEBHOOK_URL")
    if url:
        try:
            requests.post(url, json=payload, timeout=30,
                          headers={"Authorization": f"Bearer {os.getenv('WEBHOOK_TOKEN', '')}"})
        except requests.RequestException as e:
            print("webhook failed:", e)


if __name__ == "__main__":
    main()
