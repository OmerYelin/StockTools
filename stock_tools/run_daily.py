"""Daily pipeline: data -> regime -> quant score -> triggers -> base rates (with edge) -> AI (budgeted)
-> sizing (regime + correlation aware) -> files.
Usage: python -m stock_tools.run_daily [--only-triggered] [--no-ai] [--tickers AAPL,MSFT]"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os

import requests

from . import analyze, base_rates, config, data, events, features, picks, quant, research, sizing


def append_rows(rows, path, key_fields):
    if not rows:
        return
    exists = os.path.exists(path)
    seen = set()
    if exists:
        with open(path, newline="") as fh:
            seen = {tuple(r.get(k, "") for k in key_fields) for r in csv.DictReader(fh)}
    new = [r for r in rows if tuple(str(r[k]) for k in key_fields) not in seen]
    if not new:
        return
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new[0].keys()), extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerows(new)


def build_extra(t, f, q, regime, fund, close, classified, rs=None) -> dict:
    """Extra evidence lines: quant score, market regime, sector-relative performance, relevant events."""
    ex = {"Q1": f"Heuristic quant score {q['score']}/100 ({q['label']}); components {q['components']}; "
                f"fundamentals coverage {q['fundamentals_coverage']}/5",
          "R1": (f"Market regime {regime.get('label')}: SPY above MA200 {regime.get('spy_above_ma200')}, "
                 f"63d {regime.get('spy_ret_63d', 0):+.1%}, 20d vol {regime.get('spy_vol_20d', 0):.0%}, "
                 f"drawdown {regime.get('spy_dd', 0):+.1%}") if regime.get("spy_ret_63d") is not None
          else "Market regime unknown"}
    etf = events.YF_SECTOR_TO_ETF.get(fund.get("sector", ""))
    if etf and etf in close.columns:
        s, e = close[t].dropna(), close[etf].dropna()
        if len(s) > 64 and len(e) > 64:
            r21 = (s.iloc[-1] / s.iloc[-22] - 1) - (e.iloc[-1] / e.iloc[-22] - 1)
            r63 = (s.iloc[-1] / s.iloc[-64] - 1) - (e.iloc[-1] / e.iloc[-64] - 1)
            ex["S1"] = f"Versus its sector ETF {etf}: 21d {r21:+.1%}, 63d {r63:+.1%}"
    if etf:
        k = 0
        for e in classified:
            side = "up" if etf in e["sectors_up"] else ("down" if etf in e["sectors_down"] else None)
            if side and k < 4:
                k += 1
                ex[f"V{k}"] = (f"World event ({e['type']}, importance {e['importance']}): {e['headline']} "
                               f"-> AI estimate: sector {etf} {side} (uncertain)")
    if rs and rs.get("ai"):
        ai, val, age = rs["ai"], rs.get("valuation") or {}, research.age_days(rs)
        ex["D1"] = (f"Deep research file ({rs['date']}, {age} days old{', STALE' if age > 60 else ''}): stance {ai.get('stance')}, "
                    f"thesis status {ai.get('thesis_status')}. Thesis: {str(ai.get('thesis'))[:500]}")
        if val.get("dcf"):
            d = val["dcf"]
            ex["D2"] = (f"Valuation computed from SEC filings: DCF per share low/base/high "
                        f"{d['low']['value_per_share']}/{d['base']['value_per_share']}/{d['high']['value_per_share']} vs price "
                        f"{val.get('price')} (base margin of safety {val.get('margin_of_safety_base', 0):+.0%}); "
                        f"FCF yield {val.get('fcf_yield', 0):.1%}; P/E {val.get('pe')}; DCF is assumption-sensitive")
        elif val:
            ex["D2"] = f"Valuation (no DCF): P/E {val.get('pe')}, P/S {val.get('ps')}, notes {val.get('notes')}"
        if ai.get("kill_criteria"):
            ex["D3"] = "Thesis kill criteria: " + "; ".join(map(str, ai["kill_criteria"][:4]))
        risks = [r.get("text") for r in ((rs.get("filing_analysis") or {}).get("risks_from_filing") or [])[:3]]
        if risks:
            ex["D4"] = "Key risks from the 10-K: " + "; ".join(map(str, risks))
    return ex


def main():
    from . import __version__
    print("stock_tools version", __version__, flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(config.WATCHLIST))
    ap.add_argument("--only-triggered", action="store_true",
                    help="deep AI analysis only for stocks with an unusual move")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--no-picks", action="store_true", help="do not add discovered stocks to the run")
    a = ap.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    wanted = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    extra_t = [] if a.no_picks else [t for t in picks.tickers() if t not in wanted][:config.DISCOVERY_PICKS_MAX]
    wanted += extra_t
    if extra_t:
        print("Discovered stocks added to tracking:", extra_t, flush=True)
    universe = wanted + [config.BENCHMARK] + list(events.SECTOR_ETFS)
    print("Downloading prices for", universe, flush=True)
    close, vol = data.get_prices(universe, years=10)
    print("Prices ready:", close.shape, flush=True)
    close.round(4).to_csv(os.path.join(config.OUTPUT_DIR, "prices.csv"))
    tickers = [t for t in wanted if t in close.columns]
    bench = close[config.BENCHMARK]
    today = dt.date.today().isoformat()

    regime = quant.regime(bench)
    print("Market regime:", regime.get("label"), flush=True)
    world = data.get_world_news()

    # ---- world events (1 AI call)
    ai_ok = not a.no_ai
    try:
        classified = analyze.classify_world_events(world) if ai_ok else []
    except Exception as e:
        print("event classification failed:", e, flush=True)
        classified = []
    if classified:
        with open(os.path.join(config.OUTPUT_DIR, "events.json"), "w") as fh:
            json.dump({"date": today, "events": classified}, fh, indent=2, ensure_ascii=False)
        append_rows([{"date": today, "headline": e["headline"], "type": e["type"],
                      "importance": e["importance"], "sectors_up": " ".join(e["sectors_up"]),
                      "sectors_down": " ".join(e["sectors_down"])} for e in classified],
                    os.path.join(config.OUTPUT_DIR, "events_log.csv"), ("date", "headline"))
        print("Classified world events:", len(classified), flush=True)

    # ---- quant layer for every stock (no AI cost) + parallel data fetch
    pre = data.prefetch(tickers)
    baseline = base_rates.baseline(close[tickers], bench)
    items = {}
    for t in tickers:
        f = features.compute(close[t], vol[t])
        if f.get("n_bars", 0) < 30:
            continue
        fund = pre[t]["fund"]
        q = quant.score(close[t], bench, f, fund)
        trig = features.trigger_reasons(f)
        items[t] = {"f": f, "q": q, "trig": trig, "fund": fund}

    # ---- choose where to spend the AI budget
    def priority(t):
        return (len(items[t]["trig"]) > 0, len(items[t]["trig"]), abs(items[t]["q"]["score"] - 50))

    pool = [t for t in items if items[t]["trig"]] if a.only_triggered else list(items)
    ai_set = sorted(pool, key=priority, reverse=True)[:config.AI_MAX_STOCKS]
    print(f"AI budget: {len(ai_set)} of {len(items)} stocks ->", ai_set, flush=True)

    results, ai_fails = [], 0
    for t, it in items.items():
        f, q, trig, fund = it["f"], it["q"], it["trig"], it["fund"]
        base_info = {"ticker": t, "features": f, "triggers": trig, "quant": q}
        if t not in ai_set:
            res = {"ticker": t, "decision": "no_ai", "confidence": "Low",
                   "reason": "לא נבחרה לניתוח AI עמוק היום (תקציב/אין תנועה חריגה)"}
        else:
            label, base = ((None, {}) if f.get("n_bars", 0) < 300
                           else base_rates.base_rate_for(close[tickers], bench, f, baseline))
            print("Analyzing", t, flush=True)
            try:
                res = analyze.analyze_ticker(
                    t, f, fund, pre[t]["news"], label, base, world, pre[t]["earnings"], trig,
                    use_ai=ai_ok, extra=build_extra(t, f, q, regime, fund, close, classified, research.load(t)),
                    min_adv=config.DISCOVERY_MIN_ADV if t in extra_t else None)
                res["base_rate"] = {"label": label, "stats": base}
                rs = research.load(t)
                if rs and (rs.get("ai") or {}).get("thesis_status") == "broken" and res["decision"] == "invest_now":
                    res["decision"] = "wait"
                    res.setdefault("notes", []).append("תזת המחקר העמוק סומנה כשבורה: הורדה ל-wait")
                ai_fails = 0
            except Exception as e:   # one failing stock must never kill the whole run
                ai_fails += 1
                print(f"AI failed for {t}: {e}", flush=True)
                res = {"ticker": t, "decision": "no_ai", "confidence": "Low",
                       "reason": f"AI unavailable: {str(e)[:150]}"}
                if ai_fails >= 2 and ai_ok:
                    ai_ok = False
                    print("AI switched off for the rest of this run (quota?).", flush=True)
        res.update(base_info)
        res["source"] = "discovery" if t in extra_t else "watchlist"
        results.append(res)
        print(f"{t}: {res['decision']} ({res.get('confidence')}) quant={q['score']} trig={trig} "
              f"{res.get('reason', '')}", flush=True)

    # ---- sizing: regime-aware, correlation-aware, best ideas first
    exposure, chosen = config.CURRENT_EXPOSURE_USD, []
    buys = sorted([r for r in results if r["decision"] == "invest_now"],
                  key=lambda r: -r["quant"]["score"])
    for r in results:
        r["sizing"] = sizing.size_position(0, None, "Low", "wait")
    for r in buys:
        f = r["features"]
        cmult, note = 1.0, None
        if chosen:
            cmax = max(quant.correlation(close, r["ticker"], c) for c in chosen)
            if cmax > config.CORR_LIMIT:
                cmult, note = 0.5, f"הקטנה: מתאם {cmax:.2f} עם פוזיציה שכבר נבחרה"
        sz = sizing.size_position(f["last_price"], f.get("vol_ann"), r.get("confidence", "Low"),
                                  r["decision"], current_exposure=exposure,
                                  regime_mult=regime.get("size_mult", 1.0) * cmult * (0.5 if r.get("source") == "discovery" else 1.0),
                                  adv=f.get("avg_dollar_volume"))
        if note:
            sz["math"] += f" | {note}"
        r["sizing"] = sz
        exposure += sz["amount_usd"]
        chosen.append(r["ticker"])

    log_rows = [{"date": today, "ticker": r["ticker"], "price": r["features"].get("last_price"),
                 "decision": r["decision"], "horizon": r.get("horizon", ""),
                 "confidence": r.get("confidence", ""), "split": r.get("run_decisions", ""),
                 "trigger": "; ".join(r["triggers"]), "amount_usd": r["sizing"]["amount_usd"],
                 "quant": r["quant"]["score"]} for r in results]

    order = {"invest_now": 0, "wait": 1, "avoid": 2}
    results.sort(key=lambda r: (order.get(r["decision"], 3), -r["quant"]["score"]))
    payload = {"date": today, "disclaimer": "Research tool, not financial advice.",
               "regime": regime, "ai_budget": {"used": len(ai_set), "of": len(items)}, "results": results}
    for name in (f"recommendations_{today}.json", "latest.json"):
        with open(os.path.join(config.OUTPUT_DIR, name), "w") as fh:
            json.dump(payload, fh, indent=2, default=str, ensure_ascii=False)
    append_rows(log_rows, os.path.join(config.OUTPUT_DIR, "log.csv"), ("date", "ticker"))

    url = os.getenv("WEBHOOK_URL")
    if url:
        try:
            requests.post(url, json=payload, timeout=30,
                          headers={"Authorization": f"Bearer {os.getenv('WEBHOOK_TOKEN', '')}"})
        except requests.RequestException as e:
            print("webhook failed:", e)


if __name__ == "__main__":
    main()
