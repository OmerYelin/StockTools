"""AI layer: several analyst runs + a skeptic (Gemini), then hard rules in code.
The AI never supplies numbers: it only reads the evidence packet we build from APIs.
Claims without valid evidence keys are removed in code."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from collections import Counter

import requests

from . import config

CONF = ["Low", "Medium", "High"]
DECISIONS = {"invest_now", "wait", "avoid"}


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
PREFERRED = ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
             "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
_BAD = ("live", "tts", "image", "audio", "embedding", "robotics", "transcribe",
        "veo", "imagen", "computer", "deep-research", "native")
_MODEL = None  # chosen model, cached for the whole run


def _headers():
    return {"x-goog-api-key": config.GEMINI_API_KEY, "Content-Type": "application/json"}


def _candidates() -> list[str]:
    """Models this API key can use, best first. Avoids hard-coding a name that Google retires."""
    ordered = [config.GEMINI_MODEL] if config.GEMINI_MODEL else []
    try:
        r = requests.get(f"{GEMINI_BASE}/models", params={"pageSize": 200},
                         headers=_headers(), timeout=30)
        r.raise_for_status()
        names = [m["name"].split("/")[-1] for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
    except requests.RequestException as e:
        print("could not list Gemini models:", e)
        names = []
    ordered += [n for n in PREFERRED if n in names and n not in ordered]
    ordered += [n for n in names if "flash" in n and not any(b in n for b in _BAD) and n not in ordered]
    return ordered


def gemini_json(prompt: str, temperature: float = 0.3, retries: int = 3) -> dict:
    global _MODEL
    models = [_MODEL] if _MODEL else _candidates()[:4]
    if not _MODEL:
        print("Gemini models to try:", models, flush=True)
    if not models:
        raise RuntimeError("No Gemini model available for this API key (check GEMINI_API_KEY)")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}}
    last = None
    for model in models:
        for a in range(retries):
            try:
                r = requests.post(f"{GEMINI_BASE}/models/{model}:generateContent",
                                  headers=_headers(), json=body, timeout=120)
                if r.status_code in (400, 403, 404):      # model not usable: try the next one
                    last = f"{model}: HTTP {r.status_code} {r.text[:200]}"
                    print("Gemini:", last, flush=True)
                    break
                if r.status_code in (429, 500, 503):
                    last = f"{model}: HTTP {r.status_code}"
                    print("Gemini:", last, "- waiting and retrying", flush=True)
                    time.sleep(5 * (2 ** a))
                    continue
                r.raise_for_status()
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
                out = json.loads(text)
                if _MODEL != model:
                    print(f"Using Gemini model: {model}", flush=True)
                _MODEL = model
                return out
            except (ValueError, KeyError, IndexError, requests.RequestException) as e:
                last = f"{model}: {e}"
                print("Gemini:", last, flush=True)
                time.sleep(3)
    raise RuntimeError(f"Gemini failed: {last}")


def _p(x):
    return "n/a" if x is None else f"{x:+.1%}"


def build_evidence(ticker, f, fund, news, base_label, base, world, earnings, triggers) -> dict:
    ev = {
        "P1": f"{ticker} last close {f['last_price']:.2f} on {f['last_date']}",
        "P2": f"Returns: 1d {_p(f['ret_1d'])}, 5d {_p(f['ret_5d'])}, 21d {_p(f['ret_21d'])}, "
              f"63d {_p(f['ret_63d'])}, 252d {_p(f['ret_252d'])}",
        "P3": f"Annualized volatility {f['vol_ann']:.0%}; today's move z-score {f['z_1d']:+.1f}",
        "P4": f"{f['dd_from_52w_high']:.1%} from 52w high; {f['above_52w_low']:+.1%} above 52w low; "
              f"RSI14 {f['rsi14']:.0f}; above MA200: {f['above_ma200']}",
    }
    if triggers:
        ev["T1"] = "Triggers today: " + "; ".join(triggers)
    for i, (k, v) in enumerate(fund.items(), 1):
        ev[f"F{i}"] = f"{k} = {v}"
    for i, n in enumerate(news, 1):
        ev[f"N{i}"] = f"{n['date']} ({n['source']}): {n['headline']}"
    for i, n in enumerate(world[:10], 1):
        ev[f"W{i}"] = f"World news {n['date']} ({n['source']}): {n['headline']}"
    for h, s in (base or {}).items():
        weak = " (WEAK evidence, n<30)" if s["weak_evidence"] else ""
        ev[f"B{h}"] = (f"Historical base rate after {base_label}, {h} trading days later "
                       f"(pooled over my watchlist, survivorship-biased): n={s['n']}, mean excess vs SPY "
                       f"{s['mean_excess']:+.1%}, median {s['median_excess']:+.1%}, "
                       f"beat SPY {s['beat_spy_rate']:.0%}{weak}")
    if earnings:
        ev["E1"] = f"Next earnings date: {earnings}"
    return ev


def _fmt(ev: dict) -> str:
    return "\n".join(f"[{k}] {v}" for k, v in ev.items())


ANALYST_PROMPT = """You are a careful, skeptical equity research analyst.
Use ONLY the evidence below. Do not use outside knowledge for prices or numbers.
If evidence is insufficient, choose "wait" and say what is missing.

Question: is {ticker} worth buying NOW for a US retail investor with a mixed time horizon?
Also classify the recent move: "overreaction" (price moved but the evidence about the business did not),
"real_deterioration", "unclear" or "not_applicable".

EVIDENCE:
{evidence}

Return ONLY JSON in this shape:
{{"decision":"invest_now|wait|avoid","horizon":"short|medium|long","confidence":"Low|Medium|High",
"move_type":"overreaction|real_deterioration|unclear|not_applicable",
"bull":[{{"text":"","evidence":["P1"]}}],"bear":[{{"text":"","evidence":["P1"]}}],
"catalysts":[""],"entry_condition":"price/condition for a better entry, or empty",
"main_risk":"","change_my_mind":""}}
Rules: every bull/bear point MUST cite evidence keys that exist above. Be conservative: confidence High only
with strong, consistent evidence. Prefer "wait" over weak conviction."""

SKEPTIC_PROMPT = """You are a hostile reviewer. Try to REFUTE the analyst's conclusion for {ticker}.
Use only the evidence below. Look for missing data, base-rate problems, weak sample sizes,
bias, contradictions, and risks the analyst ignored.

EVIDENCE:
{evidence}

ANALYST OUTPUT:
{analysis}

Return ONLY JSON: {{"refutation_strength":"weak|moderate|strong",
"flaws":[{{"text":"","evidence":["P1"]}}],"missing_data":[""]}}"""


def validate_points(points, ev: dict):
    kept, dropped = [], 0
    for p in points or []:
        keys = p.get("evidence") or []
        if p.get("text") and keys and all(k in ev for k in keys):
            kept.append(p)
        else:
            dropped += 1
    return kept, dropped


def _norm(run: dict) -> dict:
    run["decision"] = run.get("decision") if run.get("decision") in DECISIONS else "wait"
    run["confidence"] = run.get("confidence") if run.get("confidence") in CONF else "Low"
    return run


def _down(conf: str) -> str:
    return CONF[max(0, CONF.index(conf) - 1)]


def consensus(runs: list[dict], skeptic: dict | None) -> dict:
    runs = [_norm(dict(r)) for r in runs]
    notes = []
    decs = Counter(r["decision"] for r in runs)
    top, cnt = decs.most_common(1)[0]
    split = len(decs) > 1
    if cnt <= len(runs) / 2:
        decision, conf, rep = "wait", "Low", runs[0]
        notes.append("analyst runs disagree: no majority")
    else:
        decision = top
        agree = [r for r in runs if r["decision"] == top]
        conf = min((r["confidence"] for r in agree), key=CONF.index)
        rep = agree[0]
        if split:
            conf = _down(conf)
            notes.append("analyst runs not unanimous: confidence lowered")
    strength = (skeptic or {}).get("refutation_strength", "moderate")
    if strength == "strong":
        conf = _down(conf)
        notes.append("skeptic found a strong counter-case")
        if decision == "invest_now":
            decision = "wait"
            notes.append("downgraded invest_now -> wait")
    elif strength == "moderate" and conf == "High":
        conf = "Medium"
        notes.append("skeptic raised moderate objections: High -> Medium")
    horizon = Counter(r.get("horizon") for r in runs).most_common(1)[0][0]
    move = Counter(r.get("move_type") for r in runs).most_common(1)[0][0]
    return {"decision": decision, "confidence": conf, "horizon": horizon, "move_type": move,
            "split": split, "notes": notes, "rep": rep,
            "run_decisions": [r["decision"] for r in runs]}


def hard_gates(f: dict, earnings, today: dt.date | None = None):
    today = today or dt.date.today()
    blocks, downgrade = [], []
    if f.get("n_bars", 0) < config.MIN_BARS:
        blocks.append("not enough price history")
    else:
        last = dt.date.fromisoformat(f["last_date"])
        if (today - last).days > config.MAX_STALE_DAYS:
            blocks.append(f"price data is stale (last {last})")
        adv = f.get("avg_dollar_volume")
        if adv is not None and adv < config.MIN_AVG_DOLLAR_VOLUME:
            blocks.append("low liquidity")
    if earnings and 0 <= (earnings - today).days <= config.EARNINGS_BLOCK_DAYS:
        downgrade.append(f"earnings on {earnings}: too close to enter")
    return blocks, downgrade


def analyze_ticker(ticker, f, fund, news, base_label, base, world, earnings, triggers,
                   use_ai: bool = True) -> dict:
    blocks, downgrade = hard_gates(f, earnings)
    if blocks:
        return {"ticker": ticker, "decision": "no_recommendation", "confidence": "Low",
                "reason": "; ".join(blocks)}
    ev = build_evidence(ticker, f, fund, news, base_label, base, world, earnings, triggers)
    if not use_ai or not config.GEMINI_API_KEY:
        return {"ticker": ticker, "decision": "no_ai", "confidence": "Low",
                "reason": "AI disabled or GEMINI_API_KEY missing", "evidence": ev}

    runs, temps = [], [0.2, 0.5, 0.8, 0.3, 0.6]
    for i in range(config.ANALYST_RUNS):
        out = gemini_json(ANALYST_PROMPT.format(ticker=ticker, evidence=_fmt(ev)), temps[i % len(temps)])
        runs.append(out)
        time.sleep(config.SECONDS_BETWEEN_CALLS)
    first = consensus(runs, None)
    skeptic = gemini_json(SKEPTIC_PROMPT.format(
        ticker=ticker, evidence=_fmt(ev),
        analysis=json.dumps(first["rep"], ensure_ascii=False)), 0.3)
    time.sleep(config.SECONDS_BETWEEN_CALLS)
    final = consensus(runs, skeptic)

    decision, notes = final["decision"], list(final["notes"])
    if downgrade and decision == "invest_now":
        decision = "wait"
        notes += downgrade
    rep = final["rep"]
    bull, d1 = validate_points(rep.get("bull"), ev)
    bear, d2 = validate_points(rep.get("bear"), ev)
    flaws, d3 = validate_points(skeptic.get("flaws"), ev)
    return {
        "ticker": ticker, "decision": decision, "confidence": final["confidence"],
        "horizon": final["horizon"], "move_type": final["move_type"],
        "run_decisions": final["run_decisions"], "notes": notes,
        "bull": bull, "bear": bear, "catalysts": rep.get("catalysts", []),
        "entry_condition": rep.get("entry_condition", ""), "main_risk": rep.get("main_risk", ""),
        "change_my_mind": rep.get("change_my_mind", ""),
        "skeptic": {"strength": skeptic.get("refutation_strength"), "flaws": flaws,
                    "missing_data": skeptic.get("missing_data", [])},
        "dropped_unsupported_claims": d1 + d2 + d3, "evidence": ev,
    }
