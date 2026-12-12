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
_MODEL = None   # last model that worked
_ORDER = None   # candidate models, best first (cached for the run)
_DEAD = {"plain": set(), "grounded": set()}   # models out of quota this run, tracked separately per call type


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
        print("could not list Gemini models:", e, flush=True)
        names = []
    ordered += [n for n in PREFERRED if n in names and n not in ordered]
    ordered += [n for n in names if "flash" in n and not any(b in n for b in _BAD) and n not in ordered]
    return ordered


def _models_to_try(kind: str = "plain") -> list[str]:
    global _ORDER
    if _ORDER is None:
        _ORDER = _candidates()[:4]
        print("Gemini models to try:", _ORDER, flush=True)
    live = [m for m in _ORDER if m not in _DEAD[kind]]
    if _MODEL in live:                      # last model that worked goes first
        live.remove(_MODEL)
        live.insert(0, _MODEL)
    return live


def _quota_info(r):
    """Short human-readable reason + suggested wait (seconds) from a Gemini 429 response."""
    try:
        e = r.json().get("error", {})
    except Exception:
        return r.text[:200].replace("\n", " "), None
    msg = e.get("message") or ""
    short = msg.split("\n* ", 1)[1] if "\n* " in msg else msg
    delay = None
    for d in e.get("details", []) or []:
        if str(d.get("@type", "")).endswith("RetryInfo"):
            try:
                delay = float(str(d.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
    return short[:260].replace("\n", " "), delay


def _generate(body: dict, retries: int, as_json: bool, with_meta: bool = False):
    """Call Gemini; on quota/availability trouble fall back to the next model.
    Google-Search (grounded) calls have their own quota, so their failures never disable normal calls."""
    global _MODEL
    kind = "grounded" if body.get("tools") else "plain"
    models = _models_to_try(kind)
    if not models:
        raise RuntimeError(f"No usable Gemini model left for {kind} calls (quota exhausted or key problem)")
    last = None
    for model in models:
        failed_hard = False
        for a in range(retries):
            try:
                r = requests.post(f"{GEMINI_BASE}/models/{model}:generateContent",
                                  headers=_headers(), json=body, timeout=120)
                if r.status_code in (400, 403, 404):          # model not usable at all
                    last = f"{model}: HTTP {r.status_code} {r.text[:200]}"
                    print("Gemini:", last, flush=True)
                    failed_hard = True
                    break
                if r.status_code in (429, 500, 503):          # quota / overload
                    last = f"{model}: HTTP {r.status_code}"
                    info, delay = _quota_info(r) if r.status_code == 429 else (r.text[:120].replace("\n", " "), None)
                    print(f"Gemini[{kind}]:", last, info, f"(retry in {delay:.0f}s)" if delay else "", flush=True)
                    if delay and delay > 90:                  # long wait = per-day style limit: go to the next model now
                        failed_hard = True
                        break
                    failed_hard = a == retries - 1
                    if a < retries - 1:
                        time.sleep(min(delay + 1, 60) if delay else 15 * (2 ** a))
                    continue
                r.raise_for_status()
                parts = r.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts)
                if as_json:
                    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
                    out = json.loads(text)
                else:
                    out = text.strip()
                if _MODEL != model:
                    print(f"Using Gemini model: {model}", flush=True)
                _MODEL = model
                if with_meta:
                    return out, r.json()["candidates"][0].get("groundingMetadata", {})
                return out
            except (ValueError, KeyError, IndexError, requests.RequestException) as e:
                last = f"{model}: {e}"
                print("Gemini:", last, flush=True)
                time.sleep(3)
        if failed_hard:
            _DEAD[kind].add(model)
            print(f"Gemini[{kind}]: giving up on {model} for this run", flush=True)
    raise RuntimeError(f"Gemini failed: {last}")


def gemini_json(prompt: str, temperature: float = 0.3, retries: int = 3) -> dict:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}}
    return _generate(body, retries, True)


def _p(x):
    return "n/a" if x is None else f"{x:+.1%}"


def build_evidence(ticker, f, fund, news, base_label, base, world, earnings, triggers, extra=None) -> dict:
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
    for k, v in (extra or {}).items():
        ev[k] = v
    for i, (k, v) in enumerate(fund.items(), 1):
        ev[f"F{i}"] = f"{k} = {v}"
    for i, n in enumerate(news, 1):
        ev[f"N{i}"] = f"{n['date']} ({n['source']}): {n['headline']}"
    for i, n in enumerate(world[:10], 1):
        ev[f"W{i}"] = f"World news {n['date']} ({n['source']}): {n['headline']}"
    for h, s in (base or {}).items():
        weak = " (WEAK evidence, n<30)" if s["weak_evidence"] else ""
        edge = ""
        if "edge" in s:
            edge = (f"; unconditional baseline {s['baseline_excess']:+.1%}; EDGE (setup minus baseline) "
                    f"{s['edge']:+.1%}")
        ev[f"B{h}"] = (f"Historical base rate after {base_label}, {h} trading days later "
                       f"(pooled over my watchlist, survivorship-biased): n={s['n']}, mean excess vs SPY "
                       f"{s['mean_excess']:+.1%}, median {s['median_excess']:+.1%}, "
                       f"beat SPY {s['beat_spy_rate']:.0%}{edge}{weak}")
    if earnings:
        ev["E1"] = f"Next earnings date: {earnings}"
    return ev


def _fmt(ev: dict) -> str:
    return "\n".join(f"[{k}] {v}" for k, v in ev.items())


ANALYST_PROMPT = """You are a careful, skeptical equity research analyst.
Use ONLY the evidence below. Do not use outside knowledge for prices or numbers.
If evidence is insufficient, choose "wait" and say what is missing.

Question: is {ticker} worth buying NOW for a US retail investor with a mixed time horizon?

How to weigh the evidence:
- Q* is a HEURISTIC quantitative score (not truth). R* is the market regime: in risk_off be more conservative.
- S* is performance relative to the stock's sector; V* are world events AI-estimated to affect the sector
  (uncertain: do not treat them as facts).
- B* are historical base rates. EDGE = setup minus the unconditional average. An edge near zero or negative,
  or a weak sample, means the setup gives NO evidence of helping: do not use it to justify buying.
- Ask what is already priced in. Classify the recent move: "overreaction" (price moved, business evidence did not),
  "real_deterioration", "unclear" or "not_applicable".

EVIDENCE:
{evidence}

Return ONLY JSON in this shape:
{{"decision":"invest_now|wait|avoid","horizon":"short|medium|long","confidence":"Low|Medium|High",
"move_type":"overreaction|real_deterioration|unclear|not_applicable",
"bull":[{{"text":"","evidence":["P1"]}}],"bear":[{{"text":"","evidence":["P1"]}}],
"catalysts":[""],"priced_in":"what the market already seems to expect","entry_condition":"price/condition for a better entry, or empty",
"main_risk":"","change_my_mind":""}}
Rules: every bull/bear point MUST cite evidence keys that exist above. Be conservative: confidence High only
with strong, consistent evidence from several independent sources. Prefer "wait" over weak conviction."""

SKEPTIC_PROMPT = """You are a hostile reviewer. Try to REFUTE the analyst's conclusion for {ticker}.
Use only the evidence below. Look for missing data, base-rate problems (edge near zero, weak samples),
survivorship bias, contradictions, reliance on uncertain AI-estimated events, and ignored risks.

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
    if skeptic:                                   # skeptic only reviews buy cases
        strength = skeptic.get("refutation_strength", "moderate")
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


def hard_gates(f: dict, earnings, today: dt.date | None = None, min_adv: float | None = None):
    today = today or dt.date.today()
    blocks, downgrade = [], []
    if f.get("n_bars", 0) < config.MIN_BARS:
        blocks.append("not enough price history")
    else:
        last = dt.date.fromisoformat(f["last_date"])
        if (today - last).days > config.MAX_STALE_DAYS:
            blocks.append(f"price data is stale (last {last})")
        adv = f.get("avg_dollar_volume")
        if adv is not None and adv < (min_adv if min_adv is not None else config.MIN_AVG_DOLLAR_VOLUME):
            blocks.append("low liquidity")
    if earnings and 0 <= (earnings - today).days <= config.EARNINGS_BLOCK_DAYS:
        downgrade.append(f"earnings on {earnings}: too close to enter")
    return blocks, downgrade


def analyze_ticker(ticker, f, fund, news, base_label, base, world, earnings, triggers,
                   use_ai: bool = True, extra: dict | None = None, min_adv: float | None = None) -> dict:
    """Cost control: 2 analyst runs (a 3rd only to break a tie) + a skeptic ONLY for buy cases."""
    blocks, downgrade = hard_gates(f, earnings, min_adv=min_adv)
    if blocks:
        return {"ticker": ticker, "decision": "no_recommendation", "confidence": "Low",
                "reason": "; ".join(blocks)}
    ev = build_evidence(ticker, f, fund, news, base_label, base, world, earnings, triggers, extra)
    if not use_ai or not config.GEMINI_API_KEY:
        return {"ticker": ticker, "decision": "no_ai", "confidence": "Low",
                "reason": "AI disabled or GEMINI_API_KEY missing", "evidence": ev}

    runs, calls, temps = [], 0, [0.2, 0.5, 0.8, 0.3, 0.6]
    for i in range(max(1, config.ANALYST_RUNS)):
        runs.append(gemini_json(ANALYST_PROMPT.format(ticker=ticker, evidence=_fmt(ev)), temps[i % len(temps)]))
        calls += 1
        if i == 1 and runs[0].get("decision") == runs[1].get("decision"):
            break                                   # two runs agree: no need for a third
        time.sleep(config.SECONDS_BETWEEN_CALLS)
    first = consensus(runs, None)
    skeptic = None
    if first["decision"] == "invest_now":
        skeptic = gemini_json(SKEPTIC_PROMPT.format(
            ticker=ticker, evidence=_fmt(ev),
            analysis=json.dumps(first["rep"], ensure_ascii=False)), 0.3)
        calls += 1
        time.sleep(config.SECONDS_BETWEEN_CALLS)
    final = consensus(runs, skeptic)

    decision, notes = final["decision"], list(final["notes"])
    if downgrade and decision == "invest_now":
        decision = "wait"
        notes += downgrade
    rep = final["rep"]
    bull, d1 = validate_points(rep.get("bull"), ev)
    bear, d2 = validate_points(rep.get("bear"), ev)
    sk = skeptic or {}
    flaws, d3 = validate_points(sk.get("flaws"), ev)
    return {
        "ticker": ticker, "decision": decision, "confidence": final["confidence"],
        "horizon": final["horizon"], "move_type": final["move_type"],
        "run_decisions": final["run_decisions"], "notes": notes, "ai_calls": calls,
        "bull": bull, "bear": bear, "catalysts": rep.get("catalysts", []),
        "priced_in": rep.get("priced_in", ""),
        "entry_condition": rep.get("entry_condition", ""), "main_risk": rep.get("main_risk", ""),
        "change_my_mind": rep.get("change_my_mind", ""),
        "skeptic": ({"strength": sk.get("refutation_strength"), "flaws": flaws,
                     "missing_data": sk.get("missing_data", [])} if skeptic else None),
        "dropped_unsupported_claims": d1 + d2 + d3, "evidence": ev,
    }


def gemini_text(prompt: str, system: str = "", temperature: float = 0.3, retries: int = 2) -> str:
    """Plain-text Gemini call (used by the dashboard chat)."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return _generate(body, retries, False)


EVENTS_PROMPT = """You classify world/market news headlines. Use ONLY the headlines below.
Return an item only for headlines that could plausibly move US stock sectors; skip the rest.
Sectors are US sector ETFs: XLK tech, XLF financials, XLE energy, XLV health care,
XLY consumer discretionary, XLP consumer staples, XLI industrials, XLU utilities,
XLB materials, XLRE real estate, XLC communication.

HEADLINES:
{items}

Return ONLY JSON: {{"events":[{{"id":1,"type":"rates|inflation|geopolitics|energy|banking|trade|politics|pandemic|earnings|other",
"summary_he":"one short Hebrew sentence","sectors_up":["XLE"],"sectors_down":["XLY"],
"importance":"low|medium|high"}}]}}
Rules: sector impact is a judgement, not a fact. If unclear, leave the lists empty.
Do not add facts that are not in the headline."""


def classify_world_events(world: list[dict]) -> list[dict]:
    from .events import SECTOR_ETFS
    world = (world or [])[:20]
    if not world or not config.GEMINI_API_KEY:
        return []
    items = "\n".join(f"{i}. {n['headline']}" for i, n in enumerate(world, 1))
    out = gemini_json(EVENTS_PROMPT.format(items=items), 0.2)
    res = []
    for e in out.get("events", []):
        i = e.get("id")
        if not isinstance(i, int) or not 1 <= i <= len(world):
            continue
        n = world[i - 1]
        res.append({
            "date": n.get("date", ""), "source": n.get("source", ""), "headline": n.get("headline", ""),
            "type": e.get("type", "other"), "summary_he": e.get("summary_he", ""),
            "importance": e.get("importance", "low"),
            "sectors_up": [x for x in e.get("sectors_up", []) if x in SECTOR_ETFS],
            "sectors_down": [x for x in e.get("sectors_down", []) if x in SECTOR_ETFS],
        })
    return res


def gemini_grounded(prompt: str, system: str = "", retries: int = 2):
    """Gemini with Google Search: the model researches the web itself. Returns (text, sources)."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}], "generationConfig": {"temperature": 0.2}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    text, meta = _generate(body, retries, False, with_meta=True)
    sources, seen = [], set()
    for ch in meta.get("groundingChunks", []) or []:
        w = ch.get("web") or {}
        if w.get("uri") and w["uri"] not in seen:
            seen.add(w["uri"])
            sources.append({"title": w.get("title", ""), "uri": w["uri"]})
    return text, sources
