"""Valuation computed IN CODE from SEC financials (the AI never invents these numbers).
Simple, transparent DCF with low/base/high scenarios + multiples. Assumptions are returned with the result."""
from __future__ import annotations

NO_DCF_SECTORS = ("Financial Services", "Real Estate")


def _latest(series: dict):
    return series[max(series)] if series else None


def _cagr(series: dict, years: int = 4):
    ks = sorted(series)[-(years + 1):]
    if len(ks) < 3 or series[ks[0]] <= 0 or series[ks[-1]] <= 0:
        return None
    return (series[ks[-1]] / series[ks[0]]) ** (1 / (len(ks) - 1)) - 1


def dcf_scenarios(fcf0: float, rev_cagr: float, shares: float, net_cash: float,
                  years: int = 10, terminal_g: float = 0.025) -> dict:
    g = rev_cagr if rev_cagr is not None else 0.03
    scen = {"low": (max(0.0, g * 0.5), 0.11), "base": (min(max(g, 0.0), 0.15), 0.10),
            "high": (min(max(g * 1.3, 0.02), 0.20), 0.09)}
    out = {}
    for name, (gr, r) in scen.items():
        f, pv = fcf0, 0.0
        for y in range(1, years + 1):
            gy = gr + (terminal_g - gr) * (y - 1) / (years - 1)     # growth fades to terminal
            f *= 1 + gy
            pv += f / (1 + r) ** y
        pv += f * (1 + terminal_g) / (r - terminal_g) / (1 + r) ** years
        out[name] = {"growth": round(gr, 4), "discount_rate": r, "value_per_share": round((pv + net_cash) / shares, 2)}
    return out


def snapshot(price: float, fin: dict, sector: str | None = None, peer_pes: list | None = None) -> dict:
    res = {"price": price, "notes": []}
    shares = _latest(fin.get("shares_diluted", {}))
    eps = _latest(fin.get("eps_diluted", {}))
    rev = _latest(fin.get("revenue", {}))
    fcf_s = fin.get("fcf", {})
    fcf_latest = _latest(fcf_s)
    res["rev_cagr"] = _cagr(fin.get("revenue", {}))
    if shares and fcf_latest is not None:
        res["fcf_yield"] = fcf_latest / (price * shares)
    if eps and eps > 0:
        res["pe"] = price / eps
    if shares and rev:
        res["ps"] = price * shares / rev
    if peer_pes:
        peers = sorted(p for p in peer_pes if p and p > 0)
        if peers and res.get("pe"):
            med = peers[len(peers) // 2]
            res["peer_median_pe"] = med
            res["pe_vs_peers"] = res["pe"] / med - 1
    # DCF
    if sector in NO_DCF_SECTORS:
        res["dcf"] = None
        res["notes"].append("DCF על תזרים חופשי לא מתאים לבנקים/נדל\"ן: השתמש בהון עצמי ובמכפילים.")
        return res
    last3 = [fcf_s[k] for k in sorted(fcf_s)[-3:]]
    fcf0 = sum(last3) / len(last3) if last3 and all(v > 0 for v in last3) else (fcf_latest if fcf_latest and fcf_latest > 0 else None)
    if not (shares and fcf0):
        res["dcf"] = None
        res["notes"].append("אין תזרים חופשי חיובי או מספר מניות: אי אפשר לחשב DCF.")
        return res
    cash, debt = _latest(fin.get("cash", {})) or 0.0, _latest(fin.get("debt", {})) or 0.0
    sc = dcf_scenarios(fcf0, res["rev_cagr"], shares, cash - debt)
    res["dcf"] = sc
    res["margin_of_safety_base"] = sc["base"]["value_per_share"] / price - 1
    res["assumptions"] = (f"FCF בסיס {fcf0 / 1e9:.2f}B$ (ממוצע 3 שנים), מניות {shares / 1e6:.0f}M, מזומן-חוב {(cash - debt) / 1e9:.1f}B$, "
                          "צמיחה דועכת ל-2.5% ב-10 שנים, היוון 9%/10%/11%.")
    res["notes"].append("DCF רגיש מאוד להנחות: להתייחס לטווח ולא למספר בודד.")
    return res
