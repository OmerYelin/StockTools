"""Position sizing: risk-based, capped, scaled by confidence and volatility."""
from __future__ import annotations

from . import config

CONF_MULT = {"Low": 0.5, "Medium": 0.75, "High": 1.0}


def stop_pct_for(vol_ann: float | None) -> float:
    return min(0.25, max(0.07, 0.5 * (vol_ann or 0.30)))


def size_position(price: float, vol_ann: float | None, confidence: str, decision: str,
                  capital: float = None, risk_per_trade: float = None,
                  max_pos_pct: float = None, max_total: float = None,
                  current_exposure: float = None, regime_mult: float = 1.0,
                  adv: float | None = None) -> dict:
    capital = config.CAPITAL if capital is None else capital
    risk_per_trade = config.RISK_PER_TRADE if risk_per_trade is None else risk_per_trade
    max_pos_pct = config.MAX_POS_PCT if max_pos_pct is None else max_pos_pct
    max_total = config.MAX_TOTAL_EXPOSURE if max_total is None else max_total
    current_exposure = config.CURRENT_EXPOSURE_USD if current_exposure is None else current_exposure

    if decision != "invest_now":
        return {"amount_usd": 0.0, "shares": 0.0, "stop_pct": None, "math": "No entry recommended now."}
    stop = stop_pct_for(vol_ann)
    mult = CONF_MULT.get(confidence, 0.5)
    risk_usd = capital * risk_per_trade * mult * regime_mult
    by_risk = risk_usd / stop
    cap_pos = capital * max_pos_pct
    room = max(0.0, capital * max_total - current_exposure)
    liq = 0.02 * adv if adv else float("inf")          # never more than ~2% of average daily $ volume
    amount = max(0.0, min(by_risk, cap_pos, room, liq))
    shares = round(amount / price, 2) if price else 0.0
    math = (f"risk ${risk_usd:,.0f} (={risk_per_trade:.1%} of ${capital:,.0f} x conf {mult} x market {regime_mult}) / stop {stop:.0%} "
            f"= ${by_risk:,.0f}; cap per position ${cap_pos:,.0f}; exposure room ${room:,.0f}"
            + (f"; liquidity cap ${liq:,.0f}" if adv else "") + " "
            f"-> ${amount:,.0f}")
    return {"amount_usd": round(amount, 2), "shares": shares, "stop_pct": stop,
            "stop_price": round(price * (1 - stop), 2), "math": math}
