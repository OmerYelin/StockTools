"""Central settings. Everything is overridable with environment variables
(GitHub Actions secrets/variables), so no personal data lives in the code."""
import os


def _f(name, default):
    return float(os.getenv(name) or default)


WATCHLIST = [t.strip().upper() for t in (os.getenv("WATCHLIST") or
    "AAPL,MSFT,NVDA,GOOGL,AMZN,META,JPM,XOM,LLY,COST").split(",") if t.strip()]
BENCHMARK = "SPY"

# Money / risk (USD)
CAPITAL = _f("CAPITAL", 10000)                    # total amount you allow the system to consider
MAX_POS_PCT = _f("MAX_POS_PCT", 0.10)             # max share of CAPITAL in one stock
MAX_TOTAL_EXPOSURE = _f("MAX_TOTAL_EXPOSURE", 0.60)
RISK_PER_TRADE = _f("RISK_PER_TRADE", 0.01)       # max loss per trade as share of CAPITAL
CURRENT_EXPOSURE_USD = _f("CURRENT_EXPOSURE_USD", 0)

# AI
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or ""  # empty = auto-pick a current Flash model
ANALYST_RUNS = int(os.getenv("ANALYST_RUNS") or 3)
SECONDS_BETWEEN_CALLS = _f("SECONDS_BETWEEN_CALLS", 5)        # free-tier rate limit friendly
AI_MAX_STOCKS = int(os.getenv("AI_MAX_STOCKS") or 6)           # deep AI analysis budget per run
CORR_LIMIT = _f("CORR_LIMIT", 0.8)                            # halve size if too correlated with a pick

# Quality gates
MIN_BARS = 300
MAX_STALE_DAYS = 5
MIN_AVG_DOLLAR_VOLUME = 5_000_000
EARNINGS_BLOCK_DAYS = 5

OUTPUT_DIR = (os.getenv("OUTPUT_DIR") or "output")

# Deep research
RESEARCH_MAX = int(os.getenv("RESEARCH_MAX") or 3)        # stocks researched per weekly run
RESEARCH_MAX_AGE_DAYS = int(os.getenv("RESEARCH_MAX_AGE_DAYS") or 30)

# Discovery (finding NEW stocks from the whole market)
DISCOVERY_EXCHANGES = [x.strip() for x in (os.getenv("DISCOVERY_EXCHANGES") or "Nasdaq,NYSE,NYSE American").split(",") if x.strip()]
MIN_MCAP = _f("MIN_MCAP", 30e6)             # tiny stocks allowed, but not shells
MAX_MCAP = _f("MAX_MCAP", 20e9)             # focus on small/mid caps (the big ones are on your watchlist)
MIN_REVENUE = _f("MIN_REVENUE", 10e6)
DISCOVERY_MIN_ADV = _f("DISCOVERY_MIN_ADV", 300000)   # min average daily $ volume (tradability)
DISCOVERY_SHORTLIST = int(os.getenv("DISCOVERY_SHORTLIST") or 30)
DISCOVERY_RESEARCH_MAX = int(os.getenv("DISCOVERY_RESEARCH_MAX") or 2)   # deep AI dives per weekly run
DISCOVERY_PICKS_MAX = int(os.getenv("DISCOVERY_PICKS_MAX") or 8)         # max discovered stocks tracked daily
WEB_RESEARCH = (os.getenv("WEB_RESEARCH") or "1") != "0"   # 0 = skip Google-Search research (if it has no free quota)
