"""
STOCKVISION AI — Application Configuration

Central configuration for:
- Application identity
- Navigation
- NSE index symbols
- Default research universe
- Market-data provider settings
- Environment and secrets
- Application-wide disclaimers

Never store personal broker credentials in this file.
"""

from __future__ import annotations

import os
from pathlib import Path


# ============================================================
# APPLICATION IDENTITY
# ============================================================

APP_NAME = "STOCKVISION AI"

APP_VERSION = "1.0.0"

APP_TAGLINE = (
    "Indian Equity Research, Quantitative Analysis "
    "and Market Intelligence"
)

APP_DESCRIPTION = (
    "A modular Indian equity research platform providing "
    "historical market data, technical analysis, fundamental "
    "research, quantitative forecasting, valuation scenarios, "
    "risk analysis and portfolio research tools."
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

DATABASE_PATH = DATA_DIR / "stockvision.db"

LOG_DIR = BASE_DIR / "logs"

LOG_FILE = LOG_DIR / "stockvision.log"

CACHE_DIR = BASE_DIR / ".cache"


# Create local application directories.

for directory in (DATA_DIR, LOG_DIR, CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# NAVIGATION
# ============================================================

NAVIGATION = [
    "Market Dashboard",
    "Explore Stocks",
    "Market Data Explorer",
    "Technical Analysis",
    "Fundamental Analysis",
    "Company Comparison",
    "AI Forecasting",
    "Valuation Centre",
    "Risk Analysis",
    "Trading Planner",
    "AI Stock Scanner",
    "Watchlist & Alerts",
    "News & Sentiment",
    "Settings",
]


# ============================================================
# INDIAN MARKET INDEX SYMBOLS
# ============================================================

INDEX_SYMBOLS = {
    "NIFTY 50": "^NSEI",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "SENSEX": "^BSESN",
    "NIFTY MIDCAP 100": "NIFTY_MIDCAP_100",
}


# ============================================================
# DEFAULT RESEARCH UNIVERSE
# ============================================================

# These symbols are a starter research universe.
# They are not the complete NSE listing.

DEFAULT_UNIVERSE = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "LT.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TATAMOTORS.NS",
    "TATASTEEL.NS",
    "HINDUNILVR.NS",
    "WIPRO.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "ASIANPAINT.NS",
    "ULTRACEMCO.NS",
    "TITAN.NS",
    "ONGC.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "COALINDIA.NS",
    "HCLTECH.NS",
    "TECHM.NS",
    "JSWSTEEL.NS",
    "GRASIM.NS",
    "NESTLEIND.NS",
    "BAJAJFINSV.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "DIVISLAB.NS",
    "EICHERMOT.NS",
    "HEROMOTOCO.NS",
    "M&M.NS",
    "TATACONSUM.NS",
    "INDUSINDBK.NS",
    "APOLLOHOSP.NS",
    "BPCL.NS",
    "IOC.NS",
    "BRITANNIA.NS",
    "PIDILITIND.NS",
    "DABUR.NS",
    "GAIL.NS",
    "HINDALCO.NS",
    "SBILIFE.NS",
]


# ============================================================
# MARKET DATA CONFIGURATION
# ============================================================

DATA_PROVIDER = os.getenv(
    "STOCKVISION_DATA_PROVIDER",
    "yfinance",
).strip().lower()

DEFAULT_PERIOD = "2y"

DEFAULT_INTERVAL = "1d"

SUPPORTED_PERIODS = [
    "1mo",
    "3mo",
    "6mo",
    "1y",
    "2y",
    "5y",
    "10y",
]

SUPPORTED_INTERVALS = [
    "1d",
    "1wk",
    "1mo",
]


# ============================================================
# MARKET SESSION CONFIGURATION
# ============================================================

MARKET_TIMEZONE = "Asia/Kolkata"

MARKET_OPEN = "09:15"

MARKET_CLOSE = "15:30"

MARKET_TRADING_DAYS = 252

MARKET_CURRENCY = "INR"

MARKET_COUNTRY = "India"

MARKET_EXCHANGE = "NSE"


# ============================================================
# TECHNICAL ANALYSIS DEFAULTS
# ============================================================

RSI_PERIOD = 14

ATR_PERIOD = 14

ADX_PERIOD = 14

SMA_PERIODS = [
    20,
    50,
    100,
    200,
]

EMA_PERIODS = [
    9,
    21,
    50,
    200,
]

MACD_FAST = 12

MACD_SLOW = 26

MACD_SIGNAL = 9

BOLLINGER_PERIOD = 20

BOLLINGER_STD = 2

STOCHASTIC_PERIOD = 14

VOLUME_AVERAGE_PERIOD = 20


# ============================================================
# QUANTITATIVE ANALYSIS DEFAULTS
# ============================================================

FORECAST_HORIZONS = [
    5,
    21,
    63,
]

DEFAULT_FORECAST_HORIZON = 21

DEFAULT_TRAINING_RATIO = 0.80

DEFAULT_MINIMUM_TRAINING_ROWS = 250

DEFAULT_WALK_FORWARD_STEP = 30

DEFAULT_MAX_WALK_FORWARD_FOLDS = 10

DEFAULT_RISK_FREE_RATE = 0.06

DEFAULT_CONFIDENCE_LEVEL = 0.95


# ============================================================
# VALUATION DEFAULTS
# ============================================================

DEFAULT_DCF_GROWTH_RATE = 0.08

DEFAULT_DCF_DISCOUNT_RATE = 0.12

DEFAULT_DCF_TERMINAL_GROWTH = 0.04

DEFAULT_DCF_YEARS = 5

DEFAULT_BEAR_EXIT_PE = 12.0

DEFAULT_BASE_EXIT_PE = 20.0

DEFAULT_BULL_EXIT_PE = 28.0


# ============================================================
# TRADING PLANNER DEFAULTS
# ============================================================

DEFAULT_RISK_PERCENT = 1.0

MAX_RISK_PERCENT = 5.0

DEFAULT_ATR_STOP_MULTIPLE = 2.0

DEFAULT_REWARD_MULTIPLE = 2.0

DEFAULT_LOT_SIZE = 1


# ============================================================
# SCANNER CONFIGURATION
# ============================================================

MAX_SCANNER_UNIVERSE = 60

DEFAULT_SCANNER_WEIGHTS = {
    "Technical": 0.25,
    "Momentum": 0.20,
    "Growth": 0.15,
    "Profitability": 0.15,
    "Valuation": 0.15,
    "Risk": 0.10,
}


# ============================================================
# CACHE CONFIGURATION
# ============================================================

MARKET_DATA_CACHE_TTL = 300

FUNDAMENTALS_CACHE_TTL = 3600

NEWS_CACHE_TTL = 900


# ============================================================
# NEWS CONFIGURATION
# ============================================================

DEFAULT_NEWS_LIMIT = 20

MAX_NEWS_LIMIT = 40


# ============================================================
# APPLICATION SAFETY
# ============================================================

ALLOW_BROKER_ORDER_PLACEMENT = False

ALLOW_PUBLIC_BROKER_CREDENTIAL_INPUT = False

ALLOW_SYNTHETIC_MARKET_PRICES = False

ALLOW_SYNTHETIC_FINANCIAL_STATEMENTS = False

ALLOW_GUARANTEED_FORECAST_CLAIMS = False

ALLOW_AUTOMATIC_TRADE_EXECUTION = False


# ============================================================
# DISCLAIMER
# ============================================================

DISCLAIMER = (
    "STOCKVISION AI is an informational research platform. "
    "It does not provide personalized investment advice, "
    "guaranteed forecasts or guaranteed returns. Market data "
    "may be delayed, incomplete or inaccurate. Historical "
    "performance does not guarantee future results. Verify "
    "market information and company financial statements "
    "against official exchange filings before making decisions."
)


# ============================================================
# PROVIDER SETTINGS
# ============================================================

YFINANCE_ENABLED = (
    DATA_PROVIDER == "yfinance"
)

KOTAK_NEO_ENABLED = (
    DATA_PROVIDER == "kotak_neo"
)


# Broker credentials must be configured server-side.
# Do not commit these values to GitHub.

KOTAK_API_KEY = os.getenv("KOTAK_API_KEY", "")

KOTAK_API_SECRET = os.getenv("KOTAK_API_SECRET", "")

KOTAK_CONSUMER_KEY = os.getenv(
    "KOTAK_CONSUMER_KEY",
    "",
)

KOTAK_ACCESS_TOKEN = os.getenv(
    "KOTAK_ACCESS_TOKEN",
    "",
)


# ============================================================
# VALIDATION
# ============================================================

def validate_configuration() -> dict:
    """
    Check essential application configuration.

    Returns a dictionary of validation results.
    Does not expose secret values.
    """

    checks = {
        "application_name": bool(APP_NAME),
        "navigation_configured": bool(NAVIGATION),
        "default_universe_configured": bool(DEFAULT_UNIVERSE),
        "database_directory_exists": DATA_DIR.exists(),
        "supported_periods_configured": bool(
            SUPPORTED_PERIODS
        ),
        "valid_market_timezone": (
            MARKET_TIMEZONE == "Asia/Kolkata"
        ),
        "broker_order_placement_disabled": (
            ALLOW_BROKER_ORDER_PLACEMENT is False
        ),
    }

    return {
        "valid": all(checks.values()),
        "checks": checks,
        "provider": DATA_PROVIDER,
        "version": APP_VERSION,
    }


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            validate_configuration(),
            indent=4,
        )
    )
