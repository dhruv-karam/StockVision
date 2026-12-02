# market_data.py — Part 1 of 2

"""
STOCKVISION AI — Market Data Layer

Responsibilities:
- Retrieve historical OHLCV data.
- Normalize NSE ticker symbols.
- Retrieve company profile information.
- Retrieve basic market quotes.
- Track provider and observation freshness.

Primary public data adapter: yfinance.

Important:
Yahoo Finance is an unofficial data source. It may be delayed,
incomplete, rate-limited or unavailable. This module never
generates replacement prices when provider data is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import logging
import math
import re

import pandas as pd
import streamlit as st
import yfinance as yf

from config import (
    DATA_PROVIDER,
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    MARKET_DATA_CACHE_TTL,
    FUNDAMENTALS_CACHE_TTL,
)


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("stockvision.market_data")

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
    )
    logger.addHandler(handler)

logger.setLevel(logging.INFO)


# ============================================================
# DATA STATUS
# ============================================================

@dataclass
class DataStatus:
    """
    Describes the status of a market-data response.
    """

    provider: str
    status: str
    latest_timestamp: str | None = None
    observation_count: int = 0
    message: str = ""


# Latest status information is kept in process memory.
# This is diagnostic metadata, not a permanent audit log.

_STATUS: dict[str, DataStatus] = {}


def _record_status(
    symbol: str,
    status: str,
    latest_timestamp: str | None = None,
    observation_count: int = 0,
    message: str = "",
) -> DataStatus:

    result = DataStatus(
        provider=DATA_PROVIDER,
        status=status,
        latest_timestamp=latest_timestamp,
        observation_count=observation_count,
        message=message,
    )

    _STATUS[symbol] = result
    return result


def status_for(
    symbol: str,
    frame: pd.DataFrame | None = None,
) -> DataStatus:
    """
    Return diagnostic status for a symbol.

    When a DataFrame is provided, its latest index is used
    to describe the returned observation timestamp.
    """

    normalized = normalize_symbol(symbol)

    if frame is not None and not frame.empty:
        latest = frame.index.max()

        return DataStatus(
            provider=DATA_PROVIDER,
            status="Data returned",
            latest_timestamp=str(latest),
            observation_count=len(frame),
            message="Historical observations received.",
        )

    return _STATUS.get(
        normalized,
        DataStatus(
            provider=DATA_PROVIDER,
            status="Not checked",
            message="No provider request has been recorded.",
        ),
    )


# ============================================================
# SYMBOL NORMALIZATION
# ============================================================

def normalize_symbol(symbol: str | None) -> str:
    """
    Normalize common Indian equity ticker input.

    Examples:
        RELIANCE       -> RELIANCE.NS
        reliance.ns    -> RELIANCE.NS
        TCS            -> TCS.NS
        ^NSEI          -> ^NSEI
        RELIANCE.BO    -> RELIANCE.BO

    Existing Yahoo suffixes are retained.
    """

    if symbol is None:
        raise ValueError("A stock symbol is required.")

    value = str(symbol).strip().upper()

    if not value:
        raise ValueError("A stock symbol cannot be empty.")

    value = value.replace(" ", "")

    if not re.fullmatch(r"[\^A-Z0-9._=-]+", value):
        raise ValueError(
            f"Invalid characters in symbol: {symbol}"
        )

    if value.startswith("^"):
        return value

    if value.endswith((".NS", ".BO")):
        return value

    if "=" in value:
        return value

    return f"{value}.NS"


# ============================================================
# PROVIDER RESPONSE NORMALIZATION
# ============================================================

def _clean_ohlcv(frame: pd.DataFrame | None) -> pd.DataFrame:
    """
    Convert a provider OHLCV response into a consistent
    DataFrame with Open, High, Low, Close and Volume columns.
    """

    columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    if frame is None or not isinstance(frame, pd.DataFrame):
        return pd.DataFrame(columns=columns)

    if frame.empty:
        return pd.DataFrame(columns=columns)

    data = frame.copy()

    # yfinance may return MultiIndex columns for some
    # download configurations.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            col[0] if isinstance(col, tuple) else col
            for col in data.columns
        ]

    # Standardize provider column names.
    data.columns = [
        str(col).strip().title()
        for col in data.columns
    ]

    # Some provider responses include adjusted close.
    # The app uses the provider's Close field consistently.
    # It does not silently replace Close with adjusted close.
    missing = [
        col for col in columns
        if col not in data.columns
    ]

    if missing:
        return pd.DataFrame(columns=columns)

    data = data[columns].copy()

    for col in columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    data = data[
        (data["Open"] > 0)
        & (data["High"] > 0)
        & (data["Low"] > 0)
        & (data["Close"] > 0)
    ]

    data = data[
        (data["High"] >= data["Low"])
        & (data["High"] >= data["Open"])
        & (data["High"] >= data["Close"])
        & (data["Low"] <= data["Open"])
        & (data["Low"] <= data["Close"])
    ]

    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)

    try:
        data.index = pd.to_datetime(data.index)

        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_localize(None)

    except Exception:
        logger.exception("Unable to normalize history index.")
        return pd.DataFrame(columns=columns)

    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    return data


# ============================================================
# HISTORICAL PRICE DATA
# ============================================================

@st.cache_data(
    ttl=MARKET_DATA_CACHE_TTL,
    show_spinner=False,
)
def _history_cached(
    symbol: str,
    period: str,
    interval: str,
) -> pd.DataFrame:
    """
    Cached provider request.

    Cached data is a convenience, not a guarantee that
    the observations are current or real-time.
    """

    ticker = yf.Ticker(symbol)

    frame = ticker.history(
        period=period,
        interval=interval,
        auto_adjust=False,
        actions=False,
        repair=False,
    )

    return _clean_ohlcv(frame)


def history(
    symbol: str,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
) -> pd.DataFrame:
    """
    Retrieve historical OHLCV data.

    Returns an empty DataFrame when the provider cannot
    supply valid observations.
    """

    normalized = normalize_symbol(symbol)

    allowed_periods = {
        "1d", "5d", "1mo", "3mo", "6mo",
        "1y", "2y", "5y", "10y", "ytd",
        "max",
    }

    allowed_intervals = {
        "1m", "2m", "5m", "15m", "30m",
        "60m", "90m", "1h", "1d", "5d",
        "1wk", "1mo", "3mo",
    }

    if period not in allowed_periods:
        raise ValueError(f"Unsupported history period: {period}")

    if interval not in allowed_intervals:
        raise ValueError(
            f"Unsupported history interval: {interval}"
        )

    try:
        frame = _history_cached(
            normalized,
            period,
            interval,
        )

        if frame.empty:
            _record_status(
                normalized,
                "No data",
                message="Provider returned no valid OHLCV observations.",
            )
            return frame

        latest = str(frame.index.max())

        _record_status(
            normalized,
            "Data returned",
            latest_timestamp=latest,
            observation_count=len(frame),
            message="Historical observations received.",
        )

        return frame

    except Exception as exc:
        logger.exception(
            "Historical data request failed for %s",
            normalized,
        )

        _record_status(
            normalized,
            "Provider error",
            message=str(exc),
        )

        return pd.DataFrame(
            columns=[
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
            ]
        )# market_data.py — Part 2 of 2


# ============================================================
# COMPANY PROFILE
# ============================================================

@st.cache_data(
    ttl=FUNDAMENTALS_CACHE_TTL,
    show_spinner=False,
)
def _company_info_cached(symbol: str) -> dict:
    """
    Retrieve the provider's company profile.

    Missing fields remain missing. No financial values
    are estimated or filled with synthetic data.
    """

    try:
        ticker = yf.Ticker(symbol)
        info = ticker.get_info()

        if not isinstance(info, dict):
            return {}

        return info

    except Exception:
        logger.exception(
            "Company profile request failed for %s",
            symbol,
        )
        return {}


def company_info(symbol: str) -> dict:
    """
    Public company-profile interface.
    """

    normalized = normalize_symbol(symbol)
    return _company_info_cached(normalized)


# ============================================================
# COMPANY FINANCIAL STATEMENTS
# ============================================================

@st.cache_data(
    ttl=FUNDAMENTALS_CACHE_TTL,
    show_spinner=False,
)
def _statements_cached(symbol: str) -> dict:
    """
    Retrieve income statement, balance sheet and cash flow.

    These are provider-reported statement tables. Their
    availability and accounting conventions can vary.
    """

    result = {
        "income": pd.DataFrame(),
        "balance": pd.DataFrame(),
        "cashflow": pd.DataFrame(),
    }

    try:
        ticker = yf.Ticker(symbol)

        try:
            result["income"] = ticker.financials.copy()
        except Exception:
            logger.exception(
                "Income statement unavailable for %s",
                symbol,
            )

        try:
            result["balance"] = ticker.balance_sheet.copy()
        except Exception:
            logger.exception(
                "Balance sheet unavailable for %s",
                symbol,
            )

        try:
            result["cashflow"] = ticker.cashflow.copy()
        except Exception:
            logger.exception(
                "Cash flow statement unavailable for %s",
                symbol,
            )

    except Exception:
        logger.exception(
            "Financial statement request failed for %s",
            symbol,
        )

    for key, frame in result.items():
        if not isinstance(frame, pd.DataFrame):
            result[key] = pd.DataFrame()

    return result


def statements(symbol: str) -> dict:
    """
    Return available financial statement tables.
    """

    normalized = normalize_symbol(symbol)
    return _statements_cached(normalized)


# ============================================================
# LATEST QUOTE
# ============================================================

def latest_quote(symbol: str) -> dict:
    """
    Retrieve the latest available daily close and its
    change relative to the previous available close.

    This is not represented as a real-time quote.

    Output:
        {
            "available": bool,
            "symbol": str,
            "close": float | None,
            "change": float | None,
            "volume": float | None,
            "timestamp": str | None,
            "provider": str,
        }
    """

    normalized = normalize_symbol(symbol)

    result = {
        "available": False,
        "symbol": normalized,
        "close": None,
        "change": None,
        "volume": None,
        "timestamp": None,
        "provider": DATA_PROVIDER,
    }

    try:
        frame = history(
            normalized,
            period="5d",
            interval="1d",
        )

        if frame.empty:
            return result

        close = float(frame["Close"].iloc[-1])

        if not math.isfinite(close) or close <= 0:
            return result

        change = None

        if len(frame) >= 2:
            previous = float(frame["Close"].iloc[-2])

            if (
                math.isfinite(previous)
                and previous > 0
            ):
                change = close / previous - 1

        volume = float(frame["Volume"].iloc[-1])

        if not math.isfinite(volume):
            volume = None

        result.update({
            "available": True,
            "close": close,
            "change": change,
            "volume": volume,
            "timestamp": str(frame.index[-1]),
        })

        return result

    except Exception:
        logger.exception(
            "Latest quote request failed for %s",
            normalized,
        )
        return result


# ============================================================
# PROVIDER DIAGNOSTICS
# ============================================================

def provider_diagnostics() -> dict:
    """
    Perform a small provider connectivity check.

    This is a connectivity check, not a certification
    of market-data accuracy, completeness or timeliness.
    """

    diagnostic_symbol = "^NSEI"

    result = {
        "provider": DATA_PROVIDER,
        "checked_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "connected": False,
        "symbol_tested": diagnostic_symbol,
        "observations_received": 0,
        "latest_observation": None,
        "message": "",
    }

    try:
        frame = history(
            diagnostic_symbol,
            period="5d",
            interval="1d",
        )

        if frame.empty:
            result["message"] = (
                "The provider returned no valid index observations."
            )
            return result

        result.update({
            "connected": True,
            "observations_received": len(frame),
            "latest_observation": str(frame.index.max()),
            "message": (
                "Historical data was returned. "
                "This does not confirm real-time availability."
            ),
        })

        return result

    except Exception as exc:
        logger.exception("Provider diagnostic failed.")

        result["message"] = str(exc)
        return result


# ============================================================
# DATA QUALITY SUMMARY
# ============================================================

def data_quality_report(
    frame: pd.DataFrame,
) -> dict:
    """
    Summarize basic structural properties of an OHLCV frame.

    This report does not certify the correctness of the
    underlying provider observations.
    """

    if frame is None or frame.empty:
        return {
            "available": False,
            "rows": 0,
            "missing_values": None,
            "duplicate_timestamps": None,
            "date_start": None,
            "date_end": None,
            "message": "No observations available.",
        }

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing_columns = [
        col for col in required
        if col not in frame.columns
    ]

    if missing_columns:
        return {
            "available": False,
            "rows": len(frame),
            "missing_columns": missing_columns,
            "message": "Required OHLCV columns are missing.",
        }

    missing_values = int(
        frame[required].isna().sum().sum()
    )

    duplicate_timestamps = int(
        frame.index.duplicated().sum()
    )

    return {
        "available": True,
        "rows": len(frame),
        "missing_values": missing_values,
        "duplicate_timestamps": duplicate_timestamps,
        "date_start": str(frame.index.min()),
        "date_end": str(frame.index.max()),
        "message": (
            "Structural checks completed. "
            "Provider accuracy is not independently verified."
        ),
    }


# ============================================================
# MODULE SELF-CHECK
# ============================================================

if __name__ == "__main__":

    print("STOCKVISION AI — Market Data Module")
    print("=" * 48)

    test_symbols = [
        "RELIANCE",
        "TCS.NS",
        "^NSEI",
    ]

    for item in test_symbols:
        print(
            f"{item:20s} -> {normalize_symbol(item)}"
        )

    print("\nProvider configuration:")
    print(DATA_PROVIDER)

    print("\nConnectivity diagnostic:")
    print(provider_diagnostics())
