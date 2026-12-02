"""
STOCKVISION AI
Technical Analysis Engine

Provides:
- Moving averages: SMA and EMA
- Momentum indicators: RSI, MACD, ROC
- Volatility indicators: Bollinger Bands, ATR
- Trend indicators: ADX, +DI, -DI
- Volume indicators: OBV, rolling VWAP
- Stochastic oscillator
- Donchian channels
- Candlestick pattern recognition
- Pivot, support and resistance levels
- Breakout and breakdown detection
- Technical signal scoring
- Latest indicator snapshots

All calculations use historical OHLCV data supplied by the
configured market-data provider.

This module does not generate or fabricate market prices.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONSTANTS
# ============================================================

REQUIRED_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

DEFAULT_WINDOWS = {
    "sma_short": 20,
    "sma_medium": 50,
    "sma_long": 200,
    "rsi": 14,
    "atr": 14,
    "adx": 14,
    "bollinger": 20,
    "stochastic": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
}


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and normalize an OHLCV DataFrame.

    Returns a copy containing numeric OHLCV columns.

    Raises:
        TypeError: If input is not a DataFrame.
        ValueError: If required columns are missing.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if frame.empty:
        return pd.DataFrame(
            columns=REQUIRED_COLUMNS,
            index=frame.index,
        )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required OHLCV columns: "
            + ", ".join(missing)
        )

    data = frame.copy()

    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    data = data.dropna(
        subset=["High", "Low", "Close"],
    )

    data = data[
        (data["High"] >= data["Low"])
        & (data["Close"] > 0)
        & (data["High"] > 0)
        & (data["Low"] > 0)
    ]

    data = data.sort_index()

    return data


def _series(
    frame: pd.DataFrame,
    name: str,
) -> pd.Series:
    """
    Retrieve a numeric OHLCV series.
    """

    if name not in frame.columns:
        raise ValueError(
            f"Required OHLCV field missing: {name}"
        )

    return pd.to_numeric(
        frame[name],
        errors="coerce",
    )


def _safe_float(value: Any) -> float:
    """
    Convert a value to float safely.
    """

    try:
        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


# ============================================================
# MOVING AVERAGES
# ============================================================

def sma(
    close: pd.Series,
    window: int,
) -> pd.Series:
    """
    Simple Moving Average.
    """

    if window <= 0:
        raise ValueError(
            "Moving-average window must be positive."
        )

    return close.rolling(
        window=window,
        min_periods=window,
    ).mean()


def ema(
    close: pd.Series,
    window: int,
) -> pd.Series:
    """
    Exponential Moving Average.
    """

    if window <= 0:
        raise ValueError(
            "Moving-average window must be positive."
        )

    return close.ewm(
        span=window,
        adjust=False,
        min_periods=window,
    ).mean()


def weighted_moving_average(
    close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """
    Linear Weighted Moving Average.
    """

    if window <= 0:
        raise ValueError(
            "Window must be positive."
        )

    weights = np.arange(
        1,
        window + 1,
        dtype=float,
    )

    weight_sum = weights.sum()

    return close.rolling(
        window,
        min_periods=window,
    ).apply(
        lambda values: np.dot(
            values,
            weights,
        ) / weight_sum,
        raw=True,
    )


def moving_average_state(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """
    Describe the latest moving-average structure.
    """

    if frame.empty:
        return {
            "state": "Unavailable",
            "above_sma_20": None,
            "above_sma_50": None,
            "above_sma_200": None,
        }

    data = enrich(frame)
    last = data.iloc[-1]

    close = _safe_float(last.get("Close"))

    comparisons = {}

    for period in (20, 50, 200):
        average = _safe_float(
            last.get(f"SMA_{period}")
        )

        comparisons[f"above_sma_{period}"] = (
            close > average
            if np.isfinite(close)
            and np.isfinite(average)
            else None
        )

    valid = [
        value
        for value in comparisons.values()
        if value is not None
    ]

    if not valid:
        state = "Insufficient history"
    elif all(valid):
        state = "Bullish alignment"
    elif not any(valid):
        state = "Bearish alignment"
    else:
        state = "Mixed alignment"

    return {
        "state": state,
        **comparisons,
    }


# ============================================================
# RELATIVE STRENGTH INDEX
# ============================================================

def rsi(
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Wilder-style Relative Strength Index.

    RSI interpretation:
        Above 70: traditionally considered overbought.
        Below 30: traditionally considered oversold.

    These are reference levels, not trading guarantees.
    """

    if window <= 0:
        raise ValueError(
            "RSI window must be positive."
        )

    delta = close.diff()

    gains = delta.clip(
        lower=0,
    )

    losses = -delta.clip(
        upper=0,
    )

    average_gain = gains.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    relative_strength = (
        average_gain
        / average_loss.replace(0, np.nan)
    )

    result = (
        100
        - 100 / (1 + relative_strength)
    )

    result = result.mask(
        (average_loss == 0)
        & (average_gain > 0),
        100,
    )

    result = result.mask(
        (average_gain == 0)
        & (average_loss > 0),
        0,
    )

    result = result.mask(
        (average_gain == 0)
        & (average_loss == 0),
        50,
    )

    return result.clip(
        lower=0,
        upper=100,
    )


def rsi_interpretation(
    value: float,
) -> str:
    """
    Interpret a numerical RSI value.
    """

    if not np.isfinite(value):
        return "Unavailable"

    if value >= 70:
        return "Potentially overbought"

    if value <= 30:
        return "Potentially oversold"

    if value >= 55:
        return "Positive momentum"

    if value <= 45:
        return "Negative momentum"

    return "Neutral momentum"


# ============================================================
# MACD
# ============================================================

def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence.

    Returns:
        MACD line
        Signal line
        Histogram
    """

    if fast <= 0 or slow <= 0 or signal <= 0:
        raise ValueError(
            "MACD periods must be positive."
        )

    if fast >= slow:
        raise ValueError(
            "MACD fast period must be smaller than slow period."
        )

    fast_ema = ema(
        close,
        fast,
    )

    slow_ema = ema(
        close,
        slow,
    )

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=signal,
        adjust=False,
        min_periods=signal,
    ).mean()

    histogram = (
        macd_line - signal_line
    )

    return (
        macd_line,
        signal_line,
        histogram,
    )


def macd_interpretation(
    macd_value: float,
    signal_value: float,
    histogram_value: float,
) -> str:
    """
    Interpret current MACD configuration.
    """

    if not all(
        np.isfinite(value)
        for value in (
            macd_value,
            signal_value,
            histogram_value,
        )
    ):
        return "Unavailable"

    if (
        macd_value > signal_value
        and histogram_value > 0
    ):
        return "Positive MACD momentum"

    if (
        macd_value < signal_value
        and histogram_value < 0
    ):
        return "Negative MACD momentum"

    return "MACD momentum mixed"


# ============================================================
# BOLLINGER BANDS
# ============================================================

def bollinger(
    close: pd.Series,
    window: int = 20,
    deviations: float = 2.0,
) -> tuple[
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """
    Bollinger Bands.

    Returns:
        Upper band
        Middle band
        Lower band
    """

    if window <= 0:
        raise ValueError(
            "Bollinger window must be positive."
        )

    middle = sma(
        close,
        window,
    )

    standard_deviation = close.rolling(
        window,
        min_periods=window,
    ).std()

    upper = (
        middle
        + deviations * standard_deviation
    )

    lower = (
        middle
        - deviations * standard_deviation
    )

    return upper, middle, lower


def bollinger_width(
    upper: pd.Series,
    middle: pd.Series,
    lower: pd.Series,
) -> pd.Series:
    """
    Bollinger Band width as a percentage of middle band.
    """

    return (
        (upper - lower)
        / middle.replace(0, np.nan)
    ) * 100


# ============================================================
# TRUE RANGE AND ATR
# ============================================================

def true_range(
    frame: pd.DataFrame,
) -> pd.Series:
    """
    Calculate True Range.
    """

    high = _series(
        frame,
        "High",
    )

    low = _series(
        frame,
        "Low",
    )

    close = _series(
        frame,
        "Close",
    )

    previous_close = close.shift(1)

    ranges = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    )

    return ranges.max(
        axis=1,
    )


def atr(
    frame: pd.DataFrame,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range using a rolling mean.
    """

    if window <= 0:
        raise ValueError(
            "ATR window must be positive."
        )

    return true_range(
        frame
    ).rolling(
        window,
        min_periods=window,
    ).mean()


def atr_percentage(
    frame: pd.DataFrame,
    window: int = 14,
) -> pd.Series:
    """
    ATR expressed as a percentage of closing price.
    """

    average_true_range = atr(
        frame,
        window,
    )

    close = _series(
        frame,
        "Close",
    )

    return (
        average_true_range
        / close.replace(0, np.nan)
    ) * 100


# ============================================================
# VWAP
# ============================================================

def rolling_vwap(
    frame: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """
    Rolling volume-weighted average price.

    This is a rolling historical VWAP proxy.
    It is not a session-reset intraday VWAP.
    """

    high = _series(frame, "High")
    low = _series(frame, "Low")
    close = _series(frame, "Close")
    volume = _series(frame, "Volume")

    typical_price = (
        high + low + close
    ) / 3

    denominator = volume.rolling(
        window,
        min_periods=window,
    ).sum().replace(
        0,
        np.nan,
    )

    numerator = (
        typical_price * volume
    ).rolling(
        window,
        min_periods=window,
    ).sum()

    return numerator / denominator


def session_vwap(
    frame: pd.DataFrame,
) -> pd.Series:
    """
    Session VWAP when the input is intraday data.

    Session boundaries are derived from the index date.
    For daily data this naturally behaves as a one-row
    session and is not useful as a daily trend indicator.
    """

    high = _series(frame, "High")
    low = _series(frame, "Low")
    close = _series(frame, "Close")
    volume = _series(frame, "Volume")

    typical_price = (
        high + low + close
    ) / 3

    date_key = pd.Index(
        pd.to_datetime(
            frame.index
        ).date
    )

    temporary = pd.DataFrame(
        {
            "weighted_price": (
                typical_price * volume
            ),
            "volume": volume,
        },
        index=frame.index,
    )

    cumulative_price = (
        temporary["weighted_price"]
        .groupby(date_key)
        .cumsum()
    )

    cumulative_volume = (
        temporary["volume"]
        .groupby(date_key)
        .cumsum()
    )

    return (
        cumulative_price
        / cumulative_volume.replace(0, np.nan)
    )


# ============================================================
# VOLUME INDICATORS
# ============================================================

def obv(
    frame: pd.DataFrame,
) -> pd.Series:
    """
    On Balance Volume.
    """

    close = _series(
        frame,
        "Close",
    )

    volume = _series(
        frame,
        "Volume",
    )

    direction = np.sign(
        close.diff()
    ).fillna(0)

    return (
        direction * volume
    ).cumsum()


def volume_sma(
    frame: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """
    Average traded volume.
    """

    volume = _series(
        frame,
        "Volume",
    )

    return volume.rolling(
        window,
        min_periods=window,
    ).mean()


def volume_ratio(
    frame: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """
    Current volume divided by average volume.
    """

    volume = _series(
        frame,
        "Volume",
    )

    average_volume = volume_sma(
        frame,
        window,
    )

    return (
        volume
        / average_volume.replace(0, np.nan)
    )


# ============================================================
# STOCHASTIC OSCILLATOR
# ============================================================

def stochastic(
    frame: pd.DataFrame,
    window: int = 14,
    smooth: int = 3,
) -> tuple[
    pd.Series,
    pd.Series,
]:
    """
    Stochastic %K and %D.
    """

    lowest_low = _series(
        frame,
        "Low",
    ).rolling(
        window,
        min_periods=window,
    ).min()

    highest_high = _series(
        frame,
        "High",
    ).rolling(
        window,
        min_periods=window,
    ).max()

    close = _series(
        frame,
        "Close",
    )

    denominator = (
        highest_high - lowest_low
    ).replace(
        0,
        np.nan,
    )

    percent_k = (
        100
        * (close - lowest_low)
        / denominator
    )

    percent_d = percent_k.rolling(
        smooth,
        min_periods=smooth,
    ).mean()

    return (
        percent_k,
        percent_d,
    )


# ============================================================
# ADX AND DIRECTIONAL MOVEMENT
# ============================================================

def adx(
    frame: pd.DataFrame,
    window: int = 14,
) -> tuple[
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """
    Average Directional Index.

    Returns:
        ADX
        Positive Directional Indicator
        Negative Directional Indicator
    """

    high = _series(
        frame,
        "High",
    )

    low = _series(
        frame,
        "Low",
    )

    upward_move = high.diff()

    downward_move = -low.diff()

    positive_dm = upward_move.where(
        (upward_move > downward_move)
        & (upward_move > 0),
        0.0,
    )

    negative_dm = downward_move.where(
        (downward_move > upward_move)
        & (downward_move > 0),
        0.0,
    )

    tr = true_range(
        frame
    )

    smoothed_tr = tr.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    positive_smoothed = positive_dm.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    negative_smoothed = negative_dm.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    positive_di = (
        100
        * positive_smoothed
        / smoothed_tr.replace(0, np.nan)
    )

    negative_di = (
        100
        * negative_smoothed
        / smoothed_tr.replace(0, np.nan)
    )

    denominator = (
        positive_di + negative_di
    ).replace(
        0,
        np.nan,
    )

    dx = (
        100
        * (positive_di - negative_di).abs()
        / denominator
    )

    adx_value = dx.ewm(
        alpha=1 / window,
        adjust=False,
        min_periods=window,
    ).mean()

    return (
        adx_value,
        positive_di,
        negative_di,
    )


# ============================================================
# DONCHIAN CHANNELS
# ============================================================

def donchian_channels(
    frame: pd.DataFrame,
    window: int = 20,
) -> tuple[
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """
    Donchian upper, middle and lower channels.
    """

    high = _series(
        frame,
        "High",
    )

    low = _series(
        frame,
        "Low",
    )

    upper = high.rolling(
        window,
        min_periods=window,
    ).max()

    lower = low.rolling(
        window,
        min_periods=window,
    ).min()

    middle = (
        upper + lower
    ) / 2

    return (
        upper,
        middle,
        lower,
    )


# ============================================================
# RATE OF CHANGE
# ============================================================

def rate_of_change(
    close: pd.Series,
    window: int = 10,
) -> pd.Series:
    """
    Percentage rate of change.
    """

    previous = close.shift(
        window,
    ).replace(
        0,
        np.nan,
    )

    return (
        close / previous - 1
    ) * 100


# ============================================================
# COMPLETE INDICATOR ENRICHMENT
# ============================================================

def enrich(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add technical indicators to an OHLCV DataFrame.

    The original OHLCV fields remain unchanged.

    The returned DataFrame includes:
        SMA_20
        SMA_50
        SMA_100
        SMA_200
        EMA_9
        EMA_21
        EMA_50
        WMA_20
        RSI_14
        MACD
        MACD_SIGNAL
        MACD_HIST
        BB_UPPER
        BB_MIDDLE
        BB_LOWER
        BB_WIDTH
        ATR_14
        ATR_PERCENT
        VWAP_20
        OBV
        VOLUME_SMA_20
        VOLUME_RATIO
        STOCH_K
        STOCH_D
        ADX_14
        PLUS_DI
        MINUS_DI
        DONCHIAN_UPPER
        DONCHIAN_MIDDLE
        DONCHIAN_LOWER
        ROC_10
        DAILY_RETURN
        RETURN_5D
        RETURN_21D
        RETURN_63D
        VOLATILITY_20D
    """

    if frame is None:
        raise TypeError(
            "Input frame cannot be None."
        )

    if frame.empty:
        return frame.copy()

    data = validate_ohlcv(
        frame
    )

    if data.empty:
        return data

    close = _series(
        data,
        "Close",
    )

    # Moving averages
    data["SMA_20"] = sma(
        close,
        20,
    )

    data["SMA_50"] = sma(
        close,
        50,
    )

    data["SMA_100"] = sma(
        close,
        100,
    )

    data["SMA_200"] = sma(
        close,
        200,
    )

    data["EMA_9"] = ema(
        close,
        9,
    )

    data["EMA_21"] = ema(
        close,
        21,
    )

    data["EMA_50"] = ema(
        close,
        50,
    )

    data["WMA_20"] = weighted_moving_average(
        close,
        20,
    )

    # RSI
    data["RSI_14"] = rsi(
        close,
        14,
    )

    # MACD
    (
        data["MACD"],
        data["MACD_SIGNAL"],
        data["MACD_HIST"],
    ) = macd(
        close,
    )

    # Bollinger Bands
    (
        data["BB_UPPER"],
        data["BB_MIDDLE"],
        data["BB_LOWER"],
    ) = bollinger(
        close,
    )

    data["BB_WIDTH"] = bollinger_width(
        data["BB_UPPER"],
        data["BB_MIDDLE"],
        data["BB_LOWER"],
    )

    # Volatility
    data["ATR_14"] = atr(
        data,
        14,
    )

    data["ATR_PERCENT"] = atr_percentage(
        data,
        14,
    )

    # Volume
    data["VWAP_20"] = rolling_vwap(
        data,
        20,
    )

    data["OBV"] = obv(
        data,
    )

    data["VOLUME_SMA_20"] = volume_sma(
        data,
        20,
    )

    data["VOLUME_RATIO"] = volume_ratio(
        data,
        20,
    )

    # Stochastic
    (
        data["STOCH_K"],
        data["STOCH_D"],
    ) = stochastic(
        data,
    )

    # Trend strength
    (
        data["ADX_14"],
        data["PLUS_DI"],
        data["MINUS_DI"],
    ) = adx(
        data,
    )

    # Donchian channels
    (
        data["DONCHIAN_UPPER"],
        data["DONCHIAN_MIDDLE"],
        data["DONCHIAN_LOWER"],
    ) = donchian_channels(
        data,
    )

    # Momentum
    data["ROC_10"] = rate_of_change(
        close,
        10,
    )

    data["DAILY_RETURN"] = close.pct_change()

    data["RETURN_5D"] = close.pct_change(
        5,
    )

    data["RETURN_21D"] = close.pct_change(
        21,
    )

    data["RETURN_63D"] = close.pct_change(
        63,
    )

    data["VOLATILITY_20D"] = (
        data["DAILY_RETURN"]
        .rolling(
            20,
            min_periods=20,
        )
        .std()
        * np.sqrt(252)
    )

    return data.replace(
        [np.inf, -np.inf],
        np.nan,
    )


# ============================================================
# SUPPORT AND RESISTANCE
# ============================================================

def pivot_levels(
    frame: pd.DataFrame,
    lookback: int = 20,
) -> dict[str, float]:
    """
    Calculate simple rolling support, resistance,
    and the latest standard pivot point.
    """

    if frame is None or frame.empty:
        return {}

    if lookback <= 0:
        raise ValueError(
            "Lookback must be positive."
        )

    data = validate_ohlcv(
        frame
    ).tail(
        lookback
    )

    if data.empty:
        return {}

    latest = data.iloc[-1]

    support = _safe_float(
        data["Low"].min()
    )

    resistance = _safe_float(
        data["High"].max()
    )

    pivot = (
        _safe_float(latest["High"])
        + _safe_float(latest["Low"])
        + _safe_float(latest["Close"])
    ) / 3

    return {
        "support": support,
        "resistance": resistance,
        "pivot": pivot,
    }


def classic_pivots(
    frame: pd.DataFrame,
) -> dict[str, float]:
    """
    Classic pivot, support and resistance levels.

    Uses the last available candle's high, low and close.
    """

    if frame is None or frame.empty:
        return {}

    data = validate_ohlcv(
        frame
    )

    last = data.iloc[-1]

    high = float(last["High"])
    low = float(last["Low"])
    close = float(last["Close"])

    pivot = (
        high + low + close
    ) / 3

    r1 = (
        2 * pivot - low
    )

    s1 = (
        2 * pivot - high
    )

    r2 = (
        pivot + high - low
    )

    s2 = (
        pivot - high + low
    )

    r3 = (
        high + 2 * (pivot - low)
    )

    s3 = (
        low - 2 * (high - pivot)
    )

    return {
        "pivot": pivot,
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "s1": s1,
        "s2": s2,
        "s3": s3,
    }


def swing_levels(
    frame: pd.DataFrame,
    left: int = 3,
    right: int = 3,
) -> tuple[
    pd.Series,
    pd.Series,
]:
    """
    Detect local swing highs and swing lows.

    A swing point is only confirmed after the specified
    number of right-side candles have occurred.
    """

    if frame is None or frame.empty:
        empty = pd.Series(
            dtype=float
        )

        return empty, empty

    if left < 1 or right < 1:
        raise ValueError(
            "Swing windows must be at least 1."
        )

    high = _series(
        frame,
        "High",
    )

    low = _series(
        frame,
        "Low",
    )

    total_window = (
        left + right + 1
    )

    rolling_high = high.rolling(
        total_window,
        center=True,
    ).max()

    rolling_low = low.rolling(
        total_window,
        center=True,
    ).min()

    swing_high = high[
        high == rolling_high
    ].dropna()

    swing_low = low[
        low == rolling_low
    ].dropna()

    return (
        swing_high,
        swing_low,
    )


# ============================================================
# CANDLESTICK PATTERN RECOGNITION
# ============================================================

def candle_patterns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Recognize selected candlestick patterns.

    Adds a PATTERN column to the returned DataFrame.

    Patterns:
        Bullish engulfing
        Bearish engulfing
        Hammer
        Shooting star
        Doji
        Bullish harami
        Bearish harami
        Piercing line
        Dark cloud cover
        Inside bar
        Bullish marubozu
        Bearish marubozu
    """

    if frame is None:
        raise TypeError(
            "Input frame cannot be None."
        )

    data = validate_ohlcv(
        frame
    )

    if data.empty:
        data["PATTERN"] = pd.Series(
            dtype="object",
        )

        return data

    opening = _series(
        data,
        "Open",
    )

    high = _series(
        data,
        "High",
    )

    low = _series(
        data,
        "Low",
    )

    close = _series(
        data,
        "Close",
    )

    body = (
        close - opening
    ).abs()

    candle_range = (
        high - low
    ).replace(
        0,
        np.nan,
    )

    upper_shadow = (
        high
        - pd.concat(
            [opening, close],
            axis=1,
        ).max(axis=1)
    )

    lower_shadow = (
        pd.concat(
            [opening, close],
            axis=1,
        ).min(axis=1)
        - low
    )

    body_ratio = (
        body / candle_range
    )

    previous_open = opening.shift(1)
    previous_close = close.shift(1)

    previous_high = high.shift(1)
    previous_low = low.shift(1)

    bullish = close > opening
    bearish = close < opening

    previous_bullish = (
        previous_close > previous_open
    )

    previous_bearish = (
        previous_close < previous_open
    )

    # Individual candle patterns
    doji = (
        body_ratio <= 0.10
    )

    hammer = (
        (lower_shadow >= 2 * body)
        & (upper_shadow <= body)
        & (body_ratio <= 0.35)
    )

    shooting_star = (
        (upper_shadow >= 2 * body)
        & (lower_shadow <= body)
        & (body_ratio <= 0.35)
    )

    bullish_marubozu = (
        bullish
        & (body_ratio >= 0.90)
        & (upper_shadow <= candle_range * 0.05)
        & (lower_shadow <= candle_range * 0.05)
    )

    bearish_marubozu = (
        bearish
        & (body_ratio >= 0.90)
        & (upper_shadow <= candle_range * 0.05)
        & (lower_shadow <= candle_range * 0.05)
    )

    # Two-candle patterns
    bullish_engulfing = (
        bullish
        & previous_bearish
        & (opening <= previous_close)
        & (close >= previous_open)
    )

    bearish_engulfing = (
        bearish
        & previous_bullish
        & (opening >= previous_close)
        & (close <= previous_open)
    )

    bullish_harami = (
        bullish
        & previous_bearish
        & (opening > previous_close)
        & (close < previous_open)
    )

    bearish_harami = (
        bearish
        & previous_bullish
        & (opening < previous_close)
        & (close > previous_open)
    )

    midpoint_previous = (
        previous_open + previous_close
    ) / 2

    piercing_line = (
        bullish
        & previous_bearish
        & (opening < previous_low)
        & (close > midpoint_previous)
        & (close < previous_open)
    )

    dark_cloud_cover = (
        bearish
        & previous_bullish
        & (opening > previous_high)
        & (close < midpoint_previous)
        & (close > previous_open)
    )

    inside_bar = (
        (high < previous_high)
        & (low > previous_low)
    )

    data["PATTERN"] = "None"

    # Assign weaker/simpler patterns first.
    data.loc[
        doji,
        "PATTERN",
    ] = "Doji"

    data.loc[
        hammer,
        "PATTERN",
    ] = "Hammer"

    data.loc[
        shooting_star,
        "PATTERN",
    ] = "Shooting star"

    data.loc[
        inside_bar,
        "PATTERN",
    ] = "Inside bar"

    data.loc[
        bullish_marubozu,
        "PATTERN",
    ] = "Bullish marubozu"

    data.loc[
        bearish_marubozu,
        "PATTERN",
    ] = "Bearish marubozu"

    data.loc[
        bullish_harami,
        "PATTERN",
    ] = "Bullish harami"

    data.loc[
        bearish_harami,
        "PATTERN",
    ] = "Bearish harami"

    data.loc[
        piercing_line,
        "PATTERN",
    ] = "Piercing line"

    data.loc[
        dark_cloud_cover,
        "PATTERN",
    ] = "Dark cloud cover"

    # Engulfing patterns take precedence over simpler patterns.
    data.loc[
        bullish_engulfing,
        "PATTERN",
    ] = "Bullish engulfing"

    data.loc[
        bearish_engulfing,
        "PATTERN",
    ] = "Bearish engulfing"

    return data


# ============================================================
# BREAKOUT AND BREAKDOWN DETECTION
# ============================================================

def breakout_state(
    frame: pd.DataFrame,
    window: int = 20,
) -> dict[str, Any]:
    """
    Detect a close beyond the preceding range.

    The current candle is excluded from the reference
    high and low calculations.
    """

    if frame is None or frame.empty:
        return {
            "state": "Insufficient history",
        }

    if window <= 0:
        raise ValueError(
            "Breakout window must be positive."
        )

    data = validate_ohlcv(
        frame
    )

    if len(data) < window + 2:
        return {
            "state": "Insufficient history",
        }

    close = float(
        data["Close"].iloc[-1]
    )

    prior = data.iloc[
        -(window + 1):-1
    ]

    prior_high = float(
        prior["High"].max()
    )

    prior_low = float(
        prior["Low"].min()
    )

    average_volume = float(
        prior["Volume"].mean()
    )

    current_volume = float(
        data["Volume"].iloc[-1]
    )

    if close > prior_high:
        state = "Upside breakout"

    elif close < prior_low:
        state = "Downside breakdown"

    else:
        state = "Inside range"

    volume_multiple = (
        current_volume / average_volume
        if average_volume > 0
        else np.nan
    )

    return {
        "state": state,
        "close": close,
        "prior_high": prior_high,
        "prior_low": prior_low,
        "volume_ratio": volume_multiple,
        "window": window,
    }


# ============================================================
# TREND CLASSIFICATION
# ============================================================

def trend_classification(
    enriched: pd.DataFrame,
) -> dict[str, Any]:
    """
    Classify the latest trend using moving averages
    and directional movement.
    """

    if enriched is None or enriched.empty:
        return {
            "trend": "Unavailable",
            "details": [],
        }

    latest = enriched.iloc[-1]

    close = _safe_float(
        latest.get("Close")
    )

    sma_20 = _safe_float(
        latest.get("SMA_20")
    )

    sma_50 = _safe_float(
        latest.get("SMA_50")
    )

    sma_200 = _safe_float(
        latest.get("SMA_200")
    )

    adx_value = _safe_float(
        latest.get("ADX_14")
    )

    positive_di = _safe_float(
        latest.get("PLUS_DI")
    )

    negative_di = _safe_float(
        latest.get("MINUS_DI")
    )

    bullish_checks = [
        np.isfinite(close)
        and np.isfinite(sma_20)
        and close > sma_20,

        np.isfinite(sma_20)
        and np.isfinite(sma_50)
        and sma_20 > sma_50,

        np.isfinite(sma_50)
        and np.isfinite(sma_200)
        and sma_50 > sma_200,

        np.isfinite(positive_di)
        and np.isfinite(negative_di)
        and positive_di > negative_di,
    ]

    score = sum(
        bool(value)
        for value in bullish_checks
    )

    if score >= 3:
        trend = "Bullish"

    elif score <= 1:
        trend = "Bearish"

    else:
        trend = "Mixed"

    if not np.isfinite(adx_value):
        strength = "Unavailable"

    elif adx_value >= 25:
        strength = "Stronger trend"

    else:
        strength = "Weak or developing trend"

    return {
        "trend": trend,
        "trend_score": score,
        "max_score": len(bullish_checks),
        "trend_strength": strength,
        "adx": adx_value,
        "positive_di": positive_di,
        "negative_di": negative_di,
    }


# ============================================================
# TECHNICAL SIGNAL SUMMARY
# ============================================================

def signal_summary(
    enriched: pd.DataFrame,
) -> dict[str, Any]:
    """
    Build a transparent technical signal summary.

    This score is an indicator checklist, not a prediction
    of future share-price performance.
    """

    if enriched is None or enriched.empty:
        return {
            "bias": "Unavailable",
            "score": np.nan,
            "max_score": 0,
            "reasons": [],
        }

    latest = enriched.iloc[-1]

    close = _safe_float(
        latest.get("Close")
    )

    sma_50 = _safe_float(
        latest.get("SMA_50")
    )

    sma_200 = _safe_float(
        latest.get("SMA_200")
    )

    macd_value = _safe_float(
        latest.get("MACD")
    )

    macd_signal_value = _safe_float(
        latest.get("MACD_SIGNAL")
    )

    rsi_value = _safe_float(
        latest.get("RSI_14")
    )

    adx_value = _safe_float(
        latest.get("ADX_14")
    )

    checks = {
        "Close above SMA50": (
            np.isfinite(close)
            and np.isfinite(sma_50)
            and close > sma_50
        ),

        "SMA50 above SMA200": (
            np.isfinite(sma_50)
            and np.isfinite(sma_200)
            and sma_50 > sma_200
        ),

        "MACD above signal": (
            np.isfinite(macd_value)
            and np.isfinite(macd_signal_value)
            and macd_value > macd_signal_value
        ),

        "RSI above 50": (
            np.isfinite(rsi_value)
            and rsi_value > 50
        ),

        "ADX above 20": (
            np.isfinite(adx_value)
            and adx_value > 20
        ),
    }

    score = sum(
        bool(value)
        for value in checks.values()
    )

    maximum_score = len(checks)

    if score >= 4:
        bias = "Constructive"

    elif score >= 2:
        bias = "Mixed"

    else:
        bias = "Weak"

    reasons = [
        (
            f"{'✓' if value else '–'} {name}"
        )
        for name, value in checks.items()
    ]

    return {
        "bias": bias,
        "score": score,
        "max_score": maximum_score,
        "reasons": reasons,
        "checks": checks,
    }


# ============================================================
# INDICATOR SNAPSHOT
# ============================================================

def indicator_snapshot(
    enriched: pd.DataFrame,
) -> dict[str, float]:
    """
    Return the latest available indicator values.

    Missing values are omitted.
    """

    if enriched is None or enriched.empty:
        return {}

    latest = enriched.iloc[-1]

    keys = [
        "Close",
        "SMA_20",
        "SMA_50",
        "SMA_200",
        "EMA_9",
        "EMA_21",
        "EMA_50",
        "RSI_14",
        "MACD",
        "MACD_SIGNAL",
        "MACD_HIST",
        "BB_UPPER",
        "BB_MIDDLE",
        "BB_LOWER",
        "BB_WIDTH",
        "ATR_14",
        "ATR_PERCENT",
        "VWAP_20",
        "OBV",
        "VOLUME_RATIO",
        "STOCH_K",
        "STOCH_D",
        "ADX_14",
        "PLUS_DI",
        "MINUS_DI",
        "ROC_10",
        "VOLATILITY_20D",
    ]

    result = {}

    for key in keys:

        if key not in latest.index:
            continue

        value = _safe_float(
            latest[key]
        )

        if np.isfinite(value):
            result[key] = value

    return result


# ============================================================
# INDICATOR INTERPRETATION
# ============================================================

def indicator_interpretations(
    enriched: pd.DataFrame,
) -> dict[str, str]:
    """
    Generate human-readable descriptions of key indicators.
    """

    if enriched is None or enriched.empty:
        return {}

    latest = enriched.iloc[-1]

    rsi_value = _safe_float(
        latest.get("RSI_14")
    )

    macd_value = _safe_float(
        latest.get("MACD")
    )

    macd_signal_value = _safe_float(
        latest.get("MACD_SIGNAL")
    )

    histogram = _safe_float(
        latest.get("MACD_HIST")
    )

    adx_value = _safe_float(
        latest.get("ADX_14")
    )

    close = _safe_float(
        latest.get("Close")
    )

    upper_band = _safe_float(
        latest.get("BB_UPPER")
    )

    lower_band = _safe_float(
        latest.get("BB_LOWER")
    )

    interpretations = {
        "RSI": rsi_interpretation(
            rsi_value
        ),

        "MACD": macd_interpretation(
            macd_value,
            macd_signal_value,
            histogram,
        ),
    }

    if np.isfinite(adx_value):

        if adx_value >= 25:
            interpretations["ADX"] = (
                "Trend strength is relatively strong"
            )

        else:
            interpretations["ADX"] = (
                "Trend strength is relatively weak"
            )

    else:
        interpretations["ADX"] = "Unavailable"

    if (
        np.isfinite(close)
        and np.isfinite(upper_band)
        and close > upper_band
    ):
        interpretations["Bollinger Bands"] = (
            "Close is above the upper band"
        )

    elif (
        np.isfinite(close)
        and np.isfinite(lower_band)
        and close < lower_band
    ):
        interpretations["Bollinger Bands"] = (
            "Close is below the lower band"
        )

    else:
        interpretations["Bollinger Bands"] = (
            "Close is within the available bands"
            if np.isfinite(close)
            and np.isfinite(upper_band)
            and np.isfinite(lower_band)
            else "Unavailable"
        )

    return interpretations


# ============================================================
# TECHNICAL ANALYSIS SUMMARY
# ============================================================

def technical_analysis_summary(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """
    Generate a consolidated technical-analysis result.

    This helper combines:
        Indicator calculations
        Current signal summary
        Trend classification
        Breakout state
        Pivot levels
        Indicator interpretations
    """

    if frame is None or frame.empty:
        return {
            "available": False,
            "message": "No historical market data available.",
        }

    enriched = enrich(
        frame
    )

    if enriched.empty:
        return {
            "available": False,
            "message": "No usable OHLCV observations.",
        }

    return {
        "available": True,
        "indicators": indicator_snapshot(
            enriched
        ),
        "signals": signal_summary(
            enriched
        ),
        "trend": trend_classification(
            enriched
        ),
        "breakout": breakout_state(
            frame
        ),
        "pivot_levels": pivot_levels(
            frame
        ),
        "interpretations": indicator_interpretations(
            enriched
        ),
        "candlestick_patterns": candle_patterns(
            frame
        ),
        "data_points": len(enriched),
        "latest_date": str(
            enriched.index[-1]
        ),
    }


# ============================================================
# MODULE SELF-CHECK
# ============================================================

def self_check() -> dict[str, Any]:
    """
    Lightweight internal consistency check using synthetic
    test observations.

    Synthetic observations are used only inside this check.
    They are not market data and are never returned by
    the market-data provider functions.
    """

    dates = pd.date_range(
        end=pd.Timestamp.today().normalize(),
        periods=260,
        freq="B",
    )

    close = pd.Series(
        np.linspace(
            100,
            160,
            len(dates),
        ),
        index=dates,
    )

    test_data = pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(
                len(dates),
                100000,
            ),
        },
        index=dates,
    )

    enriched = enrich(
        test_data
    )

    required_indicators = [
        "SMA_20",
        "SMA_50",
        "SMA_200",
        "RSI_14",
        "MACD",
        "MACD_SIGNAL",
        "BB_UPPER",
        "BB_LOWER",
        "ATR_14",
        "ADX_14",
    ]

    missing = [
        column
        for column in required_indicators
        if column not in enriched.columns
    ]

    return {
        "passed": len(missing) == 0,
        "missing_indicators": missing,
        "rows_processed": len(enriched),
    }


if __name__ == "__main__":

    result = self_check()

    print(
        "STOCKVISION AI Technical Engine"
    )

    print(
        "Self-check:",
        result,
    )
