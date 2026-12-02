"""
STOCKVISION AI
Quantitative Research Engine

Features:
- Historical return calculations
- Annualized volatility
- Maximum drawdown
- Sharpe ratio
- Sortino ratio
- Calmar ratio
- Value at Risk
- Conditional Value at Risk
- Beta and correlation
- Forecasting using historical features
- Walk-forward model evaluation
- Naive baseline comparison
- Moving-average strategy simulation
- Risk-based position sizing
- Forecast uncertainty estimates

Important:
- Forecasts are estimates, not guaranteed outcomes.
- Historical performance does not establish future returns.
- Walk-forward evaluation is designed to reduce look-ahead bias.
- Missing data is not replaced with fabricated market observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONSTANTS
# ============================================================

TRADING_DAYS = 252

DEFAULT_RISK_FREE_RATE = 0.06

DEFAULT_FORECAST_HORIZONS = [5, 21, 63]

MIN_FORECAST_OBSERVATIONS = 100

FEATURE_COLUMNS = [
    "return_1d",
    "return_2d",
    "return_5d",
    "return_10d",
    "return_21d",
    "volatility_5d",
    "volatility_10d",
    "volatility_21d",
    "sma_distance_10",
    "sma_distance_20",
    "sma_distance_50",
    "rsi_proxy",
    "volume_change",
    "high_low_range",
]


# ============================================================
# BASIC HELPERS
# ============================================================

def _number(value: Any) -> float:
    """
    Convert a value to a finite float.
    """

    try:
        result = float(value)

        if np.isfinite(result):
            return result

    except (TypeError, ValueError):
        pass

    return np.nan


def _safe_series(
    values: Any,
) -> pd.Series:
    """
    Convert input into a numeric Series.
    """

    if isinstance(values, pd.Series):
        result = values.copy()

    else:
        result = pd.Series(values)

    result = pd.to_numeric(
        result,
        errors="coerce",
    )

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def _clean_prices(
    prices: pd.Series,
) -> pd.Series:
    """
    Remove invalid prices while preserving index.
    """

    series = _safe_series(
        prices
    )

    series = series.dropna()

    series = series[
        series > 0
    ]

    return series.sort_index()


def _clean_ohlcv(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate and normalize OHLCV data.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame."
        )

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing OHLCV columns: "
            + ", ".join(missing)
        )

    data = frame[required].copy()

    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    data = data.dropna(
        subset=[
            "High",
            "Low",
            "Close",
        ]
    )

    data = data[
        (data["Close"] > 0)
        & (data["High"] >= data["Low"])
    ]

    return data.sort_index()


# ============================================================
# HISTORICAL RETURNS
# ============================================================

def calculate_returns(
    prices: pd.Series,
    periods: int = 1,
) -> pd.Series:
    """
    Calculate percentage returns.
    """

    if periods <= 0:
        raise ValueError(
            "Periods must be positive."
        )

    series = _clean_prices(
        prices
    )

    return series.pct_change(
        periods=periods
    )


def cumulative_returns(
    returns: pd.Series,
) -> pd.Series:
    """
    Calculate cumulative growth of one unit invested.
    """

    series = _safe_series(
        returns
    ).fillna(0)

    return (
        1 + series
    ).cumprod() - 1


def annualized_return(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """
    Calculate geometric annualized return.
    """

    series = _safe_series(
        returns
    ).dropna()

    if series.empty:
        return np.nan

    if periods_per_year <= 0:
        return np.nan

    wealth = (
        1 + series
    ).prod()

    if wealth <= 0:
        return np.nan

    years = (
        len(series) / periods_per_year
    )

    if years <= 0:
        return np.nan

    return (
        wealth ** (1 / years) - 1
    ) * 100


def annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """
    Calculate annualized standard deviation of returns.
    """

    series = _safe_series(
        returns
    ).dropna()

    if len(series) < 2:
        return np.nan

    return (
        series.std(ddof=1)
        * np.sqrt(periods_per_year)
        * 100
    )


def rolling_volatility(
    returns: pd.Series,
    window: int = 20,
    periods_per_year: int = TRADING_DAYS,
) -> pd.Series:
    """
    Calculate rolling annualized volatility.
    """

    series = _safe_series(
        returns
    )

    if window <= 1:
        raise ValueError(
            "Window must exceed 1."
        )

    return (
        series.rolling(
            window,
            min_periods=window,
        ).std()
        * np.sqrt(periods_per_year)
        * 100
    )


# ============================================================
# DRAWDOWN
# ============================================================

def drawdown_series(
    prices: pd.Series,
) -> pd.Series:
    """
    Calculate drawdown from running peak.
    """

    series = _clean_prices(
        prices
    )

    if series.empty:
        return pd.Series(
            dtype=float
        )

    running_peak = series.cummax()

    return (
        series / running_peak - 1
    ) * 100


def maximum_drawdown(
    prices: pd.Series,
) -> float:
    """
    Return the most negative drawdown percentage.
    """

    drawdowns = drawdown_series(
        prices
    )

    if drawdowns.empty:
        return np.nan

    return float(
        drawdowns.min()
    )


def drawdown_duration(
    prices: pd.Series,
) -> int:
    """
    Calculate the longest number of observations
    spent below a previous running peak.
    """

    drawdowns = drawdown_series(
        prices
    )

    if drawdowns.empty:
        return 0

    underwater = (
        drawdowns < 0
    )

    longest = 0
    current = 0

    for value in underwater:

        if value:
            current += 1

        else:
            longest = max(
                longest,
                current,
            )

            current = 0

    return max(
        longest,
        current,
    )


# ============================================================
# RISK-ADJUSTED PERFORMANCE
# ============================================================

def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """
    Calculate annualized Sharpe ratio.

    risk_free_rate is an annual decimal rate.
    For example, 0.06 represents 6%.
    """

    series = _safe_series(
        returns
    ).dropna()

    if len(series) < 2:
        return np.nan

    periodic_rf = (
        1 + risk_free_rate
    ) ** (1 / periods_per_year) - 1

    excess = (
        series - periodic_rf
    )

    deviation = excess.std(
        ddof=1
    )

    if deviation == 0 or not np.isfinite(deviation):
        return np.nan

    return float(
        excess.mean()
        / deviation
        * np.sqrt(periods_per_year)
    )


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """
    Calculate annualized Sortino ratio.
    """

    series = _safe_series(
        returns
    ).dropna()

    if len(series) < 2:
        return np.nan

    periodic_rf = (
        1 + risk_free_rate
    ) ** (1 / periods_per_year) - 1

    excess = (
        series - periodic_rf
    )

    downside = np.minimum(
        excess,
        0,
    )

    downside_deviation = np.sqrt(
        np.mean(
            downside ** 2
        )
    )

    if (
        downside_deviation == 0
        or not np.isfinite(downside_deviation)
    ):
        return np.nan

    return float(
        excess.mean()
        / downside_deviation
        * np.sqrt(periods_per_year)
    )


def calmar_ratio(
    returns: pd.Series,
    prices: pd.Series,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """
    Calculate annualized return divided by absolute
    maximum drawdown.
    """

    annual_return = annualized_return(
        returns,
        periods_per_year,
    )

    mdd = maximum_drawdown(
        prices
    )

    if not np.isfinite(annual_return):
        return np.nan

    if not np.isfinite(mdd) or mdd == 0:
        return np.nan

    return (
        annual_return / abs(mdd)
    )


# ============================================================
# VALUE AT RISK AND EXPECTED SHORTFALL
# ============================================================

def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Historical Value at Risk.

    Returns the positive magnitude of the loss threshold.
    """

    if not 0 < confidence < 1:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    series = _safe_series(
        returns
    ).dropna()

    if len(series) < 10:
        return np.nan

    quantile = np.quantile(
        series,
        1 - confidence,
    )

    return float(
        max(0, -quantile * 100)
    )


def conditional_value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Historical Conditional Value at Risk.

    Returns average loss magnitude among observations
    at or below the VaR return threshold.
    """

    if not 0 < confidence < 1:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    series = _safe_series(
        returns
    ).dropna()

    if len(series) < 10:
        return np.nan

    threshold = np.quantile(
        series,
        1 - confidence,
    )

    tail = series[
        series <= threshold
    ]

    if tail.empty:
        return np.nan

    return float(
        max(0, -tail.mean() * 100)
    )


# ============================================================
# BETA AND CORRELATION
# ============================================================

def beta_against_benchmark(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Estimate beta using aligned return observations.
    """

    combined = pd.concat(
        [
            _safe_series(asset_returns).rename("asset"),
            _safe_series(benchmark_returns).rename("benchmark"),
        ],
        axis=1,
    ).dropna()

    if len(combined) < 20:
        return np.nan

    benchmark_variance = combined[
        "benchmark"
    ].var(ddof=1)

    if benchmark_variance == 0:
        return np.nan

    covariance = combined[
        "asset"
    ].cov(
        combined["benchmark"]
    )

    return float(
        covariance / benchmark_variance
    )


def return_correlation(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Pearson correlation between two return series.
    """

    combined = pd.concat(
        [
            _safe_series(asset_returns).rename("asset"),
            _safe_series(benchmark_returns).rename("benchmark"),
        ],
        axis=1,
    ).dropna()

    if len(combined) < 3:
        return np.nan

    return float(
        combined["asset"].corr(
            combined["benchmark"]
        )
    )


# ============================================================
# COMPLETE RISK METRICS
# ============================================================

def risk_metrics(
    prices: pd.Series | pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict[str, Any]:
    """
    Calculate a comprehensive risk report.

    Accepts either:
        - A closing-price Series
        - An OHLCV DataFrame containing Close
    """

    if isinstance(prices, pd.DataFrame):

        if "Close" not in prices.columns:
            raise ValueError(
                "DataFrame must contain Close."
            )

        price_series = prices["Close"]

    else:
        price_series = prices

    clean_prices = _clean_prices(
        price_series
    )

    returns = calculate_returns(
        clean_prices
    ).dropna()

    result = {
        "observations": len(clean_prices),
        "return_observations": len(returns),
        "last_price": (
            float(clean_prices.iloc[-1])
            if not clean_prices.empty
            else np.nan
        ),
        "cumulative_return": (
            float(
                cumulative_returns(returns).iloc[-1] * 100
            )
            if not returns.empty
            else np.nan
        ),
        "annualized_return": annualized_return(
            returns
        ),
        "annualized_volatility": annualized_volatility(
            returns
        ),
        "maximum_drawdown": maximum_drawdown(
            clean_prices
        ),
        "drawdown_duration": drawdown_duration(
            clean_prices
        ),
        "sharpe_ratio": sharpe_ratio(
            returns,
            risk_free_rate,
        ),
        "sortino_ratio": sortino_ratio(
            returns,
            risk_free_rate,
        ),
        "calmar_ratio": calmar_ratio(
            returns,
            clean_prices,
        ),
        "var_95": value_at_risk(
            returns,
            0.95,
        ),
        "cvar_95": conditional_value_at_risk(
            returns,
            0.95,
        ),
        "var_99": value_at_risk(
            returns,
            0.99,
        ),
        "cvar_99": conditional_value_at_risk(
            returns,
            0.99,
        ),
        "beta": np.nan,
        "correlation": np.nan,
    }

    if benchmark_prices is not None:

        benchmark_returns = calculate_returns(
            benchmark_prices
        )

        result["beta"] = beta_against_benchmark(
            returns,
            benchmark_returns,
        )

        result["correlation"] = return_correlation(
            returns,
            benchmark_returns,
        )

    return result


# ============================================================
# FORECAST FEATURE ENGINEERING
# ============================================================

def build_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct historical features from OHLCV observations.

    Features are based only on current and previous
    observations. The forecast target is added separately.
    """

    data = _clean_ohlcv(
        frame
    )

    if data.empty:
        return pd.DataFrame()

    close = data["Close"]

    volume = data["Volume"]

    result = pd.DataFrame(
        index=data.index
    )

    daily_returns = close.pct_change()

    result["return_1d"] = daily_returns

    result["return_2d"] = close.pct_change(2)

    result["return_5d"] = close.pct_change(5)

    result["return_10d"] = close.pct_change(10)

    result["return_21d"] = close.pct_change(21)

    result["volatility_5d"] = (
        daily_returns.rolling(5).std()
    )

    result["volatility_10d"] = (
        daily_returns.rolling(10).std()
    )

    result["volatility_21d"] = (
        daily_returns.rolling(21).std()
    )

    sma_10 = close.rolling(10).mean()

    sma_20 = close.rolling(20).mean()

    sma_50 = close.rolling(50).mean()

    result["sma_distance_10"] = (
        close / sma_10 - 1
    )

    result["sma_distance_20"] = (
        close / sma_20 - 1
    )

    result["sma_distance_50"] = (
        close / sma_50 - 1
    )

    # RSI-like momentum feature.
    delta = close.diff()

    gains = delta.clip(
        lower=0
    ).rolling(14).mean()

    losses = (
        -delta.clip(
            upper=0
        )
    ).rolling(14).mean()

    rs = (
        gains
        / losses.replace(0, np.nan)
    )

    rsi_value = (
        100 - 100 / (1 + rs)
    )

    result["rsi_proxy"] = (
        rsi_value / 100
    )

    result["volume_change"] = (
        volume.pct_change()
    )

    result["high_low_range"] = (
        data["High"] - data["Low"]
    ) / close

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def make_forecast_dataset(
    frame: pd.DataFrame,
    horizon: int,
) -> tuple[
    pd.DataFrame,
    pd.Series,
]:
    """
    Build a supervised learning dataset.

    Target is the forward horizon return.

    A feature observation at time t is associated with
    the close-to-close return from t to t+horizon.
    """

    if horizon <= 0:
        raise ValueError(
            "Forecast horizon must be positive."
        )

    data = _clean_ohlcv(
        frame
    )

    features = build_features(
        data
    )

    future_return = (
        data["Close"].shift(-horizon)
        / data["Close"]
        - 1
    )

    dataset = features.copy()

    dataset["target"] = future_return

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    dataset = dataset.dropna(
        subset=["target"]
    )

    if dataset.empty:
        return (
            pd.DataFrame(),
            pd.Series(dtype=float),
        )

    X = dataset[
        FEATURE_COLUMNS
    ]

    y = dataset[
        "target"
    ]

    return X, y


# ============================================================
# MODEL FACTORY
# ============================================================

def create_forecast_model(
    model_name: str = "ridge",
    random_state: int = 42,
) -> Pipeline:
    """
    Construct a forecasting model pipeline.
    """

    name = model_name.lower().strip()

    if name == "ridge":

        estimator = Ridge(
            alpha=10.0,
        )

        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    estimator,
                ),
            ]
        )

    if name == "random_forest":

        estimator = RandomForestRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )

        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "model",
                    estimator,
                ),
            ]
        )

    if name == "extra_trees":

        estimator = ExtraTreesRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )

        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "model",
                    estimator,
                ),
            ]
        )

    raise ValueError(
        f"Unsupported model: {model_name}"
    )


# ============================================================
# FORECAST METRICS
# ============================================================

def mean_absolute_error(
    actual: Any,
    predicted: Any,
) -> float:
    """
    Calculate mean absolute error.
    """

    a = np.asarray(
        actual,
        dtype=float,
    )

    p = np.asarray(
        predicted,
        dtype=float,
    )

    valid = (
        np.isfinite(a)
        & np.isfinite(p)
    )

    if not valid.any():
        return np.nan

    return float(
        np.mean(
            np.abs(
                a[valid] - p[valid]
            )
        )
    )


def root_mean_squared_error(
    actual: Any,
    predicted: Any,
) -> float:
    """
    Calculate root mean squared error.
    """

    a = np.asarray(
        actual,
        dtype=float,
    )

    p = np.asarray(
        predicted,
        dtype=float,
    )

    valid = (
        np.isfinite(a)
        & np.isfinite(p)
    )

    if not valid.any():
        return np.nan

    return float(
        np.sqrt(
            np.mean(
                (a[valid] - p[valid]) ** 2
            )
        )
    )


def directional_accuracy(
    actual: Any,
    predicted: Any,
) -> float:
    """
    Percentage of observations where predicted and actual
    return directions match.

    Returns a percentage from 0 to 100.
    """

    a = np.asarray(
        actual,
        dtype=float,
    )

    p = np.asarray(
        predicted,
        dtype=float,
    )

    valid = (
        np.isfinite(a)
        & np.isfinite(p)
    )

    if not valid.any():
        return np.nan

    return float(
        np.mean(
            np.sign(a[valid])
            == np.sign(p[valid])
        ) * 100
    )


# ============================================================
# WALK-FORWARD EVALUATION
# ============================================================

def walk_forward_evaluation(
    frame: pd.DataFrame,
    horizon: int = 5,
    model_name: str = "ridge",
    min_train_size: int = 100,
    step: int | None = None,
    max_folds: int = 40,
) -> dict[str, Any]:
    """
    Evaluate a forecasting model using expanding-window
    walk-forward validation.

    Each model is trained only on observations available
    before the evaluated observation.

    Because the target spans multiple future trading days,
    training observations whose target windows overlap
    the test observation are excluded.

    This is a conservative purging rule.

    The evaluation uses a fixed historical dataset and
    does not represent live trading performance.
    """

    if horizon <= 0:
        raise ValueError(
            "Horizon must be positive."
        )

    if min_train_size < 30:
        raise ValueError(
            "Minimum training size should be at least 30."
        )

    if step is None:
        step = max(
            1,
            horizon,
        )

    X, y = make_forecast_dataset(
        frame,
        horizon,
    )

    if len(X) < min_train_size + horizon:
        return {
            "available": False,
            "message": "Insufficient observations for walk-forward evaluation.",
            "evaluation": pd.DataFrame(),
            "mae": np.nan,
            "rmse": np.nan,
            "directional_accuracy": np.nan,
            "baseline_mae": np.nan,
            "folds": 0,
        }

    predictions = []

    indices = []

    fold_count = 0

    for test_position in range(
        min_train_size,
        len(X),
        step,
    ):

        # Remove observations whose forward target
        # period overlaps the current test period.
        train_end = (
            test_position - horizon
        )

        if train_end <= 0:
            continue

        X_train = X.iloc[
            :train_end
        ]

        y_train = y.iloc[
            :train_end
        ]

        X_test = X.iloc[
            [test_position]
        ]

        y_test = float(
            y.iloc[test_position]
        )

        if len(X_train) < min_train_size:
            continue

        model = create_forecast_model(
            model_name
        )

        model.fit(
            X_train,
            y_train,
        )

        prediction = float(
            model.predict(
                X_test
            )[0]
        )

        predictions.append(
            {
                "actual": y_test,
                "predicted": prediction,
                "baseline": 0.0,
            }
        )

        indices.append(
            X.index[test_position]
        )

        fold_count += 1

        if fold_count >= max_folds:
            break

    evaluation = pd.DataFrame(
        predictions,
        index=indices,
    )

    if evaluation.empty:
        return {
            "available": False,
            "message": "No valid walk-forward folds could be produced.",
            "evaluation": evaluation,
            "mae": np.nan,
            "rmse": np.nan,
            "directional_accuracy": np.nan,
            "baseline_mae": np.nan,
            "folds": 0,
        }

    actual = evaluation[
        "actual"
    ]

    predicted = evaluation[
        "predicted"
    ]

    baseline = evaluation[
        "baseline"
    ]

    return {
        "available": True,
        "message": "Walk-forward evaluation completed.",
        "evaluation": evaluation,
        "mae": mean_absolute_error(
            actual,
            predicted,
        ),
        "rmse": root_mean_squared_error(
            actual,
            predicted,
        ),
        "directional_accuracy": directional_accuracy(
            actual,
            predicted,
        ),
        "baseline_mae": mean_absolute_error(
            actual,
            baseline,
        ),
        "folds": fold_count,
        "horizon": horizon,
        "model": model_name,
    }


# ============================================================
# FORECAST EVALUATION
# ============================================================

def evaluate_forecast(
    frame: pd.DataFrame,
    horizon: int = 5,
    model_name: str = "ridge",
) -> Any:
    """
    Fit a model on historical observations and forecast
    the requested horizon.

    Returns an object with attributes expected by the
    STOCKVISION AI Streamlit application.

    Attributes:
        last_close
        forecast_price
        forecast_return
        mae
        baseline_mae
        directional_accuracy
        empirical_low
        empirical_high
        evaluation
        holdout_size
        model
        horizon
        feature_importance

    The evaluation metrics are calculated from a separate
    walk-forward evaluation. The final model is fitted on
    all eligible historical observations.
    """

    from types import SimpleNamespace

    data = _clean_ohlcv(
        frame
    )

    if data.empty:
        raise ValueError(
            "No valid market observations are available."
        )

    if horizon <= 0:
        raise ValueError(
            "Forecast horizon must be positive."
        )

    X, y = make_forecast_dataset(
        data,
        horizon,
    )

    if len(X) < MIN_FORECAST_OBSERVATIONS:
        raise ValueError(
            "Insufficient historical observations to build a forecast."
        )

    walk_forward = walk_forward_evaluation(
        data,
        horizon=horizon,
        model_name=model_name,
        min_train_size=80,
    )

    model = create_forecast_model(
        model_name
    )

    model.fit(
        X,
        y,
    )

    latest_features = build_features(
        data
    ).iloc[
        [-1]
    ]

    latest_features = latest_features[
        FEATURE_COLUMNS
    ]

    forecast_return = float(
        model.predict(
            latest_features
        )[0]
    )

    last_close = float(
        data["Close"].iloc[-1]
    )

    forecast_price = (
        last_close * (1 + forecast_return)
    )

    evaluation = walk_forward.get(
        "evaluation",
        pd.DataFrame(),
    )

    if (
        isinstance(evaluation, pd.DataFrame)
        and not evaluation.empty
        and "predicted" in evaluation.columns
    ):

        residuals = (
            evaluation["actual"]
            - evaluation["predicted"]
        ).dropna()

        if len(residuals) >= 5:

            lower_residual = float(
                residuals.quantile(0.10)
            )

            upper_residual = float(
                residuals.quantile(0.90)
            )

        else:

            lower_residual = np.nan
            upper_residual = np.nan

    else:

        lower_residual = np.nan
        upper_residual = np.nan

    if np.isfinite(lower_residual):

        empirical_low = (
            last_close
            * (1 + forecast_return + lower_residual)
        )

        empirical_high = (
            last_close
            * (1 + forecast_return + upper_residual)
        )

    else:

        empirical_low = np.nan
        empirical_high = np.nan

    feature_importance = pd.DataFrame(
        columns=[
            "feature",
            "importance",
        ]
    )

    final_estimator = model.named_steps.get(
        "model"
    )

    if hasattr(
        final_estimator,
        "feature_importances_",
    ):

        importance = final_estimator.feature_importances_

        feature_importance = pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": importance,
            }
        ).sort_values(
            "importance",
            ascending=False,
        )

    elif hasattr(
        final_estimator,
        "coef_",
    ):

        importance = np.abs(
            final_estimator.coef_
        )

        feature_importance = pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": importance,
            }
        ).sort_values(
            "importance",
            ascending=False,
        )

    result = SimpleNamespace(
        last_close=last_close,

        forecast_price=forecast_price,

        forecast_return=forecast_return * 100,

        mae=walk_forward.get(
            "mae",
            np.nan,
        ),

        baseline_mae=walk_forward.get(
            "baseline_mae",
            np.nan,
        ),

        directional_accuracy=walk_forward.get(
            "directional_accuracy",
            np.nan,
        ),

        empirical_low=empirical_low,

        empirical_high=empirical_high,

        evaluation=evaluation,

        holdout_size=len(
            evaluation
        ),

        model=model_name,

        horizon=horizon,

        feature_importance=feature_importance,

        walk_forward=walk_forward,

        warning=(
            "Model estimates are uncertain and should not "
            "be treated as guaranteed future prices."
        ),
    )

    return result


# ============================================================
# MOVING AVERAGE STRATEGY SIMULATION
# ============================================================

def simulate_moving_average_strategy(
    prices: pd.Series | pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50,
    transaction_cost_bps: float = 10.0,
) -> dict[str, Any]:
    """
    Simulate a long-only moving-average crossover strategy.

    Position signals are shifted by one observation so that
    a signal based on a closing price is not applied to the
    same closing-price return.

    Transaction costs are applied when the position changes.

    This is a historical simulation, not a live trading engine.
    """

    if short_window <= 0 or long_window <= 0:
        raise ValueError(
            "Moving-average windows must be positive."
        )

    if short_window >= long_window:
        raise ValueError(
            "Short window must be smaller than long window."
        )

    if isinstance(prices, pd.DataFrame):
        if "Close" not in prices.columns:
            raise ValueError(
                "DataFrame must contain Close."
            )

        price_series = prices["Close"]

    else:
        price_series = prices

    close = _clean_prices(
        price_series
    )

    if len(close) < long_window + 5:
        raise ValueError(
            "Insufficient observations for strategy simulation."
        )

    short_average = close.rolling(
        short_window
    ).mean()

    long_average = close.rolling(
        long_window
    ).mean()

    signal = (
        short_average > long_average
    ).astype(float)

    position = signal.shift(
        1
    ).fillna(0)

    market_returns = close.pct_change().fillna(
        0
    )

    turnover = position.diff().abs().fillna(
        position.abs()
    )

    transaction_cost = (
        transaction_cost_bps / 10000
    )

    strategy_returns = (
        position * market_returns
        - turnover * transaction_cost
    )

    buy_hold_returns = market_returns

    strategy_equity = (
        1 + strategy_returns
    ).cumprod()

    buy_hold_equity = (
        1 + buy_hold_returns
    ).cumprod()

    strategy_drawdown = (
        strategy_equity
        / strategy_equity.cummax()
        - 1
    )

    buy_hold_drawdown = (
        buy_hold_equity
        / buy_hold_equity.cummax()
        - 1
    )

    results = pd.DataFrame(
        {
            "Close": close,
            "Short_MA": short_average,
            "Long_MA": long_average,
            "Position": position,
            "Market_Return": market_returns,
            "Strategy_Return": strategy_returns,
            "Buy_Hold_Equity": buy_hold_equity,
            "Strategy_Equity": strategy_equity,
            "Strategy_Drawdown": strategy_drawdown,
            "Buy_Hold_Drawdown": buy_hold_drawdown,
        }
    )

    return {
        "results": results,

        "strategy_total_return": (
            strategy_equity.iloc[-1] - 1
        ) * 100,

        "buy_hold_total_return": (
            buy_hold_equity.iloc[-1] - 1
        ) * 100,

        "strategy_max_drawdown": (
            strategy_drawdown.min() * 100
        ),

        "buy_hold_max_drawdown": (
            buy_hold_drawdown.min() * 100
        ),

        "strategy_sharpe": sharpe_ratio(
            strategy_returns
        ),

        "buy_hold_sharpe": sharpe_ratio(
            buy_hold_returns
        ),

        "strategy_trading_days": int(
            (turnover > 0).sum()
        ),

        "short_window": short_window,

        "long_window": long_window,

        "transaction_cost_bps": transaction_cost_bps,
    }


# ============================================================
# POSITION SIZING
# ============================================================

def position_size(
    capital: float,
    entry_price: float,
    stop_price: float,
    risk_percent: float = 1.0,
    maximum_allocation_percent: float = 100.0,
) -> dict[str, Any]:
    """
    Calculate risk-based position size.

    Inputs:
        capital: available capital
        entry_price: intended entry price
        stop_price: planned stop-loss price
        risk_percent: percentage of capital risked
        maximum_allocation_percent: maximum capital allocation

    The calculation does not include taxes, brokerage,
    slippage, liquidity constraints, or exchange lot sizes.
    """

    capital = _number(
        capital
    )

    entry = _number(
        entry_price
    )

    stop = _number(
        stop_price
    )

    risk_percent = _number(
        risk_percent
    )

    maximum_allocation_percent = _number(
        maximum_allocation_percent
    )

    if not all(
        np.isfinite(value)
        for value in (
            capital,
            entry,
            stop,
            risk_percent,
            maximum_allocation_percent,
        )
    ):
        raise ValueError(
            "All position-sizing inputs must be valid numbers."
        )

    if capital <= 0:
        raise ValueError(
            "Capital must be positive."
        )

    if entry <= 0:
        raise ValueError(
            "Entry price must be positive."
        )

    if stop <= 0:
        raise ValueError(
            "Stop price must be positive."
        )

    if stop >= entry:
        raise ValueError(
            "For a long position, stop price must be below entry."
        )

    if not 0 < risk_percent <= 100:
        raise ValueError(
            "Risk percentage must be greater than 0 and at most 100."
        )

    if not 0 < maximum_allocation_percent <= 100:
        raise ValueError(
            "Maximum allocation must be greater than 0 and at most 100."
        )

    risk_amount = (
        capital * risk_percent / 100
    )

    risk_per_share = (
        entry - stop
    )

    risk_based_quantity = int(
        risk_amount / risk_per_share
    )

    maximum_allocation = (
        capital * maximum_allocation_percent / 100
    )

    allocation_based_quantity = int(
        maximum_allocation / entry
    )

    quantity = min(
        risk_based_quantity,
        allocation_based_quantity,
    )

    investment_value = (
        quantity * entry
    )

    potential_loss = (
        quantity * risk_per_share
    )

    return {
        "quantity": quantity,

        "entry_price": entry,

        "stop_price": stop,

        "risk_per_share": risk_per_share,

        "risk_amount_budget": risk_amount,

        "potential_loss_at_stop": potential_loss,

        "investment_value": investment_value,

        "capital": capital,

        "allocation_percent": (
            investment_value / capital * 100
        ),

        "risk_percent": risk_percent,

        "maximum_allocation_percent": (
            maximum_allocation_percent
        ),

        "remaining_capital": (
            capital - investment_value
        ),
    }


# ============================================================
# RISK-BASED TRADE LEVELS
# ============================================================

def risk_reward_ratio(
    entry: float,
    stop: float,
    target: float,
) -> float:
    """
    Calculate reward-to-risk ratio for a long trade.
    """

    entry = _number(entry)
    stop = _number(stop)
    target = _number(target)

    if not all(
        np.isfinite(value)
        for value in (
            entry,
            stop,
            target,
        )
    ):
        return np.nan

    risk = entry - stop

    reward = target - entry

    if risk <= 0:
        return np.nan

    return reward / risk


def trade_return_percent(
    entry: float,
    exit_price: float,
) -> float:
    """
    Calculate percentage return between two prices.
    """

    entry = _number(entry)
    exit_price = _number(exit_price)

    if (
        not np.isfinite(entry)
        or not np.isfinite(exit_price)
        or entry <= 0
    ):
        return np.nan

    return (
        exit_price / entry - 1
    ) * 100


# ============================================================
# FORECAST SUMMARY
# ============================================================

def forecast_summary(
    forecast: Any,
) -> dict[str, Any]:
    """
    Create a compact dictionary from a forecast object.
    """

    if forecast is None:
        return {
            "available": False,
        }

    return {
        "available": True,

        "last_close": _number(
            getattr(
                forecast,
                "last_close",
                np.nan,
            )
        ),

        "forecast_price": _number(
            getattr(
                forecast,
                "forecast_price",
                np.nan,
            )
        ),

        "forecast_return": _number(
            getattr(
                forecast,
                "forecast_return",
                np.nan,
            )
        ),

        "horizon": getattr(
            forecast,
            "horizon",
            None,
        ),

        "model": getattr(
            forecast,
            "model",
            None,
        ),

        "mae": _number(
            getattr(
                forecast,
                "mae",
                np.nan,
            )
        ),

        "baseline_mae": _number(
            getattr(
                forecast,
                "baseline_mae",
                np.nan,
            )
        ),

        "directional_accuracy": _number(
            getattr(
                forecast,
                "directional_accuracy",
                np.nan,
            )
        ),

        "warning": getattr(
            forecast,
            "warning",
            "",
        ),
    }


# ============================================================
# ROLLING FORECAST DIAGNOSTICS
# ============================================================

def rolling_forecast_errors(
    evaluation: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """
    Calculate rolling forecast error diagnostics.
    """

    if evaluation is None or evaluation.empty:
        return pd.DataFrame()

    required = [
        "actual",
        "predicted",
    ]

    if any(
        column not in evaluation.columns
        for column in required
    ):
        raise ValueError(
            "Evaluation requires actual and predicted columns."
        )

    data = evaluation.copy()

    data["error"] = (
        data["actual"] - data["predicted"]
    )

    data["absolute_error"] = (
        data["error"].abs()
    )

    data["squared_error"] = (
        data["error"] ** 2
    )

    data["rolling_mae"] = (
        data["absolute_error"]
        .rolling(
            window,
            min_periods=1,
        )
        .mean()
    )

    data["rolling_rmse"] = np.sqrt(
        data["squared_error"]
        .rolling(
            window,
            min_periods=1,
        )
        .mean()
    )

    return data


# ============================================================
# MODEL COMPARISON
# ============================================================

def compare_forecast_models(
    frame: pd.DataFrame,
    horizon: int = 5,
    models: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compare multiple models using the same walk-forward
    evaluation approach.
    """

    if models is None:
        models = [
            "ridge",
            "random_forest",
            "extra_trees",
        ]

    rows = []

    for model_name in models:

        try:

            result = walk_forward_evaluation(
                frame,
                horizon=horizon,
                model_name=model_name,
            )

            rows.append(
                {
                    "Model": model_name,
                    "Available": result["available"],
                    "Folds": result["folds"],
                    "MAE": result["mae"],
                    "RMSE": result["rmse"],
                    "Directional Accuracy": (
                        result["directional_accuracy"]
                    ),
                    "Baseline MAE": (
                        result["baseline_mae"]
                    ),
                }
            )

        except Exception as exc:

            rows.append(
                {
                    "Model": model_name,
                    "Available": False,
                    "Folds": 0,
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "Directional Accuracy": np.nan,
                    "Baseline MAE": np.nan,
                    "Error": str(exc),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# MONTE CARLO RETURN SCENARIOS
# ============================================================

def monte_carlo_scenarios(
    prices: pd.Series,
    horizon: int = 21,
    simulations: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Generate illustrative return scenarios using
    bootstrapped historical daily returns.

    These scenarios are not price targets or guarantees.
    They assume historical daily return observations
    are informative about the scenario distribution.
    """

    if horizon <= 0:
        raise ValueError(
            "Horizon must be positive."
        )

    if simulations < 100:
        raise ValueError(
            "At least 100 simulations are required."
        )

    clean = _clean_prices(
        prices
    )

    returns = clean.pct_change().dropna()

    if len(returns) < 30:
        raise ValueError(
            "Insufficient return observations for scenarios."
        )

    rng = np.random.default_rng(
        random_state
    )

    sampled = rng.choice(
        returns.to_numpy(),
        size=(
            simulations,
            horizon,
        ),
        replace=True,
    )

    paths = (
        1 + sampled
    ).prod(
        axis=1
    )

    final_price = (
        float(clean.iloc[-1])
        * paths
    )

    return {
        "current_price": float(
            clean.iloc[-1]
        ),

        "horizon": horizon,

        "simulations": simulations,

        "p10": float(
            np.quantile(final_price, 0.10)
        ),

        "p25": float(
            np.quantile(final_price, 0.25)
        ),

        "median": float(
            np.quantile(final_price, 0.50)
        ),

        "p75": float(
            np.quantile(final_price, 0.75)
        ),

        "p90": float(
            np.quantile(final_price, 0.90)
        ),

        "scenario_prices": final_price,

        "method": "Historical daily-return bootstrap",

        "warning": (
            "Illustrative scenarios only. The bootstrap "
            "assumes historical return observations are "
            "relevant to the scenario horizon."
        ),
    }


# ============================================================
# RISK CLASSIFICATION
# ============================================================

def classify_volatility(
    annualized_volatility_percent: float,
) -> str:
    """
    Classify annualized historical volatility.
    """

    value = _number(
        annualized_volatility_percent
    )

    if not np.isfinite(value):
        return "Unavailable"

    if value < 15:
        return "Lower historical volatility"

    if value < 25:
        return "Moderate historical volatility"

    if value < 40:
        return "Elevated historical volatility"

    return "High historical volatility"


def classify_drawdown(
    drawdown_percent: float,
) -> str:
    """
    Classify maximum historical drawdown magnitude.
    """

    value = _number(
        drawdown_percent
    )

    if not np.isfinite(value):
        return "Unavailable"

    magnitude = abs(
        value
    )

    if magnitude < 10:
        return "Smaller historical drawdown"

    if magnitude < 20:
        return "Moderate historical drawdown"

    if magnitude < 35:
        return "Large historical drawdown"

    return "Very large historical drawdown"


# ============================================================
# COMPREHENSIVE QUANTITATIVE REPORT
# ============================================================

def quantitative_report(
    frame: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict[str, Any]:
    """
    Produce a consolidated quantitative research report.
    """

    data = _clean_ohlcv(
        frame
    )

    if data.empty:
        return {
            "available": False,
            "message": "No valid market observations.",
        }

    close = data["Close"]

    risk = risk_metrics(
        close,
        benchmark_prices=benchmark_prices,
        risk_free_rate=risk_free_rate,
    )

    returns = calculate_returns(
        close
    )

    return {
        "available": True,

        "observations": len(data),

        "risk": risk,

        "volatility_classification": classify_volatility(
            risk["annualized_volatility"]
        ),

        "drawdown_classification": classify_drawdown(
            risk["maximum_drawdown"]
        ),

        "rolling_volatility": rolling_volatility(
            returns
        ),

        "drawdown_series": drawdown_series(
            close
        ),

        "cumulative_returns": cumulative_returns(
            returns
        ),

        "returns": returns,
    }


# ============================================================
# MODULE SELF-CHECK
# ============================================================

def self_check() -> dict[str, Any]:
    """
    Run internal calculations using synthetic observations.

    These observations are used only for code checks.
    They are not real market data.
    """

    dates = pd.date_range(
        end=pd.Timestamp.today().normalize(),
        periods=300,
        freq="B",
    )

    rng = np.random.default_rng(
        42
    )

    daily_returns = rng.normal(
        0.0005,
        0.015,
        len(dates),
    )

    close = (
        100
        * np.cumprod(
            1 + daily_returns
        )
    )

    frame = pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(
                100000,
                500000,
                len(dates),
            ),
        },
        index=dates,
    )

    returns = calculate_returns(
        frame["Close"]
    )

    risk = risk_metrics(
        frame["Close"]
    )

    features = build_features(
        frame
    )

    passed = (
        len(returns.dropna()) > 0
        and np.isfinite(
            risk["annualized_volatility"]
        )
        and not features.empty
        and len(FEATURE_COLUMNS) == features.shape[1]
    )

    return {
        "passed": passed,
        "return_observations": len(
            returns.dropna()
        ),
        "annualized_volatility": (
            risk["annualized_volatility"]
        ),
        "feature_count": features.shape[1],
    }


if __name__ == "__main__":

    print(
        "STOCKVISION AI Quantitative Engine"
    )

    print(
        "Self-check:",
        self_check(),
    )
