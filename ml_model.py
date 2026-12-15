"""STOCKVISION AI forecasting and recommendation engine.

Keep this module beside app.py in the repository. It contains the feature
engineering, time-ordered model training, holdout validation, model selection,
and return-to-action mapping. It intentionally has no Streamlit dependency.
"""
from __future__ import annotations

import math
import json
import copy
import hashlib
from html import escape as html_escape
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "1.6.0"
RECOMMENDATION_MIN_MONTHS = 3
RECOMMENDATION_MAX_MONTHS = 12
FORECAST_NEWS_FEATURES = [
    "news_sentiment_1d", "news_sentiment_3d", "news_sentiment_7d",
    "news_volume_3d", "news_volume_7d",
    "news_positive_share_7d", "news_negative_share_7d",
    "news_earnings_events_7d", "news_regulatory_events_7d",
    "news_contract_events_7d", "news_macro_events_7d",
]


def safe_num(value: Any) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan

def add_model_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    data["SMA20"] = close.rolling(20, min_periods=20).mean()
    data["SMA50"] = close.rolling(50, min_periods=50).mean()
    data["SMA100"] = close.rolling(100, min_periods=100).mean()
    data["SMA200"] = close.rolling(200, min_periods=200).mean()
    data["EMA20"] = close.ewm(span=20, adjust=False).mean()
    data["EMA50"] = close.ewm(span=50, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACDSignal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACDHist"] = data["MACD"] - data["MACDSignal"]

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - 100 / (1 + relative_strength)
    data.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    data.loc[(gain == 0) & (loss > 0), "RSI"] = 0

    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std()
    data["BBMiddle"] = middle
    data["BBUpper"] = middle + 2 * deviation
    data["BBLower"] = middle - 2 * deviation

    true_range = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR"] = true_range.rolling(14, min_periods=14).mean()

    # Directional movement / ADX (14) and Money Flow Index (14).
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_for_adx = true_range.rolling(14, min_periods=14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    minus_di = 100 * minus_dm.rolling(14, min_periods=14).sum() / (atr_for_adx * 14)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX"] = dx.rolling(14, min_periods=14).mean()

    typical = (high + low + close) / 3
    raw_money_flow = typical * volume
    positive_flow = raw_money_flow.where(typical.diff() > 0, 0.0).rolling(14, min_periods=14).sum()
    negative_flow = raw_money_flow.where(typical.diff() < 0, 0.0).rolling(14, min_periods=14).sum()
    money_ratio = positive_flow / negative_flow.replace(0, np.nan)
    data["MFI"] = 100 - (100 / (1 + money_ratio))
    data.loc[(negative_flow == 0) & (positive_flow > 0), "MFI"] = 100

    volume_sum = volume.rolling(20, min_periods=1).sum().replace(0, np.nan)
    data["VWAP20"] = (typical * volume).rolling(20, min_periods=1).sum() / volume_sum
    data["Return"] = close.pct_change()
    data["VolumeSMA20"] = volume.rolling(20, min_periods=1).mean()
    return data

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal price/technical features using information available at each bar."""
    data = add_model_indicators(frame)
    close = pd.to_numeric(data["Close"], errors="coerce")
    open_price = pd.to_numeric(data["Open"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce")

    for lag in [1, 2, 3, 5, 10, 20, 60, 120, 252]:
        data[f"ret_{lag}"] = close.pct_change(lag)

    returns = close.pct_change()
    for window in [5, 20, 60]:
        data[f"volatility_{window}"] = returns.rolling(window, min_periods=window).std()

    # Regime and downside-risk features. These are strictly trailing windows:
    # every value at t uses observations at or before t.
    downside_returns = returns.clip(upper=0.0)
    for window in (20, 60):
        data[f"downside_volatility_{window}"] = np.sqrt(
            downside_returns.pow(2).rolling(window, min_periods=window).mean()
        )
    data["volatility_ratio_5_20"] = (
        data["volatility_5"] / data["volatility_20"].replace(0, np.nan)
    )
    data["volatility_ratio_20_60"] = (
        data["volatility_20"] / data["volatility_60"].replace(0, np.nan)
    )
    data["return_skew_20"] = returns.rolling(20, min_periods=20).skew()
    data["return_skew_60"] = returns.rolling(60, min_periods=60).skew()

    # Kaufman-style trend efficiency: values nearer one indicate a cleaner
    # directional move; values nearer zero indicate a choppy path.
    for window in (20, 60):
        net_move = close.diff(window).abs()
        path_length = close.diff().abs().rolling(window, min_periods=window).sum()
        data[f"trend_efficiency_{window}"] = net_move / path_length.replace(0, np.nan)

    for window in [20, 50, 100, 200]:
        average = close.rolling(window, min_periods=window).mean()
        data[f"sma{window}_gap"] = close / average - 1

    data["drawdown_63"] = close / close.rolling(63, min_periods=63).max() - 1
    data["drawdown_252"] = close / close.rolling(252, min_periods=252).max() - 1
    data["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    data["volume_ratio_20"] = volume / data.VolumeSMA20.replace(0, np.nan) - 1
    data["volume_volatility_20"] = data["volume_change"].rolling(20, min_periods=20).std()
    dollar_volume = close * volume
    dollar_volume_mean = dollar_volume.rolling(20, min_periods=20).mean()
    dollar_volume_std = dollar_volume.rolling(20, min_periods=20).std()
    data["dollar_volume_zscore_20"] = (
        (dollar_volume - dollar_volume_mean) / dollar_volume_std.replace(0, np.nan)
    )

    previous_close = close.shift(1)
    data["overnight_gap"] = open_price / previous_close.replace(0, np.nan) - 1
    data["intraday_return"] = close / open_price.replace(0, np.nan) - 1
    intraday_range = (high - low).replace(0, np.nan)
    data["close_location"] = ((close - low) / intraday_range).clip(0, 1)
    data["range_pct"] = (high - low) / previous_close.replace(0, np.nan)

    data["rsi_scaled"] = data.RSI / 100
    data["macd_scaled"] = data.MACD / close.replace(0, np.nan)
    data["atr_scaled"] = data.ATR / close.replace(0, np.nan)
    return data.replace([np.inf, -np.inf], np.nan)


PRICE_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
    "ret_60", "ret_120", "ret_252",
    "volatility_5", "volatility_20", "volatility_60",
    "downside_volatility_20", "downside_volatility_60",
    "volatility_ratio_5_20", "volatility_ratio_20_60",
    "return_skew_20", "return_skew_60",
    "trend_efficiency_20", "trend_efficiency_60",
    "sma20_gap", "sma50_gap", "sma100_gap", "sma200_gap",
    "drawdown_63", "drawdown_252",
    "volume_change", "volume_ratio_20", "volume_volatility_20",
    "dollar_volume_zscore_20",
    "overnight_gap", "intraday_return", "close_location", "range_pct",
    "rsi_scaled", "macd_scaled", "atr_scaled",
]


def _directional_baseline_accuracy(actual: Any) -> float:
    """Accuracy of the strongest constant-direction baseline on the sample.

    The classes are down / flat / up, matching the exact-sign directional
    metric used by this module. This prevents a model from passing merely
    because the test period itself was predominantly bullish or bearish.
    """
    values = np.asarray(actual, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    _, counts = np.unique(np.sign(values), return_counts=True)
    return float(np.max(counts) / len(values))

BENCHMARK_FEATURES = [
    "market_ret_5", "market_ret_20", "market_ret_60",
    "market_volatility_20", "market_volatility_60", "market_trend_50",
    "relative_ret_20", "relative_ret_60",
]


def _daily_index_without_timezone(index: pd.Index) -> pd.DatetimeIndex:
    """Normalise daily index labels without shifting their local calendar date."""
    converted = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    if converted.tz is not None:
        converted = converted.tz_localize(None)
    return converted.normalize()


def _add_benchmark_features(
    data: pd.DataFrame,
    benchmark_frame: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Add lagged NIFTY features; gracefully fall back when benchmark data is weak."""
    if benchmark_frame is None or benchmark_frame.empty or "Close" not in benchmark_frame:
        return data, []
    try:
        market_close = pd.to_numeric(benchmark_frame["Close"], errors="coerce")
        market_index = _daily_index_without_timezone(benchmark_frame.index)
        market = pd.Series(market_close.to_numpy(), index=market_index).dropna()
        market = market[~market.index.duplicated(keep="last")].sort_index()
        stock_index = _daily_index_without_timezone(data.index)
    except (TypeError, ValueError, KeyError):
        return data, []

    if len(market) < 252 or len(stock_index) != len(data):
        return data, []
    try:
        market_returns = market.pct_change()
        market_features = pd.DataFrame(index=market.index)
        for window in (5, 20, 60):
            market_features[f"market_ret_{window}"] = market.pct_change(window)
        market_features["market_volatility_20"] = market_returns.rolling(20).std()
        market_features["market_volatility_60"] = market_returns.rolling(60).std()
        market_features["market_trend_50"] = market / market.rolling(50).mean() - 1

        aligned = market_features.reindex(stock_index).ffill()
        aligned.index = data.index
        stock_close = pd.to_numeric(data["Close"], errors="coerce")
        aligned["relative_ret_20"] = stock_close.pct_change(20) - aligned["market_ret_20"]
        aligned["relative_ret_60"] = stock_close.pct_change(60) - aligned["market_ret_60"]

        latest_market_date = market.index.max()
        latest_stock_date = stock_index.max()
        if pd.isna(latest_market_date) or pd.isna(latest_stock_date):
            return data, []
        if (latest_stock_date - latest_market_date).days > 7:
            return data, []

        valid_rows = aligned[BENCHMARK_FEATURES].notna().all(axis=1)
        if int(valid_rows.sum()) < max(200, int(len(data) * 0.60)) or not bool(valid_rows.iloc[-1]):
            return data, []
        for column in BENCHMARK_FEATURES:
            data[column] = aligned[column].to_numpy()
        return data, list(BENCHMARK_FEATURES)
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return data, []



def _canonicalise_daily_ohlcv(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Return one clean, unique, chronological daily OHLCV frame.

    Positional purging and selection-period metadata both rely on this exact
    row order, so all daily entry points share the same normalisation.
    """
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("No market observations are available.")
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Market history is missing required columns: " + ", ".join(missing))
    source = frame.copy()
    try:
        source.index = pd.DatetimeIndex(pd.to_datetime(source.index, errors="coerce"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Market history index must contain sortable date/time values.") from exc
    source = source.loc[~pd.isna(source.index)].sort_index()
    source = source.loc[~source.index.duplicated(keep="last")].copy()
    for column in required:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    source = source.dropna(subset=required)
    source = source.loc[(source["Close"] > 0) & (source["Open"] > 0)].copy()
    if source.empty:
        raise ValueError("No valid OHLCV observations are available.")
    return source


def _prepare_forecast_data(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
    benchmark_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Prepare causal features and forward labels while retaining original bar positions."""
    source = _canonicalise_daily_ohlcv(frame)

    data = build_features(source)
    if data.empty:
        raise ValueError("Unable to build model features from the supplied history.")

    # Keep original bar positions for purging even if news coverage filters rows.
    data["_original_position"] = np.arange(len(data), dtype=int)
    data["target"] = data.Close.shift(-horizon) / data.Close - 1
    features = list(PRICE_FEATURES)

    data, benchmark_columns = _add_benchmark_features(data, benchmark_frame)
    features.extend(benchmark_columns)

    if news_features is not None:
        news_aligned = news_features.reindex(data.index)
        if "news_coverage" not in news_aligned.columns:
            raise ValueError("News feature coverage flag is missing.")
        covered_mask = (
            pd.to_numeric(news_aligned["news_coverage"], errors="coerce")
            .fillna(0)
            .gt(0)
        )
        data = data.loc[covered_mask].copy()
        news_aligned = news_aligned.loc[covered_mask]
        for column in FORECAST_NEWS_FEATURES + ["news_coverage"]:
            if column in news_aligned.columns:
                data[column] = news_aligned[column].to_numpy()

        if include_news:
            missing_news = [
                column for column in FORECAST_NEWS_FEATURES
                if column not in data.columns
            ]
            if missing_news:
                raise ValueError(
                    "Required timestamped news features are missing: "
                    + ", ".join(missing_news)
                )
            features.extend(FORECAST_NEWS_FEATURES)
    elif include_news:
        raise ValueError(
            "News inputs were requested but no timestamped news feature frame was supplied."
        )

    clean = data.dropna(subset=features + ["target"]).copy()
    return data, features, clean


def _build_forecast_model(model_name: str):
    """Create a conservatively regularised estimator with reproducible settings."""
    extra_trees = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=8,
        max_features=0.80,
        n_jobs=-1,
        random_state=37,
    )
    gradient = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.045,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        l2_regularization=4.0,
        # sklearn's internal early-stopping split is random, not chronological.
        # Keep the fixed iteration budget and let the outer walk-forward folds
        # provide the time-aware validation instead.
        early_stopping=False,
        random_state=37,
    )
    ridge = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=12.0),
    )
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=120, max_depth=6, min_samples_leaf=8,
            max_features=0.80, max_samples=0.85, n_jobs=-1,
            random_state=37,
        )
    if model_name == "Extra Trees":
        return extra_trees
    if model_name == "Gradient Boosting":
        return gradient
    if model_name == "Ridge Regression":
        return ridge
    if model_name == "Robust Ensemble":
        return VotingRegressor(
            estimators=[
                ("extra_trees", extra_trees),
                ("gradient", gradient),
                ("ridge", ridge),
            ],
            weights=[1.0, 1.0, 1.0],
            n_jobs=1,
        )
    raise ValueError("Unknown model selection.")


def _forecast_importance(model: Any, model_name: str) -> Any:
    importance = getattr(model, "feature_importances_", None)
    if importance is not None:
        return importance
    if model_name == "Ridge Regression":
        try:
            return np.abs(model[-1].coef_)
        except Exception:
            return None
    if model_name == "Robust Ensemble":
        try:
            tree_importances = [
                np.asarray(estimator.feature_importances_, dtype=float)
                for estimator in model.estimators_
                if hasattr(estimator, "feature_importances_")
            ]
            return np.mean(tree_importances, axis=0) if tree_importances else None
        except Exception:
            return None
    return None


def run_forecast(
    frame: pd.DataFrame,
    horizon: int,
    model_name: str,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
    target_end_before_position: int | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit and evaluate a forecast with purged walk-forward model selection.

    When target_end_before_position is supplied, development scoring requires
    two expanding chronological folds. Otherwise, a separate final
    chronological holdout is retained for one-time evaluation. After metrics
    are recorded, the estimator is refit on every labelled row available as of
    the current date before it predicts the latest feature row.
    """
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    data, features, clean = _prepare_forecast_data(
        frame, horizon, news_features, include_news, benchmark_frame
    )
    if target_end_before_position is not None:
        boundary = int(target_end_before_position)
        clean = clean.loc[
            clean["_original_position"] + int(horizon) < boundary
        ].copy()

    if len(clean) < max(200, horizon + 180):
        raise ValueError(
            f"Not enough clean observations for a {horizon}-bar forecast. "
            "Select a longer history window or a shorter horizon."
        )

    fold_metrics: list[dict[str, float | int]] = []
    fold_actual: list[np.ndarray] = []
    fold_predictions: list[np.ndarray] = []
    fold_indices: list[pd.Index] = []

    if target_end_before_position is not None:
        # Two chronological validation blocks. Training labels are purged
        # by the forecast horizon measured in original trading bars.
        n_rows = len(clean)
        block_size = max(25, int(n_rows * 0.10))
        for start_fraction in (0.58, 0.76):
            start_idx = int(n_rows * start_fraction)
            end_idx = min(n_rows, start_idx + block_size)
            if end_idx - start_idx < 25:
                continue
            test = clean.iloc[start_idx:end_idx]
            test_start_position = int(test["_original_position"].iloc[0])
            train = clean.loc[
                clean["_original_position"] < (test_start_position - horizon)
            ]
            if len(train) < 120 or len(test) < 25:
                continue
            fold_model = _build_forecast_model(model_name)
            fold_model.fit(train[features], train["target"])
            fold_prediction = np.asarray(fold_model.predict(test[features]), dtype=float)
            fold_target = test["target"].to_numpy(dtype=float)
            fold_directional = float(
                np.mean(np.sign(fold_target) == np.sign(fold_prediction))
            )
            fold_actual.append(fold_target)
            fold_predictions.append(fold_prediction)
            fold_indices.append(test.index)
            fold_metrics.append({
                "train_count": int(len(train)),
                "test_count": int(len(test)),
                "mae": float(mean_absolute_error(fold_target, fold_prediction)),
                "baseline_mae": float(mean_absolute_error(fold_target, np.zeros(len(fold_target)))),
                "directional_accuracy": fold_directional,
                "directional_baseline_accuracy": _directional_baseline_accuracy(fold_target),
            })

    if target_end_before_position is not None and len(fold_actual) < 2:
        raise ValueError(
            "Both purged development folds must be available; refusing to use a fallback holdout for model selection."
        )

    if target_end_before_position is None:
        # Independent final chronological holdout.
        split = int(len(clean) * 0.80)
        if split >= len(clean):
            raise ValueError("Not enough observations for a chronological holdout.")
        test_start_position = int(clean["_original_position"].iloc[split])
        train = clean.loc[
            clean["_original_position"] < (test_start_position - horizon)
        ]
        test = clean.iloc[split:]
        if len(train) < 120 or len(test) < 25:
            raise ValueError("Not enough observations after the chronological purge gap.")
        validation_model = _build_forecast_model(model_name)
        validation_model.fit(train[features], train["target"])
        prediction = np.asarray(validation_model.predict(test[features]), dtype=float)
        actual = test["target"].to_numpy(dtype=float)
        fold_actual = [actual]
        fold_predictions = [prediction]
        fold_indices = [test.index]
        fold_metrics = [{
            "train_count": int(len(train)),
            "test_count": int(len(test)),
            "mae": float(mean_absolute_error(actual, prediction)),
            "baseline_mae": float(mean_absolute_error(actual, np.zeros(len(actual)))),
            "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(prediction))),
            "directional_baseline_accuracy": _directional_baseline_accuracy(actual),
        }]
        evaluation_start = str(test.index.min())
        evaluation_end = str(test.index.max())
        validation_folds = 1
    else:
        actual = np.concatenate(fold_actual)
        prediction = np.concatenate(fold_predictions)
        flattened_index = fold_indices[0]
        for index in fold_indices[1:]:
            flattened_index = flattened_index.append(index)
        evaluation_start = str(flattened_index.min()) if len(flattened_index) else str(clean.index.min())
        evaluation_end = str(flattened_index.max()) if len(flattened_index) else str(clean.index.max())
        validation_folds = len(fold_metrics)

    residual = actual - prediction
    low_residual, high_residual = np.quantile(residual, [0.10, 0.90]) if len(residual) >= 10 else (np.nan, np.nan)
    close_series = pd.to_numeric(data["Close"], errors="coerce").dropna()
    if close_series.empty:
        raise ValueError("No valid closing prices are available.")
    spot = float(close_series.iloc[-1])

    # Refit for the current prediction using all labels that are observable
    # as of the latest bar. Holdout predictions above remain untouched.
    model = _build_forecast_model(model_name)
    model.fit(clean[features], clean["target"])
    latest_rows = data.dropna(subset=features)
    if latest_rows.empty:
        raise ValueError("Latest feature row is incomplete.")
    latest_features = latest_rows[features].iloc[[-1]]
    estimated_return = float(model.predict(latest_features)[0])
    importance = _forecast_importance(model, model_name)

    mae = float(mean_absolute_error(actual, prediction))
    baseline_mae = float(mean_absolute_error(actual, np.zeros(len(actual))))
    directional_accuracy = float(np.mean(np.sign(actual) == np.sign(prediction)))
    directional_baseline_accuracy = _directional_baseline_accuracy(actual)
    fold_gains = [
        (float(metric["baseline_mae"]) - float(metric["mae"])) / max(float(metric["baseline_mae"]), 1e-12)
        for metric in fold_metrics
    ]
    return {
        "spot": spot,
        "estimate": spot * (1 + estimated_return),
        "return": estimated_return,
        "empirical_low": spot * (1 + estimated_return + low_residual) if np.isfinite(low_residual) else np.nan,
        "empirical_high": spot * (1 + estimated_return + high_residual) if np.isfinite(high_residual) else np.nan,
        "mae": mae,
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "baseline_mae": baseline_mae,
        "directional_accuracy": directional_accuracy,
        "directional_baseline_accuracy": directional_baseline_accuracy,
        "test_index": flattened_index if "flattened_index" in locals() else fold_indices[0],
        "evaluation_start": evaluation_start,
        "evaluation_end": evaluation_end,
        "actual": actual,
        "predicted": prediction,
        "test_count": int(len(actual)),
        "importance": importance,
        "features": features,
        "news_used": bool(include_news),
        "news_coverage_sessions": int(len(clean)) if news_features is not None else 0,
        "validation_folds": int(validation_folds),
        "fold_metrics": fold_metrics,
        "fold_relative_mae_gain_std": float(np.std(fold_gains)) if len(fold_gains) > 1 else 0.0,
        "final_training_observations": int(len(clean)),
        "evaluation_scheme": "Purged expanding walk-forward folds" if target_end_before_position is not None else "Purged chronological final holdout",
        "benchmark_features_used": bool(any(feature in features for feature in BENCHMARK_FEATURES)),
    }


def _holdout_start_position(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    include_news: bool = False,
    benchmark_frame: pd.DataFrame | None = None,
) -> int:
    """Return the first original bar in a given final holdout sample."""
    _, _, clean = _prepare_forecast_data(
        frame, horizon, news_features, include_news, benchmark_frame
    )
    if len(clean) < max(200, horizon + 180):
        raise ValueError("Not enough observations to establish a final holdout.")

    split = int(len(clean) * 0.8)
    test_start_position = int(clean["_original_position"].iloc[split])
    train = clean.loc[
        clean["_original_position"] < (test_start_position - horizon)
    ]
    test = clean.iloc[split:]
    if len(train) < 120 or len(test) < 25:
        raise ValueError(
            "Not enough observations after the final holdout purge gap."
        )
    return test_start_position


def _selection_boundary(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> int:
    """Find a conservative bar boundary before each possible final test sample."""
    boundaries: list[int] = []
    samples = [(None, False)]
    if news_features is not None and not news_features.empty:
        samples.extend([
            (news_features, False),
            (news_features, True),
        ])

    for aligned_news, include_news in samples:
        try:
            boundaries.append(
                _holdout_start_position(
                    frame, horizon, aligned_news, include_news, benchmark_frame
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    if not boundaries:
        raise ValueError(
            "Insufficient history to create separate model-selection and final-holdout periods."
        )
    # If a news-covered sample is available, reserve its earliest possible
    # holdout too, so model selection cannot consume those final test labels.
    return min(boundaries)

def intraday_signal_decision(
    forecast_result: Mapping[str, Any] | None,
    verdict: Mapping[str, Any] | None,
    entry_price: float,
    atr: float,
    neutral_band: float = 0.0015,
    atr_multiple: float = 1.5,
) -> dict[str, Any]:
    """Classify an intraday forecast without bypassing the holdout gate.

    A failed validation is reported as a directional WATCH when the forecast
    is directional and the projected move clears the risk-distance filter.
    It is never promoted to BUY/SELL. Neutral, conflicting or too-small moves
    remain NO TRADE, with a stock-specific reason.
    """
    result = forecast_result or {}
    view = verdict or {}
    entry = safe_num(entry_price)
    volatility = safe_num(atr)
    estimate = safe_num(result.get("estimate"))
    expected_return = safe_num(result.get("return"))

    if not all(np.isfinite(value) and value > 0 for value in (entry, volatility, estimate)):
        return {
            "action": "UNAVAILABLE",
            "direction": 0,
            "is_tradeable": False,
            "projected_move": np.nan,
            "minimum_move": np.nan,
            "reason": "Entry, forecast estimate or ATR is unavailable.",
            "validation_passed": False,
            "validation_detail": "Validation metrics unavailable.",
        }

    if not np.isfinite(expected_return):
        expected_return = estimate / entry - 1.0
    projected_move = estimate / entry - 1.0
    raw_tilt = str(view.get("raw_tilt", "UNAVAILABLE")).upper()
    direction = 1 if raw_tilt == "BULLISH" else -1 if raw_tilt == "BEARISH" else 0
    # Require both development walk-forward validation and the untouched final
    # holdout to pass before a live BUY/SELL action can be issued.
    # Missing development-validation metadata must fail closed: absence of
    # evidence is not treated as a successful model gate.
    development_passed = bool(result.get("selection_validation_passed", False))
    validation_passed = bool(view.get("validation_passed", False)) and development_passed
    if not development_passed and bool(view.get("validation_passed", False)):
        view_validation_note = (
            "The final holdout passed, but the independent development folds "
            "did not all beat both the zero-return MAE and majority-direction baselines."
        )
    else:
        view_validation_note = str(view.get("validation_note") or "The independent validation gates were not both passed.")
    risk_distance = atr_multiple * volatility
    minimum_move = max(neutral_band * entry, risk_distance)

    mae = safe_num(result.get("mae"))
    baseline_mae = safe_num(result.get("baseline_mae"))
    directional_accuracy = safe_num(result.get("directional_accuracy"))
    directional_baseline = safe_num(result.get("directional_baseline_accuracy"))
    test_count_value = safe_num(result.get("test_count"))
    test_count = int(test_count_value) if np.isfinite(test_count_value) and test_count_value > 0 else 0
    metric_parts: list[str] = []
    if np.isfinite(directional_accuracy):
        direction_text = f"direction accuracy {directional_accuracy:.1%}"
        if np.isfinite(directional_baseline):
            direction_text += f" vs majority baseline {directional_baseline:.1%}"
        metric_parts.append(direction_text)
    if np.isfinite(mae) and np.isfinite(baseline_mae):
        metric_parts.append(f"MAE {mae:.3%} vs zero-return baseline {baseline_mae:.3%}")
    if test_count > 0:
        metric_parts.append(f"{test_count} holdout bars")
    validation_detail = " · ".join(metric_parts) or str(
        view.get("validation_note") or "Validation metrics unavailable."
    )

    if direction == 0:
        action = "NO TRADE"
        reason = (
            f"Forecast is neutral ({expected_return:+.2%}); the directional band is "
            f"±{neutral_band:.2%}."
        )
    elif direction * (estimate - entry) <= 0:
        action = "NO TRADE"
        side = "bullish" if direction > 0 else "bearish"
        reason = f"The {side} model direction conflicts with the projected price relative to entry."
    elif abs(estimate - entry) < minimum_move:
        action = "NO TRADE"
        reason = (
            f"Projected move {abs(projected_move):.2%} is below the required "
            f"risk-distance threshold {minimum_move / entry:.2%}."
        )
    elif not validation_passed:
        action = "BULLISH WATCH" if direction > 0 else "BEARISH WATCH"
        validation_note = view_validation_note
        reason = (
            f"Directional setup detected, but not validated: {validation_note} "
            "Watch only; no trade levels are issued."
        )
    else:
        action = "BUY" if direction > 0 else "SELL"
        reason = "Holdout validation passed and the projected move clears the risk-distance threshold."

    return {
        "action": action,
        "direction": direction,
        "is_tradeable": action in {"BUY", "SELL"},
        "projected_move": float(projected_move),
        "minimum_move": float(minimum_move),
        "reason": reason,
        "validation_passed": validation_passed,
        "validation_detail": validation_detail,
    }


def forecast_verdict(result: dict[str, Any], neutral_band: float) -> dict[str, Any]:
    """Turn a model return estimate into a cautious, validation-aware verdict."""
    expected_return = float(result.get("return", np.nan))
    mae = float(result.get("mae", np.nan))
    baseline_mae = float(result.get("baseline_mae", np.nan))
    directional_accuracy = float(result.get("directional_accuracy", np.nan))
    directional_baseline = safe_num(result.get("directional_baseline_accuracy"))
    if not np.isfinite(directional_baseline) and result.get("actual") is not None:
        directional_baseline = _directional_baseline_accuracy(result.get("actual"))

    if not np.isfinite(expected_return):
        raw_tilt = "UNAVAILABLE"
    elif expected_return > neutral_band:
        raw_tilt = "BULLISH"
    elif expected_return < -neutral_band:
        raw_tilt = "BEARISH"
    else:
        raw_tilt = "NEUTRAL"

    beats_baseline = (
        np.isfinite(mae)
        and np.isfinite(baseline_mae)
        and mae < baseline_mae
    )
    directional_threshold = max(0.50, directional_baseline) if np.isfinite(directional_baseline) else 0.50
    directional_edge = (
        np.isfinite(directional_accuracy)
        and directional_accuracy > directional_threshold + 0.01
    )

    # Require consistency across development folds. A strong pooled score
    # should not conceal a fold that materially fails both baselines.
    fold_metrics = result.get("fold_metrics") or []
    fold_consistency = True
    if len(fold_metrics) > 1:
        fold_consistency = all(
            safe_num(item.get("mae")) < safe_num(item.get("baseline_mae"))
            and safe_num(item.get("directional_accuracy"))
            > max(
                0.50,
                safe_num(item.get("directional_baseline_accuracy"))
                if np.isfinite(safe_num(item.get("directional_baseline_accuracy")))
                else 0.50,
            ) + 0.01
            for item in fold_metrics
        )
    development_gate_supplied = "selection_validation_passed" in result
    development_gate_passed = bool(result.get("selection_validation_passed", True))
    validation_passed = (
        beats_baseline
        and directional_edge
        and fold_consistency
        and development_gate_passed
    )
    verdict = raw_tilt if validation_passed else "INCONCLUSIVE"

    if validation_passed:
        validation_note = (
            "MAE beat the zero-return baseline, directional accuracy beat the "
            "majority-direction baseline by more than one percentage point, "
            "and all development folds passed."
        )
    elif not beats_baseline and not directional_edge:
        validation_note = (
            "The model did not beat the zero-return MAE baseline and did not "
            "beat the majority-direction accuracy baseline by more than one percentage point."
        )
    elif not beats_baseline:
        validation_note = "The model did not beat the zero-return baseline on holdout MAE."
    elif not directional_edge:
        validation_note = (
            f"Directional accuracy did not exceed the majority-direction baseline "
            f"({directional_threshold:.1%}) by more than one percentage point."
        )
    elif development_gate_supplied and not development_gate_passed:
        validation_note = str(
            result.get("selection_validation_note")
            or "The development model-selection validation gates did not pass."
        )
    else:
        validation_note = "Pooled metrics passed, but at least one development fold failed the validation gates."

    return {
        "verdict": verdict,
        "raw_tilt": raw_tilt,
        "validation_passed": validation_passed,
        "validation_note": validation_note,
    }

def _choose_best_forecast_in_sample(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    target_end_before_position: int | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Choose a model using only pre-final-holdout walk-forward development folds."""
    candidates = [
        "Extra Trees", "Gradient Boosting",
        "Ridge Regression", "Robust Ensemble",
    ]

    def select_candidate(
        aligned_news: pd.DataFrame | None = None,
        use_news: bool = False,
    ) -> dict[str, Any]:
        tested: list[dict[str, Any]] = []
        errors: list[str] = []
        for name in candidates:
            try:
                result = run_forecast(
                    frame, horizon, name,
                    news_features=aligned_news,
                    include_news=use_news,
                    target_end_before_position=target_end_before_position,
                    benchmark_frame=benchmark_frame,
                )
                result["selected_model"] = name
                tested.append(result)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if not tested:
            raise ValueError("No forecasting model could be validated. " + "; ".join(errors[:2]))

        def candidate_rank(result: dict[str, Any]) -> tuple[float, ...]:
            mae = safe_num(result.get("mae"))
            baseline_mae = safe_num(result.get("baseline_mae"))
            directional = safe_num(result.get("directional_accuracy"))
            beats_baseline = np.isfinite(mae) and np.isfinite(baseline_mae) and mae < baseline_mae
            directional_baseline = safe_num(result.get("directional_baseline_accuracy"))
            directional_threshold = max(0.50, directional_baseline) if np.isfinite(directional_baseline) else 0.50
            directional_edge = np.isfinite(directional) and directional > directional_threshold + 0.01
            fold_metrics = result.get("fold_metrics") or []
            folds_passed = all(
                safe_num(item.get("mae")) < safe_num(item.get("baseline_mae"))
                and safe_num(item.get("directional_accuracy"))
                > max(
                    0.50,
                    safe_num(item.get("directional_baseline_accuracy"))
                    if np.isfinite(safe_num(item.get("directional_baseline_accuracy")))
                    else 0.50,
                ) + 0.01
                for item in fold_metrics
            ) if fold_metrics else False
            validated = beats_baseline and directional_edge and folds_passed
            relative_improvement = (
                (baseline_mae - mae) / max(abs(baseline_mae), 1e-12)
                if np.isfinite(mae) and np.isfinite(baseline_mae) else -np.inf
            )
            stability = safe_num(result.get("fold_relative_mae_gain_std"))
            stability = stability if np.isfinite(stability) else np.inf
            return (
                0.0 if validated else 1.0,
                0.0 if beats_baseline else 1.0,
                -relative_improvement,
                stability,
                -directional if np.isfinite(directional) else 1.0,
                mae if np.isfinite(mae) else np.inf,
            )

        return min(tested, key=candidate_rank)

    baseline = select_candidate()
    baseline["news_used"] = False
    baseline["news_model_status"] = "News archive is not yet sufficient; this forecast uses price, technical and available market-regime features."
    if news_features is None or news_features.empty:
        return baseline

    aligned = news_features.reindex(pd.DatetimeIndex(frame.index))
    coverage = pd.to_numeric(aligned.get("news_coverage"), errors="coerce").fillna(0).gt(0)
    covered_sessions = int(coverage.sum())
    active_sessions = int(
        (coverage & pd.to_numeric(aligned.get("news_volume_7d"), errors="coerce").fillna(0).gt(0)).sum()
    ) if "news_volume_7d" in aligned else 0
    latest_is_covered = bool(coverage.iloc[-1]) if len(coverage) else False
    minimum_sessions = max(
        200, int(horizon) + 180,
        int(math.ceil((120 + int(horizon)) / 0.8)),
    )
    minimum_active_sessions = 20
    if covered_sessions < minimum_sessions or active_sessions < minimum_active_sessions or not latest_is_covered:
        baseline["news_coverage_sessions"] = covered_sessions
        baseline["news_active_sessions"] = active_sessions
        baseline["news_model_status"] = (
            f"News model learning phase: {covered_sessions}/{minimum_sessions} timestamp-covered sessions "
            f"and {active_sessions}/{minimum_active_sessions} sessions with news. "
            "Forecast remains price/technical/market-regime-only until sufficient point-in-time history is available."
        )
        return baseline

    selected_name = baseline["selected_model"]
    try:
        matched_price = run_forecast(
            frame, horizon, selected_name,
            news_features=aligned, include_news=False,
            target_end_before_position=target_end_before_position,
            benchmark_frame=benchmark_frame,
        )
        news_candidate = run_forecast(
            frame, horizon, selected_name,
            news_features=aligned, include_news=True,
            target_end_before_position=target_end_before_position,
            benchmark_frame=benchmark_frame,
        )
    except Exception as exc:
        baseline["news_model_status"] = f"News features are archived, but the matched news comparison could not be completed: {exc}"
        return baseline

    mae_improved = news_candidate["mae"] < matched_price["mae"] * 0.995
    direction_not_worse = news_candidate["directional_accuracy"] >= matched_price["directional_accuracy"] - 0.01
    if mae_improved and direction_not_worse and news_candidate["mae"] < news_candidate["baseline_mae"]:
        news_candidate["selected_model"] = selected_name
        news_candidate["news_used"] = True
        news_candidate["news_coverage_sessions"] = covered_sessions
        news_candidate["news_active_sessions"] = active_sessions
        news_candidate["news_model_status"] = (
            "Timestamped news features improved matched walk-forward MAE by "
            f"{(matched_price['mae'] - news_candidate['mae']) / max(matched_price['mae'], 1e-12):.1%}; "
            "directional accuracy did not materially deteriorate."
        )
        return news_candidate

    baseline["news_coverage_sessions"] = covered_sessions
    baseline["news_active_sessions"] = active_sessions
    baseline["news_model_status"] = (
        "News history was sufficient to test, but it did not improve matched walk-forward performance. "
        "The price/technical/market-regime model was retained."
    )
    return baseline


def choose_best_forecast(
    frame: pd.DataFrame,
    horizon: int,
    news_features: pd.DataFrame | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Select on multi-fold development history, then evaluate once on a final holdout."""
    frame = _canonicalise_daily_ohlcv(frame)
    boundary = _selection_boundary(frame, horizon, news_features, benchmark_frame)
    selected = _choose_best_forecast_in_sample(
        frame,
        horizon,
        news_features=news_features,
        target_end_before_position=boundary,
        benchmark_frame=benchmark_frame,
    )
    selected_model = str(selected["selected_model"])
    selected_news = bool(selected.get("news_used", False))

    try:
        evaluated = run_forecast(
            frame,
            horizon,
            selected_model,
            news_features=news_features if selected_news else None,
            include_news=selected_news,
            benchmark_frame=benchmark_frame,
        )
    except Exception as exc:
        if not selected_news:
            raise
        evaluated = run_forecast(frame, horizon, selected_model, benchmark_frame=benchmark_frame)
        selected_news = False
        selected["selection_validation_passed"] = False
        selected["selection_validation_note"] = (
            "The news model was selected during development, but the final holdout "
            "required a price-only fallback. Its development validation is not "
            "treated as validation of the fallback model."
        )
        evaluated["news_model_status"] = (
            "News was selected during development, but the final holdout did not "
            f"support the news sample ({exc}). The price/market-regime version was evaluated instead."
        )

    evaluated["selected_model"] = selected_model
    evaluated["selection_test_count"] = int(selected.get("test_count", 0))
    evaluated["selection_validation_passed"] = bool(
        selected.get(
            "selection_validation_passed",
            forecast_verdict(selected, 0.0).get("validation_passed", False),
        )
    )
    evaluated["selection_validation_folds"] = int(selected.get("validation_folds", 0))
    evaluated["selection_fold_metrics"] = selected.get("fold_metrics", [])
    evaluated["selection_period_end"] = str(frame.index[boundary - 1])
    evaluated["news_used"] = selected_news
    evaluated["evaluation_scheme"] = (
        "Nested validation: multi-period purged walk-forward model selection, "
        "followed by one untouched chronological final holdout."
    )
    if selected_news and not evaluated.get("news_model_status"):
        evaluated["news_model_status"] = (
            "Timestamped news features were selected on development walk-forward folds "
            "and evaluated on a separate final chronological holdout."
        )
    return evaluated



# =============================================================================
# INTRADAY FORECASTING (session-aware 5-minute model)
# =============================================================================
INTRADAY_FEATURE_VERSION = "2.1"
INTRADAY_BASE_FEATURES = [
    "bar_ret_1", "bar_ret_2", "bar_ret_3", "bar_ret_6", "bar_ret_12",
    "realized_vol_6", "realized_vol_12", "realized_vol_24",
    "realized_downside_vol_12", "realized_downside_vol_24",
    "volatility_ratio_6_24", "return_skew_12",
    "trend_efficiency_6", "trend_efficiency_12",
    "range_mean_6", "range_mean_12", "atr_scaled_14",
    "body_pct", "upper_wick_pct", "lower_wick_pct", "close_location",
    "vwap_distance", "session_open_return", "session_high_distance",
    "session_low_distance", "opening_range_pct", "opening_breakout_up",
    "opening_breakout_down", "overnight_gap", "slot_volume_ratio",
    "volume_momentum_3", "rsi_7", "time_sin", "time_cos",
    "weekday_sin", "weekday_cos",
]
INTRADAY_BENCHMARK_FEATURES = [
    "market_ret_1", "market_ret_3", "market_ret_6", "market_ret_12",
    "market_volatility_12", "relative_ret_3", "relative_ret_6", "relative_ret_12",
]

def _normalise_intraday_bars(
    frame: pd.DataFrame | None,
    *,
    require_ohlcv: bool = True,
) -> pd.DataFrame:
    """Normalize bars to Asia/Kolkata wall time and retain NSE regular-session rows only."""
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    data = frame.copy()
    data.columns = [str(column).title() for column in data.columns]
    required = ["Close"] if not require_ohlcv else ["Open", "High", "Low", "Close", "Volume"]
    if any(column not in data.columns for column in required):
        return pd.DataFrame()
    try:
        index = pd.DatetimeIndex(pd.to_datetime(data.index, errors="coerce"))
        if index.tz is not None:
            index = index.tz_convert("Asia/Kolkata").tz_localize(None)
        data.index = index
    except Exception:
        return pd.DataFrame()
    data = data.loc[~pd.isna(data.index)].sort_index()
    data = data.loc[~data.index.duplicated(keep="last")].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    data = data.loc[data["Close"] > 0]
    if require_ohlcv:
        data = data.loc[
            (data["Open"] > 0) & (data["High"] > 0) & (data["Low"] > 0)
            & (data["High"] >= data[["Open", "Close"]].max(axis=1))
            & (data["Low"] <= data[["Open", "Close"]].min(axis=1))
            & (data["High"] >= data["Low"]) & (data["Volume"] >= 0)
        ]
    minute_of_day = data.index.hour * 60 + data.index.minute
    data = data.loc[(minute_of_day >= 9 * 60 + 15) & (minute_of_day < 15 * 60 + 30)].copy()
    return data

def _intraday_interval_minutes(index: pd.DatetimeIndex) -> int:
    """Infer the bar interval from within-session differences, ignoring overnight gaps."""
    if len(index) < 3:
        raise ValueError("Too few intraday timestamps to infer the candle interval.")
    sessions = pd.Series(index.normalize(), index=index)
    stamps = pd.Series(index, index=index)
    gaps = stamps.groupby(sessions).diff().dt.total_seconds().div(60.0).dropna()
    gaps = gaps.loc[(gaps > 0) & (gaps <= 60)]
    if gaps.empty:
        raise ValueError("Intraday candle interval could not be determined.")
    interval = int(round(float(gaps.median())))
    if interval < 1 or interval > 15:
        raise ValueError(f"Unsupported intraday candle interval ({interval} minutes). Use 1–15 minute candles.")
    return interval

def _add_intraday_benchmark_features(
    data: pd.DataFrame,
    benchmark_frame: pd.DataFrame | None,
    interval_minutes: int,
    stock_returns: Mapping[str, pd.Series],
) -> tuple[pd.DataFrame, list[str]]:
    """Align lagged NIFTY intraday returns with backward as-of matching only."""
    benchmark = _normalise_intraday_bars(benchmark_frame, require_ohlcv=False)
    if benchmark.empty or len(benchmark) < 100:
        return data, []
    try:
        market_index = pd.DatetimeIndex(benchmark.index)
        market_sessions = pd.Series(market_index.normalize(), index=market_index)
        market_close = pd.to_numeric(benchmark["Close"], errors="coerce")
        market_features = pd.DataFrame(index=market_index)
        for lag in (1, 3, 6, 12):
            market_features[f"market_ret_{lag}"] = market_close.groupby(market_sessions).pct_change(lag)
        market_one = market_close.groupby(market_sessions).pct_change()
        market_features["market_volatility_12"] = market_one.groupby(market_sessions).transform(
            lambda values: values.rolling(12, min_periods=8).std()
        )
        left = pd.DataFrame({"_timestamp": pd.DatetimeIndex(data.index)})
        right = market_features.reset_index(names="_timestamp")
        aligned = pd.merge_asof(
            left.sort_values("_timestamp"),
            right.sort_values("_timestamp"),
            on="_timestamp",
            direction="backward",
            tolerance=pd.Timedelta(minutes=max(10, interval_minutes * 2)),
        ).set_index("_timestamp").reindex(data.index)
        for lag in (3, 6, 12):
            aligned[f"relative_ret_{lag}"] = stock_returns[f"bar_ret_{lag}"] - aligned[f"market_ret_{lag}"]
        valid = aligned[INTRADAY_BENCHMARK_FEATURES].notna().all(axis=1)
        if int(valid.sum()) < max(100, int(len(data) * 0.60)) or not bool(valid.iloc[-1]):
            return data, []
        for column in INTRADAY_BENCHMARK_FEATURES:
            data[column] = aligned[column].to_numpy()
        return data, list(INTRADAY_BENCHMARK_FEATURES)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return data, []

def build_intraday_features(
    frame: pd.DataFrame,
    benchmark_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Create causal, session-aware features for short-horizon NSE cash forecasting."""
    data = _normalise_intraday_bars(frame, require_ohlcv=True)
    if data.empty or len(data) < 250:
        raise ValueError("Not enough valid regular-session OHLCV candles for intraday modelling.")
    interval = _intraday_interval_minutes(pd.DatetimeIndex(data.index))
    index = pd.DatetimeIndex(data.index)
    sessions = pd.Series(index.normalize(), index=index)
    minute_of_day = index.hour * 60 + index.minute
    slots = pd.Series(np.rint((minute_of_day - (9 * 60 + 15)) / interval).astype(int), index=index)

    open_price = pd.to_numeric(data["Open"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    close = pd.to_numeric(data["Close"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce").fillna(0.0)
    grouped_close = close.groupby(sessions)
    returns: dict[str, pd.Series] = {}
    for lag in (1, 2, 3, 6, 12):
        returns[f"bar_ret_{lag}"] = grouped_close.pct_change(lag)
        data[f"bar_ret_{lag}"] = returns[f"bar_ret_{lag}"]

    one_bar_return = returns["bar_ret_1"]
    for window in (6, 12, 24):
        data[f"realized_vol_{window}"] = one_bar_return.groupby(sessions).transform(
            lambda values: values.rolling(window, min_periods=max(4, window // 2)).std()
        )
    downside_returns = one_bar_return.clip(upper=0.0)
    for window in (12, 24):
        data[f"realized_downside_vol_{window}"] = downside_returns.pow(2).groupby(sessions).transform(
            lambda values: np.sqrt(values.rolling(window, min_periods=max(6, window // 2)).mean())
        )
    data["volatility_ratio_6_24"] = (
        data["realized_vol_6"] / data["realized_vol_24"].replace(0, np.nan)
    )
    data["return_skew_12"] = one_bar_return.groupby(sessions).transform(
        lambda values: values.rolling(12, min_periods=8).skew()
    )
    for window in (6, 12):
        net_move = close.groupby(sessions).diff(window).abs()
        path_length = one_bar_return.abs().groupby(sessions).transform(
            lambda values: values.rolling(window, min_periods=max(4, window // 2)).sum()
        )
        # Normalise the absolute price move into return units for scale stability.
        data[f"trend_efficiency_{window}"] = (
            (net_move / close.groupby(sessions).shift(window).replace(0, np.nan))
            / path_length.replace(0, np.nan)
        )
    bar_range = (high - low) / close.replace(0, np.nan)
    data["range_mean_6"] = bar_range.groupby(sessions).transform(
        lambda values: values.rolling(6, min_periods=4).mean()
    )
    data["range_mean_12"] = bar_range.groupby(sessions).transform(
        lambda values: values.rolling(12, min_periods=7).mean()
    )
    prior_close = close.groupby(sessions).shift(1)
    true_range = pd.concat(
        [(high - low), (high - prior_close).abs(), (low - prior_close).abs()], axis=1
    ).max(axis=1)
    atr_14 = true_range.groupby(sessions).transform(
        lambda values: values.rolling(14, min_periods=7).mean()
    )
    data["atr_scaled_14"] = atr_14 / close.replace(0, np.nan)
    data["_atr_14"] = atr_14

    candle_range = (high - low).replace(0, np.nan)
    body_high = pd.concat([open_price, close], axis=1).max(axis=1)
    body_low = pd.concat([open_price, close], axis=1).min(axis=1)
    data["body_pct"] = (close - open_price) / open_price.replace(0, np.nan)
    data["upper_wick_pct"] = (high - body_high) / close.replace(0, np.nan)
    data["lower_wick_pct"] = (body_low - low) / close.replace(0, np.nan)
    data["close_location"] = ((close - low) / candle_range).clip(0, 1)

    typical = (high + low + close) / 3.0
    cumulative_volume = volume.groupby(sessions).cumsum()
    cumulative_turnover = (typical * volume).groupby(sessions).cumsum()
    vwap = cumulative_turnover / cumulative_volume.replace(0, np.nan)
    data["vwap_distance"] = close / vwap.replace(0, np.nan) - 1.0

    session_open = open_price.groupby(sessions).transform("first")
    session_high = high.groupby(sessions).cummax()
    session_low = low.groupby(sessions).cummin()
    data["session_open_return"] = close / session_open.replace(0, np.nan) - 1.0
    data["session_high_distance"] = close / session_high.replace(0, np.nan) - 1.0
    data["session_low_distance"] = close / session_low.replace(0, np.nan) - 1.0

    opening_bars = max(2, int(round(30 / interval)))
    opening_high = high.where(slots < opening_bars).groupby(sessions).cummax().groupby(sessions).ffill()
    opening_low = low.where(slots < opening_bars).groupby(sessions).cummin().groupby(sessions).ffill()
    data["opening_range_pct"] = opening_high / opening_low.replace(0, np.nan) - 1.0
    data["opening_breakout_up"] = close / opening_high.replace(0, np.nan) - 1.0
    data["opening_breakout_down"] = close / opening_low.replace(0, np.nan) - 1.0

    session_closes = close.groupby(sessions).last()
    previous_session_close = sessions.map(session_closes.shift(1))
    data["overnight_gap"] = session_open / previous_session_close.replace(0, np.nan) - 1.0

    slot_volume_median = volume.groupby(slots).transform(
        lambda values: values.shift(1).expanding(min_periods=4).median()
    )
    data["slot_volume_ratio"] = volume / slot_volume_median.replace(0, np.nan)
    data["volume_momentum_3"] = volume / volume.groupby(sessions).transform(
        lambda values: values.rolling(3, min_periods=2).mean()
    ).replace(0, np.nan) - 1.0

    delta = close.groupby(sessions).diff()
    gain = delta.clip(lower=0).groupby(sessions).transform(
        lambda values: values.ewm(alpha=1 / 7, adjust=False, min_periods=4).mean()
    )
    loss = (-delta.clip(upper=0)).groupby(sessions).transform(
        lambda values: values.ewm(alpha=1 / 7, adjust=False, min_periods=4).mean()
    )
    strength = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + strength))
    rsi.loc[(loss == 0) & (gain > 0)] = 100
    rsi.loc[(gain == 0) & (loss > 0)] = 0
    data["rsi_7"] = rsi / 100.0

    session_progress = slots.astype(float) * interval / 375.0
    data["time_sin"] = np.sin(2 * np.pi * session_progress)
    data["time_cos"] = np.cos(2 * np.pi * session_progress)
    weekday_progress = index.dayofweek.to_numpy(dtype=float) / 5.0
    data["weekday_sin"] = np.sin(2 * np.pi * weekday_progress)
    data["weekday_cos"] = np.cos(2 * np.pi * weekday_progress)

    features = list(INTRADAY_BASE_FEATURES)
    data, benchmark_columns = _add_intraday_benchmark_features(
        data, benchmark_frame, interval, returns
    )
    features.extend(benchmark_columns)

    # The forward label is deliberately confined to the same trading session.
    future_close = close.groupby(sessions).shift(-12)
    future_stamp = pd.Series(index, index=index).groupby(sessions).shift(-12)
    elapsed = (future_stamp - pd.Series(index, index=index)).dt.total_seconds().div(60.0)
    horizon_minutes = 12 * interval
    horizon_tolerance = max(2 * interval, 2)
    elapsed_matches_horizon = elapsed.between(
        max(interval, horizon_minutes - horizon_tolerance),
        horizon_minutes + horizon_tolerance,
        inclusive="both",
    )
    data["target"] = (future_close / close - 1.0).where(elapsed_matches_horizon)
    data["_session"] = sessions
    data["_slot"] = slots
    data["_original_timestamp"] = index
    data = data.replace([np.inf, -np.inf], np.nan)
    return data, features, interval

def _build_intraday_model(model_name: str):
    """Smaller, regularized estimators sized for the limited 1-month candle window."""
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=8.0))
    trees = ExtraTreesRegressor(
        n_estimators=90, max_depth=5, min_samples_leaf=10, max_features=0.75,
        n_jobs=-1, random_state=51,
    )
    gradient = HistGradientBoostingRegressor(
        max_iter=90, learning_rate=0.04, max_leaf_nodes=10, min_samples_leaf=25,
        l2_regularization=5.0, early_stopping=False, random_state=51,
    )
    if model_name == "Intraday Ridge":
        return ridge
    if model_name == "Intraday Extra Trees":
        return trees
    if model_name == "Intraday Ensemble":
        return VotingRegressor(
            estimators=[("trees", trees), ("gradient", gradient), ("ridge", ridge)],
            weights=[1.0, 1.0, 1.0], n_jobs=1,
        )
    raise ValueError("Unknown intraday model selection.")

def choose_best_intraday_forecast(
    frame: pd.DataFrame,
    horizon_bars: int = 12,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Select and evaluate a 12-bar intraday model with session-separated validation."""
    if int(horizon_bars) != 12:
        raise ValueError("The current intraday model is calibrated for a 12-bar horizon.")
    data, features, interval = build_intraday_features(frame, benchmark_frame)
    clean = data.dropna(subset=features + ["target"]).copy()
    sessions = pd.Index(sorted(pd.unique(clean["_session"])))
    if len(sessions) < 14 or len(clean) < 500:
        raise ValueError(
            f"Intraday model needs at least 14 usable sessions and 500 labelled candles; "
            f"received {len(sessions)} sessions and {len(clean)} candles."
        )

    holdout_session_count = max(3, int(math.ceil(len(sessions) * 0.20)))
    development_sessions = sessions[:-holdout_session_count]
    holdout_sessions = sessions[-holdout_session_count:]
    holdout_start = holdout_sessions[0]
    final_train = clean.loc[clean["_session"] < holdout_start]
    final_test = clean.loc[clean["_session"].isin(holdout_sessions)]
    if len(final_train) < 350 or len(final_test) < 100:
        raise ValueError("Not enough complete-session observations for independent intraday holdout validation.")

    fold_windows: list[pd.Index] = []
    for fraction in (0.56, 0.76):
        start = int(len(development_sessions) * fraction)
        window = development_sessions[start:start + 2]
        if len(window) == 2 and (not fold_windows or window[0] > fold_windows[-1][-1]):
            fold_windows.append(window)
    if len(fold_windows) < 2:
        raise ValueError("Not enough distinct sessions for two intraday walk-forward folds.")

    candidates = ["Intraday Ridge", "Intraday Extra Trees", "Intraday Ensemble"]
    candidate_scores: dict[str, dict[str, Any]] = {}
    for name in candidates:
        fold_actual: list[np.ndarray] = []
        fold_predicted: list[np.ndarray] = []
        fold_metrics: list[dict[str, Any]] = []
        for test_sessions in fold_windows:
            train = clean.loc[clean["_session"] < test_sessions[0]]
            test = clean.loc[clean["_session"].isin(test_sessions)]
            if train["_session"].nunique() < 6 or len(train) < 250 or len(test) < 60:
                continue
            model = _build_intraday_model(name)
            model.fit(train[features], train["target"])
            prediction = np.asarray(model.predict(test[features]), dtype=float)
            actual = test["target"].to_numpy(dtype=float)
            fold_actual.append(actual)
            fold_predicted.append(prediction)
            fold_metrics.append({
                "train_sessions": int(train["_session"].nunique()),
                "test_sessions": int(test["_session"].nunique()),
                "train_count": int(len(train)),
                "test_count": int(len(test)),
                "mae": float(mean_absolute_error(actual, prediction)),
                "baseline_mae": float(mean_absolute_error(actual, np.zeros(len(actual)))),
                "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(prediction))),
                "directional_baseline_accuracy": _directional_baseline_accuracy(actual),
            })
        if len(fold_actual) < 2:
            continue
        actual_all = np.concatenate(fold_actual)
        predicted_all = np.concatenate(fold_predicted)
        mae = float(mean_absolute_error(actual_all, predicted_all))
        baseline = float(mean_absolute_error(actual_all, np.zeros(len(actual_all))))
        direction = float(np.mean(np.sign(actual_all) == np.sign(predicted_all)))
        directional_baseline = _directional_baseline_accuracy(actual_all)
        gains = [
            (float(item["baseline_mae"]) - float(item["mae"])) / max(float(item["baseline_mae"]), 1e-12)
            for item in fold_metrics
        ]
        candidate_scores[name] = {
            "mae": mae, "baseline_mae": baseline,
            "directional_accuracy": direction,
            "directional_baseline_accuracy": directional_baseline,
            "fold_gain_std": float(np.std(gains)),
            "fold_metrics": fold_metrics,
            "test_count": int(len(actual_all)),
        }
    if not candidate_scores:
        raise ValueError("No intraday model completed both chronological development folds.")

    def rank_candidate(item: tuple[str, dict[str, Any]]) -> tuple[float, ...]:
        _, score = item
        mae = float(score["mae"])
        baseline = float(score["baseline_mae"])
        direction = float(score["directional_accuracy"])
        direction_baseline = safe_num(score.get("directional_baseline_accuracy"))
        direction_threshold = max(0.50, direction_baseline) if np.isfinite(direction_baseline) else 0.50
        folds_passed = all(
            safe_num(fold.get("mae")) < safe_num(fold.get("baseline_mae"))
            and safe_num(fold.get("directional_accuracy"))
            > max(
                0.50,
                safe_num(fold.get("directional_baseline_accuracy"))
                if np.isfinite(safe_num(fold.get("directional_baseline_accuracy")))
                else 0.50,
            ) + 0.01
            for fold in score.get("fold_metrics", [])
        )
        passes = (
            mae < baseline
            and direction > direction_threshold + 0.01
            and folds_passed
        )
        return (
            0.0 if passes else 1.0,
            mae / max(baseline, 1e-12),
            -direction,
            float(score["fold_gain_std"]),
        )
    selected_name, selected_score = min(candidate_scores.items(), key=rank_candidate)

    # The final most-recent sessions are untouched during estimator selection.
    final_model = _build_intraday_model(selected_name)
    final_model.fit(final_train[features], final_train["target"])
    holdout_prediction = np.asarray(final_model.predict(final_test[features]), dtype=float)
    holdout_actual = final_test["target"].to_numpy(dtype=float)
    holdout_mae = float(mean_absolute_error(holdout_actual, holdout_prediction))
    baseline_mae = float(mean_absolute_error(holdout_actual, np.zeros(len(holdout_actual))))
    directional_accuracy = float(np.mean(np.sign(holdout_actual) == np.sign(holdout_prediction)))
    residual = holdout_actual - holdout_prediction
    if len(residual) >= 20:
        residual_low, residual_high = np.quantile(residual, [0.10, 0.90])
    else:
        residual_low, residual_high = np.nan, np.nan

    # Forecast from the most recent candle that still has a full same-session
    # horizon. A 15:25 candle cannot support a next-60-minute same-session
    # forecast, so use the latest eligible point (normally 14:25 for 5m bars).
    # This is also the correct snapshot to display after the cash market closes.
    latest_rows = data.dropna(subset=features).copy()
    if latest_rows.empty:
        raise ValueError("No recent intraday candle contains a complete feature set.")
    # NSE cash session runs 09:15–15:30; the final 5-minute bar starts at 15:25.
    last_session_slot = int(math.floor((375 - interval) / interval))
    last_forecastable_slot = max(-1, last_session_slot - int(horizon_bars))
    forecast_candidates = latest_rows.loc[latest_rows["_slot"] <= last_forecastable_slot]
    if forecast_candidates.empty:
        raise ValueError(
            f"No available candle leaves a complete {interval * horizon_bars}-minute "
            "forecast window within the trading session."
        )
    latest = forecast_candidates.iloc[-1]
    latest_features = forecast_candidates[features].iloc[[-1]]
    forecast_session = latest["_session"]

    # Train the current snapshot only on sessions before its forecast session.
    # This prevents later candles from the same session entering the training
    # labels for a forecast that is timestamped earlier in that session.
    current_train = clean.loc[clean["_session"] < forecast_session]
    if current_train["_session"].nunique() < 6 or len(current_train) < 250:
        raise ValueError("Not enough earlier-session labels to build an unbiased available forecast.")
    current_model = _build_intraday_model(selected_name)
    current_model.fit(current_train[features], current_train["target"])
    estimated_return = float(current_model.predict(latest_features)[0])
    spot = float(latest["Close"])
    atr = safe_num(latest.get("_atr_14"))
    last_slot = int(latest.get("_slot", -1))
    latest_stamp = pd.Timestamp(latest["_original_timestamp"])
    latest_available_stamp = pd.Timestamp(data["_original_timestamp"].iloc[-1])
    can_complete_horizon = True  # forecast_candidates is restricted to eligible slots
    holdout_index = final_test.index

    return {
        "spot": spot,
        "estimate": spot * (1.0 + estimated_return),
        "return": estimated_return,
        "empirical_low": spot * (1.0 + estimated_return + residual_low) if np.isfinite(residual_low) else np.nan,
        "empirical_high": spot * (1.0 + estimated_return + residual_high) if np.isfinite(residual_high) else np.nan,
        "mae": holdout_mae,
        "rmse": float(np.sqrt(mean_squared_error(holdout_actual, holdout_prediction))),
        "baseline_mae": baseline_mae,
        "directional_accuracy": directional_accuracy,
        "directional_baseline_accuracy": _directional_baseline_accuracy(holdout_actual),
        "test_index": holdout_index,
        "evaluation_start": str(holdout_index.min()),
        "evaluation_end": str(holdout_index.max()),
        "actual": holdout_actual,
        "predicted": holdout_prediction,
        "test_count": int(len(holdout_actual)),
        "importance": getattr(current_model, "feature_importances_", None),
        "features": features,
        "selected_model": selected_name,
        "validation_folds": 1,
        "selection_validation_folds": 2,
        "selection_fold_metrics": selected_score["fold_metrics"],
        "selection_test_count": int(selected_score["test_count"]),
        "selection_validation_passed": bool(
            selected_score["mae"] < selected_score["baseline_mae"]
            and selected_score["directional_accuracy"]
            > max(0.50, selected_score["directional_baseline_accuracy"]) + 0.01
            and all(
                fold["mae"] < fold["baseline_mae"]
                and fold["directional_accuracy"]
                > max(0.50, fold["directional_baseline_accuracy"]) + 0.01
                for fold in selected_score["fold_metrics"]
            )
        ),
        "fold_relative_mae_gain_std": float(selected_score["fold_gain_std"]),
        "final_training_observations": int(len(clean)),
        "final_training_sessions": int(clean["_session"].nunique()),
        "holdout_sessions": int(final_test["_session"].nunique()),
        "intraday_interval_minutes": int(interval),
        "forecast_horizon_bars": int(horizon_bars),
        "forecast_horizon_minutes": int(interval * horizon_bars),
        "forecast_horizon_label": f"~{interval * horizon_bars}-minute horizon",
        "latest_bar_timestamp": latest_stamp.isoformat(),
        "forecast_origin_timestamp": latest_stamp.isoformat(),
        "latest_available_bar_timestamp": latest_available_stamp.isoformat(),
        "forecast_session": str(pd.Timestamp(forecast_session).date()),
        "forecast_training_end_session": str(pd.Timestamp(current_train["_session"].max()).date()),
        "current_training_sessions": int(current_train["_session"].nunique()),
        "latest_session_slot": int(last_slot),
        "latest_available_session_slot": int(data["_slot"].iloc[-1]),
        "last_forecastable_slot": int(last_forecastable_slot),
        "intraday_window_available": can_complete_horizon,
        "atr": float(atr) if np.isfinite(atr) else np.nan,
        "benchmark_features_used": bool(any(feature in features for feature in INTRADAY_BENCHMARK_FEATURES)),
        "evaluation_scheme": "Session-separated walk-forward model selection with an untouched final-session holdout.",
        "intraday_feature_version": INTRADAY_FEATURE_VERSION,
        "news_used": False,
    }

def recommendation_action_from_return(signed_target_return: float) -> tuple[str, str]:
    """Map forecast return to the user's requested ±3% neutral core.

    The transition bands from 3% to 6% are assigned to ADD/REDUCE so a
    +4% forecast is not incorrectly labelled HOLD. Stronger thresholds at
    ±12% retain BUY/SELL labels.
    """
    value = safe_num(signed_target_return)
    if not np.isfinite(value):
        return "UNAVAILABLE", "A reliable target return could not be calculated."
    if value >= 0.12:
        return "BUY", "The forecast implies at least 12% upside from the latest price."
    if value > 0.03:
        return "ADD", "The forecast implies more than 3% and less than 12% upside."
    if value <= -0.12:
        return "SELL", "The forecast implies at least 12% downside from the latest price."
    if value < -0.03:
        return "REDUCE", "The forecast implies more than 3% and less than 12% downside."
    return "HOLD", "The forecast is within the neutral range of -3% to +3%."


def recommendation_action_from_forecast(
    forecast: Mapping[str, Any] | None,
) -> tuple[str, str]:
    """Return an investable label only after both model-selection and holdout gates pass.

    ``recommendation_action_from_return`` remains available as a threshold-only
    compatibility helper. New application code should call this function so
    an unvalidated estimate cannot be presented as BUY / ADD / HOLD / REDUCE / SELL.
    """
    if not isinstance(forecast, Mapping):
        return "UNAVAILABLE", "No validated forecast result is available."
    if not bool(forecast.get("selection_validation_passed", False)):
        note = str(
            forecast.get("selection_validation_note")
            or "The development walk-forward validation gates did not pass."
        )
        return "UNVALIDATED", f"Development validation failed: {note}"
    if not bool(forecast.get("validation_passed", False)):
        note = str(
            forecast.get("validation_note")
            or "The independent final holdout validation gates did not pass."
        )
        return "UNVALIDATED", f"Final holdout validation failed: {note}"
    target_return = safe_num(
        forecast.get("forecast_return", forecast.get("return"))
    )
    return recommendation_action_from_return(target_return)

def select_best_recommendation_forecast(
    frame: pd.DataFrame,
    symbol: str = "",
    news_features: pd.DataFrame | None = None,
    cache: dict[str, Any] | None = None,
    risk_data: Mapping[str, Any] | None = None,
    benchmark_frame: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Select model/horizon on development history and test the selection once.

    The final chronological holdout is not used to choose among the 3–12 month
    horizons. Only after a horizon and estimator have been selected using
    pre-holdout data is the chosen combination evaluated on the final holdout.
    """
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty or len(frame) < 260:
        return None
    try:
        # Selection boundaries are positional. Canonicalise the input first so
        # the cache timestamp and reported period end refer to the same
        # chronological rows used by feature preparation.
        frame = _canonicalise_daily_ohlcv(frame)
        if len(frame) < 260:
            return None
        close_series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        close = float(close_series.iloc[-1])
        stamp = pd.Timestamp(frame.index[-1]).isoformat()
    except Exception:
        return None
    if not np.isfinite(close) or close <= 0:
        return None

    cache = cache if cache is not None else {}
    risk_signature = (
        json.dumps(dict(risk_data), sort_keys=True, default=str)
        if risk_data is not None else "no-risk-data"
    )
    benchmark_signature = "no-benchmark"
    if benchmark_frame is not None and not benchmark_frame.empty:
        try:
            benchmark_close = _extract_close_series(benchmark_frame)
            benchmark_digest = hashlib.sha256(
                pd.util.hash_pandas_object(benchmark_close, index=True).to_numpy().tobytes()
            ).hexdigest()[:24]
            benchmark_signature = f"{len(benchmark_close)}:{benchmark_digest}"
        except (KeyError, TypeError, ValueError):
            benchmark_signature = f"invalid:{len(benchmark_frame)}"
    price_signature = "no-price-hash"
    try:
        price_columns = [column for column in ("Open", "High", "Low", "Close", "Volume") if column in frame]
        price_signature = hashlib.sha256(
            pd.util.hash_pandas_object(frame[price_columns], index=True).to_numpy().tobytes()
        ).hexdigest()[:24]
    except (TypeError, ValueError, KeyError):
        price_signature = f"fallback:{len(frame)}:{stamp}:{close:.4f}"
    news_signature = "no-news"
    if news_features is not None and not news_features.empty:
        try:
            ordered_news = news_features.sort_index()
            news_signature = hashlib.sha256(
                pd.util.hash_pandas_object(ordered_news, index=True).to_numpy().tobytes()
            ).hexdigest()[:24]
        except (TypeError, ValueError):
            news_signature = f"news:{len(news_features)}"
    cache_key = (
        f"ml-rec-v{MODEL_VERSION}|{symbol}|{stamp}|{close:.4f}|"
        f"{len(frame)}|prices:{price_signature}|news:{news_signature}|"
        f"risk:{risk_signature}|benchmark:{benchmark_signature}"
    )
    if cache_key in cache:
        return copy.deepcopy(cache[cache_key])

    candidates: list[dict[str, Any]] = []
    for horizon_months in range(
        RECOMMENDATION_MIN_MONTHS,
        RECOMMENDATION_MAX_MONTHS + 1,
        3,
    ):
        horizon_bars = horizon_months * 21
        try:
            boundary = _selection_boundary(frame, horizon_bars, news_features, benchmark_frame)
            selection_result = _choose_best_forecast_in_sample(
                frame,
                horizon_bars,
                news_features=news_features,
                target_end_before_position=boundary,
                benchmark_frame=benchmark_frame,
            )
            forecast_return = safe_num(selection_result.get("return"))
            mae = safe_num(selection_result.get("mae"))
            baseline_mae = safe_num(selection_result.get("baseline_mae"))
            directional = safe_num(selection_result.get("directional_accuracy"))
            if not all(
                np.isfinite(value)
                for value in (forecast_return, mae, baseline_mae, directional)
            ):
                continue
            if baseline_mae <= 0 or forecast_return <= -0.95:
                continue

            relative_mae_gain = (baseline_mae - mae) / baseline_mae
            directional_baseline = safe_num(
                selection_result.get("directional_baseline_accuracy")
            )
            directional_edge = directional - max(
                0.50, directional_baseline if np.isfinite(directional_baseline) else 0.50
            )
            fold_instability = safe_num(selection_result.get("fold_relative_mae_gain_std"))
            if not np.isfinite(fold_instability):
                fold_instability = 0.0
            quality_score = (
                0.65 * relative_mae_gain
                + 0.35 * (2.0 * directional_edge)
                - 0.10 * min(fold_instability, 0.50)
            )
            selection_verdict = forecast_verdict(selection_result, 0.0)
            candidates.append({
                "horizon_bars": int(horizon_bars),
                "horizon_months": int(horizon_months),
                "selected_model": str(
                    selection_result.get("selected_model", "Selected model")
                ),
                "news_used": bool(selection_result.get("news_used", False)),
                "selection_forecast_return": float(forecast_return),
                "selection_mae": float(mae),
                "selection_baseline_mae": float(baseline_mae),
                "selection_directional_accuracy": float(directional),
                "selection_relative_mae_gain": float(relative_mae_gain),
                "selection_quality_score": float(quality_score),
                "selection_validation_passed": bool(
                    selection_verdict.get("validation_passed", False)
                ),
                "selection_validation_note": str(
                    selection_verdict.get("validation_note", "")
                ),
                "selection_test_count": int(
                    selection_result.get("test_count", 0)
                ),
                "selection_validation_folds": int(selection_result.get("validation_folds", 0)),
                "fold_relative_mae_gain_std": float(selection_result.get("fold_relative_mae_gain_std", 0.0)),
                "selection_period_end": str(frame.index[boundary - 1]),
                "news_model_status": str(
                    selection_result.get("news_model_status", "")
                ),
            })
        except Exception:
            # Shorter histories may support shorter horizons only. A horizon
            # without enough pre-holdout data is excluded rather than guessed.
            continue

    if not candidates:
        cache[cache_key] = None
        return None

    selection_passed = [
        item for item in candidates if item["selection_validation_passed"]
    ]
    pool = selection_passed if selection_passed else candidates
    best_score = max(item["selection_quality_score"] for item in pool)
    tolerance = max(0.015, abs(best_score) * 0.12)
    near_best = [
        item for item in pool
        if item["selection_quality_score"] >= best_score - tolerance
    ]
    # Prefer the longer horizon only when its development score is close.
    selected = dict(
        max(
            near_best,
            key=lambda item: (
                item["horizon_months"],
                item["selection_quality_score"],
            ),
        )
    )

    selected_horizon = int(selected["horizon_bars"])
    selected_model = str(selected["selected_model"])
    selected_news = bool(selected["news_used"])
    try:
        final_result = run_forecast(
            frame,
            selected_horizon,
            selected_model,
            news_features=news_features if selected_news else None,
            include_news=selected_news,
            benchmark_frame=benchmark_frame,
        )
    except Exception as exc:
        if not selected_news:
            cache[cache_key] = None
            return None
        # The development sample may contain more historical news coverage than
        # the final test window. Fall back to an independently evaluated
        # price-only version of the same estimator, never reuse the dev metrics.
        try:
            final_result = run_forecast(frame, selected_horizon, selected_model, benchmark_frame=benchmark_frame)
            selected_news = False
            selected["selection_validation_passed"] = False
            selected["selection_validation_note"] = (
                "The news model was selected during development, but the final "
                "holdout required a price-only fallback. The original development "
                "validation is not treated as validation of the fallback model."
            )
            selected["news_model_status"] = (
                "News was selected on development history, but the final holdout "
                f"could not support it ({exc}). The price-only estimator was tested."
            )
        except Exception:
            cache[cache_key] = None
            return None

    final_return = safe_num(final_result.get("return"))
    final_mae = safe_num(final_result.get("mae"))
    final_baseline_mae = safe_num(final_result.get("baseline_mae"))
    final_directional = safe_num(final_result.get("directional_accuracy"))
    final_directional_baseline = safe_num(
        final_result.get("directional_baseline_accuracy")
    )
    final_spot = safe_num(final_result.get("spot"))
    final_estimate = safe_num(final_result.get("estimate"))
    if not all(
        np.isfinite(value)
        for value in (
            final_return,
            final_mae,
            final_baseline_mae,
            final_directional,
            final_spot,
        )
    ):
        cache[cache_key] = None
        return None
    if final_baseline_mae <= 0:
        cache[cache_key] = None
        return None
    if not np.isfinite(final_estimate) or final_estimate <= 0:
        final_estimate = final_spot * (1.0 + final_return)

    final_relative_gain = (
        final_baseline_mae - final_mae
    ) / final_baseline_mae
    final_quality_score = (
        0.65 * final_relative_gain
        + 0.35 * (
            2.0 * (
                final_directional
                - max(
                    0.50,
                    final_directional_baseline
                    if np.isfinite(final_directional_baseline) else 0.50,
                )
            )
        )
        - 0.10 * min(safe_num(selected.get("fold_relative_mae_gain_std")) if np.isfinite(safe_num(selected.get("fold_relative_mae_gain_std"))) else 0.0, 0.50)
    )
    final_result["selection_validation_passed"] = bool(
        selected.get("selection_validation_passed", False)
    )
    final_result["selection_validation_note"] = str(
        selected.get("selection_validation_note", "")
    )
    final_verdict = forecast_verdict(final_result, 0.0)
    final_passed = bool(final_verdict.get("validation_passed", False))

    selected.update({
        "forecast_return": float(final_return),
        "forecast_price": float(final_estimate),
        "spot": float(final_spot),
        "selected_model": selected_model,
        "news_used": selected_news,
        "mae": float(final_mae),
        "baseline_mae": float(final_baseline_mae),
        "directional_accuracy": float(final_directional),
        "directional_baseline_accuracy": float(final_directional_baseline),
        "relative_mae_gain": float(final_relative_gain),
        "quality_score": float(final_quality_score),
        "validation_passed": final_passed,
        "validation_note": str(final_verdict.get("validation_note", "")),
        "evaluation_test_count": int(final_result.get("test_count", 0)),
        "evaluation_start": str(final_result.get("evaluation_start", "")),
        "evaluation_end": str(final_result.get("evaluation_end", "")),
        "features": list(final_result.get("features", [])),
        "benchmark_features_used": bool(final_result.get("benchmark_features_used", False)),
        "validation_folds": int(final_result.get("validation_folds", 1)),
        "fold_metrics": final_result.get("fold_metrics", []),
        "final_training_observations": int(final_result.get("final_training_observations", 0)),
        "model_version": MODEL_VERSION,
        "evaluation_scheme": (
            "Nested validation: the model and horizon were selected using purged "
            "walk-forward development folds; the independent final holdout was evaluated once."
        ),
        "selection_validation_folds": int(selected.get("selection_validation_folds", 0)),
        "selection_fold_gain_std": float(selected.get("fold_relative_mae_gain_std", 0.0)),
        "candidate_horizons_tested": len(candidates),
        "selection_passed_horizons": len(selection_passed),
        "validated_horizons": 1 if final_passed else 0,
        "news_model_status": str(
            selected.get("news_model_status")
            or final_result.get("news_model_status", "")
        ),
    })

    if final_passed:
        selected["status"] = (
            f"Development and independent holdout passed · {selected['horizon_months']}-month "
            f"forecast · {selected_model} · MAE improvement "
            f"{final_relative_gain:.1%} · directional accuracy "
            f"{final_directional:.1%}"
        )
    else:
        selected["status"] = (
            f"UNVALIDATED {selected['horizon_months']}-month model estimate · "
            f"{selected_model} · independent holdout: "
            f"{selected['validation_note']} · MAE improvement "
            f"{final_relative_gain:.1%} · directional accuracy "
            f"{final_directional:.1%}"
        )

    if risk_data is not None:
        selected["risk_assessment"] = calculate_stock_risk(
            risk_data,
            historical_prices=frame,
            benchmark_prices=benchmark_frame,
        )

    action, action_reason = recommendation_action_from_forecast(selected)
    selected["recommendation_action"] = action
    selected["recommendation_reason"] = action_reason

    cache[cache_key] = copy.deepcopy(selected)
    if len(cache) > 120:
        for stale_key in list(cache.keys())[:-120]:
            cache.pop(stale_key, None)
    return copy.deepcopy(selected)


# ---------------------------------------------------------------------------
# Fundamental + market risk scoring
# ---------------------------------------------------------------------------
# All risk scores are oriented in the same direction: 0 = lower risk, 100 =
# higher risk. The 0-10 card displays one decimal; the companion 0-100 score
# is rounded to the nearest 10 points.
RISK_MODEL_VERSION = "1.3.0"
RISK_MIN_COVERAGE = 0.70

# Auditor & Governance has been removed from the risk model. The remaining
# original weights total 95 points; rescale them proportionally to 100 so the
# displayed weights remain intuitive. Uniform scaling does not change the
# weighted risk score or coverage ratio.
_RISK_METRIC_BASE_WEIGHTS: dict[str, float] = {
    "debt_to_equity": 8.0,
    "interest_coverage": 7.0,
    "current_ratio": 5.0,
    "operating_cash_flow": 5.0,
    "free_cash_flow": 5.0,
    "revenue_growth": 6.0,
    "roe": 6.0,
    "roce": 6.0,
    "ebitda_margin": 6.0,
    "eps_growth": 6.0,
    "pe_ratio": 10.0,
    "beta": 7.5,
    "max_drawdown": 7.5,
    "promoter_pledging_pct": 10.0,
}
_RISK_WEIGHT_SCALE = 100.0 / sum(_RISK_METRIC_BASE_WEIGHTS.values())
RISK_METRIC_WEIGHTS: dict[str, float] = {
    metric: weight * _RISK_WEIGHT_SCALE
    for metric, weight in _RISK_METRIC_BASE_WEIGHTS.items()
}

RISK_METRIC_CATEGORIES: dict[str, str] = {
    "debt_to_equity": "Financial health",
    "interest_coverage": "Financial health",
    "current_ratio": "Financial health",
    "operating_cash_flow": "Financial health",
    "free_cash_flow": "Financial health",
    "revenue_growth": "Profitability and growth",
    "roe": "Profitability and growth",
    "roce": "Profitability and growth",
    "ebitda_margin": "Profitability and growth",
    "eps_growth": "Profitability and growth",
    "pe_ratio": "Valuation",
    "beta": "Market risk",
    "max_drawdown": "Market risk",
    "promoter_pledging_pct": "Ownership risk",
}

RISK_METRIC_LABELS: dict[str, str] = {
    "debt_to_equity": "Debt-to-Equity",
    "interest_coverage": "Interest Coverage Ratio",
    "current_ratio": "Current Ratio",
    "operating_cash_flow": "Operating Cash Flow",
    "free_cash_flow": "Free Cash Flow",
    "revenue_growth": "Revenue Growth",
    "roe": "ROE",
    "roce": "ROCE",
    "ebitda_margin": "EBITDA Margin",
    "eps_growth": "EPS Growth",
    "pe_ratio": "P/E Ratio",
    "beta": "Beta",
    "max_drawdown": "Maximum Drawdown",
    "promoter_pledging_pct": "Promoter Pledging",
}

_FINANCIAL_SECTOR_TERMS = (
    "bank", "nbfc", "insurance", "lending", "microfinance",
    "credit institution", "financial institution",
)
_FINANCIAL_SECTOR_NOT_APPLICABLE = {
    "debt_to_equity", "interest_coverage", "current_ratio",
    "operating_cash_flow", "free_cash_flow",
}


def _normalise_key(value: Any) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _lookup_risk_value(data: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    """Look up common API/display aliases without mutating the supplied data."""
    normalised = {_normalise_key(key): value for key, value in data.items()}
    for name in names:
        key = _normalise_key(name)
        if key in normalised:
            return normalised[key]
    return None


def _as_fraction(value: Any) -> float:
    """Accept percentages as either 0.12 or 12; return a decimal fraction."""
    number = safe_num(value)
    if not np.isfinite(number):
        return np.nan
    return number / 100.0 if abs(number) > 1.0 else number


def _risk_interpolate(value: float, points: list[tuple[float, float]]) -> float:
    """Linearly interpolate a risk score between ordered (value, risk) points."""
    if not np.isfinite(value):
        return np.nan
    if value <= points[0][0]:
        return float(points[0][1])
    if value >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= value <= x1:
            ratio = (value - x0) / (x1 - x0)
            return float(y0 + ratio * (y1 - y0))
    return float(points[-1][1])


def _extract_close_series(prices: pd.DataFrame | pd.Series | None) -> pd.Series:
    if prices is None:
        return pd.Series(dtype=float)
    if isinstance(prices, pd.Series):
        series = prices.copy()
    elif isinstance(prices, pd.DataFrame):
        column = "Close" if "Close" in prices.columns else "close" if "close" in prices.columns else None
        if column is None:
            raise KeyError("Price history must contain a 'Close' column.")
        series = prices[column].copy()
    else:
        raise TypeError("Price history must be a pandas DataFrame or Series.")
    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[np.isfinite(series) & (series > 0)]
    return series.sort_index()


def _derive_max_drawdown(prices: pd.DataFrame | pd.Series | None) -> float:
    close = _extract_close_series(prices)
    if len(close) < 2:
        return np.nan
    drawdown = close / close.cummax() - 1.0
    return float(abs(drawdown.min()))


def _derive_beta(
    stock_prices: pd.DataFrame | pd.Series | None,
    benchmark_prices: pd.DataFrame | pd.Series | None,
    minimum_observations: int = 60,
) -> float:
    stock_close = _extract_close_series(stock_prices)
    benchmark_close = _extract_close_series(benchmark_prices)
    if stock_close.empty or benchmark_close.empty:
        return np.nan
    returns = pd.concat(
        [stock_close.pct_change().rename("stock"), benchmark_close.pct_change().rename("benchmark")],
        axis=1,
        join="inner",
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < minimum_observations:
        return np.nan
    market_variance = float(returns["benchmark"].var(ddof=1))
    if not np.isfinite(market_variance) or market_variance <= 0:
        return np.nan
    beta = float(returns["stock"].cov(returns["benchmark"]) / market_variance)
    return beta if np.isfinite(beta) else np.nan


def _metric_risk_score(metric: str, value: Any, data: Mapping[str, Any]) -> float:
    number = safe_num(value)
    if not np.isfinite(number):
        return np.nan

    if metric == "debt_to_equity":
        if number < 0:  # commonly signals negative shareholder equity
            return 100.0
        return _risk_interpolate(number, [(0, 5), (0.25, 10), (0.5, 20), (1, 40), (2, 65), (3, 80), (5, 95)])

    if metric == "interest_coverage":
        if number < 0:
            return 100.0
        return _risk_interpolate(number, [(0, 100), (0.5, 95), (1, 85), (1.5, 75), (2, 60), (3, 40), (5, 20), (8, 10), (12, 5)])

    if metric == "current_ratio":
        if number < 0:
            return 100.0
        return _risk_interpolate(number, [(0, 100), (0.5, 90), (0.75, 75), (1, 60), (1.25, 45), (1.5, 30), (2, 18), (3, 10), (5, 10)])

    if metric in {"operating_cash_flow", "free_cash_flow"}:
        margin_key = "operating_cash_flow_margin" if metric == "operating_cash_flow" else "free_cash_flow_margin"
        margin = _lookup_risk_value(data, (margin_key,))
        if margin is not None and np.isfinite(safe_num(margin)):
            fraction = _as_fraction(margin)
            return _risk_interpolate(fraction, [(-0.3, 100), (-0.1, 90), (0, 65), (0.05, 40), (0.1, 25), (0.2, 10)])
        # Absolute cash amounts are not comparable across company sizes. In the
        # absence of revenue, use only the sign, not the size of the cash flow.
        if number < 0:
            return 90.0 if metric == "free_cash_flow" else 85.0
        if number == 0:
            return 65.0
        return 20.0 if metric == "free_cash_flow" else 25.0

    if metric in {"revenue_growth", "eps_growth"}:
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.5, 100), (-0.2, 95), (-0.1, 80), (0, 60), (0.05, 40), (0.1, 25), (0.2, 10), (0.4, 5)])

    if metric == "roe":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.1, 95), (0, 80), (0.05, 65), (0.1, 45), (0.15, 25), (0.2, 15), (0.3, 10), (0.4, 8)])

    if metric == "roce":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.1, 95), (0, 85), (0.05, 70), (0.1, 50), (0.15, 30), (0.2, 15), (0.3, 10), (0.4, 8)])

    if metric == "ebitda_margin":
        fraction = _as_fraction(number)
        return _risk_interpolate(fraction, [(-0.2, 100), (-0.05, 95), (0, 85), (0.05, 70), (0.1, 50), (0.15, 35), (0.2, 20), (0.3, 10), (0.4, 5)])

    if metric == "pe_ratio":
        if number <= 0:
            return 95.0  # loss-making / unusable P/E is treated as a warning
        return _risk_interpolate(number, [(0, 95), (5, 10), (10, 15), (15, 25), (20, 35), (25, 45), (35, 60), (50, 75), (75, 90), (100, 95)])

    if metric == "beta":
        return _risk_interpolate(abs(number), [(0, 5), (0.5, 10), (0.8, 20), (1, 30), (1.2, 45), (1.5, 65), (2, 85), (3, 100)])

    if metric == "max_drawdown":
        fraction = abs(_as_fraction(number))
        return _risk_interpolate(fraction, [(0, 5), (0.05, 10), (0.1, 20), (0.15, 30), (0.2, 40), (0.3, 60), (0.4, 80), (0.5, 95), (0.7, 100)])

    if metric == "promoter_pledging_pct":
        fraction = _as_fraction(number)
        if fraction < 0:
            return np.nan
        return _risk_interpolate(fraction, [(0, 5), (0.01, 15), (0.05, 30), (0.1, 45), (0.2, 65), (0.3, 80), (0.5, 95), (0.75, 100), (1, 100)])

    return np.nan


def _risk_level(score_100: float | None) -> str:
    if score_100 is None or not np.isfinite(score_100):
        return "INSUFFICIENT DATA"
    if score_100 <= 20:
        return "VERY LOW RISK"
    if score_100 <= 40:
        return "LOW RISK"
    if score_100 <= 60:
        return "MODERATE RISK"
    if score_100 <= 80:
        return "HIGH RISK"
    return "VERY HIGH RISK"


def calculate_stock_risk(
    fundamentals: Mapping[str, Any],
    historical_prices: pd.DataFrame | pd.Series | None = None,
    benchmark_prices: pd.DataFrame | pd.Series | None = None,
    sector: str | None = None,
    min_coverage: float = RISK_MIN_COVERAGE,
) -> dict[str, Any]:
    """Calculate an explainable fundamental + market risk score.

    Parameters
    ----------
    fundamentals:
        Mapping containing the 14 risk inputs. Growth, ROE, ROCE, EBITDA margin,
        drawdown and promoter pledge accept either decimal fractions (0.12 =
        12%) or percentage numbers (12 = 12%). Operating/free cash flow should
        be absolute amounts; optional *_margin values make those two scores
        more comparable across companies.
    historical_prices:
        Optional stock price history with a Close column (or a Close Series).
        Used to derive maximum drawdown when it is not explicitly supplied.
    benchmark_prices:
        Optional benchmark history. Beta is derived from aligned daily returns
        when at least 60 paired observations are available and beta is absent.
    sector:
        Optional sector override. Banks, NBFCs and insurers exclude the five
        conventional industrial leverage/liquidity/cash-flow metrics by default.
    min_coverage:
        Minimum weighted data coverage required for an official score.

    Returns
    -------
    A JSON-serialisable dictionary. The raw weighted score is retained to two
    decimals internally; the card displays it to one decimal on a 0-10 scale.
    The companion 0-100 headline score is rounded to a multiple of 10. Low
    coverage returns a
    provisional score but no official score or risk label.
    """
    if not isinstance(fundamentals, Mapping):
        raise TypeError("fundamentals must be a mapping of metric names to values.")
    if not 0 < float(min_coverage) <= 1:
        raise ValueError("min_coverage must be greater than 0 and at most 1.")

    data = dict(fundamentals)
    sector_value = sector if sector is not None else _lookup_risk_value(data, ("sector", "industry"))
    sector_text = str(sector_value or "").strip().lower()
    is_financial_sector = any(term in sector_text for term in _FINANCIAL_SECTOR_TERMS)
    exclude_financial_ratios = is_financial_sector and str(
        _lookup_risk_value(data, ("exclude_standard_financial_ratios",))
    ).strip().lower() not in {"false", "0", "no"}

    aliases: dict[str, tuple[str, ...]] = {
        "debt_to_equity": ("debt_to_equity", "debt_equity", "debt/equity", "debt to equity"),
        "interest_coverage": ("interest_coverage", "interest_coverage_ratio", "interest coverage ratio"),
        "current_ratio": ("current_ratio", "current ratio"),
        "operating_cash_flow": ("operating_cash_flow", "operating cash flow", "ocf"),
        "free_cash_flow": ("free_cash_flow", "free cash flow", "fcf"),
        "revenue_growth": ("revenue_growth", "revenue growth", "sales_growth"),
        "roe": ("roe", "return_on_equity", "return on equity"),
        "roce": ("roce", "return_on_capital_employed", "return on capital employed"),
        "ebitda_margin": ("ebitda_margin", "ebitda margin"),
        "eps_growth": ("eps_growth", "eps growth", "earnings_per_share_growth"),
        "pe_ratio": ("pe_ratio", "p/e", "pe", "price_earnings"),
        "beta": ("beta",),
        "max_drawdown": ("max_drawdown", "maximum_drawdown", "maximum drawdown"),
        "promoter_pledging_pct": ("promoter_pledging_pct", "promoter_pledging", "promoter pledging", "pledged_promoter_holding_pct"),
    }

    metric_values: dict[str, Any] = {
        metric: _lookup_risk_value(data, names)
        for metric, names in aliases.items()
    }
    # Provider payloads often include a key with NaN/None rather than omitting
    # the key. Derive from price history whenever the supplied value is not a
    # finite number; testing only `is None` silently blocked both fallbacks.
    if not np.isfinite(safe_num(metric_values["max_drawdown"])):
        derived_drawdown = _derive_max_drawdown(historical_prices)
        metric_values["max_drawdown"] = derived_drawdown if np.isfinite(derived_drawdown) else None
    # Prefer a beta computed from aligned stock/benchmark closes. A vendor beta
    # is only the fallback when there are not enough paired observations.
    derived_beta = _derive_beta(historical_prices, benchmark_prices)
    if np.isfinite(derived_beta):
        metric_values["beta"] = derived_beta
    elif not np.isfinite(safe_num(metric_values["beta"])):
        metric_values["beta"] = None

    metric_scores: dict[str, dict[str, Any]] = {}
    available_weight = 0.0
    eligible_weight = 0.0
    weighted_risk_sum = 0.0
    category_numerators: dict[str, float] = {}
    category_denominators: dict[str, float] = {}

    for metric, weight in RISK_METRIC_WEIGHTS.items():
        value = metric_values.get(metric)
        if exclude_financial_ratios and metric in _FINANCIAL_SECTOR_NOT_APPLICABLE:
            metric_scores[metric] = {
                "label": RISK_METRIC_LABELS[metric], "value": None,
                "risk_score": None, "weight": weight,
                "status": "not_applicable_for_financial_sector",
            }
            continue

        eligible_weight += weight
        score = _metric_risk_score(metric, value, data) if value is not None else np.nan
        if np.isfinite(score):
            available_weight += weight
            weighted_risk_sum += float(score) * weight
            category = RISK_METRIC_CATEGORIES[metric]
            category_numerators[category] = category_numerators.get(category, 0.0) + float(score) * weight
            category_denominators[category] = category_denominators.get(category, 0.0) + weight
            status = "scored"
            score_value: float | None = round(float(score), 2)
        else:
            status = "missing_or_invalid"
            score_value = None

        metric_scores[metric] = {
            "label": RISK_METRIC_LABELS[metric],
            "value": None if value is None or not np.isfinite(safe_num(value)) else float(safe_num(value)),
            "risk_score": score_value,
            "weight": weight,
            "status": status,
        }

    coverage = available_weight / eligible_weight if eligible_weight > 0 else 0.0
    provisional_raw = weighted_risk_sum / available_weight if available_weight > 0 else np.nan
    enough_data = coverage >= float(min_coverage) and np.isfinite(provisional_raw)

    def round_to_ten(number: float) -> int:
        return int(min(100, max(0, math.floor(number / 10.0 + 0.5) * 10)))

    provisional_rounded = round_to_ten(provisional_raw) if np.isfinite(provisional_raw) else None
    official_rounded = provisional_rounded if enough_data else None
    # Preserve fine-grained differences on the 0-10 card. The separate 0-100
    # headline score remains rounded to the user's requested 10-point bands.
    provisional_score_10 = round(float(provisional_raw) / 10.0, 2) if np.isfinite(provisional_raw) else None
    official_score_10 = provisional_score_10 if enough_data else None
    official_risk_level = _risk_level(provisional_raw) if enough_data else _risk_level(None)
    category_scores = {
        category: round(numerator / category_denominators[category], 2)
        for category, numerator in category_numerators.items()
        if category_denominators.get(category, 0) > 0
    }

    contributors = []
    for metric, details in metric_scores.items():
        score = details.get("risk_score")
        if score is not None:
            contributors.append({
                "metric": metric,
                "label": details["label"],
                "risk_score": score,
                "weight": details["weight"],
                "weighted_risk_points": round(score * details["weight"] / max(available_weight, 1e-12), 2),
            })
    contributors.sort(key=lambda item: item["weighted_risk_points"], reverse=True)

    missing_metrics = [
        details["label"] for details in metric_scores.values()
        if details["status"] == "missing_or_invalid"
    ]
    excluded_metrics = [
        details["label"] for details in metric_scores.values()
        if details["status"] == "not_applicable_for_financial_sector"
    ]

    return {
        "model_version": RISK_MODEL_VERSION,
        "risk_score_raw_100": round(float(provisional_raw), 2) if np.isfinite(provisional_raw) else None,
        "risk_score_100": official_rounded,
        "risk_score_10": official_score_10,
        "risk_score_rounded_10": round(official_rounded / 10.0, 1) if official_rounded is not None else None,
        "provisional_score_100": provisional_rounded,
        "provisional_score_10": provisional_score_10,
        "provisional_score_rounded_10": round(provisional_rounded / 10.0, 1) if provisional_rounded is not None else None,
        "risk_level": official_risk_level,
        "assessment_status": "ASSESSED" if enough_data else "INSUFFICIENT_DATA",
        "coverage_pct": round(coverage * 100.0, 1),
        "minimum_coverage_pct": round(float(min_coverage) * 100.0, 1),
        "metrics_available": sum(1 for item in metric_scores.values() if item["status"] == "scored"),
        "metrics_expected": sum(1 for item in metric_scores.values() if item["status"] != "not_applicable_for_financial_sector"),
        "sector": str(sector_value or "Not specified"),
        "financial_sector_adjustment": bool(exclude_financial_ratios),
        "category_scores": category_scores,
        "metric_scores": metric_scores,
        "top_risk_contributors": contributors[:5],
        "missing_metrics": missing_metrics,
        "sector_excluded_metrics": excluded_metrics,
        "scoring_note": (
            "Higher scores indicate higher risk. The 0-10 card shows the weighted raw score to one decimal; "
            "the companion 0-100 score is rounded to the nearest 10. Missing data is excluded and "
            "remaining weights are renormalised; coverage is shown separately. "
            "A provisional score is not presented as an official score when coverage is below the threshold."
        ),
    }


def _risk_card_palette(score_100: float | None, assessed: bool) -> dict[str, str]:
    """Return a severity-matched colour palette for the complete risk card.

    The same score bands as ``_risk_level`` drive the accent, left border and
    background. This keeps the card's colour semantics consistent with its
    displayed risk classification.
    """
    if not assessed or score_100 is None or not np.isfinite(score_100):
        return {
            "accent": "#94A3B8",
            "border": "#94A3B8",
            "background_start": "#1B2A39",
            "background_end": "#172432",
        }

    score = min(100.0, max(0.0, float(score_100)))
    if score <= 20:
        return {
            "accent": "#34D399",
            "border": "#34D399",
            "background_start": "#10352E",
            "background_end": "#102D37",
        }
    if score <= 40:
        return {
            "accent": "#2DD4BF",
            "border": "#2DD4BF",
            "background_start": "#0F343A",
            "background_end": "#102C3B",
        }
    if score <= 60:
        return {
            "accent": "#FBBF24",
            "border": "#FBBF24",
            "background_start": "#382D16",
            "background_end": "#292B2B",
        }
    if score <= 80:
        return {
            "accent": "#FB923C",
            "border": "#FB923C",
            "background_start": "#3A261A",
            "background_end": "#2C2730",
        }
    return {
        "accent": "#FB7185",
        "border": "#FB7185",
        "background_start": "#3B1F2A",
        "background_end": "#292330",
    }


def _risk_card_display_fields(
    risk_result: Mapping[str, Any],
    stock_name: str,
    ticker: str,
) -> dict[str, str]:
    """Build escaped display fields and severity colours for the risk card."""
    status = str(risk_result.get("assessment_status", "INSUFFICIENT_DATA"))
    score = risk_result.get("risk_score_10")
    provisional = risk_result.get("provisional_score_10")
    coverage = safe_num(risk_result.get("coverage_pct", 0))
    coverage = coverage if np.isfinite(coverage) else 0.0
    label = str(risk_result.get("risk_level", "INSUFFICIENT DATA"))

    score_label = "RISK SCORE"
    if status == "ASSESSED" and score is not None:
        score_value = safe_num(score)
        score_text = f"{score_value:.1f}/10" if np.isfinite(score_value) else "--/10"
        raw_score = safe_num(risk_result.get("risk_score_raw_100"))
        if not np.isfinite(raw_score) and np.isfinite(score_value):
            raw_score = score_value * 10.0
        palette = _risk_card_palette(raw_score, assessed=True)
        headline = label
        subline = (
            f"{int(risk_result.get('metrics_available', 0))}/"
            f"{int(risk_result.get('metrics_expected', 0))} inputs scored · "
            f"{coverage:.0f}% weighted data coverage"
        )
    else:
        provisional_value = safe_num(provisional)
        has_provisional_score = np.isfinite(provisional_value)
        # Keep the provisional number visible, but label it explicitly. The
        # assessment remains incomplete and uses the neutral palette until the
        # minimum evidence threshold is met; this is not an official rating.
        score_label = "PROVISIONAL SCORE" if has_provisional_score else "RISK SCORE"
        score_text = f"{provisional_value:.1f}/10" if has_provisional_score else "--/10"
        palette = _risk_card_palette(None, assessed=False)
        headline = "ASSESSMENT INCOMPLETE"
        subline = (
            f"{int(risk_result.get('metrics_available', 0))}/"
            f"{int(risk_result.get('metrics_expected', 0))} inputs scored · "
            f"{coverage:.0f}% weighted data coverage"
        )

    return {
        "stock_name": html_escape(str(stock_name), quote=True),
        "ticker": html_escape(str(ticker), quote=True),
        "headline": html_escape(headline, quote=True),
        "subline": html_escape(subline, quote=True),
        "score_label": html_escape(score_label, quote=True),
        "score": html_escape(score_text, quote=True),
        **palette,
    }


def render_risk_card_markup(
    risk_result: Mapping[str, Any],
    stock_name: str = "Stock",
    ticker: str = "",
) -> str:
    """Return a compact in-page risk card fragment (no iframe/document wrapper)."""
    fields = _risk_card_display_fields(risk_result, stock_name, ticker)
    return f"""<div class=\"sv-risk-summary-shell\">
  <section class=\"sv-risk-summary-card\" aria-label=\"Stock risk score\" style=\"--sv-risk-summary-accent:{fields['accent']};--sv-risk-summary-border:{fields['border']};--sv-risk-summary-bg-start:{fields['background_start']};--sv-risk-summary-bg-end:{fields['background_end']}\">
    <div class=\"sv-risk-summary-left\">
      <div class=\"sv-risk-summary-eyebrow\">RISK VIEW</div>
      <div class=\"sv-risk-summary-headline\">{fields['headline']}</div>
      <div class=\"sv-risk-summary-subline\">{fields['stock_name']} · {fields['subline']}</div>
    </div>
    <div class=\"sv-risk-summary-right\">
      <div class=\"sv-risk-summary-label\">{fields['score_label']}</div>
      <div class=\"sv-risk-summary-score\">{fields['score']}</div>
      <div class=\"sv-risk-summary-ticker\">{fields['ticker']}</div>
    </div>
  </section>
</div>"""


def render_risk_card_html(
    risk_result: Mapping[str, Any],
    stock_name: str = "Stock",
    ticker: str = "",
) -> str:
    """Render the compact risk card as a standalone HTML document."""
    markup = render_risk_card_markup(risk_result, stock_name=stock_name, ticker=ticker)
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>{html_escape(str(stock_name), quote=True)} · Risk View</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ width: 100%; min-height: 0; margin: 0; padding: 0; background: transparent; overflow: hidden; }}
  body {{ font-family: Inter, Arial, sans-serif; color: #f6fbff; }}
  .sv-risk-summary-shell {{ width: 560px; max-width: 100%; margin: 0; }}
  .sv-risk-summary-card {{ width: 100%; min-height: 92px; padding: 12px 16px; display: flex; align-items: center; justify-content: space-between; gap: 14px; border-left: 4px solid var(--sv-risk-summary-border, #27b9e6); border-radius: 11px; background: linear-gradient(110deg, var(--sv-risk-summary-bg-start, #102e3d) 0%, var(--sv-risk-summary-bg-end, #102a39) 100%); box-shadow: 0 7px 18px rgba(0,0,0,.16); }}
  .sv-risk-summary-left {{ min-width: 0; }}
  .sv-risk-summary-eyebrow, .sv-risk-summary-label {{ color: #a9c0ce; font-size: 10px; letter-spacing: 1.3px; font-weight: 800; }}
  .sv-risk-summary-eyebrow {{ margin-bottom: 6px; }}
  .sv-risk-summary-headline {{ color: var(--sv-risk-summary-accent); font-size: 23px; line-height: 1.08; font-weight: 900; }}
  .sv-risk-summary-subline {{ color: #c0d1dc; font-size: 11px; line-height: 1.35; margin-top: 7px; }}
  .sv-risk-summary-right {{ text-align: right; flex: 0 0 auto; }}
  .sv-risk-summary-label {{ margin-bottom: 3px; }}
  .sv-risk-summary-score {{ color: #fff; font-size: 38px; line-height: 1.05; font-weight: 900; letter-spacing: -1.5px; white-space: nowrap; }}
  .sv-risk-summary-ticker {{ color: #91aebb; font-size: 9px; margin-top: 3px; }}
  @media (max-width: 560px) {{
    .sv-risk-summary-card {{ min-height: 86px; padding: 11px 12px; gap: 9px; }}
    .sv-risk-summary-eyebrow, .sv-risk-summary-label {{ font-size: 9px; }}
    .sv-risk-summary-headline {{ font-size: 18px; }}
    .sv-risk-summary-subline {{ font-size: 9px; line-height: 1.3; }}
    .sv-risk-summary-score {{ font-size: clamp(25px, 7vw, 32px); }}
  }}
</style>
</head>
<body>{markup}</body>
</html>"""


def assess_and_render_stock_risk(
    fundamentals: Mapping[str, Any],
    historical_prices: pd.DataFrame | pd.Series | None = None,
    benchmark_prices: pd.DataFrame | pd.Series | None = None,
    stock_name: str = "Stock",
    ticker: str = "",
    sector: str | None = None,
    min_coverage: float = RISK_MIN_COVERAGE,
) -> tuple[dict[str, Any], str]:
    """Convenience helper returning the risk JSON and its HTML display card."""
    result = calculate_stock_risk(
        fundamentals,
        historical_prices=historical_prices,
        benchmark_prices=benchmark_prices,
        sector=sector,
        min_coverage=min_coverage,
    )
    return result, render_risk_card_html(result, stock_name=stock_name, ticker=ticker)
